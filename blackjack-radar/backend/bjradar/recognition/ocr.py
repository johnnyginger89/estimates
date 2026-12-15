"""Shuffle / new-shoe banner and cut-card detection -> :class:`ShuffleEvidence` events.

Live-dealer interfaces show text banners ("SHUFFLING", "NEW SHOE", "LAST ROUND",
"PLACE YOUR BETS") and the dealer exposes a coloured plastic cut card when the
shoe is nearly finished. :class:`BannerDetector` watches the layout's banner and
cut-card regions:

* Banner text is read with Tesseract (``pytesseract``) when it is installed;
  otherwise a template matcher compares the banner text against rendered
  keyword templates (works for simple sans-serif banners only; lower
  confidences are reported in that mode).
* OCR only runs when the banner region contains text-like structure and its
  content changed since the last OCR call (cheap gating keeps the frame rate up).
* An observation must persist for ``stable_frames`` frames before an event is
  emitted, and each banner is reported once per appearance.

Confidences are deliberately conservative. A banner is evidence, not proof:
the core :class:`~bjradar.core.shoe.ShoeTracker` only confirms a new shoe when
*combined* evidence reaches ``shuffle_confirm_threshold`` (0.95), e.g.
"SHUFFLING" (0.85) + "NEW SHOE" (0.90) -> 0.985, or "SHUFFLING" + cut card
(0.70) -> 0.955. A single banner alone never confirms a shuffle.
"""

from __future__ import annotations

import difflib
import functools
import logging
import os
import re
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np

from ..core.events import EventSource, GamePhase, PhaseChanged, ShuffleEvidence, ShuffleEvidenceKind
from .layout import TableLayout, default_layout

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class BannerRule:
    name: str
    keywords: tuple[str, ...]
    kind: Optional[ShuffleEvidenceKind] = None
    phase: Optional[GamePhase] = None
    confidence_ocr: float = 0.8
    confidence_template: float = 0.65


DEFAULT_RULES: tuple[BannerRule, ...] = (
    BannerRule("shuffle", ("SHUFFLING", "SHUFFLE", "RESHUFFLING"), ShuffleEvidenceKind.ANNOUNCEMENT, None, 0.85, 0.70),
    BannerRule("new_shoe", ("NEW SHOE",), ShuffleEvidenceKind.NEW_SHOE_INDICATOR, None, 0.90, 0.75),
    BannerRule("cut_card", ("CUT CARD", "LAST ROUND", "LAST HAND"), ShuffleEvidenceKind.CUT_CARD, None, 0.75, 0.60),
    BannerRule("bets", ("PLACE YOUR BETS",), None, GamePhase.BETTING, 1.0, 1.0),
)


def tesseract_available() -> bool:
    """True when pytesseract and the tesseract binary are usable."""
    try:
        import pytesseract

        pytesseract.get_tesseract_version()
        return True
    except Exception:  # pragma: no cover - depends on the host
        return False


def _normalise_text(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^A-Z ]", " ", text.upper())).strip()


def keyword_ratio(text: str, keyword: str) -> float:
    """Best fuzzy match ratio of ``keyword`` against any word window of ``text``."""
    text = _normalise_text(text)
    if not text:
        return 0.0
    words = text.split(" ")
    n = len(keyword.split(" "))
    best = 0.0
    for i in range(len(words)):
        for m in (n - 1, n, n + 1):
            if m < 1 or i + m > len(words):
                continue
            cand = " ".join(words[i:i + m])
            best = max(best, difflib.SequenceMatcher(None, cand, keyword).ratio())
    return best


@functools.lru_cache(maxsize=64)
def _keyword_templates(keyword: str) -> list[np.ndarray]:
    out = []
    for font in (cv2.FONT_HERSHEY_DUPLEX, cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_TRIPLEX):
        for thick in (2, 3):
            (tw, th), base = cv2.getTextSize(keyword, font, 1.5, thick)
            img = np.zeros((th + base + 10, tw + 10), np.uint8)
            cv2.putText(img, keyword, (5, th + 5), font, 1.5, 255, thick, cv2.LINE_AA)
            ys, xs = np.nonzero(img > 60)
            out.append(img[ys.min(): ys.max() + 1, xs.min(): xs.max() + 1].astype(np.float32))
    return out


@dataclass
class _RuleState:
    streak: int = 0
    absent: int = 10**6
    armed: bool = True


@dataclass
class BannerReading:
    text: str
    engine: str
    matches: dict[str, float] = field(default_factory=dict)  # rule name -> match ratio
    cut_card: bool = False


class BannerDetector:
    """Detects shuffle-related banners and the cut card in the layout's regions."""

    def __init__(self, layout: Optional[TableLayout] = None, *, use_tesseract: Optional[bool] = None,
                 rules: tuple[BannerRule, ...] = DEFAULT_RULES, stable_frames: int = 2, rearm_frames: int = 6,
                 cut_card_confidence: float = 0.70, cut_card_min_area_frac: float = 0.35,
                 cut_card_hsv_low: tuple[int, int, int] = (18, 110, 140),
                 cut_card_hsv_high: tuple[int, int, int] = (38, 255, 255),
                 min_ratio: float = 0.80, min_text_contrast: float = 45.0, stroke_kernel_frac: float = 0.12,
                 change_threshold: float = 90.0, refresh_frames: int = 8) -> None:
        self.layout = layout or default_layout()
        self.use_tesseract = tesseract_available() if use_tesseract is None else bool(use_tesseract)
        if self.use_tesseract and not tesseract_available():
            raise RuntimeError("use_tesseract=True but pytesseract / the tesseract binary is not available")
        self.engine = "tesseract" if self.use_tesseract else "template"
        self.rules = rules
        self.stable_frames = stable_frames
        self.rearm_frames = rearm_frames
        self.cut_card_confidence = cut_card_confidence
        self.cut_card_min_area_frac = cut_card_min_area_frac
        self.cut_low, self.cut_high = cut_card_hsv_low, cut_card_hsv_high
        self.min_ratio = min_ratio
        self.min_text_contrast = min_text_contrast
        self.stroke_kernel_frac = stroke_kernel_frac
        self.change_threshold = change_threshold
        self.refresh_frames = refresh_frames
        self._last_box: Optional[tuple[int, int, int, int]] = None
        self._cached_frames = 0
        self._state: dict[str, _RuleState] = {r.name: _RuleState() for r in rules}
        self._cut = _RuleState()
        self._last_sig: Optional[np.ndarray] = None
        self._last_text = ""
        self.ocr_calls = 0
        self.last_reading: Optional[BannerReading] = None

    # ------------------------------------------------------------------ reading
    def read(self, frame: np.ndarray) -> BannerReading:
        """Read the banner text and cut-card presence of one frame (no state change except OCR caching)."""
        H, W = frame.shape[:2]
        text = ""
        if self.layout.banner is not None:
            x0, y0, x1, y1 = self.layout.banner.to_px(W, H)
            roi = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
            text = self._read_text(roi)
        matches = {}
        for rule in self.rules:
            ratio = max((keyword_ratio(text, k) for k in rule.keywords), default=0.0)
            if ratio >= self.min_ratio:
                matches[rule.name] = ratio
        reading = BannerReading(text, self.engine, matches, self._cut_card_present(frame))
        self.last_reading = reading
        return reading

    def _read_text(self, roi: np.ndarray) -> str:
        if roi.size == 0:
            return ""
        ink = self.text_mask(roi)
        if ink is None:
            self._last_sig = None
            self._last_box = None
            self._last_text = ""
            return ""
        # re-read only when the text visibly changed (stroke signature or text extent) - robust to
        # noise and small shifts - and in any case every ``refresh_frames`` frames
        sig = cv2.resize(ink, (96, 16), interpolation=cv2.INTER_AREA).astype(np.float32)
        ys, xs = np.nonzero(ink)
        box = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
        if self._last_sig is not None and self._last_box is not None and self._cached_frames < self.refresh_frames:
            tol = 0.04 * ink.shape[1]
            same_box = all(abs(a - b) <= tol for a, b in zip(box, self._last_box))
            if same_box and float(np.percentile(np.abs(sig - self._last_sig), 99)) < self.change_threshold:
                self._cached_frames += 1
                return self._last_text
        self._last_sig = sig
        self._last_box = box
        self._cached_frames = 0
        pad = 8
        y0, y1 = max(0, ys.min() - pad), min(ink.shape[0], ys.max() + pad + 1)
        x0, x1 = max(0, xs.min() - pad), min(ink.shape[1], xs.max() + pad + 1)
        binary = 255 - ink[y0:y1, x0:x1]  # black text on white
        if binary.shape[0] < 60:
            binary = cv2.resize(binary, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
        text = self._ocr(binary) if self.use_tesseract else self._template_text(binary)
        self._last_text = text
        return text

    def text_mask(self, roi: np.ndarray) -> Optional[np.ndarray]:
        """Binary mask (255 = ink) of thin high-contrast strokes in a grey ROI, or ``None`` if there is no text.

        Uses a morphological top-hat (bright text) or black-hat (dark text), so the
        banner box, felt and gradients behind the text do not matter.
        """
        k = max(5, int(round(roi.shape[0] * self.stroke_kernel_frac)) | 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        g = cv2.GaussianBlur(roi, (3, 3), 0)
        tophat = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, kernel)
        blackhat = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, kernel)
        pw = float(np.percentile(tophat, 99.5))
        pb = float(np.percentile(blackhat, 99.5))
        resp, peak = (tophat, pw) if pw >= pb else (blackhat, pb)
        if peak < self.min_text_contrast:
            return None
        _, mask = cv2.threshold(resp, max(self.min_text_contrast * 0.6, 0.45 * peak), 255, cv2.THRESH_BINARY)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        keep = np.zeros(n, bool)
        min_h = 0.12 * roi.shape[0]
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] >= 8 and stats[i, cv2.CC_STAT_HEIGHT] >= min_h:
                keep[i] = True
        mask = (keep[labels] * 255).astype(np.uint8)
        frac = float((mask > 0).mean())
        if frac < 0.002 or frac > 0.35:
            return None
        return mask

    def _ocr(self, binary: np.ndarray) -> str:
        import pytesseract

        self.ocr_calls += 1
        # one OCR thread: tesseract's OpenMP pool is much slower than single-threaded on busy hosts
        os.environ.setdefault("OMP_THREAD_LIMIT", "1")
        try:
            raw = pytesseract.image_to_string(binary, config="--psm 7", timeout=5)
        except Exception as exc:  # pragma: no cover - tesseract runtime failure
            log.warning("tesseract failed: %s", exc)
            return ""
        return _normalise_text(raw)

    def _template_text(self, binary: np.ndarray) -> str:
        """Fallback without Tesseract: return the best matching keyword (or ``""``)."""
        self.ocr_calls += 1
        ink = (binary < 128).astype(np.uint8)
        ys, xs = np.nonzero(ink)
        if len(xs) < 20:
            return ""
        crop = ink[ys.min(): ys.max() + 1, xs.min(): xs.max() + 1].astype(np.float32) * 255.0
        best_kw, best = "", 0.0
        for rule in self.rules:
            for kw in rule.keywords:
                for tpl in _keyword_templates(kw):
                    aspect_t = tpl.shape[1] / tpl.shape[0]
                    aspect_c = crop.shape[1] / crop.shape[0]
                    if abs(np.log(aspect_t / aspect_c)) > 0.25:
                        continue
                    t = cv2.resize(tpl, (crop.shape[1], crop.shape[0]), interpolation=cv2.INTER_AREA)
                    a = crop - crop.mean()
                    b = t - t.mean()
                    score = float((a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-6))
                    if score > best:
                        best_kw, best = kw, score
        return best_kw if best >= 0.6 else ""

    def _cut_card_present(self, frame: np.ndarray) -> bool:
        rect = self.layout.cut_card or self.layout.burn
        if rect is None:
            return False
        H, W = frame.shape[:2]
        x0, y0, x1, y1 = rect.to_px(W, H)
        roi = frame[y0:y1, x0:x1]
        if roi.size == 0:
            return False
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        m = cv2.inRange(hsv, self.cut_low, self.cut_high)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        card_h = (self.layout.card_height_rel or 0.10) * H
        card_area = card_h * card_h / self.layout.card_aspect
        for c in contours:
            area = cv2.contourArea(c)
            if area < self.cut_card_min_area_frac * card_area:
                continue
            (_, _), (rw, rh), _ = cv2.minAreaRect(c)
            if rw * rh > 0 and area / (rw * rh) >= 0.8:
                return True
        return False

    # ------------------------------------------------------------------ events
    def process(self, frame: np.ndarray, ts: float, table_id: str) -> list:
        """Read the frame and return newly confirmed banner / cut-card events."""
        reading = self.read(frame)
        events: list = []
        for rule in self.rules:
            st = self._state[rule.name]
            ratio = reading.matches.get(rule.name)
            if ratio is None:
                st.streak = 0
                st.absent += 1
                if st.absent >= self.rearm_frames:
                    st.armed = True
                continue
            st.absent = 0
            st.streak += 1
            if st.streak >= self.stable_frames and st.armed:
                st.armed = False
                events.append(self._rule_event(rule, ratio, reading.text, ts, table_id))
        st = self._cut
        if reading.cut_card:
            st.absent = 0
            st.streak += 1
            if st.streak >= self.stable_frames and st.armed:
                st.armed = False
                events.append(ShuffleEvidence(table_id=table_id, ts=ts, source=EventSource.VISION,
                                              kind=ShuffleEvidenceKind.CUT_CARD, confidence=self.cut_card_confidence,
                                              detail="cut card visible"))
        else:
            st.streak = 0
            st.absent += 1
            if st.absent >= self.rearm_frames:
                st.armed = True
        return events

    def _rule_event(self, rule: BannerRule, ratio: float, text: str, ts: float, table_id: str):
        if rule.phase is not None:
            return PhaseChanged(table_id=table_id, ts=ts, source=EventSource.VISION, phase=rule.phase)
        base = rule.confidence_ocr if self.use_tesseract else rule.confidence_template
        conf = base if ratio >= 0.95 else base * ratio * 0.9
        assert rule.kind is not None
        return ShuffleEvidence(table_id=table_id, ts=ts, source=EventSource.VISION, kind=rule.kind,
                               confidence=round(conf, 3), detail=f"banner text {text!r} ({self.engine}, match {ratio:.2f})")
