"""Reader of a live blackjack game's crisp DIGITAL UI: hand-total badges and card icons.

Read-only image analysis of a frame of the screen region the user marked. Nothing here captures,
clicks, types or talks to a browser.

What it reads (regions come from the profile's ``layout.json`` ``extra.digital``, see
:mod:`bjradar.recognition.digital_layout`):

* **Total badges** ("pills"): a uniformly filled rounded badge with contrasting text. In a badge
  region the reader finds every closed, rounded shape of about the expected height (an edge map is
  flood-filled from the region border: whatever the border cannot reach is enclosed), checks that
  both ends are rounded (a badge cut by a chat pop-up or the region edge is refused), separates the
  text from the fill colour, segments the glyphs and classifies each one (``0-9``, ``/``, and the
  letters of ``BJ`` / ``BUST``). The text must parse as a badge (``"17"``, ``"7/17"``, ``"BJ"``,
  ``"BUST"``), otherwise the region is *unreadable*.
* **Card icons** (single-seat games): small white rounded cards in a row; each icon's rank glyph
  (top half) is classified as ``A 2 3 4 5 6 7 8 9 10 J Q K``. Icons are grouped into hands by the
  gaps between them; an irregular gap (a hidden icon) or a cut icon makes the row unreadable.

Glyph templates are rendered from the common UI fonts available on the computer (OpenCV's built-in
Hershey fonts plus TrueType fonts such as DejaVu Sans, Liberation Sans, Inter, FreeSans, Arial when
installed) and from templates LEARNT on this very table (:class:`LearnedTemplates`, filled by the
self-checking tracker only from rounds that fully reconciled). Every glyph gets a normalised
cross-correlation score and a margin to the best other class; a badge's confidence is its weakest
glyph's.

Per-frame readings flicker during animations (badge fade-ins, cards in flight). :class:`Stabilizer`
only accepts a region reading once it was identical in ``K`` consecutive frames.

Honest limits: the region geometry, the badge look and the fonts come from a SIMULATED look-alike
(:mod:`bjradar.recognition.pragmatic_synth`, whose badge font is one of the template fonts). Nothing
here has been tested on a real Pragmatic Play stream.
"""

from __future__ import annotations

import functools
import json
import math
import os
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence, Union

import cv2
import numpy as np

from .digital_layout import DigitalLayout

__all__ = [
    "BADGE_CHARS", "ICON_RANKS", "GlyphBank", "LearnedTemplates", "Pill", "BadgeRegionRead", "Icon",
    "IconRowRead", "FrameRead", "DigitalReader", "Stabilizer", "parse_badge", "BadgeValue", "font_paths",
]

#: glyph classes of total badges
BADGE_CHARS = tuple("0123456789/") + ("B", "J", "U", "S", "T")
#: rank labels of card icons (``10`` is one label: the whole "10" glyph pair is classified at once)
ICON_RANKS = ("A", "2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K")
_ICON_TO_RANK = {"10": "T"}
_DIGITS = frozenset("0123456789/")
_LETTERS = frozenset("BJUST")

GW, GH = 16, 24  # normalised glyph size

_TTF_CANDIDATES = (
    "DejaVuSans-Bold.ttf", "DejaVuSans.ttf", "LiberationSans-Bold.ttf", "LiberationSans-Regular.ttf",
    "FreeSansBold.ttf", "FreeSans.ttf", "Inter-Bold.otf", "Inter-SemiBold.otf", "Inter-Regular.otf",
    "Carlito-Bold.ttf", "Arial Bold.ttf", "arialbd.ttf", "Arial.ttf", "arial.ttf", "Roboto-Bold.ttf",
    "Roboto-Regular.ttf", "Helvetica.ttc", "SegoeUI-Bold.ttf", "segoeuib.ttf", "Verdana Bold.ttf", "verdanab.ttf",
)
_FONT_DIRS = ("/usr/share/fonts", "/usr/local/share/fonts", os.path.expanduser("~/.fonts"),
              os.path.expanduser("~/.local/share/fonts"), "/Library/Fonts", "/System/Library/Fonts",
              os.path.expanduser("~/Library/Fonts"), "C:\\Windows\\Fonts")


@functools.lru_cache(maxsize=1)
def font_paths() -> tuple[str, ...]:
    """Paths of the common UI fonts found on this computer (read-only file lookup)."""
    want = {n.lower() for n in _TTF_CANDIDATES}
    found: dict[str, str] = {}
    for d in _FONT_DIRS:
        if not os.path.isdir(d):
            continue
        for root, _dirs, files in os.walk(d):
            for f in files:
                if f.lower() in want and f.lower() not in found:
                    found[f.lower()] = os.path.join(root, f)
    return tuple(found[n.lower()] for n in _TTF_CANDIDATES if n.lower() in found)


# ======================================================================================= glyphs
def normalise_glyph(mask: np.ndarray) -> Optional[tuple[np.ndarray, float]]:
    """``(zero-mean unit-norm GHxGW vector image, aspect w/h)`` of a binary/grey ink mask (``None`` if empty)."""
    if mask is None or mask.size == 0:
        return None
    m = mask.astype(np.float32)
    if m.max() <= 0:
        return None
    ys, xs = np.nonzero(m > 0.25 * m.max())
    if len(xs) == 0:
        return None
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    m = m[y0:y1, x0:x1]
    h, w = m.shape
    aspect = w / float(h)
    # keep narrow glyphs narrow: scale by height, centre horizontally (a '1' must not become a block)
    tw = max(1, min(GW, int(round(GH * aspect))))
    g = cv2.resize(m, (tw, GH), interpolation=cv2.INTER_AREA)
    out = np.zeros((GH, GW), np.float32)
    ox = (GW - tw) // 2
    out[:, ox:ox + tw] = g
    out -= out.mean()
    n = float(np.linalg.norm(out))
    if n < 1e-6:
        return None
    return out / n, aspect


def _render_cv(text: str, font: int, thick_rel: float) -> np.ndarray:
    h = 48
    (_, th), _ = cv2.getTextSize(text, font, 1.0, 1)
    scale = h / max(th, 1)
    t = max(1, int(round(h * thick_rel)))
    (tw, th2), base = cv2.getTextSize(text, font, scale, t)
    img = np.zeros((th2 + base + 24, tw + 24), np.uint8)
    cv2.putText(img, text, (12, th2 + 12), font, scale, 255, t, cv2.LINE_AA)
    return img


def _render_ttf(text: str, path: str) -> Optional[np.ndarray]:
    try:
        from PIL import Image, ImageDraw, ImageFont
    except Exception:  # pragma: no cover - Pillow is optional
        return None
    try:
        font = ImageFont.truetype(path, 56)
    except Exception:
        return None
    img = Image.new("L", (56 * max(1, len(text)) + 40, 100), 0)
    ImageDraw.Draw(img).text((20, 10), text, fill=255, font=font)
    return np.array(img)


def _fill_holes(mask: np.ndarray) -> np.ndarray:
    m = mask.astype(np.uint8)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = np.zeros_like(m)
    cv2.drawContours(out, cnts, -1, 1, -1)
    return out > 0


def _split_touching(g: np.ndarray, n: int) -> Optional[list[np.ndarray]]:
    """Split a component of ``n`` touching characters at the weakest ink columns."""
    h, w = g.shape
    proj = g.sum(axis=0)
    cuts = []
    for k in range(1, n):
        c = w * k / n
        lo, hi = int(max(1, c - 0.22 * w)), int(min(w - 1, c + 0.22 * w))
        if cuts:
            lo = max(lo, cuts[-1] + 2)
        if hi <= lo:
            return None
        cuts.append(lo + int(np.argmin(proj[lo:hi])))
    edges = [0] + cuts + [w]
    out = [_trim(g[:, a:b]) for a, b in zip(edges, edges[1:])]
    if any(p.shape[1] < 2 for p in out):
        return None
    return out


def _trim(p: np.ndarray) -> np.ndarray:
    """Drop faint columns at both ends of a cut piece (remnants of the neighbouring character)."""
    cs = p.sum(axis=0)
    if cs.size == 0 or cs.max() <= 0:
        return p
    keep = np.nonzero(cs >= 0.2 * cs.max())[0]
    return p[:, keep[0]:keep[-1] + 1]


def _separate(g: np.ndarray) -> Optional[list[np.ndarray]]:
    """Pieces of touching characters that come apart at a higher ink threshold (``None`` if they do not)."""
    h, w = g.shape
    top = float(g.max())
    for f in (0.45, 0.55, 0.65, 0.75):
        m = (g > f * top).astype(np.uint8)
        n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
        parts = [i for i in range(1, n) if st[i, 3] >= 0.5 * h]
        if len(parts) < 2 or len(parts) > 3:
            continue
        parts.sort(key=lambda i: st[i, 0])
        spans = [(st[i, 0], st[i, 0] + st[i, 2]) for i in parts]
        if any(b[0] < a[1] for a, b in zip(spans, spans[1:])) or any((b - a) / float(h) > 1.0 for a, b in spans):
            continue
        # cut half-way between the pieces, keep the full grey glyphs
        cuts = [int((a[1] + b[0]) / 2) for a, b in zip(spans, spans[1:])]
        edges = [0] + cuts + [w]
        return [_trim(g[:, a:b]) for a, b in zip(edges, edges[1:])]
    return None


def _components(mask: np.ndarray, min_area: int) -> list[np.ndarray]:
    n, lab, stats, _ = cv2.connectedComponentsWithStats((mask > 127).astype(np.uint8), 8)
    out = []
    for i in sorted(range(1, n), key=lambda k: stats[k, 0]):
        if stats[i, 4] >= min_area:
            x, y, w, h = stats[i, :4]
            out.append(((lab[y:y + h, x:x + w] == i) * 255).astype(np.uint8))
    return out


@functools.lru_cache(maxsize=4)
def _font_bank(kind: str) -> tuple[tuple[str, np.ndarray, float], ...]:
    """Templates ``(label, normalised glyph, aspect)`` rendered from the local fonts.

    ``kind`` = ``badge`` (single characters) or ``icon`` (rank labels, "10" as one glyph)."""
    labels = BADGE_CHARS if kind == "badge" else ICON_RANKS
    renders: list[tuple[str, np.ndarray]] = []
    cv_fonts = [(cv2.FONT_HERSHEY_SIMPLEX, 0.10), (cv2.FONT_HERSHEY_SIMPLEX, 0.16), (cv2.FONT_HERSHEY_DUPLEX, 0.13),
                (cv2.FONT_HERSHEY_DUPLEX, 0.09), (cv2.FONT_HERSHEY_TRIPLEX, 0.10), (cv2.FONT_HERSHEY_COMPLEX, 0.10)]
    for lab in labels:
        for f, t in cv_fonts:
            renders.append((lab, _render_cv(lab, f, t)))
        for p in font_paths():
            img = _render_ttf(lab, p)
            if img is not None:
                renders.append((lab, img))
    out = []
    for lab, img in renders:
        if kind == "badge":
            comps = _components(img, 20)
            if len(comps) != 1:
                continue  # a font that draws the glyph in pieces is not a usable template
            g = comps[0]
        else:
            g = img
        ng = normalise_glyph(g)
        if ng is not None:
            out.append((lab, ng[0], ng[1]))
    return tuple(out)


class LearnedTemplates:
    """Glyph / icon templates learnt on ONE table (per table + profile), persisted as ``.npz``.

    Only the self-checking tracker adds samples, and only from rounds that fully reconciled (every
    hand's card values add up to the final badge, the dealer's play is consistent with the rules).
    Samples are labels the table itself established - no user labels. At most ``per_class`` most
    recent samples are kept per class."""

    def __init__(self, path: Optional[Path] = None, per_class: int = 12) -> None:
        self.path = Path(path) if path is not None else None
        self.per_class = per_class
        self.samples: dict[str, dict[str, list[tuple[np.ndarray, float]]]] = {"badge": {}, "icon": {}}
        self.added = 0
        self.dirty = False
        if self.path is not None and self.path.is_file():
            try:
                self._load()
            except Exception:  # a damaged file is ignored (templates are relearnt)
                self.samples = {"badge": {}, "icon": {}}

    def _load(self) -> None:
        assert self.path is not None
        with np.load(self.path, allow_pickle=False) as z:
            meta = json.loads(str(z["meta"]))
            for i, (kind, lab, aspect) in enumerate(meta["items"]):
                self.samples.setdefault(kind, {}).setdefault(lab, []).append((z[f"g{i}"].astype(np.float32), float(aspect)))

    def add(self, kind: str, label: str, glyph: Optional[np.ndarray], aspect: float) -> None:
        if glyph is None:
            return
        lst = self.samples.setdefault(kind, {}).setdefault(label, [])
        lst.append((glyph.astype(np.float32), float(aspect)))
        del lst[:-self.per_class]
        self.added += 1
        self.dirty = True

    def bank(self, kind: str) -> list[tuple[str, np.ndarray, float]]:
        return [(lab, g, a) for lab, lst in self.samples.get(kind, {}).items() for g, a in lst]

    def counts(self) -> dict:
        return {k: {lab: len(v) for lab, v in d.items()} for k, d in self.samples.items()}

    def save(self) -> None:
        if self.path is None or not self.dirty:
            return
        items, arrays = [], {}
        for kind, d in self.samples.items():
            for lab, lst in d.items():
                for g, a in lst:
                    arrays[f"g{len(items)}"] = g
                    items.append([kind, lab, a])
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + ".tmp.npz")
        np.savez_compressed(tmp, meta=np.array(json.dumps({"version": 1, "items": items})), **arrays)
        os.replace(tmp, self.path)
        self.dirty = False


class GlyphBank:
    """Classifies normalised glyphs against font templates + templates learnt on this table."""

    def __init__(self, kind: str, learned: Optional[LearnedTemplates] = None) -> None:
        self.kind = kind
        self.learned = learned
        fb = _font_bank(kind)
        self._labels = [l for l, _, _ in fb]
        self._mat = np.stack([g.ravel() for _, g, _ in fb]) if fb else np.zeros((0, GW * GH), np.float32)
        self._aspects = np.array([a for _, _, a in fb], np.float32)

    def classify(self, glyph: np.ndarray, aspect: float, allowed: Optional[frozenset] = None,
                 min_score: float = 0.0, min_margin: float = 0.0) -> tuple[Optional[str], float, float]:
        """``(label, score, margin)``: best normalised correlation (minus an aspect penalty) and its
        margin over the best template of any other label.

        Font templates and templates learnt on this table are ranked separately. The learnt bank
        is only consulted once it holds at least ``MIN_LEARNED_PER_LABEL`` samples of every
        candidate label (a bank missing the true label would pick a wrong one with confidence).
        When both banks pass ``min_score`` / ``min_margin`` and disagree, the glyph is unreadable."""
        font = self._rank(self._labels, self._mat, self._aspects, glyph, aspect, allowed)
        learnt = None
        if self.learned is not None:
            lb = self.learned.bank(self.kind)
            if lb:
                cand = set(self._labels) if allowed is None else (set(self._labels) & set(allowed))
                have = Counter(l for l, _, _ in lb)
                if cand and all(have.get(l, 0) >= MIN_LEARNED_PER_LABEL for l in cand):
                    learnt = self._rank([l for l, _, _ in lb], np.stack([g.ravel() for _, g, _ in lb]),
                                        np.array([a for _, _, a in lb], np.float32), glyph, aspect, allowed)
        if learnt is None or learnt[0] is None:
            return font
        if font[0] == learnt[0]:
            return font[0], max(font[1], learnt[1]), max(font[2], learnt[2])
        f_ok = font[0] is not None and font[1] >= min_score and font[2] >= min_margin
        l_ok = learnt[1] >= min_score and learnt[2] >= min_margin
        if f_ok and l_ok:
            return None, 0.0, 0.0  # the two banks disagree: unreadable
        return learnt if l_ok else font

    @staticmethod
    def _rank(labels, mat, aspects, glyph, aspect, allowed) -> tuple[Optional[str], float, float]:
        if mat.shape[0] == 0:
            return None, 0.0, 0.0
        s = mat @ glyph.ravel()
        s = s - 0.35 * np.abs(np.log(np.maximum(aspect, 0.05) / np.maximum(aspects, 0.05)))
        best: dict[str, float] = {}
        for lab, v in zip(labels, s):
            if allowed is not None and lab not in allowed:
                continue
            if v > best.get(lab, -9.0):
                best[lab] = float(v)
        if not best:
            return None, 0.0, 0.0
        ranked = sorted(best.items(), key=lambda kv: -kv[1])
        top, score = ranked[0]
        second = ranked[1][1] if len(ranked) > 1 else -1.0
        return top, score, score - second


#: the learnt bank of a glyph kind is used only once every candidate label has this many samples
MIN_LEARNED_PER_LABEL = 3


# ======================================================================================= badge text
@dataclass(frozen=True)
class BadgeValue:
    """What a badge text says: ``kind`` = hard | soft | blackjack | bust; ``hard`` (aces = 1) is
    ``None`` for ``"BUST"``; ``total`` is the best total (``None`` for ``"BUST"``)."""

    text: str
    kind: str
    hard: Optional[int]
    total: Optional[int]


_SOFT_RE = re.compile(r"^(\d{1,2})/(\d{1,2})$")


def parse_badge(text: Optional[str]) -> Optional[BadgeValue]:
    """Parse a badge text; ``None`` if it is not a valid total display."""
    if not text:
        return None
    if text == "BJ":
        return BadgeValue(text, "blackjack", 11, 21)
    if text == "BUST":
        return BadgeValue(text, "bust", None, None)
    m = _SOFT_RE.match(text)
    if m:
        a, b = int(m.group(1)), int(m.group(2))
        if 1 <= a <= 10 and b == a + 10 and b <= 20 and not text.startswith("0") and not m.group(2).startswith("0"):
            return BadgeValue(text, "soft", a, b)
        return None
    if text.isdigit() and not text.startswith("0"):
        n = int(text)
        if 2 <= n <= 30:
            return BadgeValue(text, "bust" if n > 21 else "hard", n, n)
    return None


# ======================================================================================= results
@dataclass
class Pill:
    text: Optional[str]
    confidence: float
    bbox: tuple[int, int, int, int]  # x, y, w, h in frame px
    glyphs: list = field(default_factory=list, repr=False)  # [(normalised glyph, aspect, label)] for learning

    @property
    def value(self) -> Optional[BadgeValue]:
        return parse_badge(self.text)


@dataclass
class BadgeRegionRead:
    """``state`` = ``empty`` (nothing there) | ``read`` (every pill read) | ``unreadable``."""

    owner: Union[int, str]
    state: str
    pills: list[Pill] = field(default_factory=list)
    reason: str = ""

    @property
    def key(self) -> Optional[tuple]:
        if self.state == "empty":
            return ()
        if self.state == "read":
            return tuple(p.text for p in self.pills)
        return None


@dataclass
class Icon:
    rank: Optional[str]  # canonical rank (T for "10"), None = unread
    confidence: float
    group: int
    bbox: tuple[int, int, int, int]
    glyph: Any = field(default=None, repr=False)  # (normalised glyph, aspect)


@dataclass
class IconRowRead:
    owner: str
    state: str
    icons: list[Icon] = field(default_factory=list)
    reason: str = ""

    @property
    def groups(self) -> list[list[Icon]]:
        out: list[list[Icon]] = []
        for ic in self.icons:
            while len(out) <= ic.group:
                out.append([])
            out[ic.group].append(ic)
        return out

    @property
    def key(self) -> Optional[tuple]:
        if self.state == "empty":
            return ()
        if self.state == "read":
            return tuple(tuple(i.rank for i in g) for g in self.groups)
        return None


@dataclass
class FrameRead:
    blank: bool
    badges: dict[Any, BadgeRegionRead] = field(default_factory=dict)
    icons: dict[str, IconRowRead] = field(default_factory=dict)
    ms: float = 0.0

    def keys(self) -> dict:
        """Hashable reading per region: ``("badge", owner)`` / ``("icons", owner)`` -> key (None = unreadable)."""
        out: dict = {}
        for o, r in self.badges.items():
            out[("badge", o)] = None if self.blank else r.key
        for o, r in self.icons.items():
            out[("icons", o)] = None if self.blank else r.key
        return out


# ======================================================================================= reader
@dataclass
class ReaderConfig:
    min_glyph_score: float = 0.62
    min_glyph_margin: float = 0.04
    fused_check_aspect: float = 0.75  # single glyphs wider than this are also tried as two touching ones
    word_relax: float = 0.1  # lower per-glyph floor for the four-letter word BUST only
    min_icon_score: float = 0.60
    min_icon_margin: float = 0.04
    canny_low: int = 40
    canny_high: int = 110
    #: a frame (almost) uniform / black does not show the table: no reading at all
    blank_std_max: float = 4.0
    blank_mean_max: float = 14.0


class DigitalReader:
    """Reads every badge / icon region of a frame of the marked table region."""

    def __init__(self, layout: DigitalLayout, learned: Optional[LearnedTemplates] = None,
                 config: Optional[ReaderConfig] = None) -> None:
        self.layout = layout
        self.cfg = config or ReaderConfig()
        self.learned = learned
        self.badge_bank = GlyphBank("badge", learned)
        self.icon_bank = GlyphBank("icon", learned)

    # ------------------------------------------------------------------ frame
    def read(self, frame: np.ndarray) -> FrameRead:
        t0 = time.perf_counter()
        H, W = frame.shape[:2]
        g = frame[::4, ::4].mean(axis=2) if frame.ndim == 3 else frame[::4, ::4]
        blank = float(g.std()) <= self.cfg.blank_std_max or float(g.mean()) <= self.cfg.blank_mean_max
        out = FrameRead(blank=blank)
        if blank:
            out.ms = (time.perf_counter() - t0) * 1000.0
            return out
        for kind, owner, (x0, y0, x1, y1) in self.layout.regions_px(W, H):
            crop = frame[y0:y1, x0:x1]
            if kind in ("badge", "player_badges"):
                r = self.read_badges(crop, owner, (x0, y0))
                out.badges[owner] = r
            elif kind == "icons":
                out.icons[str(owner)] = self.read_icons(crop, str(owner), (x0, y0))
        out.ms = (time.perf_counter() - t0) * 1000.0
        return out

    # ------------------------------------------------------------------ badges
    def _enclosed(self, crop: np.ndarray) -> np.ndarray:
        """Mask of everything enclosed by edges (not reachable from the crop border)."""
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, self.cfg.canny_low, self.cfg.canny_high)
        edges = cv2.dilate(edges, np.ones((2, 2), np.uint8))
        h, w = edges.shape
        free = (edges == 0).astype(np.uint8)
        ff = np.zeros((h + 2, w + 2), np.uint8)
        ff[1:-1, 1:-1] = 1 - free  # mask: edges block the fill
        flood = free.copy() * 255
        for (x, y) in [(x, 0) for x in range(w)] + [(x, h - 1) for x in range(w)] + \
                      [(0, y) for y in range(h)] + [(w - 1, y) for y in range(h)]:
            if flood[y, x] == 255 and ff[y + 1, x + 1] == 0:
                cv2.floodFill(flood, ff, (x, y), 128)
        inside = (flood == 255).astype(np.uint8)
        # give the enclosed areas their edge ring back
        return cv2.dilate(inside, np.ones((5, 5), np.uint8)) & ((flood != 128).astype(np.uint8))

    def read_badges(self, crop: np.ndarray, owner, origin: tuple[int, int]) -> BadgeRegionRead:
        h, w = crop.shape[:2]
        if h < 8 or w < 8:
            return BadgeRegionRead(owner, "unreadable", reason="region too small")
        exp_h = 0.6 * h
        inside = self._enclosed(crop)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(inside, 8)
        pills: list[Pill] = []
        foreign = False
        for i in range(1, n):
            x, y, bw, bh, area = stats[i]
            if area < 0.12 * exp_h * exp_h:
                continue  # speckle
            if not (0.6 * exp_h <= bh <= 1.45 * exp_h) or bw < 0.9 * bh or y <= 0 or y + bh >= h or x <= 0 or x + bw >= w:
                foreign = True
                continue
            m = _fill_holes(lab[y:y + bh, x:x + bw] == i)
            area = int(m.sum())
            cols = m.sum(axis=0).astype(np.float32)
            k = max(1, int(round(0.08 * bw)))
            if cols[:k].mean() > 0.85 * bh or cols[-k:].mean() > 0.85 * bh or area < 0.62 * bw * bh:
                foreign = True  # not a complete rounded badge (cut by an overlay / the region edge)
                continue
            pills.append(self._read_pill(crop[y:y + bh, x:x + bw], m, (origin[0] + x, origin[1] + y, bw, bh)))
        pills.sort(key=lambda p: p.bbox[0])
        if not pills:
            return BadgeRegionRead(owner, "unreadable" if foreign else "empty",
                                   reason="something that is not a badge" if foreign else "")
        if foreign or any(p.text is None for p in pills):
            return BadgeRegionRead(owner, "unreadable", pills, reason="badge text not readable")
        return BadgeRegionRead(owner, "read", pills)

    def _read_pill(self, img: np.ndarray, m: np.ndarray, bbox) -> Pill:
        if m.shape[0] < 32:
            # small badges: work on a smoothly upscaled copy (keeps thin gaps / counters apart)
            f = 32.0 / m.shape[0]
            img = cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
            m = cv2.resize(m.astype(np.uint8), (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
        bh = m.shape[0]
        er = max(1, int(round(0.12 * bh)))
        interior = cv2.erode(m.astype(np.uint8), np.ones((2 * er + 1, 2 * er + 1), np.uint8)) > 0
        if interior.sum() < 10:
            return Pill(None, 0.0, bbox)
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
        fill = np.median(lab[interior], axis=0)
        dist = np.linalg.norm(lab - fill, axis=2)
        dist[~interior] = 0
        vals = dist[interior]
        if vals.max() < 35:
            return Pill(None, 0.0, bbox)  # no text contrast (fading badge)
        t, _ = cv2.threshold(np.clip(vals, 0, 255).astype(np.uint8).reshape(-1, 1), 0, 255,
                             cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        ink = ((dist > max(float(t), 35.0)) & interior).astype(np.uint8) * 255
        n, labm, stats, _ = cv2.connectedComponentsWithStats((ink > 0).astype(np.uint8), 8)
        comps = [i for i in range(1, n) if stats[i, 4] >= max(3, 0.004 * bh * bh) and stats[i, 3] >= 0.25 * bh]
        if not comps or len(comps) > 6:
            return Pill(None, 0.0, bbox)
        comps.sort(key=lambda i: stats[i, 0])
        hmax = max(stats[i, 3] for i in comps)
        if any(stats[i, 3] < 0.55 * hmax for i in comps):
            return Pill(None, 0.0, bbox)  # a fragment, not a character
        glyph_imgs = []
        for i in comps:
            x, y, gw, gh = stats[i, :4]
            glyph_imgs.append(np.where(labm[y:y + gh, x:x + gw] == i, dist[y:y + gh, x:x + gw], 0).astype(np.float32))
        # a badge is all digits (and "/") or all letters (BJ / BUST): read it with each alphabet and keep
        # the reading that parses (5 vs S, 8 vs B, 1 vs J are told apart by the rest of the badge)
        best_pill: Optional[Pill] = None
        for alphabet in (_DIGITS, _LETTERS):
            res = self._read_text(glyph_imgs, alphabet)
            if res is None:
                continue
            text, conf, glyphs = res
            if parse_badge(text) is not None and (best_pill is None or conf > best_pill.confidence):
                best_pill = Pill(text, round(conf, 3), bbox, glyphs)
        if best_pill is None and len(glyph_imgs) == 4:
            # the whole word "BUST" is four glyphs that must all agree in order; its letters may be read
            # with a lower per-glyph floor (a digit badge never has four glyphs without a "/"). Relaxed
            # reads are never learnt from.
            res = self._read_text(glyph_imgs, _LETTERS, relax=self.cfg.word_relax)
            if res is not None and res[0] == "BUST":
                best_pill = Pill("BUST", round(res[1], 3), bbox, [])
        return best_pill or Pill(None, 0.0, bbox)

    def _read_text(self, glyph_imgs: list[np.ndarray], allowed: frozenset,
                   relax: float = 0.0) -> Optional[tuple[str, float, list]]:
        text, conf, glyphs = "", 1.0, []
        for g in glyph_imgs:
            gh, gw = g.shape
            best = None
            asp = gw / float(gh)
            if asp <= 1.0:
                best = self._classify_pieces([g], allowed=allowed, relax=relax)
                if asp > self.cfg.fused_check_aspect:
                    # as wide as two narrow characters touching ("21" at small sizes): if it also reads
                    # as two characters, the reading is ambiguous -> unreadable, never a guess
                    alt = self._split_read(g, allowed, relax)
                    if alt is not None and (best is None or alt[0] != best[0]):
                        if best is not None:
                            return None
                        best = alt
            elif asp <= 2.6:
                # touching characters: first try to separate them at a higher ink threshold (natural
                # gaps); a forced cut at the weakest ink column must pass stricter thresholds and its
                # pieces are never used as learning samples
                best = self._split_read(g, allowed, relax)
            if best is None:
                return None
            text += best[0]
            conf = min(conf, best[1])
            glyphs.extend(best[2])
        return text, conf, glyphs

    def _split_read(self, g: np.ndarray, allowed: frozenset, relax: float = 0.0) -> Optional[tuple[str, float, list]]:
        """Read one component as several touching characters: natural separation at a higher ink
        threshold first; a forced cut at the weakest ink columns must pass stricter thresholds and its
        pieces are never used as learning samples."""
        nat = _separate(g)
        if nat is not None:
            best = self._classify_pieces(nat, allowed=allowed, relax=relax)
            if best is not None:
                return best
        best = None
        for n in (2, 3):
            pieces = _split_touching(g, n)
            res = self._classify_pieces(pieces, strict=True, allowed=allowed) if pieces is not None else None
            if res is not None and (best is None or res[1] > best[1]):
                best = (res[0], res[1], [])
        return best

    def _classify_pieces(self, pieces: list[np.ndarray], strict: bool = False,
                         allowed: Optional[frozenset] = None,
                         relax: float = 0.0) -> Optional[tuple[str, float, list]]:
        text, conf, glyphs = "", 1.0, []
        min_score = self.cfg.min_glyph_score + (0.1 if strict else 0.0) - relax
        min_margin = self.cfg.min_glyph_margin + (0.08 if strict else 0.0)
        for piece in pieces:
            ng = normalise_glyph(piece)
            if ng is None:
                return None
            c, score, margin = self.badge_bank.classify(*ng, allowed=allowed, min_score=min_score, min_margin=min_margin)
            if c is None or score < min_score or margin < min_margin:
                return None
            text += c
            conf = min(conf, float(score))
            glyphs.append((ng[0], ng[1], c))
        return text, conf, glyphs

    # ------------------------------------------------------------------ icons
    def read_icons(self, crop: np.ndarray, owner: str, origin: tuple[int, int]) -> IconRowRead:
        h, w = crop.shape[:2]
        if h < 8 or w < 8:
            return IconRowRead(owner, "unreadable", reason="region too small")
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        white = ((hsv[..., 2] >= 185) & (hsv[..., 1] <= 60)).astype(np.uint8)
        # the rank / suit ink inside a white icon belongs to the icon
        closed = cv2.morphologyEx(white, cv2.MORPH_CLOSE, np.ones((2, 2), np.uint8))
        cnts, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        exp_h = 0.86 * h
        boxes, foreign = [], False
        for c in cnts:
            x, y, bw, bh = cv2.boundingRect(c)
            if bw * bh < 0.05 * exp_h * exp_h:
                continue
            ok = 0.6 * exp_h <= bh <= 1.12 * exp_h and 0.5 <= bw / float(bh) <= 0.95 and y > 0 and y + bh < h
            fill = cv2.contourArea(c) / float(max(1, bw * bh))
            if not ok or fill < 0.8 or x + bw >= w:
                foreign = True
                continue
            boxes.append((x, y, bw, bh))
        if not boxes:
            return IconRowRead(owner, "unreadable" if foreign else "empty")
        if foreign:
            return IconRowRead(owner, "unreadable", reason="an icon is cut / covered")
        boxes.sort()
        iw = float(np.median([b[2] for b in boxes]))
        if boxes[0][0] > 0.6 * iw:
            return IconRowRead(owner, "unreadable", reason="first icon missing (row starts late)")
        icons, group = [], 0
        for k, (x, y, bw, bh) in enumerate(boxes):
            if k:
                gap = (x - boxes[k - 1][0]) / iw
                if gap < 0.95:
                    return IconRowRead(owner, "unreadable", reason="overlapping icons")
                if gap >= 1.95:
                    return IconRowRead(owner, "unreadable", reason="irregular gap (a hidden icon?)")
                if gap >= 1.42:
                    group += 1
            rank, conf, glyph = self._read_icon(crop[y:y + bh, x:x + bw])
            icons.append(Icon(rank, conf, group, (origin[0] + x, origin[1] + y, bw, bh), glyph))
        if any(i.rank is None for i in icons):
            return IconRowRead(owner, "unreadable", icons, reason="icon rank not readable")
        return IconRowRead(owner, "read", icons)

    def _read_icon(self, img: np.ndarray) -> tuple[Optional[str], float, Any]:
        h, w = img.shape[:2]
        top = img[int(0.04 * h):int(0.52 * h), int(0.06 * w):int(0.94 * w)]
        hsv = cv2.cvtColor(top, cv2.COLOR_BGR2HSV)
        ink = np.clip((255.0 - hsv[..., 2].astype(np.float32)) + np.maximum(hsv[..., 1].astype(np.float32) - 60, 0), 0, 255)
        ink[ink < 60] = 0
        ng = normalise_glyph(ink)
        if ng is None:
            return None, 0.0, None
        lab, score, margin = self.icon_bank.classify(*ng, min_score=self.cfg.min_icon_score, min_margin=self.cfg.min_icon_margin)
        if lab is None or score < self.cfg.min_icon_score or margin < self.cfg.min_icon_margin:
            return None, round(float(score), 3), ng
        return _ICON_TO_RANK.get(lab, lab), round(float(score), 3), ng


# ======================================================================================= stability
class Stabilizer:
    """Accepts a region's reading once it was the same in ``k`` consecutive frames.

    ``update(keys, ts)`` returns ``{region: (key, first_ts)}`` for regions whose STABLE reading
    changed in this frame (``first_ts`` = time of the first of the ``k`` frames). ``last_seen[region]``
    is the last time the region's current stable reading was seen in a raw frame (an unreadable or
    different raw reading does not move it)."""

    def __init__(self, k: int = 2) -> None:
        self.k = max(1, int(k))
        self.run: dict = {}  # region -> (key, count, first_ts)
        self.stable: dict = {}
        self.last_seen: dict = {}

    def update(self, keys: dict, ts: float) -> dict:
        changed = {}
        for region, key in keys.items():
            if key is None:
                self.run.pop(region, None)
                continue
            if region in self.stable and self.stable[region] == key:
                self.last_seen[region] = ts
            prev = self.run.get(region)
            if prev is not None and prev[0] == key:
                cnt, first = prev[1] + 1, prev[2]
            else:
                cnt, first = 1, ts
            self.run[region] = (key, cnt, first)
            if cnt >= self.k and self.stable.get(region, object()) != key:
                self.stable[region] = key
                self.last_seen[region] = ts
                changed[region] = (key, first)
        return changed

    def reset(self) -> None:
        self.run.clear()
        self.stable.clear()
        self.last_seen.clear()


# ======================================================================================= banners
BANNER_WORDS = {"SHUFFLING": "shuffle", "SHUFFLE": "shuffle", "RESHUFFLING": "shuffle", "NEW SHOE": "new_shoe"}


@functools.lru_cache(maxsize=1)
def _word_bank() -> tuple[tuple[str, np.ndarray, float], ...]:
    out = []
    for word in BANNER_WORDS:
        imgs = [_render_cv(word, f, t) for f, t in ((cv2.FONT_HERSHEY_SIMPLEX, 0.10), (cv2.FONT_HERSHEY_DUPLEX, 0.13),
                                                     (cv2.FONT_HERSHEY_TRIPLEX, 0.10), (cv2.FONT_HERSHEY_COMPLEX, 0.10))]
        imgs += [i for i in (_render_ttf(word, p) for p in font_paths()) if i is not None]
        for img in imgs:
            nw = _norm_word(img)
            if nw is not None:
                out.append((word, nw[0], nw[1]))
    return tuple(out)


def _norm_word(mask: np.ndarray) -> Optional[tuple[np.ndarray, float]]:
    ys, xs = np.nonzero(mask > 0.3 * max(1, mask.max()))
    if len(xs) < 10:
        return None
    m = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.float32)
    aspect = m.shape[1] / float(m.shape[0])
    g = cv2.resize(m, (160, 20), interpolation=cv2.INTER_AREA)
    g -= g.mean()
    n = float(np.linalg.norm(g))
    return (g / n, aspect) if n > 1e-6 else None


def read_banner_word(frame: np.ndarray, rect) -> tuple[Optional[str], float]:
    """``(word, score)`` of a shuffle-screen banner (SHUFFLING / NEW SHOE ...) in ``rect`` (layout Rect)."""
    H, W = frame.shape[:2]
    x0, y0, x1, y1 = rect.to_px(W, H)
    roi = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    if roi.size == 0:
        return None, 0.0
    if float(roi.std()) < 12:
        return None, 0.0
    t, _ = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    ink = np.where(roi > max(t, 150), roi, 0).astype(np.float32)
    nw = _norm_word(ink)
    if nw is None:
        return None, 0.0
    best, score = None, -1.0
    for word, g, a in _word_bank():
        s = float((g * nw[0]).sum()) - 0.5 * abs(math.log(max(nw[1], 0.05) / max(a, 0.05)))
        if s > score:
            best, score = word, s
    return (best, score) if score >= 0.6 else (None, score)
