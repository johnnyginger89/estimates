"""Rank classification from the card's corner index.

The detector warps every card into a *canonical* frame (card width
:data:`CANON_W` units, top-left corner at the origin, deskewed) and hands the
classifier the corner region :data:`INDEX_CROP` of that canonical card. The
classifier then

1. separates ink from paper (Otsu threshold, clamped to the local paper level),
2. keeps only ink components that are fully enclosed by card paper (this drops
   the felt around the rounded corner, card borders and the next overlapping
   card),
3. selects the rank glyph: the top-most significant component plus every
   component on the same text line (``"10"`` is two glyphs),
4. normalises the glyph's bounding box to :data:`TEMPLATE_SHAPE` (this is what
   makes the matching scale invariant) and computes normalised
   cross-correlation against every template over a small search of shifts and
   scales (multi-scale template matching),
5. turns the best score and the margin to the best *different-value* rank into
   a calibrated confidence.

Default templates are rendered from the built-in synthetic deck styles
(:data:`bjradar.recognition.synth.STYLES`). For a real table the user should
build templates from their own labelled crops with
:meth:`RankClassifier.from_labeled_samples` (crops produced by
:meth:`bjradar.recognition.detector.CardDetector.index_crops`).

The confidence is the probability-like score for the *value* (``J``/``Q``/``K``/``T``
are interchangeable for counting), calibrated on synthetic data so that correct
reads are mostly > 0.9 and ambiguous / partial glyphs fall below the counting
thresholds (``CountConfig.min_card_confidence`` = 0.60, ``flag_card_confidence`` = 0.90).
"""

from __future__ import annotations

import functools
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional, Sequence, Union

import cv2
import numpy as np

from ..core.cards import RANK_TO_INDEX, RANKS, normalize_rank

#: canonical card width in canonical units (pixels of the warped card)
CANON_W = 100
#: index crop (u0, v0, u1, v1) in canonical units relative to the card's top-left corner.
#: It extends outside the card so that small corner-localisation errors are tolerated.
INDEX_CROP = (-6, -6, 46, 40)
#: normalised glyph size (height, width)
TEMPLATE_SHAPE = (32, 24)

_SCALES = (0.88, 1.0, 1.12)
_PAD = 2  # shift search radius in template pixels


@dataclass
class GlyphPatch:
    """The rank glyph extracted from an index crop."""

    patch: np.ndarray  # float32 TEMPLATE_SHAPE, ink intensity 0..1
    aspect: float  # bbox width / height
    bbox: tuple[int, int, int, int]  # x, y, w, h in crop pixels
    contrast: float  # paper - ink grey level difference
    n_components: int


@dataclass
class Classification:
    rank: Optional[str]
    confidence: float
    score: float = 0.0
    margin: float = 0.0
    glyph_found: bool = False
    scores: dict[str, float] = field(default_factory=dict)


def _to_gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img


def extract_rank_glyph(crop: np.ndarray, visible_width: Optional[float] = None,
                       crop_origin: tuple[float, float] = (INDEX_CROP[0], INDEX_CROP[1])) -> Optional[GlyphPatch]:
    """Find the rank glyph in a canonical index crop (BGR or grey).

    ``visible_width`` (canonical units from the card's left edge) blanks out everything to the
    right of the visible part of a card that is covered by the next card of a fan.
    """
    gray = _to_gray(crop).astype(np.float32)
    h, w = gray.shape
    if h < 8 or w < 8:
        return None
    if visible_width is not None:
        cut = int(np.floor(visible_width - crop_origin[0] - 1.5))
        if cut < 10:
            return None
        if cut < w:
            gray = gray.copy()
            gray[:, cut:] = np.percentile(gray[:, :cut], 92)
    paper = float(np.percentile(gray, 92))
    dark = float(np.percentile(gray, 3))
    contrast = paper - dark
    if paper < 110 or contrast < 40:
        return None
    g8 = np.clip(gray, 0, 255).astype(np.uint8)
    otsu, _ = cv2.threshold(g8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thr = float(np.clip(otsu, paper - 0.75 * contrast, paper - 0.3 * contrast))
    edge_x = -crop_origin[0]  # the card's left edge in crop pixels
    found = _extract_at(gray, thr, paper, dark, contrast, edge_x)
    if found is None:
        # blur can merge the rank glyph with the suit pip below it; retry with a stricter threshold
        found = _extract_at(gray, paper - 0.78 * contrast, paper, dark, contrast, edge_x)
    return found


def _extract_at(gray: np.ndarray, thr: float, paper: float, dark: float, contrast: float,
                edge_x: float = 0.0) -> Optional[GlyphPatch]:
    h, w = gray.shape
    ink = (gray < thr).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    comps = []
    for i in range(1, n):
        x, y, cw, ch, area = stats[i]
        if x == 0 or y == 0 or x + cw >= w or y + ch >= h:
            continue  # touches the crop border: felt, card border, suit pip cut by the crop, ...
        if area < 6 or ch < 6:
            continue
        if cw <= 3 and ch >= 10:
            continue  # thin vertical line: card edge / shadow seam, not a glyph stroke
        if x + cw <= edge_x + 3:
            continue  # at or left of the card's own edge
        comps.append((i, int(x), int(y), int(cw), int(ch), int(area)))
    if not comps:
        return None
    max_area = max(c[5] for c in comps)
    big = [c for c in comps if c[5] >= 0.2 * max_area and c[4] >= 8]
    if not big:
        return None
    seed = min(big, key=lambda c: c[2])
    sy0, sy1 = seed[2], seed[2] + seed[4]
    group = [seed]
    gx0, gx1 = seed[1], seed[1] + seed[3]
    for c in sorted(comps, key=lambda c: c[1]):
        if c is seed:
            continue
        cy0, cy1 = c[2], c[2] + c[4]
        overlap = min(sy1, cy1) - max(sy0, cy0)
        if overlap < 0.5 * min(c[4], seed[4]):
            continue
        if c[4] < 0.45 * seed[4]:
            continue  # small blob on the same line (noise / pip fragment)
        gap = max(c[1] - gx1, gx0 - (c[1] + c[3]))
        if gap > 0.6 * seed[4]:
            continue
        group.append(c)
        gx0, gx1 = min(gx0, c[1]), max(gx1, c[1] + c[3])
    ids = np.array([c[0] for c in group])
    x0 = min(c[1] for c in group)
    y0 = min(c[2] for c in group)
    x1 = max(c[1] + c[3] for c in group)
    y1 = max(c[2] + c[4] for c in group)
    sel = np.isin(labels[y0:y1, x0:x1], ids).astype(np.uint8)
    sel = cv2.dilate(sel, np.ones((3, 3), np.uint8))
    sub = gray[y0:y1, x0:x1]
    ink_level = float(np.percentile(sub[sel > 0], 10)) if np.any(sel) else dark
    inten = np.clip((paper - sub) / max(paper - ink_level, 1.0), 0.0, 1.0) * sel
    patch = cv2.resize(inten.astype(np.float32), (TEMPLATE_SHAPE[1], TEMPLATE_SHAPE[0]), interpolation=cv2.INTER_AREA)
    return GlyphPatch(patch, (x1 - x0) / max(1, (y1 - y0)), (x0, y0, x1 - x0, y1 - y0), contrast, len(group))


def _normalise_rows(m: np.ndarray) -> np.ndarray:
    m = m.astype(np.float32)
    m = m - m.mean(axis=1, keepdims=True)
    n = np.linalg.norm(m, axis=1, keepdims=True)
    return m / np.maximum(n, 1e-6)


def _search_windows(patch: np.ndarray) -> np.ndarray:
    """Shifted / rescaled versions of ``patch`` as normalised row vectors (multi-scale search)."""
    th, tw = TEMPLATE_SHAPE
    out = []
    for s in _SCALES:
        sh, sw = max(4, int(round(th * s))), max(3, int(round(tw * s)))
        canvas = np.zeros((th + 2 * _PAD, tw + 2 * _PAD), np.float32)
        r = cv2.resize(patch, (sw, sh), interpolation=cv2.INTER_LINEAR)
        oy = (canvas.shape[0] - sh) // 2
        ox = (canvas.shape[1] - sw) // 2
        ya, xa = max(0, oy), max(0, ox)
        yb, xb = min(canvas.shape[0], oy + sh), min(canvas.shape[1], ox + sw)
        canvas[ya:yb, xa:xb] = r[ya - oy: yb - oy, xa - ox: xb - ox]
        win = np.lib.stride_tricks.sliding_window_view(canvas, (th, tw))
        out.append(win.reshape(-1, th * tw))
    return _normalise_rows(np.concatenate(out, axis=0))


@dataclass(frozen=True)
class Calibration:
    """Logistic calibration of (best score, value margin) -> confidence."""

    score_mid: float = 0.70
    score_scale: float = 0.045
    margin_mid: float = 0.085
    margin_scale: float = 0.025
    aspect_weight: float = 0.35

    def confidence(self, score: float, margin: float) -> float:
        a = 1.0 / (1.0 + np.exp(-(score - self.score_mid) / self.score_scale))
        b = 1.0 / (1.0 + np.exp(-(margin - self.margin_mid) / self.margin_scale))
        return float(a * b)


class RankClassifier:
    """Template-matching rank classifier for canonical corner-index crops."""

    def __init__(self, templates: np.ndarray, labels: Sequence[str], aspects: Sequence[float],
                 calibration: Optional[Calibration] = None, source: str = "custom") -> None:
        templates = np.asarray(templates, np.float32)
        if templates.ndim != 3 or templates.shape[1:] != TEMPLATE_SHAPE:
            raise ValueError(f"templates must have shape (N, {TEMPLATE_SHAPE[0]}, {TEMPLATE_SHAPE[1]})")
        if len(labels) != len(templates) or len(aspects) != len(templates):
            raise ValueError("labels / aspects must match templates")
        self.templates = templates
        self.labels = [normalize_rank(r) for r in labels]
        self.aspects = np.asarray(aspects, np.float32)
        self.calibration = calibration or Calibration()
        self.source = source
        self._matrix = _normalise_rows(templates.reshape(len(templates), -1))
        self._rank_ids = np.array([RANKS.index(r) for r in self.labels])
        self._values = np.array([RANK_TO_INDEX[r] for r in self.labels])
        self._log_aspects = np.log(np.maximum(self.aspects, 1e-3))

    # ------------------------------------------------------------------ construction
    @classmethod
    def default(cls) -> "RankClassifier":
        """Classifier with templates rendered from the built-in synthetic deck styles (cached)."""
        return _default_classifier()

    @classmethod
    def from_labeled_samples(cls, samples: Iterable[tuple[np.ndarray, str]], *, tight: bool = False,
                             include_defaults: bool = False, calibration: Optional[Calibration] = None
                             ) -> "RankClassifier":
        """Build templates from the user's own labelled crops.

        ``samples`` yields ``(image, rank)``. With ``tight=False`` (default) each image is a
        canonical index crop as returned by :meth:`CardDetector.index_crops`; with ``tight=True``
        it is a tight crop of the rank glyph only (dark ink on light background).
        Samples whose glyph cannot be extracted are skipped; a ``ValueError`` is raised if no
        usable sample remains or a rank is unknown.
        """
        temps: list[np.ndarray] = []
        labels: list[str] = []
        aspects: list[float] = []
        for img, rank in samples:
            r = normalize_rank(rank)
            if tight:
                g = _to_gray(img).astype(np.float32)
                paper = float(np.percentile(g, 95))
                ink = float(np.percentile(g, 5))
                inten = np.clip((paper - g) / max(paper - ink, 1.0), 0, 1)
                patch = cv2.resize(inten, (TEMPLATE_SHAPE[1], TEMPLATE_SHAPE[0]), interpolation=cv2.INTER_AREA)
                gp = GlyphPatch(patch, g.shape[1] / max(1, g.shape[0]), (0, 0, g.shape[1], g.shape[0]), paper - ink, 1)
            else:
                gp = extract_rank_glyph(img)
                if gp is None:
                    continue
            temps.append(gp.patch)
            labels.append(r)
            aspects.append(gp.aspect)
        if include_defaults:
            d = cls.default()
            temps.extend(list(d.templates))
            labels.extend(d.labels)
            aspects.extend(list(d.aspects))
        if not temps:
            raise ValueError("no usable labelled samples")
        return cls(np.stack(temps), labels, aspects, calibration, source="labeled")

    # ------------------------------------------------------------------ persistence
    def save(self, path: Union[str, Path]) -> None:
        c = self.calibration
        np.savez_compressed(
            Path(path),
            templates=self.templates,
            labels=np.array(self.labels),
            aspects=self.aspects,
            calibration=np.array([c.score_mid, c.score_scale, c.margin_mid, c.margin_scale, c.aspect_weight], np.float64),
            source=np.array(self.source),
        )

    @classmethod
    def load(cls, path: Union[str, Path]) -> "RankClassifier":
        with np.load(Path(path), allow_pickle=False) as data:
            cal = Calibration(*[float(v) for v in data["calibration"]])
            return cls(data["templates"], [str(x) for x in data["labels"]], data["aspects"], cal, str(data["source"]))

    # ------------------------------------------------------------------ inference
    @property
    def ranks(self) -> list[str]:
        return sorted(set(self.labels), key=RANKS.index)

    def classify_glyph(self, glyph: GlyphPatch) -> Classification:
        windows = _search_windows(glyph.patch)
        # cv2.gemm instead of numpy matmul: OpenBLAS thread start-up dominates such small products
        # (measured 20+ ms vs 0.3 ms per call on a busy 4-core host)
        sims = cv2.gemm(windows, self._matrix, 1.0, None, 0.0, flags=cv2.GEMM_2_T)  # (n_windows, n_templates)
        best = sims.max(axis=0)
        best = best - self.calibration.aspect_weight * np.abs(np.log(max(glyph.aspect, 1e-3)) - self._log_aspects)
        rank_scores: dict[str, float] = {}
        for r_id in np.unique(self._rank_ids):
            rank_scores[RANKS[r_id]] = float(best[self._rank_ids == r_id].max())
        top = max(rank_scores, key=rank_scores.get)
        s1 = rank_scores[top]
        v = RANK_TO_INDEX[top]
        others = [s for r, s in rank_scores.items() if RANK_TO_INDEX[r] != v]
        s2 = max(others) if others else -1.0
        margin = s1 - s2
        conf = self.calibration.confidence(s1, margin)
        return Classification(top, conf, s1, margin, True, rank_scores)

    def classify_crop(self, crop: np.ndarray, visible_width: Optional[float] = None) -> Classification:
        """Classify a canonical index crop (see :data:`INDEX_CROP`)."""
        glyph = extract_rank_glyph(crop, visible_width)
        if glyph is None:
            return Classification(None, 0.0)
        return self.classify_glyph(glyph)


def canonical_index_crop_from_card(card_bgr: np.ndarray, background: tuple[int, int, int] = (40, 100, 30)) -> np.ndarray:
    """Canonical index crop of an upright, unrotated card image (used to build templates)."""
    h, w = card_bgr.shape[:2]
    scale = CANON_W / w
    canon = cv2.resize(card_bgr, (CANON_W, int(round(h * scale))), interpolation=cv2.INTER_LINEAR)
    u0, v0, u1, v1 = INDEX_CROP
    out = np.empty((v1 - v0, u1 - u0, 3), np.uint8)
    out[:] = background
    ys, xs = max(0, v0), max(0, u0)
    out[ys - v0: min(v1, canon.shape[0]) - v0, xs - u0: min(u1, canon.shape[1]) - u0] = canon[ys:v1, xs:u1]
    return out


@functools.lru_cache(maxsize=1)
def _default_classifier() -> RankClassifier:
    from .synth import STYLES, render_card

    temps, labels, aspects = [], [], []
    bg = (40, 100, 30)
    for style in STYLES.values():
        for width in (56, 72, 100):
            for rank in RANKS:
                for suit in ("s",):
                    img, alpha = render_card(rank + suit, width, style)
                    a = alpha[..., None]
                    comp = (img.astype(np.float32) * a + np.array(bg, np.float32) * (1 - a)).astype(np.uint8)
                    crop = canonical_index_crop_from_card(comp, bg)
                    g = extract_rank_glyph(crop)
                    if g is None:  # pragma: no cover - built-in styles always yield a glyph
                        raise RuntimeError(f"cannot extract template glyph {rank}{suit} {style.name} {width}")
                    temps.append(g.patch)
                    labels.append(rank)
                    aspects.append(g.aspect)
    return RankClassifier(np.stack(temps), labels, aspects, source="builtin-synthetic")
