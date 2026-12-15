"""Card detection in table frames.

Algorithm (per frame):

1. **Card mask** - pixels that are card paper (bright, unsaturated) or clearly
   *not felt* (Lab colour far from the felt colour, estimated as the median of
   the regions of interest). Ink, card backs and occluders are therefore part
   of the mask; felt and faint felt printing are not.
2. **Blobs** - connected components of the mask. Overlapping (fanned) cards of
   one hand form one blob.
3. **Card edges** - inside each blob, near-vertical straight edges at least
   ``min_edge_frac`` x card height long are found with Canny + probabilistic
   Hough. Fans are dealt left to right with later cards on top, so every
   visible card contributes exactly one *left* edge: the blob's outer left
   boundary for the first card and the border/shadow line of each overlaying
   card for the others. Edges whose right side is outside the blob are outer
   *right* edges and are ignored.
4. **Corner localisation** - the top-left corner is the top of the left edge
   moved up by the corner radius, refined with a vertical paper profile.
5. **Orientation** - a left edge only ~1/aspect of the card height long, with
   no card overlapping it from the right, is a sideways (doubled) card.
6. **Canonical warp** - the corner region is warped (deskewed, scale
   normalised) to the classifier's canonical frame; everything right of the
   next card's edge is blanked.
7. **Face up / face down** - face-up cards show paper around the index; a
   textured non-paper region is a card back (``face_up=False``, ``rank=None``);
   uniform yellow is the cut card (not a playing card, ignored); anything else
   is reported as face-up but unrecognised (``rank=None``, ``confidence=0``)
   so that the tracker can report it as *missed* instead of guessing.

Assumptions (documented limits): cards are roughly upright (within
``max_tilt_deg``), fanned left-to-right with later cards on top, the corner
index is visible, card size is approximately known (from the layout) or
estimated from the blobs, and faces are light with dark/red ink.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional, Sequence

import cv2
import numpy as np

from ..core.cards import RANK_TO_INDEX
from .classifier import CANON_W, INDEX_CROP, Classification, RankClassifier


@dataclass
class Detection:
    """One card found in a frame."""

    bbox: tuple[int, int, int, int]  # x, y, w, h (axis-aligned, full card extent incl. covered part)
    rank: Optional[str]
    confidence: float
    face_up: bool
    center: tuple[float, float]
    corner: tuple[float, float] = (0.0, 0.0)  # top-left corner in card orientation
    angle_deg: float = 0.0  # tilt of the card's left edge from vertical (clockwise positive)
    orientation: str = "portrait"  # or "landscape" (sideways doubled card)
    card_size: tuple[float, float] = (0.0, 0.0)  # (width, height) of the card in portrait orientation
    visible_fraction: float = 1.0  # visible width / card width (fanned cards)
    score: float = 0.0
    margin: float = 0.0

    @property
    def value(self) -> Optional[int]:
        from ..core.cards import RANK_TO_INDEX

        return None if self.rank is None else RANK_TO_INDEX[self.rank]


@dataclass
class DetectorConfig:
    card_height_px: Optional[float] = None
    card_aspect: float = 1.40
    #: card paper: V >= white_v_min and S <= white_s_max (HSV, 0..255)
    white_v_min: int = 150
    white_s_max: int = 70
    #: Lab tolerances around the felt colour (L, a, b)
    felt_tolerance: tuple[int, int, int] = (45, 14, 14)
    canny_low: int = 25
    canny_high: int = 70
    min_edge_frac: float = 0.42
    max_tilt_deg: float = 10.0
    landscape_max_frac: float = 0.93
    min_coverage: float = 0.72
    face_up_paper_min: float = 0.40
    #: a sideways (doubled) card whose first index reads below this confidence is also read at its
    #: second, diagonally opposite index
    alt_index_below: float = 0.90
    face_down_paper_max: float = 0.20
    back_texture_min: float = 7.0
    min_blob_area_frac: float = 0.25
    #: HSV range of the cut card (yellow plastic by default)
    cut_card_hsv_low: tuple[int, int, int] = (18, 110, 140)
    cut_card_hsv_high: tuple[int, int, int] = (38, 255, 255)
    corner_radius_frac: float = 0.075
    #: fraction of a candidate edge's length that must be covered by edge pixels
    min_edge_fill: float = 0.72
    #: detections whose index corners are closer than this (fraction of the card width) are one card
    duplicate_corner_frac: float = 0.25


@dataclass
class _Edge:
    x0: float  # x at y0
    y0: float
    y1: float
    slope: float  # dx/dy
    kind: str = "left"

    def x_at(self, y: float) -> float:
        return self.x0 + self.slope * (y - self.y0)

    @property
    def length(self) -> float:
        return self.y1 - self.y0


class _LabelMask:
    """Read-only boolean view ``labels == idx`` evaluated lazily at the indexed positions."""

    def __init__(self, labels: np.ndarray, idx: int) -> None:
        self.labels = labels
        self.idx = idx
        self.shape = labels.shape

    def __getitem__(self, key):
        return self.labels[key] == self.idx


# canonical working region around the corner (u0, v0, u1, v1), canonical units
_WORK = (-8, -16, 50, 62)


class CardDetector:
    """Finds cards (face up with rank, or face down) in BGR frames."""

    def __init__(self, classifier: Optional[RankClassifier] = None, config: Optional[DetectorConfig] = None) -> None:
        self.classifier = classifier or RankClassifier.default()
        self.config = config or DetectorConfig()
        self._est_card_h: Optional[float] = None
        self.last_felt_lab: Optional[tuple[int, int, int]] = None

    # ------------------------------------------------------------------ public API
    def detect(self, frame: np.ndarray, rois: Optional[Sequence[tuple[int, int, int, int]]] = None,
               card_height_px: Optional[float] = None) -> list[Detection]:
        """Detect cards in ``frame``; ``rois`` are pixel rectangles ``(x0, y0, x1, y1)`` to search."""
        return [d for d, _ in self._detect(frame, rois, card_height_px, want_crops=False)]

    def index_crops(self, frame: np.ndarray, rois: Optional[Sequence[tuple[int, int, int, int]]] = None,
                    card_height_px: Optional[float] = None) -> list[tuple[Detection, np.ndarray]]:
        """Detections of face-up cards with their canonical index crop (for labelling own templates)."""
        return [(d, c) for d, c in self._detect(frame, rois, card_height_px, want_crops=True) if c is not None]

    # ------------------------------------------------------------------ internals
    def _detect(self, frame: np.ndarray, rois, card_height_px, want_crops: bool) -> list[tuple[Detection, Optional[np.ndarray]]]:
        if frame is None or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("frame must be a BGR image (H, W, 3)")
        cfg = self.config
        H, W = frame.shape[:2]
        roi_mask = np.zeros((H, W), np.uint8)
        if rois:
            for x0, y0, x1, y1 in rois:
                roi_mask[max(0, y0):min(H, y1), max(0, x0):min(W, x1)] = 255
        else:
            roi_mask[:] = 255
        blur = cv2.GaussianBlur(frame, (5, 5), 0)
        hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)
        lab = cv2.cvtColor(blur, cv2.COLOR_BGR2LAB)
        gray = cv2.cvtColor(cv2.GaussianBlur(frame, (3, 3), 0), cv2.COLOR_BGR2GRAY)

        white = cv2.inRange(hsv, (0, 0, cfg.white_v_min), (180, cfg.white_s_max, 255))
        sample = lab[::7, ::7][roi_mask[::7, ::7] > 0]
        if len(sample) == 0:
            return []
        felt = np.median(sample, axis=0)
        self.last_felt_lab = tuple(int(v) for v in felt)
        tol = np.array(cfg.felt_tolerance, np.float64)
        lo = np.clip(felt - tol, 0, 255)
        hi = np.clip(felt + tol, 0, 255)
        feltmask = cv2.inRange(lab, tuple(float(v) for v in lo), tuple(float(v) for v in hi))
        mask = cv2.bitwise_or(white, cv2.bitwise_not(feltmask))
        mask = cv2.bitwise_and(mask, roi_mask)
        k3 = np.ones((3, 3), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k3)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k3)

        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        card_h = card_height_px or cfg.card_height_px or self._estimate_card_height(stats[1:])
        if card_h is None or card_h < 12:
            return []
        card_w = card_h / cfg.card_aspect
        min_area = cfg.min_blob_area_frac * card_w * card_h

        out: list[tuple[Detection, Optional[np.ndarray]]] = []
        for i in range(1, n):
            x, y, w, h, area = (int(v) for v in stats[i])
            if area < min_area or w < 0.45 * card_w or h < 0.45 * card_w:
                continue
            out.extend(self._process_blob(frame, gray, hsv, labels, i, (x, y, w, h), card_w, card_h, want_crops))
        return self._suppress_duplicates(out, card_w)

    @staticmethod
    def _quality(d: Detection) -> tuple:
        return (d.rank is not None or not d.face_up, d.confidence, d.visible_fraction)

    def _suppress_duplicates(self, items: list[tuple[Detection, Optional[np.ndarray]]],
                             card_w: float) -> list[tuple[Detection, Optional[np.ndarray]]]:
        """Drop detections describing the same card as a better one (same orientation, nearby index corner)."""
        if len(items) < 2:
            return items
        order = sorted(range(len(items)), key=lambda i: self._quality(items[i][0]), reverse=True)
        kept: list[int] = []
        radius = self.config.duplicate_corner_frac * card_w
        for i in order:
            d = items[i][0]
            dup = False
            for j in kept:
                e = items[j][0]
                if d.orientation != e.orientation:
                    continue
                if math.hypot(d.corner[0] - e.corner[0], d.corner[1] - e.corner[1]) <= radius:
                    dup = True
                    break
            if not dup:
                kept.append(i)
        kept.sort()
        return [items[i] for i in kept]

    def _estimate_card_height(self, stats: np.ndarray) -> Optional[float]:
        """Rough card height from blob heights when no layout size is configured (EMA over frames)."""
        if len(stats) == 0:
            return self._est_card_h
        # single cards (h/w ~1.4) and fanned hands (wider than tall) both have the card height as blob height
        hs = [s[3] for s in stats if s[4] > 400 and 0.45 < s[3] / max(1, s[2]) < 1.9]
        if not hs:
            return self._est_card_h
        est = float(np.percentile(hs, 75)) * 0.97
        self._est_card_h = est if self._est_card_h is None else 0.8 * self._est_card_h + 0.2 * est
        return self._est_card_h

    def _process_blob(self, frame, gray, hsv, labels, idx, bbox, card_w, card_h, want_crops):
        cfg = self.config
        x, y, w, h = bbox
        H, W = gray.shape
        pad = 4
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(W, x + w + pad), min(H, y + h + pad)
        sub_mask = (labels[y0:y1, x0:x1] == idx).astype(np.uint8) * 255
        sub_gray = gray[y0:y1, x0:x1]
        edges = cv2.Canny(sub_gray, cfg.canny_low, cfg.canny_high)
        boundary = cv2.morphologyEx(sub_mask, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
        edges = cv2.bitwise_or(edges, boundary)
        edges = cv2.bitwise_and(edges, cv2.dilate(sub_mask, np.ones((5, 5), np.uint8)))
        # keep only edge pixels with a predominantly horizontal gradient (i.e. vertical edges): this removes
        # diagonal card-back patterns whose crossings would otherwise line up into false vertical lines
        gx = cv2.Sobel(sub_gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(sub_gray, cv2.CV_32F, 0, 1, ksize=3)
        mgx = cv2.Sobel(sub_mask, cv2.CV_32F, 1, 0, ksize=3)
        mgy = cv2.Sobel(sub_mask, cv2.CV_32F, 0, 1, ksize=3)
        vertical = ((np.abs(gx) > 1.8 * np.abs(gy)) | (np.abs(mgx) > 1.8 * np.abs(mgy))).astype(np.uint8) * 255
        horizontal = ((np.abs(gy) > 1.8 * np.abs(gx)) | (np.abs(mgy) > 1.8 * np.abs(mgx))).astype(np.uint8) * 255
        hedges = cv2.dilate(cv2.bitwise_and(edges, horizontal), np.ones((3, 1), np.uint8)) > 0
        hctx = (hedges, x0, y0)
        edges = cv2.bitwise_and(edges, vertical)
        min_len = int(cfg.min_edge_frac * card_h)
        segs = [(sx + x0, sy0 + y0, sy1 + y0, slope) for sx, sy0, sy1, slope in
                self._vertical_segments(edges, min_len, card_h)]
        clusters = self._cluster(segs, card_w, card_h)
        full_mask = _LabelMask(labels, idx)
        lefts: list[_Edge] = []
        for e in clusters:
            kind = self._edge_side(full_mask, e, card_w)
            if kind == "left":
                lefts.append(e)
        lefts.sort(key=lambda e: e.x_at((e.y0 + e.y1) / 2))
        # drop inner lines just right of a left edge (white-bordered backs, double borders)
        kept: list[_Edge] = []
        for e in lefts:
            if kept and self._overlap_y(kept[-1], e) > 0.3 * card_h and \
                    e.x_at((e.y0 + e.y1) / 2) - kept[-1].x_at((e.y0 + e.y1) / 2) < 0.15 * card_w:
                continue
            kept.append(e)

        results = []
        for i, e in enumerate(kept):
            # the next card to the right that covers this card's index band (top ~40 % of the card)
            nxt = None
            band = _Edge(e.x0, e.y0, e.y0 + 0.4 * card_h, e.slope)
            for f in kept[i + 1:]:
                if self._overlap_y(band, f) > 0.15 * card_h:
                    nxt = f
                    break
            det = self._card_from_edge(frame, gray, hsv, full_mask, e, nxt, card_w, card_h, want_crops, hctx)
            if det is not None:
                results.append(det)
        if not kept:
            det = self._card_from_rect(frame, gray, hsv, full_mask, bbox, card_w, card_h, want_crops, hctx)
            if det is not None:
                results.append(det)
        return results


    def _vertical_segments(self, edges: np.ndarray, min_len: int, card_h: float) -> list[tuple[float, float, float, float]]:
        """Near-vertical straight segments ``(x_at_y0, y0, y1, slope)`` in an edge map.

        Standard Hough transform (restricted to near-vertical angles) proposes lines; the
        supporting extent of each line is then measured on the edge map (with +/-1 px tolerance
        and small gaps), which is more reliable than the probabilistic Hough's greedy walk.
        """
        cfg = self.config
        h, w = edges.shape
        tilt = math.radians(cfg.max_tilt_deg)
        thr = max(8, int(0.6 * min_len))
        cands = []
        for lo, hi in ((0.0, tilt), (math.pi - tilt, math.pi)):
            L = cv2.HoughLines(edges, 1, np.pi / 180, thr, min_theta=lo, max_theta=hi)
            if L is not None:
                cands.extend(np.asarray(L).reshape(-1, 2).tolist())
        if not cands:
            return []
        dil = cv2.dilate(edges, np.ones((1, 3), np.uint8)) > 0
        ys = np.arange(h, dtype=np.float32)
        gap = max(2, int(0.06 * card_h))
        found: list[tuple[float, float, float, float, float]] = []  # (length, x_top, y0, y1, slope)
        for rho, theta in cands[:80]:
            c, sn = math.cos(theta), math.sin(theta)
            if abs(c) < 1e-6:
                continue
            xs = (rho - ys * sn) / c
            slope = -sn / c
            xi = np.round(xs).astype(int)
            ok = (xi >= 0) & (xi < w)
            on = np.zeros(h, bool)
            on[ok] = dil[ys[ok].astype(int), xi[ok]]
            idx = np.nonzero(on)[0]
            if len(idx) < min_len * cfg.min_edge_fill:
                continue
            # longest run allowing gaps <= gap
            breaks = np.nonzero(np.diff(idx) > gap + 1)[0]
            starts = np.concatenate(([0], breaks + 1))
            ends = np.concatenate((breaks, [len(idx) - 1]))
            lens = idx[ends] - idx[starts]
            k = int(np.argmax(lens))
            y_a, y_b = int(idx[starts[k]]), int(idx[ends[k]])
            length = y_b - y_a
            # a real card edge is (nearly) continuous; chains of glyph / pip edges are not
            if length >= min_len and on[y_a: y_b + 1].mean() >= cfg.min_edge_fill:
                found.append((float(length), float(xs[y_a]), float(y_a), float(y_b), float(slope)))
        # non-maximum suppression: keep the longest segment among near-coincident ones
        found.sort(key=lambda t: -t[0])
        kept: list[tuple[float, float, float, float]] = []
        for length, x_top, y_a, y_b, slope in found:
            ym = (y_a + y_b) / 2
            xm = x_top + slope * (ym - y_a)
            dup = False
            for kx, ky0, ky1, ksl in kept:
                if min(y_b, ky1) - max(y_a, ky0) <= 0.3 * min(length, ky1 - ky0):
                    continue
                if abs(kx + ksl * (ym - ky0) - xm) < 3.5:
                    dup = True
                    break
            if not dup:
                kept.append((x_top, y_a, y_b, slope))
        return kept

    @staticmethod
    def _overlap_y(a: _Edge, b: _Edge) -> float:
        return min(a.y1, b.y1) - max(a.y0, b.y0)

    def _cluster(self, segs, card_w, card_h) -> list[_Edge]:
        segs = sorted(segs, key=lambda s: s[0] + s[3] * (s[2] - s[1]) / 2)
        tol = max(3.0, 0.06 * card_w)
        clusters: list[list[tuple]] = []
        for s in segs:
            xm = s[0] + s[3] * (s[2] - s[1]) / 2
            placed = False
            for c in clusters:
                ref = max(c, key=lambda t: t[2] - t[1])
                ym = (s[1] + s[2]) / 2
                xr = ref[0] + ref[3] * (ym - ref[1])
                gap = max(s[1] - max(t[2] for t in c), min(t[1] for t in c) - s[2])
                if abs(xm - xr) <= tol and gap < 0.25 * card_h:
                    c.append(s)
                    placed = True
                    break
            if not placed:
                clusters.append([s])
        out = []
        for c in clusters:
            ref = max(c, key=lambda t: t[2] - t[1])
            ytop = min(t[1] for t in c)
            ybot = max(t[2] for t in c)
            out.append(_Edge(ref[0] + ref[3] * (ytop - ref[1]), ytop, ybot, ref[3]))
        return out

    @staticmethod
    def _edge_side(mask: np.ndarray, e: _Edge, card_w: float) -> str:
        H, W = mask.shape
        d = max(4.0, 0.15 * card_w)
        left_in = right_in = 0
        n = 0
        for t in np.linspace(0.15, 0.85, 7):
            yy = e.y0 + t * e.length
            xx = e.x_at(yy)
            yi = int(round(yy))
            xl, xr = int(round(xx - d)), int(round(xx + d))
            if not (0 <= yi < H):
                continue
            n += 1
            left_in += 1 if 0 <= xl < W and mask[yi, xl] else 0
            right_in += 1 if 0 <= xr < W and mask[yi, xr] else 0
        if n == 0:
            return "none"
        if right_in >= 0.6 * n:
            return "left"
        if left_in >= 0.6 * n and right_in <= 0.4 * n:
            return "right"
        return "none"

    def _coverage(self, mask: np.ndarray, tl: np.ndarray, ex: np.ndarray, ey: np.ndarray, w: float, h: float) -> float:
        H, W = mask.shape
        us = np.linspace(0.1, 0.9, 6) * w
        vs = np.linspace(0.1, 0.9, 8) * h
        uu, vv = np.meshgrid(us, vs)
        px = tl[0] + uu * ex[0] + vv * ey[0]
        py = tl[1] + uu * ex[1] + vv * ey[1]
        xi = np.round(px).astype(int)
        yi = np.round(py).astype(int)
        inside = (xi >= 0) & (xi < W) & (yi >= 0) & (yi < H)
        if not np.any(inside):
            return 0.0
        hits = np.zeros_like(inside)
        hits[inside] = mask[yi[inside], xi[inside]]  # type: ignore[index]
        return float(hits.sum()) / hits.size

    def _warp(self, frame: np.ndarray, tl: np.ndarray, ex: np.ndarray, ey: np.ndarray, s: float,
              region: tuple[int, int, int, int]) -> np.ndarray:
        """Warp canonical region (u0, v0, u1, v1) of a card (axes ex, ey, scale s px/unit) out of ``frame``."""
        u0, v0, u1, v1 = region
        # dst (u', v') -> src: tl + (u'+u0)*s*ex + (v'+v0)*s*ey
        M = np.array([
            [s * ex[0], s * ey[0], tl[0] + u0 * s * ex[0] + v0 * s * ey[0]],
            [s * ex[1], s * ey[1], tl[1] + u0 * s * ex[1] + v0 * s * ey[1]],
        ], np.float32)
        return cv2.warpAffine(frame, M, (u1 - u0, v1 - v0), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                              borderMode=cv2.BORDER_REPLICATE)

    def _card_from_edge(self, frame, gray, hsv, mask, e: _Edge, nxt: Optional[_Edge], card_w, card_h, want_crops,
                        hctx=None):
        cfg = self.config
        r = cfg.corner_radius_frac * card_w
        s = card_w / CANON_W

        def geometry(edge: _Edge):
            norm = math.hypot(edge.slope, 1.0)
            ey_ = np.array([edge.slope / norm, 1.0 / norm])
            ex_ = np.array([ey_[1], -ey_[0]])
            tl_ = np.array([edge.x_at(edge.y0), edge.y0]) - r * ey_
            vis_ = None
            if nxt is not None and nxt.y1 > edge.y0 + 0.1 * card_h:  # next card still covers this one's index
                ym = max(edge.y0, nxt.y0) + 0.1 * card_h
                vis_ = (nxt.x_at(ym) - edge.x_at(ym)) * ex_[0]
            return ey_, ex_, tl_, vis_

        ey, ex, tl, vis = geometry(e)
        vis_c = None if vis is None else vis / s
        if vis_c is not None and vis_c < 12:
            return None  # too little of the card is visible to be a card edge
        # 1. refine the corner height in the upright frame (also valid for a sideways card's top edge)
        work = self._warp(frame, tl, ex, ey, s, _WORK)
        state, _ = self._face_state(work, vis_c)
        if state == "cut":
            return None
        pr0, pr1 = self._paper_run(hsv, e, card_w)
        has_paper = pr1 - pr0 >= 0.3 * card_h
        if has_paper and (pr0 - e.y0 > 0.1 * card_h or e.y1 - pr1 > 0.1 * card_h):
            # the fitted line ran past the card (collinear edge of something else): keep the paper part
            e2 = _Edge(e.x_at(pr0), pr0, pr1, e.slope, e.kind)
            ey2, ex2, tl2, vis2 = geometry(e2)
            vis_c2 = None if vis2 is None else vis2 / s
            if vis_c2 is None or vis_c2 >= 12:
                work2 = self._warp(frame, tl2, ex2, ey2, s, _WORK)
                state2, _ = self._face_state(work2, vis_c2)
                if state2 == "up":  # paper evidence is only meaningful for a face-up card
                    e, ey, ex, tl, vis, vis_c, work, state = e2, ey2, ex2, tl2, vis2, vis_c2, work2, state2
                else:
                    has_paper = False
            else:
                has_paper = False
        if state == "down":
            has_paper = False  # a white card-back border is not face-up paper
        if hctx is not None:
            span = (0.9 * card_w) if vis is None else max(0.3 * card_w, vis - 2.0)
            dt = self._find_top(hctx, tl, ex, ey, r, span, card_h)
            if dt is not None and dt != 0.0:
                tl = tl + dt * ey
                work = self._warp(frame, tl, ex, ey, s, _WORK)
                state, _ = self._face_state(work, vis_c)
                if state == "cut":
                    return None
        if state == "up":
            shift = self._refine_top(work, vis_c)
            if shift:
                tl = tl + shift * s * ey
                work = self._warp(frame, tl, ex, ey, s, _WORK)
        # 2. orientation
        landscape = False
        paper_len = min(e.length, pr1 - pr0) if has_paper else e.length
        if paper_len < cfg.landscape_max_frac * (card_h - 2 * r) and vis is None:
            if self._coverage(mask, tl, ex, ey, card_h, card_w) >= 0.85:
                # a sideways card has its bottom edge ~card_w below the corner, an upright one ~card_h below
                e_land = self._hline_strength(gray, tl + ey * card_w, ex, card_h)
                e_port = self._hline_strength(gray, tl + ey * card_h, ex, card_w)
                # an upright card would also cover the band between the two candidate bottom edges
                band = self._paper_fraction(hsv, tl, ex, ey, (0.08 * card_w, 0.45 * card_w),
                                            (card_w + 0.2 * (card_h - card_w), card_h - 0.2 * (card_h - card_w)))
                landscape = e_land > 1.3 * e_port + 5.0 or (has_paper and band < 0.25 and e_land > 0.6 * e_port)
        if landscape:
            # canonical portrait axes: u along -ey (up), v along +ex (right); origin at the bottom-left
            tl_c = tl + card_w * ey
            ex_c, ey_c = -ey, ex
            extent_w, extent_h = card_h, card_w
            work = self._warp(frame, tl_c, ex_c, ey_c, s, _WORK)
            state, _ = self._face_state(work, None)
            if state == "up":
                shift = self._refine_top(work, None)
                if shift:
                    tl_c = tl_c + shift * s * ey_c
                    tl = tl + shift * s * ey_c
                    work = self._warp(frame, tl_c, ex_c, ey_c, s, _WORK)
        else:
            extent_w, extent_h = card_w, card_h
            if self._coverage(mask, tl, ex, ey, card_w, card_h) < cfg.min_coverage:
                return None
        crop = None
        cls = Classification(None, 0.0)
        if state == "up":
            u0, v0, u1, v1 = INDEX_CROP
            crop = work[v0 - _WORK[1]: v1 - _WORK[1], u0 - _WORK[0]: u1 - _WORK[0]]
            cls = self.classifier.classify_crop(crop, vis_c)
            if landscape and cls.confidence < cfg.alt_index_below:
                # a sideways card shows its second (diagonally opposite) index in full; read it when the
                # first one is unreadable (e.g. a chip stack over the corner)
                alt_tl = tl_c + ex_c * card_w + ey_c * card_h
                alt = self._warp(frame, alt_tl, -ex_c, -ey_c, s, _WORK)
                if self._face_state(alt, None)[0] == "up":
                    shift = self._refine_top(alt, None)
                    if shift:
                        alt = self._warp(frame, alt_tl - shift * s * ey_c, -ex_c, -ey_c, s, _WORK)
                    alt_crop = alt[v0 - _WORK[1]: v1 - _WORK[1], u0 - _WORK[0]: u1 - _WORK[0]]
                    alt_cls = self.classifier.classify_crop(alt_crop, None)
                    both_read = cls.rank is not None and alt_cls.rank is not None and min(
                        cls.confidence, alt_cls.confidence) >= cfg.alt_index_below / 2
                    if both_read and RANK_TO_INDEX[cls.rank] != RANK_TO_INDEX[alt_cls.rank]:
                        cls = Classification(None, 0.0)  # the two indices disagree: no reading
                    elif alt_cls.confidence > cls.confidence:
                        cls, crop = alt_cls, alt_crop
        corners = np.array([tl, tl + ex * extent_w, tl + ex * extent_w + ey * extent_h, tl + ey * extent_h])
        bx0, by0 = corners.min(axis=0)
        bx1, by1 = corners.max(axis=0)
        center = corners.mean(axis=0)
        det = Detection(
            bbox=(int(round(bx0)), int(round(by0)), int(round(bx1 - bx0)), int(round(by1 - by0))),
            rank=cls.rank if state == "up" else None,
            confidence=cls.confidence if state == "up" else (0.95 if state == "down" else 0.0),
            face_up=state != "down",
            center=(float(center[0]), float(center[1])),
            corner=(float(tl[0]), float(tl[1])),
            angle_deg=math.degrees(math.atan(e.slope)),
            orientation="landscape" if landscape else "portrait",
            card_size=(float(card_w), float(card_h)),
            visible_fraction=1.0 if vis_c is None else float(min(1.0, vis_c / CANON_W)),
            score=cls.score,
            margin=cls.margin,
        )
        return det, (crop.copy() if (want_crops and crop is not None) else None)

    def _card_from_rect(self, frame, gray, hsv, mask, bbox, card_w, card_h, want_crops, hctx=None):
        """Fallback for an isolated card without detectable straight edges: use the blob's min-area rectangle."""
        ys, xs = np.nonzero(mask.labels[bbox[1]:bbox[1] + bbox[3], bbox[0]:bbox[0] + bbox[2]] == mask.idx)
        if len(xs) < 20:
            return None
        pts = np.stack([xs + bbox[0], ys + bbox[1]], axis=1).astype(np.float32)
        (cx, cy), (rw, rh), ang = cv2.minAreaRect(pts)
        long_side, short_side = max(rw, rh), min(rw, rh)
        if not (0.8 * card_h <= long_side <= 1.2 * card_h and 0.8 * card_w <= short_side <= 1.2 * card_w):
            return None
        if len(xs) < 0.85 * rw * rh:
            return None
        box = cv2.boxPoints(((cx, cy), (rw, rh), ang))
        # choose the top-left corner of an upright card
        order = np.argsort(box[:, 1])
        top2 = box[order[:2]]
        tl = top2[np.argmin(top2[:, 0])]
        tr = top2[np.argmax(top2[:, 0])]
        ex = (tr - tl) / max(np.linalg.norm(tr - tl), 1e-6)
        ey = np.array([-ex[1], ex[0]])
        if np.linalg.norm(tr - tl) > 1.15 * card_w:
            return None  # landscape single card without edges: not handled by the fallback
        edge = _Edge(float(tl[0]), float(tl[1]) + self.config.corner_radius_frac * card_w,
                     float(tl[1]) + card_h, float(ey[0] / ey[1]) if ey[1] else 0.0)
        return self._card_from_edge(frame, gray, hsv, mask, edge, None, card_w, card_h, want_crops, hctx)

    def _face_state(self, work: np.ndarray, vis_c: Optional[float]) -> tuple[str, float]:
        """Classify the visible area below/around the index as 'up', 'down', 'cut' or 'unknown'."""
        cfg = self.config
        u_max = 40 if vis_c is None else min(40, vis_c - 3)
        u_a, u_b = 6 - _WORK[0], int(u_max) - _WORK[0]
        v_a, v_b = 8 - _WORK[1], 40 - _WORK[1]
        if u_b - u_a < 4:
            return "unknown", 0.0
        region = work[v_a:v_b, u_a:u_b]
        hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
        paper = (hsv[..., 2] >= cfg.white_v_min) & (hsv[..., 1] <= cfg.white_s_max)
        paper_frac = float(paper.mean())
        cut = cv2.inRange(hsv, cfg.cut_card_hsv_low, cfg.cut_card_hsv_high)
        if float((cut > 0).mean()) > 0.5:
            return "cut", paper_frac
        if paper_frac >= cfg.face_up_paper_min:
            return "up", paper_frac
        if paper_frac <= cfg.face_down_paper_max:
            g = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY).astype(np.float32)
            # texture: local contrast after removing the mean (card back pattern)
            tex = float(np.std(g - cv2.blur(g, (7, 7))))
            if tex >= cfg.back_texture_min * 0.5 and float(np.std(g)) >= cfg.back_texture_min:
                return "down", paper_frac
        return "unknown", paper_frac

    @staticmethod
    def _find_top(hctx, tl: np.ndarray, ex: np.ndarray, ey: np.ndarray, r: float, span: float, card_h: float
                  ) -> Optional[float]:
        """Offset (px along ``ey``) of the card's top edge: the longest straight horizontal edge right of the corner."""
        hedges, ox, oy = hctx
        hh, ww = hedges.shape
        ts = np.arange(-0.25 * card_h, 0.3 * card_h, 1.0)
        ks = np.arange(r + 1.0, max(r + 4.0, span), 1.0)
        px = tl[0] + ts[:, None] * ey[0] + ks[None, :] * ex[0] - ox
        py = tl[1] + ts[:, None] * ey[1] + ks[None, :] * ex[1] - oy
        xi = np.round(px).astype(int)
        yi = np.round(py).astype(int)
        inside = (xi >= 0) & (xi < ww) & (yi >= 0) & (yi < hh)
        hit = np.zeros(xi.shape, bool)
        hit[inside] = hedges[yi[inside], xi[inside]]
        cov = hit.mean(axis=1)
        best = float(cov.max())
        if best < 0.55:
            return None
        near = np.nonzero(cov >= 0.85 * best)[0]
        i = near[np.argmin(np.abs(ts[near]))]
        return float(ts[i])

    def _paper_fraction(self, hsv: np.ndarray, tl: np.ndarray, ex: np.ndarray, ey: np.ndarray,
                        u_range: tuple[float, float], v_range: tuple[float, float]) -> float:
        """Fraction of card-paper pixels on a small grid in the card-aligned box ``u_range x v_range``."""
        cfg = self.config
        H, W = hsv.shape[:2]
        us = np.linspace(u_range[0], u_range[1], 5)
        vs = np.linspace(v_range[0], v_range[1], 4)
        uu, vv = np.meshgrid(us, vs)
        xi = np.round(tl[0] + uu * ex[0] + vv * ey[0]).astype(int).ravel()
        yi = np.round(tl[1] + uu * ex[1] + vv * ey[1]).astype(int).ravel()
        ok = (xi >= 0) & (xi < W) & (yi >= 0) & (yi < H)
        if not np.any(ok):
            return 0.0
        px = hsv[yi[ok], xi[ok]]
        paper = (px[:, 2] >= cfg.white_v_min - 25) & (px[:, 1] <= cfg.white_s_max + 25)
        return float(paper.sum()) / len(xi)

    def _paper_run(self, hsv: np.ndarray, e: _Edge, card_w: float) -> tuple[float, float]:
        """Longest interval ``(y0, y1)`` along a left edge with card paper just inside it (gaps <= 3 px bridged).

        Separates the real card edge from collinear edges of other things (a chip below the
        card, the right edge of a neighbouring card above it, a decoration of the card
        underneath) that the line fit may have chained to it.
        """
        cfg = self.config
        H, W = hsv.shape[:2]
        ys = np.arange(int(e.y0), int(e.y1) + 1)
        if len(ys) == 0:
            return (e.y0, e.y0)
        inset = max(2.0, 0.04 * card_w)
        xs = np.round(e.x0 + e.slope * (ys - e.y0) + inset).astype(int)
        ok = (xs >= 0) & (xs < W) & (ys >= 0) & (ys < H)
        paper = np.zeros(len(ys), bool)
        px = hsv[ys[ok], xs[ok]]
        paper[ok] = (px[:, 2] >= cfg.white_v_min - 25) & (px[:, 1] <= cfg.white_s_max + 25)
        best = (0, 0)
        start = None
        gap = 0
        for i, p in enumerate(paper):
            if p:
                if start is None:
                    start = i
                gap = 0
                if i + 1 - start > best[1] - best[0]:
                    best = (start, i + 1)
            elif start is not None:
                gap += 1
                if gap > 3:
                    start, gap = None, 0
        return (float(ys[0] + best[0]), float(ys[0] + best[1]))

    @staticmethod
    def _hline_strength(gray: np.ndarray, p0: np.ndarray, direction: np.ndarray, length: float,
                        half: int = 7) -> float:
        """Median vertical contrast across a (nearly horizontal) line starting at ``p0``.

        Each sample column searches +/-``half`` px, which absorbs the card size / corner
        estimate error (a few percent of the card width).
        """
        H, W = gray.shape
        vals = []
        for t in np.linspace(0.2, 0.8, 9):
            x = int(round(p0[0] + direction[0] * t * length))
            y = int(round(p0[1] + direction[1] * t * length))
            if not (0 <= x < W and half <= y < H - half):
                continue
            col = gray[y - half: y + half + 1, x].astype(np.float32)
            vals.append(float(np.max(np.abs(col[3:] - col[:-3]))))
        return float(np.median(vals)) if vals else 0.0

    def _refine_top(self, work: np.ndarray, vis_c: Optional[float]) -> float:
        """Vertical correction (canonical units) of the card top.

        Uses the grey profile of a narrow column band just right of the rank index (inside the
        card, normally plain paper): the card top is the strongest dark-to-paper transition
        (border / shadow line or felt above, paper below) within +/-20 units of the estimate.
        """
        u_hi = 43 if vis_c is None else min(43, vis_c - 2)
        u_lo = u_hi - 5
        if u_lo < 30:
            return 0.0
        g = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY).astype(np.float32)
        band = g[:, int(u_lo - _WORK[0]): int(u_hi - _WORK[0])].mean(axis=1)
        v0 = _WORK[1]
        lo_v, hi_v = -8, 8
        seg = band[(lo_v - 4) - v0: (hi_v + 8) - v0]
        if len(seg) < 10:
            return 0.0
        paper = float(np.percentile(seg, 90))
        dark = float(np.min(seg))
        if paper - dark < 25:
            return 0.0
        best_v, best_score = 0.0, 0.0
        for v in range(lo_v, hi_v + 1):
            below = band[v - v0: v + 6 - v0]
            above = band[v - 3 - v0: v - v0]
            if len(below) < 6 or len(above) < 3:
                continue
            if below.mean() < paper - 0.2 * (paper - dark):
                continue
            score = float(below.mean() - above.min())
            if score < 0.35 * (paper - dark):
                continue
            score -= 0.4 * abs(v)  # prefer small corrections on ties
            if score > best_score:
                best_v, best_score = float(v), score
        return best_v
