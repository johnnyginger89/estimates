"""Is the table actually in view? (felt signature check for frames without card detections).

A frame in which no card is detected on the dealer / seat areas means one of two
very different things:

* the table is visible and empty (the round is over), or
* the table is not visible at all: a black or buffering frame, a camera cut to a
  close-up, an overlay covering the table, a frozen / blank capture.

Only the first may end a round. :class:`TableViewCheck` tells them apart by
comparing the median colour of every dealer / seat region of interest with a
per-region reference learned online from frames that *do* show cards on the
table (the evidence that the camera is on the table). The median ignores the
cards, chips and small objects on the felt; a different scene, a black frame or
an overlay moves it far away.

Before any reference has been learned (no card seen yet) only clearly blank
frames (black / uniform) are rejected; without tracked cards nothing can be lost
in that state.

Camera motion (:class:`CameraRegistration`)
-------------------------------------------
The felt-signature check cannot tell a felt-coloured close-up or a re-framed
camera from the table. :class:`CameraRegistration` estimates, for every frame,
the global image transform (translation + scale) from a slowly updated *table
reference* (gradient image of the table in the layout's - canonical - framing,
bright cards and chips masked out) to the frame, by masked phase correlation on
downscaled gradient images (a coarse scale search, then a fine one). The result
(:class:`ViewRegistration`) is one of:

* ``"still"`` - the camera shows the table in its canonical framing (the
  per-frame jitter of a real stream / the synthetic presets stays far below
  ``still_shift_px`` / ``still_scale``): coordinates are used as they are;
* ``"moved"`` - a confidently registered pan / zoom: the pipeline maps
  detections back into canonical coordinates (:func:`to_canonical`), so the
  same cards keep their identity, and searches the layout regions where they
  now are; regions that are no longer (fully) inside the frame are reported in
  ``hidden`` (cards there can come and go unseen);
* ``"lost"`` - not registrable (camera cut, close-up, overlay, other scene; a
  move needs a stronger match than the still framing, ``moved_min_response``,
  and a weak one must be confirmed by the same transform in the previous frame,
  ``moved_confirm_response``), or a move that cuts off most of the table: the
  frame does not show the table - it can never end a round (a view gap);
* ``"unknown"`` - no reference yet / registration disabled: treated as still.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Optional, Sequence

import cv2
import numpy as np

from .detector import Detection
from .layout import TableLayout


@dataclass
class ViewCheckConfig:
    enabled: bool = True
    #: pixel sub-sampling step inside each region (speed)
    sample_step: int = 4
    #: a region matches its reference when the BGR distance of the medians is at most
    #: ``max(tolerance, tolerance_rel * |reference|)``
    tolerance: float = 28.0
    tolerance_rel: float = 0.22
    #: reference update rate on frames with table cards (evidence the camera shows the table)
    learn_rate: float = 0.25
    #: slow update rate on empty frames that match (follows lighting drift)
    drift_rate: float = 0.05
    #: a region is only learned when at least this fraction of it is not covered by detections
    min_free_frac: float = 0.4
    #: without a reference: a frame whose grey level spread is below this is blank (uniform)
    blank_std: float = 1.5
    #: without a reference: a frame darker than this (mean grey) is black
    dark_mean: float = 12.0


class TableViewCheck:
    """Online felt-signature check of the dealer / seat regions (see module docstring)."""

    def __init__(self, layout: TableLayout, config: Optional[ViewCheckConfig] = None) -> None:
        self.layout = layout
        self.config = config or ViewCheckConfig()
        self._ref: dict[str, np.ndarray] = {}
        self.last_ok: bool = True
        self.last_distance: dict[str, float] = {}

    @property
    def has_reference(self) -> bool:
        return bool(self._ref)

    def reset(self) -> None:
        self._ref = {}

    def _regions(self, W: int, H: int) -> list[tuple[str, tuple[int, int, int, int]]]:
        out = []
        for kind, seat, rect in self.layout.card_regions():
            if kind == "burn":
                continue
            x0, y0, x1, y1 = rect.to_px(W, H)
            if x1 - x0 >= 2 and y1 - y0 >= 2:
                out.append((f"{kind}:{seat}", (x0, y0, x1, y1)))
        return out

    def _median(self, frame: np.ndarray, box: tuple[int, int, int, int],
                dets: Sequence[Detection]) -> Optional[np.ndarray]:
        x0, y0, x1, y1 = box
        s = max(1, int(self.config.sample_step))
        sub = frame[y0:y1:s, x0:x1:s]
        if sub.size == 0:
            return None
        if dets:
            ys = np.arange(y0, y1, s)[: sub.shape[0]]
            xs = np.arange(x0, x1, s)[: sub.shape[1]]
            mask = np.ones(sub.shape[:2], bool)
            for d in dets:
                bx, by, bw, bh = d.bbox
                pad = 0.1 * max(bw, bh)
                rows = (ys >= by - pad) & (ys < by + bh + pad)
                cols = (xs >= bx - pad) & (xs < bx + bw + pad)
                if rows.any() and cols.any():
                    mask[np.ix_(rows, cols)] = False
            if mask.mean() < self.config.min_free_frac:
                return None
            pix = sub[mask]
        else:
            pix = sub.reshape(-1, sub.shape[2])
        return np.median(pix.astype(np.float32), axis=0)

    def _blank(self, frame: np.ndarray) -> bool:
        g = frame[::8, ::8].astype(np.float32).mean(axis=2)
        return float(g.mean()) < self.config.dark_mean or float(g.std()) < self.config.blank_std

    def check(self, frame: np.ndarray, detections: Sequence[Detection]) -> bool:
        """Return True when ``frame`` shows the table (always True for frames with table cards).

        Frames with detections on the dealer / seat areas teach the reference; empty frames
        are compared with it.
        """
        cfg = self.config
        if not cfg.enabled:
            self.last_ok = True
            return True
        H, W = frame.shape[:2]
        table_dets = [d for d in detections
                      if (r := self.layout.region_of(d.center[0], d.center[1], W, H)) is not None and r[0] != "burn"]
        regions = self._regions(W, H)
        if table_dets:
            for name, box in regions:
                m = self._median(frame, box, detections)
                if m is None:
                    continue
                ref = self._ref.get(name)
                self._ref[name] = m if ref is None else (1.0 - cfg.learn_rate) * ref + cfg.learn_rate * m
            self.last_ok = True
            return True
        if self._blank(frame):
            self.last_ok = False
            return False
        if not self._ref:
            self.last_ok = True
            return True
        ok = True
        meds: dict[str, np.ndarray] = {}
        self.last_distance = {}
        for name, box in regions:
            ref = self._ref.get(name)
            if ref is None:
                continue
            m = self._median(frame, box, detections)
            if m is None:
                continue
            meds[name] = m
            dist = float(np.linalg.norm(m - ref))
            self.last_distance[name] = dist
            if dist > max(cfg.tolerance, cfg.tolerance_rel * float(np.linalg.norm(ref))):
                ok = False
        if ok:
            for name, m in meds.items():
                self._ref[name] = (1.0 - cfg.drift_rate) * self._ref[name] + cfg.drift_rate * m
        self.last_ok = ok
        return ok


# ---------------------------------------------------------------------------------- camera registration
@dataclass
class RegistrationConfig:
    enabled: bool = True
    #: registration works on the frame downscaled by this factor (speed, noise)
    downscale: int = 4
    blur_sigma: float = 1.0
    #: pixels brighter than the frame median by this much (cards, chips) are masked out (with a margin)
    bright_delta: float = 40.0
    mask_dilate: int = 7
    #: phase-correlation response a registration needs to be trusted; below it the frame is not the table
    #: (synthetic presets: >= 0.28 for the table even under heavy noise, <= 0.11 for close-ups / other scenes)
    min_response: float = 0.18
    #: a registration away from the canonical framing ("moved") needs this response (synthetic presets:
    #: >= 0.30 for pans / zooms of the table under heavy noise, <= 0.19 for close-ups)
    moved_min_response: float = 0.25
    #: ... and, below ``moved_confirm_response``, the same transform (every dealer / seat region centre
    #: within ``confirm_px`` pixels - the presets' frame-to-frame jitter stays below it) in the previous
    #: frame too: under heavy noise the weakly textured, periodic felt (seat circles) gives isolated
    #: spurious registrations of 0.28 - 0.32 while the camera has not moved, and true moves 0.30 and
    #: up; an unconfirmed one makes the frame "lost" (ignored)
    moved_confirm_response: float = 0.45
    confirm_px: float = 32.0
    #: a moved view that cuts off more than this fraction of the dealer / seat regions does not show
    #: the table ("lost")
    max_hidden_frac: float = 0.5
    #: a translation below ``still_shift_px`` (frame pixels) together with a scale within ``still_scale``
    #: of 1 is camera jitter: the frame is used as it is ("still")
    still_shift_px: float = 8.0
    still_scale: float = 0.015
    #: scale search range / steps (coarse grid, then a fine search around the best coarse scale)
    min_scale: float = 0.80
    max_scale: float = 1.25
    coarse_step: float = 0.025
    fine_step: float = 0.004
    #: the identity-scale registration is accepted without a scale search when its response reaches this
    accept_response: float = 0.30
    #: table reference: plain average of the first ``ref_frames`` registered frames, then an exponential
    #: update at ``ref_rate`` with frames registered as still (masked pixels keep their old value)
    ref_frames: int = 12
    ref_rate: float = 0.05
    #: a dealer / seat region is "in view" when at least this fraction of it lies inside the frame
    min_visible_frac: float = 0.97
    #: ECC (affine) refinement of a pan / zoom (sub-pixel; also picks up a small rotation)
    refine: bool = True
    refine_iterations: int = 50
    refine_min_cc: float = 0.5
    #: the refinement may move no frame corner further than this from the coarse estimate (pixels)
    refine_max_change_px: float = 40.0


@dataclass
class ViewRegistration:
    """Where the canonical (layout) table is in the current frame: ``frame = A @ canonical + b``.

    ``scale`` / ``tx`` / ``ty`` describe the coarse similarity estimate; ``matrix`` (2x3, canonical ->
    frame pixels) is the refined transform actually used (identity unless ``status == "moved"``).
    """

    status: str = "unknown"  # still | moved | lost | unknown
    scale: float = 1.0
    tx: float = 0.0
    ty: float = 0.0
    response: float = 0.0
    #: dealer / seat regions ``(kind, seat)`` not (fully) inside the frame ("moved" only)
    hidden: frozenset = field(default_factory=frozenset)
    matrix: Optional[np.ndarray] = None

    def __post_init__(self) -> None:
        if self.matrix is None:
            self.matrix = np.array([[self.scale, 0.0, self.tx], [0.0, self.scale, self.ty]], np.float64)

    @property
    def ok(self) -> bool:
        return self.status != "lost"

    @property
    def moved(self) -> bool:
        return self.status == "moved"

    def to_frame(self, x: float, y: float) -> tuple[float, float]:
        m = self.matrix
        return float(m[0, 0] * x + m[0, 1] * y + m[0, 2]), float(m[1, 0] * x + m[1, 1] * y + m[1, 2])

    def to_canonical(self, x: float, y: float) -> tuple[float, float]:
        m = self.matrix
        a, b, c, d = m[0, 0], m[0, 1], m[1, 0], m[1, 1]
        det = a * d - b * c
        u, v = x - m[0, 2], y - m[1, 2]
        return float((d * u - b * v) / det), float((-c * u + a * v) / det)

    @property
    def zoom(self) -> float:
        m = self.matrix
        return float(math.sqrt(abs(m[0, 0] * m[1, 1] - m[0, 1] * m[1, 0])))

    def __repr__(self) -> str:  # compact (debug output)
        return (f"ViewRegistration({self.status}, s={self.zoom:.3f}, t=({self.matrix[0, 2]:.1f}, {self.matrix[1, 2]:.1f}), "
                f"resp={self.response:.2f}, hidden={sorted(map(str, self.hidden))})")


def to_canonical(dets: Sequence[Detection], reg: ViewRegistration) -> list[Detection]:
    """Map frame detections into canonical (layout) coordinates (identity unless ``reg`` moved)."""
    if not reg.moved:
        return list(dets)
    s = reg.zoom
    out = []
    for d in dets:
        x, y, w, h = d.bbox
        x0, y0 = reg.to_canonical(x, y)
        out.append(replace(d, bbox=(int(round(x0)), int(round(y0)), max(1, int(round(w / s))), max(1, int(round(h / s)))),
                           center=reg.to_canonical(*d.center), corner=reg.to_canonical(*d.corner),
                           card_size=(d.card_size[0] / s, d.card_size[1] / s)))
    return out


class CameraRegistration:
    """Global camera transform of each frame relative to the table reference (see module docstring)."""

    def __init__(self, layout: TableLayout, config: Optional[RegistrationConfig] = None) -> None:
        self.layout = layout
        self.config = config or RegistrationConfig()
        self._num: Optional[np.ndarray] = None
        self._den: Optional[np.ndarray] = None
        self._ref: Optional[np.ndarray] = None
        self._n_ref = 0
        self._hann: Optional[np.ndarray] = None
        self._shape: Optional[tuple[int, int]] = None
        self._candidate: Optional[ViewRegistration] = None  # last frame's weak move (``moved_confirm_response``)
        self.last = ViewRegistration()

    @property
    def has_reference(self) -> bool:
        return self._ref is not None

    def reset(self) -> None:
        self._num = self._den = self._ref = None
        self._n_ref = 0
        self._candidate = None
        self.last = ViewRegistration()

    # ------------------------------------------------------------------ features
    def _features(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        cfg = self.config
        f = max(1, int(cfg.downscale))
        H, W = frame.shape[:2]
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        g = cv2.resize(g, (W // f, H // f), interpolation=cv2.INTER_AREA).astype(np.float32)
        if cfg.blur_sigma > 0:
            g = cv2.GaussianBlur(g, (0, 0), cfg.blur_sigma)
        bright = (g > float(np.median(g)) + cfg.bright_delta).astype(np.uint8)
        if cfg.mask_dilate > 1:
            bright = cv2.dilate(bright, np.ones((cfg.mask_dilate, cfg.mask_dilate), np.uint8))
        gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
        m = cv2.magnitude(gx, gy)
        keep = (bright == 0).astype(np.float32)
        return m * keep, keep

    def _learn(self, feat: np.ndarray, keep: np.ndarray) -> None:
        cfg = self.config
        if self._num is None or self._num.shape != feat.shape:
            self._num, self._den, self._n_ref = feat * keep, keep.copy(), 1
        else:
            self._n_ref += 1
            r = 1.0 / self._n_ref if self._n_ref <= cfg.ref_frames else cfg.ref_rate
            self._num = (1.0 - r) * self._num + r * feat * keep
            self._den = (1.0 - r) * self._den + r * keep
        self._ref = self._num / np.maximum(self._den, 1e-3)
        self._ref[self._den < 0.05] = 0.0

    def _correlate(self, cur: np.ndarray, s: float) -> tuple[float, float, float]:
        """Response and low-resolution shift of ``cur`` scaled by ``1/s`` (about the centre) against the reference."""
        h, w = cur.shape
        if abs(s - 1.0) > 1e-9:
            M = np.float32([[1 / s, 0, (1 - 1 / s) * w / 2], [0, 1 / s, (1 - 1 / s) * h / 2]])
            cur = cv2.warpAffine(cur, M, (w, h))
        (dx, dy), resp = cv2.phaseCorrelate(self._ref, cur, self._hann)
        return float(resp), float(dx), float(dy)

    # ------------------------------------------------------------------ public
    def register(self, frame: np.ndarray) -> ViewRegistration:
        """Register ``frame`` against the table reference (no reference yet: ``"unknown"``)."""
        cfg = self.config
        if not cfg.enabled or self._ref is None:
            self.last = ViewRegistration("unknown")
            return self.last
        feat, keep = self._features(frame)
        if feat.shape != self._ref.shape:
            self.last = ViewRegistration("lost")
            return self.last
        best = (*self._correlate(feat, 1.0), 1.0)
        if best[0] < cfg.accept_response:
            n = int(round((cfg.max_scale - cfg.min_scale) / cfg.coarse_step))
            for k in range(n + 1):
                s = cfg.min_scale + k * cfg.coarse_step
                if abs(s - 1.0) < 1e-9:
                    continue
                r = (*self._correlate(feat, s), s)
                if r[0] > best[0]:
                    best = r
            if abs(best[3] - 1.0) > 1e-9:
                s0 = best[3]
                m = int(round(cfg.coarse_step / cfg.fine_step))
                for k in range(-m, m + 1):
                    s = s0 + k * cfg.fine_step
                    if k == 0 or not cfg.min_scale - cfg.coarse_step <= s <= cfg.max_scale + cfg.coarse_step:
                        continue
                    r = (*self._correlate(feat, s), s)
                    if r[0] > best[0]:
                        best = r
        resp, dx, dy, s = best
        f = max(1, int(cfg.downscale))
        H, W = frame.shape[:2]
        h, w = feat.shape
        # canonical (low-res) p -> scaled image p + d -> frame: s * (p + d - c) + c  (c = low-res centre)
        cx, cy = w / 2.0, h / 2.0
        tx = f * (s * (dx - cx) + cx)
        ty = f * (s * (dy - cy) + cy)
        candidate, self._candidate = self._candidate, None
        if resp < cfg.min_response:
            self.last = ViewRegistration("lost", s, tx, ty, resp)
            return self.last
        if math.hypot(tx, ty) <= cfg.still_shift_px and abs(s - 1.0) <= cfg.still_scale:
            self.last = ViewRegistration("still", 1.0, 0.0, 0.0, resp)
            self._learn(feat, keep)
            return self.last
        if resp < cfg.moved_min_response:
            self.last = ViewRegistration("lost", s, tx, ty, resp)
            return self.last
        reg = ViewRegistration("moved", s, tx, ty, resp)
        if cfg.refine:
            refined = self._refine(feat, reg, W, H)
            if refined is not None:
                reg.matrix = refined
        reg.hidden = frozenset(self._hidden(reg, W, H))
        n_regions = sum(1 for kind, _, _ in self.layout.card_regions() if kind != "burn")
        if len(reg.hidden) > cfg.max_hidden_frac * n_regions:
            reg.status = "lost"
        else:
            # a weak move is trusted only when the previous frame registered the same transform
            self._candidate = reg
            if resp < cfg.moved_confirm_response and (candidate is None or not self._same_transform(candidate, reg, W, H)):
                reg = replace(reg, status="lost")
        self.last = reg
        return reg

    def _same_transform(self, a: ViewRegistration, b: ViewRegistration, W: int, H: int) -> bool:
        """Every dealer / seat region centre maps to within ``confirm_px`` pixels under both transforms."""
        lim = self.config.confirm_px
        for kind, _, rect in self.layout.card_regions():
            if kind == "burn":
                continue
            x0, y0, x1, y1 = rect.to_px(W, H)
            x, y = (x0 + x1) / 2.0, (y0 + y1) / 2.0
            pa, pb = a.to_frame(x, y), b.to_frame(x, y)
            if math.hypot(pa[0] - pb[0], pa[1] - pb[1]) > lim:
                return False
        return True

    def _refine(self, feat: np.ndarray, reg: ViewRegistration, W: int, H: int) -> Optional[np.ndarray]:
        """ECC (affine) refinement of a coarse registration on the gradient images; None if it does not
        converge close to the coarse estimate (the coarse one is kept)."""
        cfg = self.config
        f = float(max(1, int(cfg.downscale)))
        init = reg.matrix.astype(np.float32).copy()
        init[:, 2] /= f
        try:
            cc, warp = cv2.findTransformECC(self._ref.astype(np.float32), feat, init, cv2.MOTION_AFFINE,
                                            (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, cfg.refine_iterations, 1e-4),
                                            None, 1)
        except cv2.error:
            return None
        if not np.all(np.isfinite(warp)) or cc < cfg.refine_min_cc:
            return None
        m = warp.astype(np.float64)
        m[:, 2] *= f
        # must stay close to the coarse estimate everywhere in the frame
        cand = ViewRegistration("moved", matrix=m)
        for px, py in ((0.0, 0.0), (W, 0.0), (0.0, H), (W, H)):
            a, b = reg.to_frame(px, py), cand.to_frame(px, py)
            if math.hypot(a[0] - b[0], a[1] - b[1]) > cfg.refine_max_change_px:
                return None
        return m

    def learn_initial(self, frame: np.ndarray) -> None:
        """Start the table reference from ``frame`` (a frame showing table cards in the canonical framing)."""
        if not self.config.enabled:
            return
        feat, keep = self._features(frame)
        self._learn(feat, keep)
        self._hann = cv2.createHanningWindow((feat.shape[1], feat.shape[0]), cv2.CV_32F)

    def _hidden(self, reg: ViewRegistration, W: int, H: int) -> list[tuple[str, object]]:
        out = []
        for kind, seat, rect in self.layout.card_regions():
            if kind == "burn":
                continue
            x0, y0, x1, y1 = rect.x * W, rect.y * H, (rect.x + rect.w) * W, (rect.y + rect.h) * H
            fx0, fy0 = reg.to_frame(x0, y0)
            fx1, fy1 = reg.to_frame(x1, y1)
            area = max(1e-6, (fx1 - fx0) * (fy1 - fy0))
            vis = max(0.0, min(fx1, W) - max(fx0, 0.0)) * max(0.0, min(fy1, H) - max(fy0, 0.0))
            if vis / area < self.config.min_visible_frac:
                out.append((kind, seat))
        return out

    def rois_px(self, reg: ViewRegistration, W: int, H: int) -> list[tuple[int, int, int, int]]:
        """Pixel search rectangles of the layout's card regions in the current frame."""
        out = []
        for _, _, rect in self.layout.card_regions():
            x0, y0, x1, y1 = rect.x * W, rect.y * H, (rect.x + rect.w) * W, (rect.y + rect.h) * H
            if reg.moved:
                x0, y0 = reg.to_frame(x0, y0)
                x1, y1 = reg.to_frame(x1, y1)
            out.append((max(0, int(round(x0))), max(0, int(round(y0))), min(W, int(round(x1))), min(H, int(round(y1)))))
        return out
