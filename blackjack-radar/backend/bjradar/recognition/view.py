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

Phase correlation is blind to rotation and searches a limited scale range. A
frame it loses is then registered by ECC (an affine fit maximising the
correlation of the gradient images, ``recover``): from the coarse estimate and
from the identity, the best correlation of at least ``recover_min_cc`` wins (the
periodic felt has local optima a seat apart); a transform away from the canonical
framing must be found again in the next frame. A registered move is then
followed frame to frame by ECC from the previous transform, with a periodic
recheck from the identity (``recheck_every``). A region counts as out of view
(``hidden``) when less than ``min_visible_frac`` of its card zone (the region
less ``hidden_margin_frac`` card widths) is inside the frame. After a few lost
frames the scale search and the recovery only run on every
``lost_retry_every``-th frame (speed).

A large textured object moving over a still table (the dealer's torso and arms
at the top of the view) can win the global correlation and look like a camera
move. Two checks keep that from being registered as one:

* an affine fit with shear (``max_shear``) is no camera motion (a pan / zoom /
  roll has none) and is rejected - such a fit bends the image to follow the
  moving object while the seats stay put;
* a move is *verified* (``verify``) on the seat bands of the table
  (``verify_bands``, the lower part of the view where the player areas are):
  each band of the frame, mapped back by the transform, is phase-correlated
  with the reference; a band that matches confidently
  (``verify_min_response``) but is left more than ``verify_tol_px`` off
  refutes the move. A refuted move - and a frame whose global correlation is
  too weak - is still ``"still"`` when a band is *anchored*: it matches the
  reference confidently (``anchor_response``) within ``still_shift_px`` in the
  canonical framing (the seats have not moved: only part of the view is
  covered or changing). An anchored frame skips the scale search and the
  recovery (speed). Otherwise it is ``"lost"``.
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
    #: a dealer / seat region is "in view" when at least this fraction of its card zone lies inside the frame;
    #: the card zone is the region less ``hidden_margin_frac`` card widths on every side (a region may reach
    #: the frame edge, cards stay inside the frame: a card at the zone's edge is cut by at most that much)
    min_visible_frac: float = 0.97
    hidden_margin_frac: float = 0.25
    #: ECC (affine) refinement of a pan / zoom (sub-pixel; also picks up a small rotation)
    refine: bool = True
    refine_iterations: int = 50
    refine_min_cc: float = 0.5
    #: the refinement may move no frame corner further than this from the coarse estimate (pixels)
    refine_max_change_px: float = 40.0
    #: recovery of views the phase correlation cannot register (a camera knocked to a small rotation, a zoom
    #: outside the scale search, a permanent re-framing): direct ECC (affine, half then full resolution) on
    #: the gradient images from the best coarse estimate and the identity. The table reaches an ECC
    #: correlation of >= 0.66 under heavy noise (rotations up to ~6 degrees, zooms 0.75 - 1.3), close-ups /
    #: other scenes <= 0.25. A recovered transform away from the canonical framing is used only when two
    #: consecutive frames agree on it (``confirm_px``), like a weak move; a moved view is then followed
    #: frame to frame by ECC from its last transform (it must stay within ``confirm_px`` of it)
    recover: bool = True
    recover_min_cc: float = 0.5
    recover_iterations: int = 40
    #: plausible camera transforms only: zoom range, rotation (degrees) and anisotropy (singular value ratio)
    recover_min_scale: float = 0.6
    recover_max_scale: float = 1.7
    recover_max_rotation_deg: float = 15.0
    recover_max_anisotropy: float = 1.25
    #: ... and shear: a camera rotates, zooms and tilts, it does not shear the image; an affine fit with a
    #: shear (``|A01 + A10|``, zero for a rotation) above this followed something moving in front of the
    #: camera (the dealer's torso: the top of the frame sheared against the seats) - rejected (ECC
    #: refinement, recovery and following alike)
    max_shear: float = 0.025
    #: an ECC transform with a rotation below this (degrees), the frame centre moved at most
    #: ``still_shift_px`` and the zoom within ``still_scale`` of 1 is "still"
    still_rotation_deg: float = 0.4
    #: after ``lost_backoff_frames`` consecutive lost frames the scale search and the recovery run on every
    #: ``lost_retry_every``-th frame only (an unregistrable scene - a camera cut - costs little; speed),
    #: and on the frame after one that proposed a transform (which needs that frame to confirm it)
    lost_backoff_frames: int = 4
    lost_retry_every: int = 3
    #: every ``recheck_every``-th frame of a followed view, ECC from the identity too: a transform with a
    #: correlation ``recheck_margin`` higher (another optimum) replaces the followed one (once confirmed)
    recheck_every: int = 8
    recheck_margin: float = 0.05
    #: a move must hold where the table is: things that move in front of a static camera (the dealer's torso
    #: and arms at the top of the frame) drag the global estimate along. A transform away from the canonical
    #: framing is verified on the seat areas (``verify_bands``: canonical rectangles x0, y0, x1, y1 as
    #: fractions of the frame): mapped back into canonical coordinates by the transform, each band must
    #: phase-correlate with the reference at a residual shift of at most ``verify_tol_px`` frame pixels
    #: (the presets' jitter and the measurement noise stay below it, a torso drags by 20 px and more)
    #: wherever its response reaches ``verify_min_response`` (a band without a clear peak - occluded,
    #: out of view - is no evidence either way). A transform a band refutes is rejected: if the canonical
    #: framing passes the same test the frame is "still" (the camera did not move), otherwise "lost".
    verify: bool = True
    verify_bands: tuple = ((0.0, 0.55, 0.43, 1.0), (0.57, 0.55, 1.0, 1.0))
    verify_tol_px: float = 14.0
    verify_min_response: float = 0.15
    #: the seat bands also *anchor* the canonical framing: when no band refutes it and at least one
    #: correlates with the reference at its place (residual within ``still_shift_px``) with a response of at
    #: least ``anchor_response``, the camera has not moved - whatever covers the rest of the frame (a torso,
    #: an arm): "still" at once, without the scale search and the recovery (speed), and in place of a
    #: refuted move. Close-ups and other scenes correlate far below it.
    anchor_response: float = 0.35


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


def _bounds(reg: ViewRegistration, x0: float, y0: float, x1: float, y1: float) -> tuple[float, float, float, float]:
    """Axis-aligned bounds, in the frame, of the canonical rectangle ``(x0, y0) - (x1, y1)``."""
    pts = [reg.to_frame(x, y) for x, y in ((x0, y0), (x1, y0), (x0, y1), (x1, y1))]
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    return min(xs), min(ys), max(xs), max(ys)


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
        self._fresh_candidate = False  # the last frame proposed ``_candidate``
        self._track: Optional[ViewRegistration] = None  # last frame's accepted move (followed by ECC)
        self._lost_streak = 0
        self._tracked = 0
        self._ref_half: Optional[np.ndarray] = None
        self._shape_px: tuple[int, int] = (1, 1)
        self._band_hann: dict = {}
        self.last = ViewRegistration()
        #: last verification: per band (dx, dy, response) of the residual shift (debug)
        self.last_bands: list = []

    @property
    def has_reference(self) -> bool:
        return self._ref is not None

    def reset(self) -> None:
        self._num = self._den = self._ref = None
        self._n_ref = 0
        self._candidate = self._track = None
        self._fresh_candidate = False
        self._ref_half = None
        self._lost_streak = 0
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
        """Register ``frame`` against the table reference (no reference yet: ``"unknown"``).

        A view followed by ECC (the last frame was registered as moved) is tracked from its last
        transform first; otherwise (or if that fails) the phase correlation runs, and a frame it cannot
        register is tried by ECC recovery (``recover``)."""
        cfg = self.config
        if not cfg.enabled or self._ref is None:
            self.last = ViewRegistration("unknown")
            return self.last
        feat, keep = self._features(frame)
        if feat.shape != self._ref.shape:
            # the frame size changed (window resize, new capture region): the reference no longer
            # applies. This frame is a view gap; the reference is dropped and learnt again from the
            # next frame that shows the table, so the tracker is not left blind for good.
            self.reset()
            self.last = ViewRegistration("lost")
            return self.last
        H, W = frame.shape[:2]
        self._shape_px = (H, W)
        track, self._track = self._track, None
        cand_before = self._candidate
        reg: Optional[ViewRegistration] = None
        if track is not None and cfg.recover:
            m, cc = self._ecc(feat, track.matrix)
            if m is not None and cc >= cfg.recover_min_cc:
                cand = ViewRegistration("moved", matrix=m, response=cc)
                self._tracked += 1
                if self._tracked % max(1, cfg.recheck_every) == 0:
                    # a followed view may sit in a local optimum: an alternative clearly better is taken
                    alt = self._best_ecc(feat, [])
                    if alt is not None and alt.response > cc + cfg.recheck_margin and not self._same_transform(alt, cand, W, H):
                        cand = alt
                if self._same_transform(track, cand, W, H):
                    self._candidate = None
                    reg = self._finish(cand, feat, keep, W, H)
                else:
                    self._candidate = cand
        if reg is None:
            self._tracked = 0
            # (a transform proposed by the previous frame is checked at once: it needs this frame to confirm it)
            retry = (self._lost_streak < cfg.lost_backoff_frames or self._lost_streak % max(1, cfg.lost_retry_every) == 0
                     or self._fresh_candidate)
            prev_candidate = self._candidate
            reg = self._register_pc(feat, keep, W, H, retry)
            if reg.status == "lost" and cfg.recover and retry and not self._too_hidden(reg):
                reg = self._recover(feat, keep, W, H, reg, prev_candidate) or reg
        if reg.status == "moved" and cfg.verify and not self._verified(feat, reg.matrix):
            # the move does not hold on the seat areas: something in front of the camera moved
            self._candidate = None
            if self._anchored(feat):
                self._learn(feat, keep)
                reg = ViewRegistration("still", 1.0, 0.0, 0.0, reg.response)
            else:
                reg = ViewRegistration("lost", reg.scale, reg.tx, reg.ty, reg.response)
        self._lost_streak = self._lost_streak + 1 if reg.status == "lost" else 0
        self._fresh_candidate = self._candidate is not None and self._candidate is not cand_before
        if reg.status == "moved":
            self._track = reg
        else:
            self._tracked = 0
        self.last = reg
        return reg

    def _anchored(self, feat: np.ndarray) -> bool:
        """The seat bands show the table in its canonical framing (see ``anchor_response``)."""
        cfg = self.config
        return cfg.verify and self._verified(feat, None) and any(
            r >= cfg.anchor_response and math.hypot(dx, dy) <= cfg.still_shift_px for dx, dy, r in self.last_bands)

    def _verified(self, feat: np.ndarray, matrix: Optional[np.ndarray]) -> bool:
        """No seat band (``verify_bands``) refutes the transform ``matrix`` (canonical -> frame pixels; None:
        the canonical framing): mapped back by it, every band with a clear phase-correlation peak against
        the reference lies within ``verify_tol_px`` of its place."""
        cfg = self.config
        f = float(max(1, int(cfg.downscale)))
        h, w = feat.shape
        if matrix is None:
            warped = feat
        else:
            m = np.asarray(matrix, np.float64).copy()
            m[:, 2] /= f
            warped = cv2.warpAffine(feat, m, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        self.last_bands = []
        ok = True
        for x0, y0, x1, y1 in cfg.verify_bands:
            a, b, c, d = int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h)
            if c - a < 8 or d - b < 8:
                continue
            key = (c - a, d - b)
            if key not in self._band_hann:
                self._band_hann[key] = cv2.createHanningWindow(key, cv2.CV_32F)
            ref = np.ascontiguousarray(self._ref[b:d, a:c], np.float32)
            cur = np.ascontiguousarray(warped[b:d, a:c], np.float32)
            if float(cur.std()) < 1e-6 or float(ref.std()) < 1e-6:
                continue
            (dx, dy), resp = cv2.phaseCorrelate(ref, cur, self._band_hann[key])
            self.last_bands.append((dx * f, dy * f, float(resp)))
            if resp >= cfg.verify_min_response and math.hypot(dx * f, dy * f) > cfg.verify_tol_px:
                ok = False
        return ok

    def _register_pc(self, feat: np.ndarray, keep: np.ndarray, W: int, H: int, search: bool = True) -> ViewRegistration:
        """Phase-correlation registration (translation, and a scale search when ``search``; see the
        module docstring)."""
        cfg = self.config
        best = (*self._correlate(feat, 1.0), 1.0)
        if best[0] < cfg.accept_response and self._anchored(feat):
            # the seat areas are where they belong: something covers the rest of the frame
            self._candidate = None
            self._learn(feat, keep)
            return ViewRegistration("still", 1.0, 0.0, 0.0, best[0])
        if best[0] < cfg.accept_response and search:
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
        h, w = feat.shape
        # canonical (low-res) p -> scaled image p + d -> frame: s * (p + d - c) + c  (c = low-res centre)
        cx, cy = w / 2.0, h / 2.0
        tx = f * (s * (dx - cx) + cx)
        ty = f * (s * (dy - cy) + cy)
        candidate = self._candidate
        if resp < cfg.min_response:
            return ViewRegistration("lost", s, tx, ty, resp)
        if math.hypot(tx, ty) <= cfg.still_shift_px and abs(s - 1.0) <= cfg.still_scale:
            self._candidate = None
            self._learn(feat, keep)
            return ViewRegistration("still", 1.0, 0.0, 0.0, resp)
        if resp < cfg.moved_min_response:
            return ViewRegistration("lost", s, tx, ty, resp)
        reg = ViewRegistration("moved", s, tx, ty, resp)
        if cfg.refine:
            refined = self._refine(feat, reg, W, H)
            if refined is not None:
                reg.matrix = refined
        reg.hidden = frozenset(self._hidden(reg, W, H))
        if self._too_hidden(reg):
            reg.status = "lost"
        else:
            # a weak move is trusted only when the previous frame registered the same transform
            self._candidate = reg
            if resp < cfg.moved_confirm_response and (candidate is None or not self._same_transform(candidate, reg, W, H)):
                reg = replace(reg, status="lost")
        return reg

    def _too_hidden(self, reg: ViewRegistration) -> bool:
        n_regions = sum(1 for kind, _, _ in self.layout.card_regions() if kind != "burn")
        return len(reg.hidden) > self.config.max_hidden_frac * n_regions

    def _ecc(self, feat: np.ndarray, init: np.ndarray) -> tuple[Optional[np.ndarray], float]:
        """ECC (affine) registration of ``feat`` against the reference from ``init`` (2x3, canonical -> frame
        pixels): half resolution first, then full (feature) resolution. Returns the transform (frame
        pixels) and its correlation; the transform is None when ECC fails or it is implausible for a
        camera (``recover_*`` bounds)."""
        cfg = self.config
        f = float(max(1, int(cfg.downscale)))
        ref = self._ref.astype(np.float32)
        h, w = feat.shape
        m = np.asarray(init, np.float32).copy()
        m[:, 2] /= 2.0 * f
        crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, int(cfg.recover_iterations), 1e-4)
        try:
            if self._ref_half is None or self._ref_half.shape != (h // 2, w // 2):
                self._ref_half = cv2.resize(ref, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
            half = cv2.resize(feat, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
            _, m = cv2.findTransformECC(self._ref_half, half, m, cv2.MOTION_AFFINE, crit, None, 1)
            m[:, 2] *= 2.0
            cc, m = cv2.findTransformECC(ref, feat, m, cv2.MOTION_AFFINE,
                                         (crit[0], max(5, crit[1] // 2), crit[2]), None, 1)
        except cv2.error:
            return None, -1.0
        if not np.all(np.isfinite(m)):
            return None, -1.0
        out = m.astype(np.float64)
        out[:, 2] *= f
        A = out[:, :2]
        sv = np.linalg.svd(A, compute_uv=False)
        zoom = math.sqrt(abs(float(np.linalg.det(A))))
        rot = math.degrees(math.atan2(A[1, 0] - A[0, 1], A[0, 0] + A[1, 1]))
        if not (cfg.recover_min_scale <= zoom <= cfg.recover_max_scale and abs(rot) <= cfg.recover_max_rotation_deg
                and sv[1] > 0 and sv[0] / sv[1] <= cfg.recover_max_anisotropy and self._unsheared(A)):
            return None, float(cc)
        return out, float(cc)

    def _unsheared(self, A: np.ndarray) -> bool:
        """The linear part ``A`` of a transform has no more shear than a camera gives (``max_shear``)."""
        return abs(float(A[0, 1]) + float(A[1, 0])) <= self.config.max_shear

    def _is_still(self, m: np.ndarray) -> bool:
        """``m`` is the canonical framing up to camera jitter (``still_*``)."""
        cfg = self.config
        A = m[:, :2]
        zoom = math.sqrt(abs(float(np.linalg.det(A))))
        rot = math.degrees(math.atan2(A[1, 0] - A[0, 1], A[0, 0] + A[1, 1]))
        H, W = self._shape_px
        cx, cy = W / 2.0, H / 2.0  # the frame centre's move (a zoom about the centre moves no centre)
        mx = m[0, 0] * cx + m[0, 1] * cy + m[0, 2] - cx
        my = m[1, 0] * cx + m[1, 1] * cy + m[1, 2] - cy
        return (math.hypot(mx, my) <= cfg.still_shift_px and abs(zoom - 1.0) <= cfg.still_scale
                and abs(rot) <= cfg.still_rotation_deg)

    def _finish(self, reg: ViewRegistration, feat: np.ndarray, keep: np.ndarray, W: int, H: int) -> ViewRegistration:
        """An accepted ECC transform: "still" (canonical framing: the reference learns), "moved", or "lost"
        (most of the table out of view)."""
        if self._is_still(reg.matrix):
            self._learn(feat, keep)
            return ViewRegistration("still", 1.0, 0.0, 0.0, reg.response)
        reg.hidden = frozenset(self._hidden(reg, W, H))
        if self._too_hidden(reg):
            reg.status = "lost"
        return reg

    def _recover(self, feat: np.ndarray, keep: np.ndarray, W: int, H: int, coarse: ViewRegistration,
                 candidate: Optional[ViewRegistration]) -> Optional[ViewRegistration]:
        """ECC recovery of a frame the phase correlation lost (see ``recover``): from the best coarse
        estimate, then the identity. A transform away from the canonical framing needs the previous
        frame to have proposed the same one (``confirm_px``)."""
        best = self._best_ecc(feat, [coarse.matrix])
        if best is None:
            return None
        reg = self._finish(best, feat, keep, W, H)
        if reg.status != "moved":
            self._candidate = None
            return reg
        self._candidate = reg
        if candidate is None or not self._same_transform(candidate, reg, W, H):
            return replace(reg, status="lost")
        return reg

    def _best_ecc(self, feat: np.ndarray, inits: list) -> Optional[ViewRegistration]:
        """The ECC transform with the highest correlation (at least ``recover_min_cc``) from ``inits`` and the
        identity: the periodic felt (seat circles) gives local optima a seat apart - the best one is the table."""
        cfg = self.config
        ident = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        best = None
        for init in [ident] + [m for m in inits if not np.allclose(m, ident)]:
            m, cc = self._ecc(feat, init)
            if m is not None and cc >= cfg.recover_min_cc and (best is None or cc > best[1]):
                best = (m, cc)
        return None if best is None else ViewRegistration("moved", matrix=best[0], response=best[1])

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
        if not np.all(np.isfinite(warp)) or cc < cfg.refine_min_cc or not self._unsheared(warp[:, :2]):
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
        """Dealer / seat regions whose card zone is not (``min_visible_frac``) inside the frame."""
        out = []
        ch = self.layout.card_height_px(H)
        m = 0.0 if ch is None else self.config.hidden_margin_frac * ch / self.layout.card_aspect
        frame = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
        for kind, seat, rect in self.layout.card_regions():
            if kind == "burn":
                continue
            x0, y0, x1, y1 = rect.x * W, rect.y * H, (rect.x + rect.w) * W, (rect.y + rect.h) * H
            if x1 - x0 > 2 * m and y1 - y0 > 2 * m:
                x0, y0, x1, y1 = x0 + m, y0 + m, x1 - m, y1 - m
            quad = np.float32([reg.to_frame(x, y) for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))])
            area = abs(float(cv2.contourArea(quad)))
            inter, _ = cv2.intersectConvexConvex(quad, frame)
            vis = float(inter) / area if area > 0 else 0.0
            if vis < self.config.min_visible_frac:
                out.append((kind, seat))
        return out

    def rois_px(self, reg: ViewRegistration, W: int, H: int) -> list[tuple[int, int, int, int]]:
        """Pixel search rectangles of the layout's card regions in the current frame."""
        out = []
        for _, _, rect in self.layout.card_regions():
            x0, y0, x1, y1 = rect.x * W, rect.y * H, (rect.x + rect.w) * W, (rect.y + rect.h) * H
            if reg.moved:
                x0, y0, x1, y1 = _bounds(reg, x0, y0, x1, y1)
            out.append((max(0, int(round(x0))), max(0, int(round(y0))), min(W, int(round(x1))), min(H, int(round(y1)))))
        return out
