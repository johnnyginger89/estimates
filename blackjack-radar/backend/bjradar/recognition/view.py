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
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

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
