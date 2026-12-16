"""End-to-end vision pipeline: frame -> detections -> tracked table events.

``VisionPipeline.process_frame(frame, ts)`` runs, in order:

1. :class:`~bjradar.recognition.ocr.BannerDetector` on the banner / cut-card
   regions (shuffle evidence is emitted before any card of the same frame),
2. :class:`~bjradar.recognition.detector.CardDetector` on the dealer, seat and
   burn regions of the :class:`~bjradar.recognition.layout.TableLayout`, after
   :class:`~bjradar.recognition.view.CameraRegistration` located the table in
   the frame: a pan / zoom of the camera is registered, the regions are
   searched where they now are and the detections are mapped back into the
   layout's (canonical) coordinates, so every card keeps its identity; a frame
   that cannot be registered (camera cut, close-up, overlay) does not show the
   table,
3. :class:`~bjradar.recognition.view.TableViewCheck` on frames without table cards:
   an empty table and a frame that does not show the table at all (black /
   buffering frame, camera cut, overlay) are different things - only the first
   may end a round; the second is a capture gap,
4. :class:`~bjradar.recognition.tracker.FrameTracker` to turn detections into
   de-duplicated :mod:`bjradar.core.events` (regions a moved camera cuts off are
   passed as ``hidden``).

Banner events that arrive while the tracker has an open capture gap (the table has
not been seen for a while) are followed by a repeated ``ConnectionLost``: a new
shoe confirmed by a banner clears the core's issues, but cards of that shoe may be
dealt unseen until the table is in view again (``FrameTracker.reassert_gap``; the
tracker also invalidates again after the next round end or start, where the core
may confirm the shoe later).

The returned events can be applied directly to a
:class:`~bjradar.core.shoe.ShoeTracker` (all carry ``source=VISION``).
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import asdict, dataclass, replace
from typing import Optional

import numpy as np

from ..core.events import ShuffleEvidence, ShuffleEvidenceKind
from ..core.rules import TableRules
from .classifier import RankClassifier
from .detector import CardDetector, DetectorConfig
from .layout import TableLayout, default_layout
from .ocr import BannerDetector
from .tracker import FrameTracker, TrackerConfig
from .view import CameraRegistration, RegistrationConfig, TableViewCheck, ViewCheckConfig, ViewRegistration, to_canonical


@dataclass
class PipelineStats:
    frames: int = 0
    detections: int = 0
    events: int = 0
    cards_reported: int = 0
    cards_missed: int = 0
    mean_confidence: float = 0.0  # mean confidence of face-up detections with a rank
    fps: float = 0.0  # processing throughput (frames / processing second), recent window
    ms_per_frame: float = 0.0  # mean processing time, recent window
    ms_per_frame_p95: float = 0.0
    last_ts: Optional[float] = None
    banner_engine: str = "none"

    def to_dict(self) -> dict:
        return asdict(self)


class VisionPipeline:
    """Recognise cards and shuffle banners of one table from a stream of frames."""

    def __init__(self, table_id: str, layout: Optional[TableLayout] = None, classifier: Optional[RankClassifier] = None,
                 *, detector: Optional[CardDetector] = None, detector_config: Optional[DetectorConfig] = None,
                 tracker_config: Optional[TrackerConfig] = None, banners: bool = True,
                 use_tesseract: Optional[bool] = None, banner_detector: Optional[BannerDetector] = None,
                 view_check: Optional[ViewCheckConfig] = None, registration: Optional[RegistrationConfig] = None,
                 rules: Optional[TableRules] = None) -> None:
        """``rules`` (table rules, if known) enable the tracker's round-end blackjack-structure checks
        (``TrackerConfig.rules``; an explicit ``tracker_config.rules`` wins)."""
        self.table_id = table_id
        self.layout = layout or default_layout()
        self.detector = detector or CardDetector(classifier=classifier, config=detector_config)
        tcfg = tracker_config or TrackerConfig()
        if rules is not None and tcfg.rules is None:
            tcfg = replace(tcfg, rules=rules)
        self.tracker = FrameTracker(table_id, self.layout, tcfg)
        self.view_check = TableViewCheck(self.layout, view_check)
        self.registration = CameraRegistration(self.layout, registration)
        self.last_view: ViewRegistration = ViewRegistration()
        self.banner_detector: Optional[BannerDetector] = None
        if banners:
            self.banner_detector = banner_detector or BannerDetector(self.layout, use_tesseract=use_tesseract)
        self._times: deque[float] = deque(maxlen=120)
        self._conf_sum = 0.0
        self._conf_n = 0
        self._stats = PipelineStats(banner_engine=self.banner_detector.engine if self.banner_detector else "none")
        self.last_detections: list = []  # detections of the last frame, in canonical (layout) coordinates
        self.last_raw_detections: list = []  # ... in frame coordinates

    def process_frame(self, frame: np.ndarray, ts: Optional[float] = None) -> list:
        """Process one BGR frame captured at ``ts`` (epoch seconds); return new table events."""
        if frame is None or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("frame must be a BGR image (H, W, 3)")
        ts = time.time() if ts is None else float(ts)
        t0 = time.perf_counter()
        H, W = frame.shape[:2]
        events: list = []
        if self.banner_detector is not None:
            banner_events = self.banner_detector.process(frame, ts, self.table_id)
            events.extend(banner_events)
            # a shuffle / new shoe is announced: the next burn card belongs to a new shoe (burn cards
            # are otherwise remembered by position for the whole shoe so they are never counted twice)
            if any(isinstance(e, ShuffleEvidence) and e.kind in (ShuffleEvidenceKind.NEW_SHOE_INDICATOR,
                                                                 ShuffleEvidenceKind.ANNOUNCEMENT)
                   for e in banner_events):
                self.tracker.forget_burn_cards()
            if banner_events:
                # shuffle evidence may confirm a new shoe (the core then forgets the old shoe's issues):
                # while the tracker cannot see the table the new shoe is not observed either
                events.extend(self.tracker.reassert_gap(ts))
        reg = self.registration.register(frame)
        self.last_view = reg
        card_h = self.layout.card_height_px(H)
        if reg.moved:
            raw = self.detector.detect(frame, self.registration.rois_px(reg, W, H),
                                       None if card_h is None else card_h * reg.zoom)
            dets = to_canonical(raw, reg)
            # the felt check compares fixed regions: a registered view of the table shows the table
            view_ok = True
        else:
            raw = dets = self.detector.detect(frame, self.layout.roi_rects_px(W, H), card_h)
            view_ok = self.view_check.check(frame, dets) and reg.ok
            if not self.registration.has_reference and view_ok and any(
                    (r := self.layout.region_of(d.center[0], d.center[1], W, H)) is not None and r[0] != "burn"
                    for d in dets):
                # the first frame with cards on the table: the camera shows the table as laid out
                self.registration.learn_initial(frame)
        self.last_raw_detections = raw
        self.last_detections = dets
        events.extend(self.tracker.process(dets, ts, frame.shape, view_ok=view_ok, hidden=reg.hidden))
        dt = time.perf_counter() - t0
        self._times.append(dt)
        s = self._stats
        s.frames += 1
        s.detections += len(dets)
        for d in dets:
            if d.face_up and d.rank is not None:
                self._conf_sum += d.confidence
                self._conf_n += 1
        s.events += len(events)
        s.last_ts = ts
        return events

    @property
    def stats(self) -> PipelineStats:
        s = self._stats
        if self._times:
            arr = np.array(self._times)
            s.ms_per_frame = float(arr.mean() * 1000.0)
            s.ms_per_frame_p95 = float(np.percentile(arr, 95) * 1000.0)
            s.fps = float(1.0 / arr.mean()) if arr.mean() > 0 else 0.0
        s.mean_confidence = self._conf_sum / self._conf_n if self._conf_n else 0.0
        s.cards_reported = self.tracker.stats.cards_reported
        s.cards_missed = self.tracker.stats.cards_missed
        return s
