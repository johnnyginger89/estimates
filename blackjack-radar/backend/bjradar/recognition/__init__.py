"""Computer-vision card recognition for permitted screen observation of blackjack tables.

Modules:

* :mod:`.synth` - synthetic card / table renderer with ground truth (tests, demo, benchmark)
* :mod:`.classifier` - :class:`RankClassifier` (corner-index template matching)
* :mod:`.detector` - :class:`CardDetector` / :class:`Detection`
* :mod:`.layout` - :class:`TableLayout` (regions of interest, seat / hand assignment)
* :mod:`.tracker` - :class:`FrameTracker` (multi-frame de-duplication -> core events)
* :mod:`.view` - :class:`TableViewCheck` (is the table in view? empty table vs. camera cut / black frame)
* :mod:`.ocr` - :class:`BannerDetector` (shuffle / new-shoe banners, cut card)
* :mod:`.pipeline` - :class:`VisionPipeline`
* :mod:`.screen_source` - :class:`PlaywrightFrameSource` (optional dependency ``playwright``)
* :mod:`.benchmark` - :func:`benchmark`

Validation status: the pipeline is validated only on synthetic frames rendered by
:mod:`.synth` (see ``tests/test_recognition_*.py``). It has not been validated on real
casino video; real use requires a measured layout and templates built from the user's
own labelled screenshots (:meth:`RankClassifier.from_labeled_samples`).
"""

from .benchmark import benchmark
from .classifier import Calibration, Classification, RankClassifier
from .detector import CardDetector, Detection, DetectorConfig
from .layout import Rect, TableLayout, default_layout
from .ocr import BannerDetector
from .pipeline import PipelineStats, VisionPipeline
from .synth import HandVisual, Occlusion, RenderOptions, TableVisualState, generate_session, preset, render_table
from .tracker import FrameTracker, TrackerConfig
from .view import TableViewCheck, ViewCheckConfig

__all__ = [
    "BannerDetector",
    "Calibration",
    "CardDetector",
    "Classification",
    "Detection",
    "DetectorConfig",
    "FrameTracker",
    "HandVisual",
    "Occlusion",
    "PipelineStats",
    "RankClassifier",
    "Rect",
    "RenderOptions",
    "TableViewCheck",
    "TableVisualState",
    "TableLayout",
    "TrackerConfig",
    "ViewCheckConfig",
    "VisionPipeline",
    "benchmark",
    "default_layout",
    "generate_session",
    "preset",
    "render_table",
]
