"""Ground-truth evaluation of the vision pipeline on synthetic sessions.

Used by the tests and by :func:`bjradar.recognition.benchmark.benchmark`; also handy
to check a custom :class:`~bjradar.recognition.layout.TableLayout` /
:class:`~bjradar.recognition.classifier.RankClassifier` combination before using it.

The comparison is made on what the core :class:`~bjradar.core.shoe.ShoeTracker` ends up
with (its card log and snapshot), i.e. after the core's own de-duplication, so it
measures the whole chain *frames -> detections -> tracker events -> count*.
"""

from __future__ import annotations

import math
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Optional

from ..core.events import CardMissed, CardObserved, HandSplit, RoundStarted
from ..core.rules import ShuffleMethod, TableRules
from ..core.shoe import CountSnapshot, ShoeTracker
from .pipeline import VisionPipeline
from ..core.cards import RANK_TO_INDEX
from .detector import CardDetector, Detection
from .layout import TableLayout, default_layout
from .synth import (
    CardAnnotation,
    RenderOptions,
    SyntheticSession,
    hilo_running_count,
    random_table_state,
    render_table,
)

SlotKey = tuple[int, str, int, int]  # (round index, seat, hand, position); round -1 = shoe-start burn


@dataclass
class SessionEvaluation:
    """Result of running one synthetic session through the pipeline and the core tracker."""

    events: list
    snapshot: CountSnapshot
    shoe_tracker: ShoeTracker
    pipeline: VisionPipeline
    frames: int
    seconds: float
    expected: dict[SlotKey, Optional[str]]  # truth of the last shoe: slot -> rank (None = never exposed)
    observed: dict[SlotKey, Optional[str]]  # core card log of the last shoe: slot -> rank (None = unseen / missed)
    observed_states: dict[SlotKey, str]
    duplicate_slots: list[SlotKey] = field(default_factory=list)  # slots logged more than once by the core
    expected_running_count: float = 0.0

    @property
    def fps(self) -> float:
        return self.frames / self.seconds if self.seconds > 0 else 0.0

    @property
    def wrong(self) -> list[tuple[SlotKey, Optional[str], Optional[str]]]:
        """Slots whose counted rank differs from the truth (a misread that was counted)."""
        return [(k, self.expected.get(k), v) for k, v in self.observed.items()
                if self.observed_states.get(k) == "counted" and k in self.expected and self.expected[k] != v]

    @property
    def missing(self) -> list[SlotKey]:
        """Exposed truth cards the core never counted (and did not record as missed)."""
        return [k for k, v in self.expected.items() if v is not None and self.observed_states.get(k) != "counted"
                and self.observed_states.get(k) != "missed"]

    @property
    def extra(self) -> list[SlotKey]:
        """Slots the core logged that do not exist in the truth (phantom / duplicated cards)."""
        return [k for k in self.observed if k not in self.expected]

    @property
    def missed(self) -> list[SlotKey]:
        return [k for k, s in self.observed_states.items() if s == "missed"]

    @property
    def exact(self) -> bool:
        """Card list identical to the truth: same slots, same ranks, nothing missed or duplicated."""
        return (not self.duplicate_slots and not self.extra and not self.missed
                and all(self.observed.get(k) == v for k, v in self.expected.items())
                and set(self.observed) == set(self.expected))


def default_rules(decks: int = 6) -> TableRules:
    return TableRules(decks=decks, shuffle_method=ShuffleMethod.SHOE, rules_confirmed=True)


def evaluate_session(session: SyntheticSession, options: RenderOptions, *, pipeline: Optional[VisionPipeline] = None,
                     table_id: str = "synthetic", decks: int = 6, frame_interval: float = 0.5,
                     use_tesseract: Optional[bool] = False) -> SessionEvaluation:
    """Render every frame of ``session`` with ``options``, run the pipeline and feed a core ShoeTracker.

    The core tracker is created with ``joined_at_shoe_start=True`` (the synthetic session starts
    with a fresh shoe). Rendering time is excluded from ``seconds``.
    """
    pipe = pipeline or VisionPipeline(table_id, use_tesseract=use_tesseract, rules=default_rules(decks))
    core = ShoeTracker(table_id, default_rules(decks), joined_at_shoe_start=True)
    events: list = []
    round_index: dict[str, int] = {}
    seconds = 0.0
    n = 0
    for idx, state in session.frames():
        img = render_table(state, options, frame_index=idx)
        t0 = time.perf_counter()
        evs = pipe.process_frame(img, idx * frame_interval)
        seconds += time.perf_counter() - t0
        n += 1
        for e in evs:
            if isinstance(e, RoundStarted):
                round_index.setdefault(e.round_id, len(round_index))
            core.apply(e)
            events.append(e)
    snap = core.snapshot()

    last_shoe = session.shoe_changes
    expected: dict[SlotKey, Optional[str]] = {}
    for t in session.truth:
        if t.shoe != last_shoe:
            continue
        expected[(t.round_index, str(t.seat), t.hand, t.position)] = t.rank

    observed: dict[SlotKey, Optional[str]] = {}
    states: dict[SlotKey, str] = {}
    counts: Counter = Counter()
    current_shoe = core.shoe_id if hasattr(core, "shoe_id") else None
    for c in core.card_history():
        if current_shoe is not None and c["shoe_id"] != current_shoe:
            continue
        ridx = -1 if c["round_id"] == "shoe-start" else round_index.get(c["round_id"], -2)
        key = (ridx, str(c["seat"]), int(c["hand"]), int(c["position"]))
        counts[key] += 1
        observed[key] = c["rank"]
        states[key] = c["state"]
    dups = [k for k, v in counts.items() if v > 1]
    return SessionEvaluation(events=events, snapshot=snap, shoe_tracker=core, pipeline=pipe, frames=n,
                             seconds=seconds, expected=expected, observed=observed, observed_states=states,
                             duplicate_slots=dups,
                             expected_running_count=float(hilo_running_count(session.exposed_ranks(last_shoe))))


def event_counts(events: list) -> dict[str, int]:
    """Number of events per type name (diagnostics)."""
    out: Counter = Counter(type(e).__name__ for e in events)
    out["CardObserved_face_up"] = sum(1 for e in events if isinstance(e, CardObserved) and e.face_up)
    out["CardMissed"] = sum(1 for e in events if isinstance(e, CardMissed))
    out["HandSplit"] = sum(1 for e in events if isinstance(e, HandSplit))
    return dict(out)


@dataclass
class DetectionStats:
    """Per-card detection / classification statistics over many synthetic frames."""

    frames: int = 0
    cards: int = 0  # visible (non-occluded) annotated cards
    face_up_cards: int = 0
    face_down_cards: int = 0
    detections: int = 0
    matched: int = 0  # detections matched to an annotated card
    false_positives: int = 0  # detections not matching any card
    correct: int = 0  # face-up cards read with the right value at confidence >= min_confidence
    abstained: int = 0  # face-up cards detected but read below min_confidence (-> CardMissed, never a guess)
    wrong_confident: int = 0  # face-up cards read with a wrong value at confidence >= min_confidence
    face_down_correct: int = 0
    occluded_cards: int = 0
    occluded_confident: int = 0  # occluded cards read confidently (should be 0 or correct)
    occluded_confident_wrong: int = 0
    seconds: float = 0.0
    confidences_correct: list[float] = field(default_factory=list)
    errors: list[tuple] = field(default_factory=list)

    @property
    def recall(self) -> float:
        return self.matched / self.cards if self.cards else 0.0

    @property
    def precision(self) -> float:
        return self.matched / self.detections if self.detections else 0.0

    @property
    def accuracy(self) -> float:
        """Correct confident reads / face-up cards (missed detections and abstentions count as failures)."""
        return self.correct / self.face_up_cards if self.face_up_cards else 0.0

    @property
    def precision_reads(self) -> float:
        """Correct / all confident reads: how often a reported rank is right."""
        n = self.correct + self.wrong_confident
        return self.correct / n if n else 1.0

    @property
    def ms_per_frame(self) -> float:
        return 1000.0 * self.seconds / self.frames if self.frames else 0.0

    def to_dict(self) -> dict:
        return {
            "frames": self.frames, "cards": self.cards, "face_up_cards": self.face_up_cards,
            "face_down_cards": self.face_down_cards, "detections": self.detections, "matched": self.matched,
            "false_positives": self.false_positives, "correct": self.correct, "abstained": self.abstained,
            "wrong_confident": self.wrong_confident, "face_down_correct": self.face_down_correct,
            "occluded_cards": self.occluded_cards, "occluded_confident_wrong": self.occluded_confident_wrong,
            "recall": round(self.recall, 4), "precision": round(self.precision, 4),
            "accuracy": round(self.accuracy, 4), "precision_reads": round(self.precision_reads, 4),
            "ms_per_frame": round(self.ms_per_frame, 1),
        }


def _match(dets: list[Detection], anns: list[CardAnnotation], radius_frac: float = 0.3
           ) -> tuple[dict[int, int], list[int]]:
    """Greedy match of detections to annotations by index-corner distance (same orientation)."""
    pairs = []
    for i, d in enumerate(dets):
        for j, a in enumerate(anns):
            if (d.orientation == "landscape") != a.landscape:
                continue
            dist = math.hypot(d.corner[0] - a.corner[0], d.corner[1] - a.corner[1])
            if dist <= radius_frac * a.size[0]:
                pairs.append((dist, i, j))
    pairs.sort()
    used_d: set[int] = set()
    out: dict[int, int] = {}
    for _, i, j in pairs:
        if i in used_d or j in out:
            continue
        used_d.add(i)
        out[j] = i
    return out, [i for i in range(len(dets)) if i not in used_d]


def evaluate_detections(n_frames: int, options: RenderOptions, *, seed: int = 0,
                        detector: Optional[CardDetector] = None, layout: Optional[TableLayout] = None,
                        min_confidence: float = 0.60, state_kwargs: Optional[dict] = None) -> DetectionStats:
    """Detect and read the cards of ``n_frames`` random table states (single frames, no tracking)."""
    det = detector or CardDetector()
    lay = layout or default_layout()
    st = DetectionStats()
    for k in range(n_frames):
        state = random_table_state(seed * 100003 + k, **(state_kwargs or {}))
        rf = render_table(state, options, frame_index=k, layout=lay, with_annotations=True)
        H, W = rf.image.shape[:2]
        t0 = time.perf_counter()
        dets = det.detect(rf.image, lay.roi_rects_px(W, H), lay.card_height_px(H))
        st.seconds += time.perf_counter() - t0
        st.frames += 1
        st.detections += len(dets)
        visible = [a for a in rf.annotations if not a.occluded]
        st.occluded_cards += len(rf.annotations) - len(visible)
        match, unmatched = _match(dets, rf.annotations)
        st.false_positives += len(unmatched)
        for j, a in enumerate(rf.annotations):
            i = match.get(j)
            d = dets[i] if i is not None else None
            if a.occluded:
                if d is not None:
                    st.matched += 0
                    if d.rank is not None and d.confidence >= min_confidence:
                        st.occluded_confident += 1
                        if a.rank is None or RANK_TO_INDEX[d.rank] != RANK_TO_INDEX[a.rank]:
                            st.occluded_confident_wrong += 1
                continue
            st.cards += 1
            if a.face_up:
                st.face_up_cards += 1
            else:
                st.face_down_cards += 1
            if d is None:
                st.errors.append(("not_detected", k, a.region, a.seat, a.position, a.rank))
                continue
            st.matched += 1
            if not a.face_up:
                if not d.face_up:
                    st.face_down_correct += 1
                else:
                    st.errors.append(("face_down_as_up", k, a.seat, a.position, d.rank, d.confidence))
                continue
            assert a.rank is not None
            if d.rank is not None and d.confidence >= min_confidence and d.face_up:
                if RANK_TO_INDEX[d.rank] == RANK_TO_INDEX[a.rank]:
                    st.correct += 1
                    st.confidences_correct.append(d.confidence)
                else:
                    st.wrong_confident += 1
                    st.errors.append(("wrong", k, a.seat, a.position, a.rank, d.rank, d.confidence))
            else:
                st.abstained += 1
                st.errors.append(("abstained", k, a.seat, a.position, a.rank, d.rank, round(d.confidence, 3)))
    return st
