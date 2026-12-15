"""Tests for banner / cut-card shuffle evidence (bjradar.recognition.ocr)."""

from __future__ import annotations

import pytest

from bjradar.core.events import GamePhase, PhaseChanged, RoundStarted, ShuffleEvidence, ShuffleEvidenceKind
from bjradar.core.rules import ShuffleMethod, TableRules
from bjradar.core.shoe import ShoeTracker
from bjradar.recognition.ocr import BannerDetector, keyword_ratio, tesseract_available
from bjradar.recognition.synth import TableVisualState, preset, render_table

ENGINES = [False] + ([True] if tesseract_available() else [])

SEQUENCE = (
    [TableVisualState()] * 3
    + [TableVisualState(dealer=["Ks", "7h"], seats={1: [["As", "Kd"]], 4: [["9c", "9d", "2h"]]})] * 4
    + [TableVisualState(cut_card=True)] * 4
    + [TableVisualState(banner="SHUFFLING")] * 4
    + [TableVisualState(banner="NEW SHOE")] * 4
    + [TableVisualState()] * 3
    + [TableVisualState(banner="PLACE YOUR BETS")] * 3
)


def run(detector: BannerDetector, level: str, states=SEQUENCE):
    out = []
    for i, st in enumerate(states):
        frame = render_table(st, preset(level, seed=i), frame_index=i)
        for e in detector.process(frame, float(i), "t1"):
            out.append((i, e))
    return out


def test_keyword_ratio():
    assert keyword_ratio("SHUFFLING", "SHUFFLING") == 1.0
    assert keyword_ratio("SHUFFL1NG", "SHUFFLING") > 0.8
    assert keyword_ratio("NEW SHOE NOW", "NEW SHOE") == 1.0
    assert keyword_ratio("BLACKJACK", "SHUFFLING") < 0.5
    assert keyword_ratio("", "SHUFFLING") == 0.0


# template engine at every level; Tesseract (slower) at the hardest level by default, all levels in the slow run
SEQUENCE_CASES = [pytest.param(False, lvl, id=f"template-{lvl}") for lvl in ("clean", "medium", "heavy")]
if tesseract_available():
    SEQUENCE_CASES += [pytest.param(True, "heavy", id="tesseract-heavy")]
    SEQUENCE_CASES += [pytest.param(True, lvl, id=f"tesseract-{lvl}", marks=pytest.mark.slow) for lvl in ("clean", "medium")]


@pytest.mark.parametrize(("use_tesseract", "level"), SEQUENCE_CASES)
def test_banner_sequence(use_tesseract, level):
    det = BannerDetector(use_tesseract=use_tesseract)
    assert det.engine == ("tesseract" if use_tesseract else "template")
    events = run(det, level)
    kinds = [(type(e).__name__, getattr(e, "kind", None)) for _, e in events]
    assert kinds == [
        ("ShuffleEvidence", ShuffleEvidenceKind.CUT_CARD),
        ("ShuffleEvidence", ShuffleEvidenceKind.ANNOUNCEMENT),
        ("ShuffleEvidence", ShuffleEvidenceKind.NEW_SHOE_INDICATOR),
        ("PhaseChanged", None),
    ]
    frames = [i for i, _ in events]
    # confirmed after `stable_frames` (2) consecutive frames, not before
    assert frames == [8, 12, 16, 23]
    phase = events[-1][1]
    assert isinstance(phase, PhaseChanged) and phase.phase is GamePhase.BETTING
    for _, e in events:
        if isinstance(e, ShuffleEvidence):
            # conservative: no single piece of evidence confirms a shuffle on its own (core threshold 0.95)
            assert 0.5 <= e.confidence < 0.95
            assert e.source.value == "vision" and e.table_id == "t1"


def test_template_confidences_are_lower_than_ocr():
    tpl = run(BannerDetector(use_tesseract=False), "clean")
    conf = {e.kind: e.confidence for _, e in tpl if isinstance(e, ShuffleEvidence)}
    assert conf[ShuffleEvidenceKind.ANNOUNCEMENT] <= 0.70
    assert conf[ShuffleEvidenceKind.NEW_SHOE_INDICATOR] <= 0.75
    assert conf[ShuffleEvidenceKind.CUT_CARD] == pytest.approx(0.70)


def test_no_events_without_banner():
    det = BannerDetector(use_tesseract=False)
    states = [TableVisualState(dealer=["Ah", None], seats={s: [["Kh", "5c", "9d"]] for s in range(1, 8)},
                               chips=(1, 2, 3, 4, 5, 6, 7))] * 6 + [TableVisualState()] * 4
    assert run(det, "heavy", states) == []
    assert det.ocr_calls == 0, "no OCR without text-like strokes in the banner area"


def test_banner_rearms_after_absence():
    det = BannerDetector(use_tesseract=False, rearm_frames=3)
    states = ([TableVisualState(banner="SHUFFLING")] * 3 + [TableVisualState()] * 4
              + [TableVisualState(banner="SHUFFLING")] * 3)
    events = run(det, "medium", states)
    assert [i for i, _ in events] == [1, 8]
    # while the banner stays up it is reported once
    det2 = BannerDetector(use_tesseract=False)
    assert len(run(det2, "medium", [TableVisualState(banner="SHUFFLING")] * 12)) == 1


def test_ocr_is_cached_while_banner_unchanged():
    det = BannerDetector(use_tesseract=False)
    run(det, "clean", [TableVisualState(banner="NEW SHOE")] * 10)
    assert det.ocr_calls <= 3


@pytest.mark.parametrize("seed", [8, 3])
def test_direct_banner_change_is_noticed(seed):
    # "SHUFFLING" immediately replaced by "NEW SHOE": similar ink layout, must still be re-read
    det = BannerDetector(use_tesseract=False)
    states = [TableVisualState(banner="SHUFFLING")] * 6 + [TableVisualState(banner="NEW SHOE")] * 6
    kinds = []
    for i, st in enumerate(states):
        frame = render_table(st, preset("medium", seed=seed), frame_index=278 + i)
        kinds += [e.kind for e in det.process(frame, float(i), "t1") if isinstance(e, ShuffleEvidence)]
    assert kinds == [ShuffleEvidenceKind.ANNOUNCEMENT, ShuffleEvidenceKind.NEW_SHOE_INDICATOR]


def test_cached_text_is_refreshed_periodically():
    det = BannerDetector(use_tesseract=False, refresh_frames=4)
    run(det, "clean", [TableVisualState(banner="NEW SHOE")] * 11)
    assert det.ocr_calls == 3  # frames 0, 5, 10


def test_read_reports_text_and_cut_card():
    det = BannerDetector(use_tesseract=False)
    r = det.read(render_table(TableVisualState(banner="NEW SHOE", cut_card=True), preset("clean")))
    assert r.text == "NEW SHOE" and "new_shoe" in r.matches and r.cut_card


@pytest.mark.parametrize("use_tesseract", ENGINES)
def test_core_confirms_shuffle_from_combined_vision_evidence(use_tesseract):
    rules = TableRules(decks=6, shuffle_method=ShuffleMethod.SHOE, rules_confirmed=True)
    core = ShoeTracker("t1", rules, joined_at_shoe_start=True)
    core.apply(RoundStarted(table_id="t1", ts=0.0, round_id="x0"))  # the shoe is in use
    shoe0 = core.shoe_id
    for _, e in run(BannerDetector(use_tesseract=use_tesseract), "medium"):
        core.apply(e)
    assert core.shoe_id != shoe0, "cut card + SHUFFLING + NEW SHOE together confirm the new shoe"
    snap = core.snapshot()
    assert snap.status.value == "valid"
    core.apply(RoundStarted(table_id="t1", ts=99.0, round_id="x1"))
    assert core.snapshot().status.value == "valid"


def test_single_banner_is_not_enough():
    rules = TableRules(decks=6, shuffle_method=ShuffleMethod.SHOE, rules_confirmed=True)
    core = ShoeTracker("t1", rules, joined_at_shoe_start=True)
    core.apply(RoundStarted(table_id="t1", ts=0.0, round_id="x0"))
    shoe0 = core.shoe_id
    for _, e in run(BannerDetector(use_tesseract=False), "clean", [TableVisualState(banner="SHUFFLING")] * 4):
        core.apply(e)
    assert core.shoe_id == shoe0


def test_core_absorbs_late_evidence_for_a_fresh_shoe():
    """Evidence arriving after the shuffle was confirmed (before any round) belongs to that shuffle."""
    rules = TableRules(decks=6, shuffle_method=ShuffleMethod.SHOE, rules_confirmed=True)
    core = ShoeTracker("t1", rules, joined_at_shoe_start=True)
    core.apply(RoundStarted(table_id="t1", ts=1.0, round_id="a"))
    for kind, conf in ((ShuffleEvidenceKind.CUT_CARD, 0.7), (ShuffleEvidenceKind.ANNOUNCEMENT, 0.85)):
        core.apply(ShuffleEvidence(table_id="t1", ts=2.0, kind=kind, confidence=conf))
    shoe = core.shoe_id
    core.apply(ShuffleEvidence(table_id="t1", ts=3.0, kind=ShuffleEvidenceKind.NEW_SHOE_INDICATOR, confidence=0.9))
    core.apply(PhaseChanged(table_id="t1", ts=3.0, phase=GamePhase.SHUFFLING))
    assert core.shoe_id == shoe
    core.apply(RoundStarted(table_id="t1", ts=4.0, round_id="b"))
    assert core.snapshot().status.value == "valid"
    assert core.snapshot().issues == []
