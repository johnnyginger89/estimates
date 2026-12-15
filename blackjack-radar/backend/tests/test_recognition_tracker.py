"""Unit tests for the multi-frame tracker (bjradar.recognition.tracker) with hand-made detections."""

from __future__ import annotations

from typing import Optional

import pytest

from bjradar.core.events import (
    CardMissed,
    CardObserved,
    CardRole,
    EventSource,
    HandSplit,
    RoundEnded,
    RoundStarted,
)
from bjradar.core.rules import ShuffleMethod, TableRules
from bjradar.core.shoe import CountStatus, ShoeTracker
from bjradar.recognition.detector import Detection
from bjradar.recognition.layout import default_layout
from bjradar.recognition.tracker import FrameTracker, TrackerConfig

SHAPE = (900, 1600, 3)
W, H = 64, 90


def det(x: float, y: float, rank: Optional[str] = None, conf: float = 0.99, face_up: bool = True,
        landscape: bool = False) -> Detection:
    w, h = (H, W) if landscape else (W, H)
    return Detection(bbox=(int(x), int(y), w, h), rank=rank, confidence=conf, face_up=face_up,
                     center=(x + w / 2, y + h / 2), corner=(x, y),
                     orientation="landscape" if landscape else "portrait", card_size=(W, H))


def seat_xy(seat: int) -> tuple[float, float]:
    r = default_layout().seats[seat]
    cx, cy = r.center
    return cx * 1600 - 0.75 * W, cy * 900 - 0.55 * H


DEALER = (700.0, 100.0)
BURN = (1400.0, 120.0)


def make(**cfg) -> FrameTracker:
    return FrameTracker("t1", default_layout(), TrackerConfig(round_prefix="r", **cfg), frame_shape=SHAPE)


def run(tr: FrameTracker, frames: list[list[Detection]]) -> list:
    out = []
    for i, dets in enumerate(frames):
        out.extend(tr.process(dets, ts=float(i)))
    return out


def observed(events: list) -> list[CardObserved]:
    return [e for e in events if isinstance(e, CardObserved)]


def core() -> ShoeTracker:
    return ShoeTracker("t1", TableRules(decks=6, shuffle_method=ShuffleMethod.SHOE, rules_confirmed=True),
                       joined_at_shoe_start=True)


def test_card_needs_stable_frames_and_is_reported_once():
    tr = make()
    x, y = seat_xy(3)
    evs = run(tr, [[det(x, y, "7")]] * 2)
    assert observed(evs) == []
    evs = tr.process([det(x + 1, y - 1, "7")], ts=3.0)
    assert isinstance(evs[0], RoundStarted) and evs[0].round_id == "r1"
    obs = observed(evs)
    assert len(obs) == 1
    o = obs[0]
    assert (o.seat, o.hand, o.position, o.rank, o.face_up) == (3, 0, 0, "7", True)
    assert o.source is EventSource.VISION and o.round_id == "r1" and o.role is CardRole.INITIAL
    assert o.confidence >= 0.9
    # long visibility with jitter: never reported again
    evs = run(tr, [[det(x + (i % 3) - 1, y + (i % 2), "7")] for i in range(40)])
    assert observed(evs) == []


def test_missing_frames_are_neutral_for_stability():
    tr = make()
    x, y = seat_xy(2)
    frames = [[det(x, y, "Q")], [], [det(x, y, "Q")], [], [det(x, y, "Q")]]
    obs = observed(run(tr, frames))
    assert [o.rank for o in obs] == ["Q"]


def test_flickering_reading_needs_agreement():
    tr = make()
    x, y = seat_xy(4)
    frames = [[det(x, y, r)] for r in ("5", "6", "5", "6", "5", "6")]
    assert observed(run(tr, frames)) == []
    obs = observed(run(tr, [[det(x, y, "6")]] * 3))
    assert len(obs) == 1 and obs[0].rank == "6"
    # agreement over the recent window is low -> the aggregated confidence is reduced
    assert obs[0].confidence < 0.9


def test_low_confidence_reading_is_not_reported_but_missed():
    tr = make()
    x, y = seat_xy(5)
    evs = run(tr, [[det(x, y, "5", conf=0.45)]] * 12)
    assert observed(evs) == []
    missed = [e for e in evs if isinstance(e, CardMissed)]
    assert len(missed) == 1
    assert (missed[0].seat, missed[0].hand, missed[0].position) == (5, 0, 0)


def test_unrecognisable_face_up_card_reports_missed_and_invalidates_count():
    tr = make(missed_frames=6)
    x, y = seat_xy(1)
    evs = run(tr, [[det(x, y, "9"), det(x + 29, y - 4, None, conf=0.0)]] * 10)
    assert [o.rank for o in observed(evs)] == ["9"]
    missed = [e for e in evs if isinstance(e, CardMissed)]
    assert len(missed) == 1 and missed[0].position == 1
    c = core()
    for e in evs:
        c.apply(e)
    snap = c.snapshot()
    assert snap.status is CountStatus.INVALID
    assert snap.cards_missed == 1 and snap.cards_counted == 1


def test_missed_card_recovered_when_read_later():
    tr = make(missed_frames=4)
    x, y = seat_xy(3)
    # the reading must dominate the recent window (8 readings) before the recovery is reported
    evs = run(tr, [[det(x, y, None, conf=0.0)]] * 5 + [[det(x, y, "K")]] * 8)
    assert [type(e).__name__ for e in evs if not isinstance(e, RoundStarted)] == ["CardMissed", "CardObserved"]
    c = core()
    for e in evs:
        c.apply(e)
    snap = c.snapshot()
    assert snap.cards_missed == 0 and snap.cards_counted == 1 and snap.running_count == -1


def test_face_down_hole_card_then_reveal_same_slot():
    tr = make()
    dx, dy = DEALER
    up = det(dx, dy, "6")
    frames = [[up]] * 4 + [[up, det(dx + 35, dy, None, conf=0.95, face_up=False)]] * 5
    frames += [[up, det(dx + 35, dy, "K")]] * 4
    evs = run(tr, frames)
    obs = observed(evs)
    assert [(o.seat, o.position, o.rank, o.face_up) for o in obs] == [
        ("dealer", 0, "6", True), ("dealer", 1, None, False), ("dealer", 1, "K", True)]
    assert obs[1].role is CardRole.HOLE and obs[2].role is CardRole.HOLE
    c = core()
    for e in evs:
        c.apply(e)
    snap = c.snapshot()
    assert snap.cards_counted == 2 and snap.cards_unseen == 0 and snap.duplicates_suppressed == 0
    assert snap.running_count == 0  # 6 (+1), K (-1)


def test_unrevealed_face_down_card_is_unseen_at_round_end():
    tr = make()
    dx, dy = DEALER
    frames = [[det(dx, dy, None, conf=0.95, face_up=False)]] * 2 + [[]] * 6
    evs = run(tr, frames)
    obs = observed(evs)
    assert len(obs) == 1 and obs[0].rank is None and not obs[0].face_up
    assert any(isinstance(e, RoundEnded) for e in evs)


def test_round_lifecycle_and_incremental_ids():
    tr = make(clear_frames=3)
    x, y = seat_xy(6)
    evs = run(tr, [[det(x, y, "2")]] * 4 + [[]] * 3 + [[det(x, y, "3")]] * 4 + [[]] * 3)
    kinds = [(type(e).__name__, e.round_id) for e in evs if isinstance(e, (RoundStarted, RoundEnded))]
    assert kinds == [("RoundStarted", "r1"), ("RoundEnded", "r1"), ("RoundStarted", "r2"), ("RoundEnded", "r2")]
    obs = observed(evs)
    assert [(o.round_id, o.rank, o.position) for o in obs] == [("r1", "2", 0), ("r2", "3", 0)]


def test_default_round_prefix_is_unique_per_tracker():
    a = FrameTracker("t1", default_layout(), frame_shape=SHAPE)
    b = FrameTracker("t1", default_layout(), frame_shape=SHAPE)
    x, y = seat_xy(3)
    ea = observed(run(a, [[det(x, y, "4")]] * 3))
    eb = observed(run(b, [[det(x, y, "4")]] * 3))
    assert ea[0].round_id != eb[0].round_id


def test_positions_follow_dealing_order_and_hands():
    tr = make()
    x, y = seat_xy(4)
    c1, c2, c3 = det(x, y, "2"), det(x + 29, y - 4, "3"), det(x + 58, y - 8, "4")
    evs = run(tr, [[c1]] * 3 + [[c1, c2]] * 3 + [[c1, c2, c3]] * 3)
    obs = observed(evs)
    assert [(o.position, o.rank, o.role) for o in obs] == [
        (0, "2", CardRole.INITIAL), (1, "3", CardRole.INITIAL), (2, "4", CardRole.HIT)]


def test_doubled_landscape_card_role():
    tr = make()
    x, y = seat_xy(4)
    c1, c2 = det(x, y, "5"), det(x + 29, y - 4, "6")
    d3 = det(x + 19, y + 47, "T", landscape=True)
    obs = observed(run(tr, [[c1, c2]] * 3 + [[c1, c2, d3]] * 3))
    assert obs[-1].rank == "T" and obs[-1].role is CardRole.DOUBLE and obs[-1].position == 2


def test_split_moves_card_without_double_count():
    tr = make()
    x, y = seat_xy(4)
    a, b = det(x, y, "8"), det(x + 29, y - 4, "8")
    frames = [[a]] * 3 + [[a, b]] * 3
    # split: the first 8 moves left, the second one moves right into its own hand
    a2 = det(x - 60, y, "8")
    b2 = det(x + 75, y, "8")
    frames += [[a2, b2]] * 4
    # second card for each hand
    a3 = det(x - 31, y - 4, "3")
    b3 = det(x + 104, y - 4, "K")
    frames += [[a2, a3, b2]] * 3 + [[a2, a3, b2, b3]] * 3
    evs = run(tr, frames)
    splits = [e for e in evs if isinstance(e, HandSplit)]
    assert len(splits) == 1 and (splits[0].seat, splits[0].from_hand, splits[0].new_hand) == (4, 0, 1)
    obs = observed(evs)
    assert [(o.hand, o.position, o.rank) for o in obs] == [(0, 0, "8"), (0, 1, "8"), (0, 1, "3"), (1, 1, "K")]
    assert obs[2].role is CardRole.SPLIT_DRAW and obs[3].role is CardRole.SPLIT_DRAW
    c = core()
    for e in evs:
        c.apply(e)
    snap = c.snapshot()
    assert snap.cards_counted == 4 and snap.duplicates_suppressed == 0 and snap.status is CountStatus.VALID
    slots = sorted((s["hand"], s["position"], s["rank"]) for s in c.card_history())
    assert slots == [(0, 0, "8"), (0, 1, "3"), (1, 0, "8"), (1, 1, "K")]


def test_burn_card_uses_shoe_start_round_and_is_forgotten():
    tr = make(burn_forget_frames=3)
    bx, by = BURN
    evs = run(tr, [[det(bx, by, "4")]] * 4 + [[]] * 2 + [[det(bx, by, "4")]] * 4)
    obs = observed(evs)
    assert len(obs) == 1, "a burn card that stays put (short dropouts) is reported once"
    assert (obs[0].round_id, obs[0].seat, obs[0].position, obs[0].role) == ("shoe-start", "burn", 0, CardRole.BURN)
    assert not any(isinstance(e, RoundStarted) for e in evs)
    # a card appearing at another spot of the burn area later is a new burn card (the old one is remembered
    # by position until forget_burn_cards, so the same card reappearing is never reported twice)
    evs = run(tr, [[]] * 5 + [[det(bx + 40, by, "J")]] * 3)
    obs2 = observed(evs)
    assert [(o.position, o.rank) for o in obs2] == [(1, "J")]
    tr.forget_burn_cards()
    assert all(t.region != "burn" for t in tr.tracks)


def test_conflicting_strong_reading_is_reported_for_core_to_flag():
    tr = make()
    x, y = seat_xy(3)
    evs = run(tr, [[det(x, y, "5")]] * 4 + [[det(x, y, "9", conf=0.98)]] * 8)
    obs = observed(evs)
    assert [o.rank for o in obs] == ["5", "9"]
    c = core()
    for e in evs:
        c.apply(e)
    assert c.snapshot().status is CountStatus.INVALID


def test_conflict_reporting_can_be_disabled():
    tr = make(report_conflicts=False)
    x, y = seat_xy(3)
    obs = observed(run(tr, [[det(x, y, "5")]] * 4 + [[det(x, y, "9", conf=0.98)]] * 8))
    assert [o.rank for o in obs] == ["5"]


def test_transient_false_detection_is_ignored():
    tr = make()
    x, y = seat_xy(2)
    evs = run(tr, [[det(x, y, None, conf=0.0)]] + [[]] * 12)
    assert not any(isinstance(e, (CardObserved, CardMissed)) for e in evs)


def test_bad_detection_does_not_steal_track_anchor():
    tr = make()
    x, y = seat_xy(6)
    good = det(x, y, "2")
    shifted_bad = det(x - 3, y + 27, "4", conf=0.0)
    evs = run(tr, [[good]] * 4 + [[shifted_bad]] + [[good]] * 6)
    assert [o.rank for o in observed(evs)] == ["2"]


def test_misplaced_face_down_detection_does_not_split_the_hole_card():
    # one face-down detection lands 27 px too low (a back-pattern edge mistaken for the card edge);
    # the hole card must keep its slot and be revealed in place, not reported again as a new card
    tr = make()
    dx, dy = DEALER
    up = det(dx, dy, "9")
    down = det(dx + 35, dy, None, conf=0.95, face_up=False)
    low = det(dx + 33, dy + 27, None, conf=0.95, face_up=False)
    frames = [[up]] * 4 + [[up, down]] * 5 + [[up, low]] + [[up, down]] * 6 + [[up, det(dx + 35, dy, "5")]] * 5
    obs = observed(run(tr, frames))
    assert [(o.position, o.rank, o.face_up) for o in obs] == [(0, "9", True), (1, None, False), (1, "5", True)]


def test_card_that_really_moves_is_followed():
    # a persistent move (camera drift) moves the anchor after two agreeing frames; a single
    # misplaced detection does not
    tr = make()
    x, y = seat_xy(4)
    frames = [[det(x, y, "8")]] * 5 + [[det(x + 12, y, "8")]] * 4 + [[det(x + 24, y, "8")]] * 4
    obs = observed(run(tr, frames))
    assert [(o.position, o.rank) for o in obs] == [(0, "8")]
    (track,) = [t for t in tr._tracks if t.reported]
    assert track.anchor.corner == (x + 24, y)
    tr.process([det(x + 24, y + 27, "8")], ts=100.0)
    assert track.anchor.corner == (x + 24, y)


def test_stray_duplicate_track_merges_into_reported_card():
    tr = make()
    x, y = seat_xy(2)
    frames = [[det(x, y, "J")]] * 6
    # a second detection of the same card, 9 px off, appears alongside for a while, then replaces the original
    frames += [[det(x, y, "J"), det(x + 9, y + 4, "J")]] * 4 + [[det(x + 9, y + 4, "J")]] * 8
    evs = run(tr, frames)
    assert [(o.position, o.rank) for o in observed(evs)] == [(0, "J")]
    c = core()
    for e in evs:
        c.apply(e)
    assert c.snapshot().running_count == -1 and c.snapshot().duplicates_suppressed == 0


def test_frame_shape_required():
    tr = FrameTracker("t1", default_layout())
    with pytest.raises(ValueError):
        tr.process([], ts=0.0)
