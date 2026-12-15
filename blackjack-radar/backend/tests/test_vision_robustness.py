"""Regression tests for the tracker robustness rework (adversarial review S1-S5, SM-1..3, K1/K2, O1,
FI-1/FI-2, T1-T7).

Principle under test: a card is a NEW card only when nothing else can explain it. When the tracker
cannot be sure, a card is reported missed or the count is invalidated - never a count that is VALID
but wrong. Each rule / threshold has a guard (a scenario that fails when the rule is removed or
loosened) and, where the rule could over-react, an over-correction guard (legitimate play stays
VALID and exact).
"""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np
import pytest

from bjradar.core.events import (
    CardMissed,
    CardObserved,
    ConnectionLost,
    ConnectionRestored,
    HandSplit,
    RoundEnded,
    RoundStarted,
)
from bjradar.core.rules import ShuffleMethod, SurrenderRule, TableRules
from bjradar.core.shoe import CountStatus, ShoeTracker
from bjradar.recognition import VisionPipeline
from bjradar.recognition.detector import Detection
from bjradar.recognition.layout import default_layout
from bjradar.recognition.synth import HandVisual, TableVisualState, hilo_running_count, preset, render_table
from bjradar.recognition.tracker import FrameTracker, TrackerConfig
from bjradar.recognition.view import CameraRegistration, RegistrationConfig

SHAPE = (900, 1600, 3)
W, H = 64, 90
DX, DY = 700.0, 100.0  # dealer area


# ------------------------------------------------------------------ helpers
def det(x: float, y: float, rank: Optional[str] = None, conf: float = 0.99, face_up: bool = True) -> Detection:
    return Detection(bbox=(int(x), int(y), W, H), rank=rank, confidence=conf, face_up=face_up,
                     center=(x + W / 2, y + H / 2), corner=(x, y), orientation="portrait", card_size=(W, H))


def seat_xy(seat: int) -> tuple[float, float]:
    cx, cy = default_layout().seats[seat].center
    return cx * 1600 - 0.75 * W, cy * 900 - 0.55 * H


def rules() -> TableRules:
    return TableRules(decks=6, shuffle_method=ShuffleMethod.SHOE, rules_confirmed=True)


def make(**cfg) -> FrameTracker:
    return FrameTracker("t1", default_layout(), TrackerConfig(round_prefix="r", **cfg), frame_shape=SHAPE)


class Feed:
    """Feeds frames at 2 fps to a tracker; frames are lists of detections (``None``: a no-view frame)."""

    def __init__(self, **cfg) -> None:
        self.tr = make(**cfg)
        self.ts = 0.0
        self.events: list = []

    def run(self, frames: list, hidden=()) -> list:
        out = []
        for dets in frames:
            self.ts += 0.5
            if dets is None:
                out.extend(self.tr.process([], ts=self.ts, view_ok=False))
            else:
                out.extend(self.tr.process(dets, ts=self.ts, hidden=hidden))
        self.events.extend(out)
        return out

    def snap(self):
        c = ShoeTracker("t1", rules(), joined_at_shoe_start=True)
        for e in self.events:
            c.apply(e)
        return c.snapshot()


def kinds(evs: list, *types) -> list:
    return [e for e in evs if isinstance(e, types)]


def assert_exact_valid(f: Feed, truth: list[str]) -> None:
    s = f.snap()
    assert not kinds(f.events, ConnectionLost, CardMissed), [getattr(e, "reason", "") for e in kinds(f.events, ConnectionLost, CardMissed)]
    assert s.status is CountStatus.VALID
    assert s.cards_counted == len(truth) and s.running_count == hilo_running_count(truth)


def assert_invalid(f: Feed, n_cards: Optional[int] = None, truth: Optional[list[str]] = None) -> None:
    """The count must not be VALID; if ``truth`` is given the counted cards still equal it (no double count)."""
    s = f.snap()
    assert s.status is CountStatus.INVALID
    if truth is not None:
        assert s.cards_counted == len(truth) and s.running_count == hilo_running_count(truth)
    if n_cards is not None:
        assert s.cards_counted == n_cards


X2, Y2 = seat_xy(2)
X5, Y5 = seat_xy(5)
# a round: dealer 5, seat 2 [6, 4], seat 5 [3, 2]
OLD = [det(DX, DY, "5"), det(X2, Y2, "6"), det(X2 + 32, Y2, "4"), det(X5, Y5, "3"), det(X5 + 32, Y5, "2")]
OLD_TRUTH = ["5", "6", "4", "3", "2"]


def returning(order: list[int], every: int, dets=OLD) -> list:
    """The cards ``dets[i]`` for ``i`` in ``order`` reappear one every ``every`` frames, then all stay 6 frames."""
    frames = []
    for n in range(1, len(order) + 1):
        frames += [[dets[i] for i in order[:n]]] * every
    return frames + [[dets[i] for i in order]] * 6


# ------------------------------------------------------------------ ghosts (S1, K2, T1, T2, FI-1, T3-T5)
@pytest.mark.parametrize("idle,k", [(5, 2), (3, 2), (20, 4), (20, 3), (20, 2)])
def test_partial_ghost_return_is_never_a_new_round(idle, k):
    # T1 / T2 / K2: only some of the ended round's cards come back (in a frame, after idle frames)
    f = Feed()
    f.run([OLD] * 6 + [[]] * idle + [OLD[1:1 + k]] * 6 + [[]] * 6)
    assert len(kinds(f.events, RoundStarted)) == 1
    assert_invalid(f, truth=OLD_TRUTH)


@pytest.mark.parametrize("every", [1, 2, 3])
def test_ghost_return_one_card_at_a_time_out_of_dealing_order_is_resumed(every):
    # S1: the cards come back one at a time (seat 2's second card before the dealer's card)
    f = Feed()
    f.run([OLD] * 6 + [[]] * 6 + returning([1, 2, 0, 3, 4], every) + [[]] * 6)
    assert len(kinds(f.events, RoundStarted)) == 1 and len(kinds(f.events, RoundEnded)) == 1
    assert_invalid(f, truth=OLD_TRUTH)


def test_three_ghost_matches_resume_before_a_new_card_arrives():
    # ``ghost_match_cards``: three ended-round cards back on their spots in dealing order resume that
    # round at once - a later genuine card does not turn them into a new round's cards
    x3, y3 = seat_xy(3)
    f = Feed()
    f.run([OLD] * 6 + [[]] * 8 + returning([1, 3, 0], 2))
    f.run([[OLD[1], OLD[3], OLD[0], det(x3, y3, "9")]] * 6 + [[]] * 6)
    assert len(kinds(f.events, RoundStarted)) == 1
    assert_invalid(f, truth=OLD_TRUTH + ["9"])


@pytest.mark.parametrize("every", [1, 2, 4])
def test_three_ghost_matches_resume_even_in_dealing_order(every):
    # ``ghost_match_cards``: three cards back on their spots with their values cannot be a coincidence,
    # even when they come back in dealing order (seat pos 0, seat pos 0, dealer, ...)
    f = Feed()
    f.run([OLD] * 6 + [[]] * 8 + returning([1, 3, 0, 2, 4], every) + [[]] * 6)
    assert_invalid(f, truth=OLD_TRUTH)


@pytest.mark.parametrize("pause", [5, 6, 12, 30])
@pytest.mark.parametrize("every", [1, 2])
def test_new_round_with_two_same_cards_on_the_same_spots_dealt_quickly_stays_valid(pause, every):
    # FI-1 / T3 / T4 over-correction guard: the next round, dealt one card per frame (2 fps) right
    # after the round end, puts the same values on two of the same spots (seat 2 first card, dealer up
    # card); its other cards differ. It is a new round: VALID and exact.
    new = [det(X2, Y2, "6"), det(X5, Y5, "9"), det(DX, DY, "5"), det(X2 + 32, Y2, "K"), det(X5 + 32, Y5, "7")]
    f = Feed()
    f.run([OLD] * 6 + [[]] * pause)
    frames = []
    for n in range(1, 6):
        frames += [new[:n]] * every
    f.run(frames + [new] * 6 + [[]] * 6)
    assert len(kinds(f.events, RoundStarted)) == 2 and len(kinds(f.events, RoundEnded)) == 2
    assert_exact_valid(f, OLD_TRUTH + ["6", "9", "5", "K", "7"])


@pytest.mark.parametrize("pause", [5, 12, 30])
@pytest.mark.parametrize("every", [1, 2])
def test_new_round_with_two_same_cards_before_any_refuting_card_stays_valid(pause, every):
    # ``ghost_match_cards`` over-correction guard: the next round's first cards put the old values on two
    # old spots (seat 2 first card, dealer up card) while its other early card lands on a spot that held
    # no card (seat 3), so nothing refutes the ghosts yet - two matches are no proof of a hidden table
    x3, y3 = seat_xy(3)
    new = [det(X2, Y2, "6"), det(x3, y3, "9"), det(DX, DY, "5"), det(X2 + 32, Y2, "K"), det(x3 + 32, y3, "7")]
    f = Feed()
    f.run([OLD] * 6 + [[]] * pause)
    frames = []
    for n in range(1, 6):
        frames += [new[:n]] * every
    f.run(frames + [new] * 6 + [[]] * 6)
    assert len(kinds(f.events, RoundStarted)) == 2
    assert_exact_valid(f, OLD_TRUTH + ["6", "9", "5", "K", "7"])


@pytest.mark.parametrize("pause", [5, 20])
def test_new_round_dealt_between_frames_onto_old_spots_is_counted(pause):
    # T3 / T5: a new round whose cards appear in one frame on the old spots - all values different (F/G)
    # or two equal and one confidently different on a ghost spot (C) - is a new round, not a ghost
    other = [det(DX, DY, "K"), det(X2, Y2, "9"), det(X2 + 32, Y2, "8"), det(X5, Y5, "A"), det(X5 + 32, Y5, "7")]
    mixed = [det(DX, DY, "5"), det(X2, Y2, "6"), det(X2 + 32, Y2, "9")]
    for new, truth in ((other, ["K", "9", "8", "A", "7"]), (mixed, ["5", "6", "9"])):
        f = Feed()
        f.run([OLD] * 6 + [[]] * pause + [new] * 6 + [[]] * 6)
        assert len(kinds(f.events, RoundStarted)) == 2
        assert_exact_valid(f, OLD_TRUTH + truth)


def test_two_ghost_cards_of_a_hand_back_together_resume_the_round():
    # ``ghost_confirm_cards``: a hand's two cards reappearing in one frame break the dealing order -
    # the ended round is back, a later genuine card does not make them a new round's cards
    x3, y3 = seat_xy(3)
    f = Feed()
    f.run([OLD] * 6 + [[]] * 8 + [[OLD[1], OLD[2]]] * 4 + [[OLD[1], OLD[2], det(x3, y3, "9")]] * 6 + [[]] * 6)
    assert len(kinds(f.events, RoundStarted)) == 1
    assert_invalid(f, truth=OLD_TRUTH + ["9"])


def test_new_round_first_card_on_an_old_second_card_spot_is_not_a_ghost():
    # over-correction guard (``ghost_confirm_cards``): the next round's first card lands on the spot of
    # the old hand's second card with its value (a 4); one card is no evidence - the next card, another
    # value on a ghost spot, shows a new round
    new = [det(X2 + 30, Y2, "4"), det(X5, Y5, "9"), det(DX, DY, "K"), det(X2 + 62, Y2, "8")]
    f = Feed()
    f.run([OLD] * 6 + [[]] * 8)
    for n in range(1, 5):
        f.run([new[:n]] * 2)
    f.run([new] * 6 + [[]] * 6)
    assert len(kinds(f.events, RoundStarted)) == 2
    assert_exact_valid(f, OLD_TRUTH + ["4", "9", "K", "8"])


@pytest.mark.parametrize("every", [0, 1])
def test_new_round_with_three_same_cards_and_another_value_on_old_spots_is_counted(every):
    # a ghost's spot showing another value refutes the ghosts, however many others match: the next
    # round (dealt between two frames, or one card per frame with the different card first among the
    # matching ones) puts 6 / 3 / 4 on the old spots and a 9 on the old 5's spot (seat 5, 3 -> 9)
    new = [det(X2, Y2, "6"), det(X5, Y5, "9"), det(DX, DY, "5"), det(X2 + 32, Y2, "4")]
    f = Feed()
    f.run([OLD] * 6 + [[]] * 12)
    if every:
        for n in range(1, 5):
            f.run([new[:n]])
    f.run([new] * 6 + [[]] * 6)
    assert len(kinds(f.events, RoundStarted)) == 2
    assert_exact_valid(f, OLD_TRUTH + ["6", "9", "5", "4"])


def test_ghost_return_with_hole_card_turned_over_while_hidden():
    # the table was hidden (looked empty) while the dealer turned the hole card over: the 9 on the
    # face-down ghost's spot may be that card - held back, never a new round
    down = det(DX + 40, DY, None, conf=0.95, face_up=False)
    up9 = det(DX + 40, DY, "9")
    r1 = OLD + [down]
    back = [OLD[0], up9, OLD[1], OLD[2], OLD[3], OLD[4]]
    for every in (1, 2, 3):
        f = Feed()
        f.run([r1] * 6 + [[]] * 6 + returning([0, 1, 2, 3, 4, 5], every, back) + [[]] * 6)
        assert len(kinds(f.events, RoundStarted)) == 1
        assert_invalid(f, truth=OLD_TRUTH + ["9"])


def test_pending_ghost_cards_that_leave_again_invalidate():
    f = Feed()
    f.run([OLD] * 6 + [[]] * 6 + [[OLD[1]]] * 4 + [[]] * 6)
    assert len(kinds(f.events, RoundStarted)) == 1
    assert_invalid(f, truth=OLD_TRUTH)


# ------------------------------------------------------------------ view events / bursts (P3)
def test_burst_of_unknown_cards_during_a_round_invalidates():
    # three new cards in one frame mid-round while reported cards vanished from their places: a view
    # event (an unregistered zoom shows the cards at new places, reading other values than nearby
    # reported cards) - counted, but the count is invalidated
    x3, y3 = seat_xy(3)
    f = Feed()
    burst = OLD[:3] + [det(x3, y3, "9"), det(x3 + 32, y3, "8"), det(X5 + 64, Y5, "7")]
    f.run([OLD] * 6 + [burst] * 6 + [[]] * 6)
    assert any("at once" in e.reason for e in kinds(f.events, ConnectionLost))
    assert f.snap().status is CountStatus.INVALID


def test_cards_dealt_between_two_frames_mid_round_stay_valid():
    # over-correction guard (low capture rate): two or three cards dealt between two captured frames
    # while every reported card stays in view where it was
    x3, y3 = seat_xy(3)
    for new in ([det(x3, y3, "9"), det(X5 + 64, Y5, "7")], [det(x3, y3, "9"), det(x3 + 32, y3, "8"), det(X5 + 64, Y5, "7")]):
        f = Feed()
        f.run([OLD] * 6 + [OLD + new] * 6 + [[]] * 6)
        assert_exact_valid(f, OLD_TRUTH + [d.rank for d in new])
    # two cards between two frames while a reported card is not detected in that frame (``burst_min_cards``)
    new = [det(x3, y3, "9"), det(X5 + 64, Y5, "7")]
    f = Feed()
    f.run([OLD] * 6 + [OLD[:3] + OLD[4:] + new] + [OLD + new] * 6 + [[]] * 6)
    assert_exact_valid(f, OLD_TRUTH + ["9", "7"])


@pytest.mark.parametrize("shift", [(40.0, 20.0), (-30.0, 25.0)])
def test_known_cards_seen_at_a_common_offset_keep_their_identity(shift):
    # an unregistered camera move: every reported card reappears displaced by one offset
    moved = [det(d.corner[0] + shift[0], d.corner[1] + shift[1], d.rank) for d in OLD]
    f = Feed()
    f.run([OLD] * 6 + [moved] * 6 + [[]] * 6)
    assert len(kinds(f.events, CardObserved)) == 5
    assert_invalid(f, truth=OLD_TRUTH)


def test_ghosts_seen_again_at_a_common_offset_resume_the_round():
    # S2: the ended round comes back in one frame at a slightly different framing
    moved = [det(d.corner[0] + 40, d.corner[1] + 20, d.rank) for d in OLD]
    f = Feed()
    f.run([OLD] * 6 + [[]] * 8 + [moved] * 6 + [[]] * 6)
    assert len(kinds(f.events, RoundStarted)) == 1
    assert_invalid(f, truth=OLD_TRUTH)


def test_shift_pairing_respects_seat_identity():
    # FI-2: seat 3 gets a J and seat 4 a 9 (the values of seat 4's / seat 5's first cards) while those
    # first cards are undetected for two frames: the offset "seat k pos 1 -> seat k+1 pos 0" is common to
    # both, but cards of different seats are never paired - a legitimate deal stays VALID and exact
    (x3, y3), (x4, y4), (x5, y5) = seat_xy(3), seat_xy(4), seat_xy(5)
    s3a, s4a, s5a, up = det(x3, y3, "5"), det(x4, y4, "J"), det(x5, y5, "9"), det(DX, DY, "7")
    s3b, s4b, s5b = det(x3 + 32, y3, "J"), det(x4 + 32, y4, "9"), det(x5 + 32, y5, "2")
    hole, holeup = det(DX + 40, DY, None, conf=0.95, face_up=False), det(DX + 40, DY, "8")
    full = [s3a, s3b, s4a, s4b, s5a, s5b, up]
    f = Feed()
    f.run([[]] * 3 + [[s3a]] * 3 + [[s3a, s4a]] * 3 + [[s3a, s4a, s5a]] * 3 + [[s3a, s4a, s5a, up]] * 4
          + [[s3a, s3b, up]] + [[s3a, s3b, s4b, up]]  # seat 4 / 5 first cards not detected (2 frames)
          + [full] * 4 + [full + [hole]] * 4 + [full + [holeup]] * 4 + [[]] * 6)
    assert_exact_valid(f, ["5", "J", "9", "7", "J", "9", "2", "8"])


def test_shift_pairing_respects_seat_identity_when_the_round_is_undetected():
    # FI-2 variant: for one frame none of the round's cards is detected (glare / the dealer's arm)
    # while seat 3 and seat 4 receive their second cards - a J and a 9, the values of seat 4's and seat
    # 5's first cards, at one common offset from them. Cards of other seats are never paired: the new
    # cards are counted, the deal stays VALID and exact.
    (x3, y3), (x4, y4), (x5, y5) = seat_xy(3), seat_xy(4), seat_xy(5)
    s3a, s4a, s5a, up = det(x3, y3, "5"), det(x4, y4, "J"), det(x5, y5, "9"), det(DX, DY, "7")
    s3b, s4b = det(x3 + 32, y3, "J"), det(x4 + 32, y4, "9")
    first = [s3a, s4a, s5a, up]
    f = Feed()
    f.run([[s3a]] * 3 + [[s3a, s4a]] * 3 + [[s3a, s4a, s5a]] * 3 + [first] * 4)
    f.run([[s3b, s4b]] + [first + [s3b, s4b]] * 6 + [[]] * 6)
    assert_exact_valid(f, ["5", "J", "9", "7", "J", "9"])


# ------------------------------------------------------------------ moved cards (S3, SM-2)
def test_single_card_moved_beyond_the_match_radius_is_not_counted_twice():
    # S3: the dealer straightens the up card by ~0.6 card widths: same value, not seen while it moved
    f = Feed()
    moved = [det(DX + 40, DY, "5")] + OLD[1:]
    f.run([OLD] * 6 + [moved] * 8 + [[]] * 6)
    assert len(kinds(f.events, CardObserved)) == 5
    assert_invalid(f, truth=OLD_TRUTH)


@pytest.mark.parametrize("dxy", [(25.0, 0.0), (-30.0, 10.0), (5.0, -30.0)])
def test_hand_slid_within_its_seat_keeps_its_identity(dxy):
    # SM-2: a two-card hand slides by ~0.4-0.5 card widths (both cards by one offset): the same cards
    slid = OLD[:3] + [det(X5 + dxy[0], Y5 + dxy[1], "3"), det(X5 + 32 + dxy[0], Y5 + dxy[1], "2")]
    f = Feed()
    f.run([OLD] * 6 + [slid] * 8 + [[]] * 6)
    assert len(kinds(f.events, CardObserved)) == 5
    assert_exact_valid(f, OLD_TRUTH)


def test_hand_slid_while_the_rest_of_the_round_is_undetected_keeps_its_identity():
    # T6: the camera-move fallback needs two regions; a hand slid within its seat while the other cards
    # are undetected for a frame (the dealer's arm) is a slid hand (a link), not a camera move
    slid = [det(X5 + 25, Y5 + 5, "3"), det(X5 + 57, Y5 + 5, "2")]
    f = Feed()
    f.run([OLD] * 6 + [slid] + [OLD[:3] + slid] * 8 + [[]] * 6)
    assert len(kinds(f.events, CardObserved)) == 5
    assert_exact_valid(f, OLD_TRUTH)


def test_moved_card_original_reappearing_makes_the_new_one_a_card():
    # P2: a same-value card next to a vanished reported card is taken for the moved card (count
    # invalidated: it could be another card); when the original is seen again while the new one is
    # still there, the new one is a distinct card and is counted - the count stays right
    f = Feed()
    near = det(DX + 40, DY, "5")
    f.run([OLD] * 6 + [[near] + OLD[1:]] * 4 + [OLD + [near]] * 6 + [[]] * 6)
    assert_invalid(f, truth=OLD_TRUTH + ["5"])


# ------------------------------------------------------------------ partial view (O1, S5, panend)
def test_part_of_the_table_out_of_view_invalidates_once_and_rounds_still_end():
    # a camera move cut seat 7 off for good: the round in progress is invalidated (cards may be dealt
    # there unseen), but rounds still end and the next round's cards are counted (no stuck round)
    hidden = {("seat", 7)}
    f = Feed()
    f.run([OLD] * 6)
    f.run([OLD] * 6 + [[]] * 6, hidden=hidden)
    assert len(kinds(f.events, RoundEnded)) == 1
    assert len(kinds(f.events, ConnectionLost)) == 1
    nxt = [det(DX, DY, "T"), det(X2, Y2, "9"), det(X2 + 32, Y2, "8")]
    f.run([nxt[:1]] * 3 + [nxt[:2]] * 3 + [nxt] * 6 + [[]] * 6, hidden=hidden)
    assert len(kinds(f.events, RoundEnded)) == 2
    assert_invalid(f, truth=OLD_TRUTH + ["T", "9", "8"])
    assert all(r.gap_free is False for r in kinds(f.events, ConnectionRestored))


def test_cards_out_of_view_do_not_look_like_an_empty_table():
    # O1: the regions holding the round's cards are cut off (the rest looks empty): the round may end,
    # but the count is invalidated (a card dealt out of view was never seen)
    hidden = {("seat", 2), ("seat", 5), ("dealer", "dealer")}
    for cfg in ({}, {"blind_gap_frames": 10}):  # the round end alone invalidates (before any partial-view gap)
        f = Feed(**cfg)
        f.run([OLD] * 6)
        f.run([[]] * 8, hidden=hidden)
        f.run([[]] * 6)
        assert_invalid(f, truth=OLD_TRUTH)


def test_short_partial_view_is_neutral():
    f = Feed()
    f.run([OLD] * 6)
    f.run([OLD] * 3, hidden={("seat", 7)})
    f.run([OLD] * 3 + [[]] * 6)
    assert_exact_valid(f, OLD_TRUTH)


# ------------------------------------------------------------------ blackjack structure (P4)
def _round(f: Feed, cards: list[Detection]) -> None:
    """Deal ``cards`` one per 4 frames (each stays), then clear the table."""
    for n in range(1, len(cards) + 1):
        f.run([cards[:n]] * 4)
    f.run([[]] * 6)


def test_single_card_player_hand_with_a_drawn_dealer_reports_a_missed_card():
    f = Feed()
    _round(f, [det(X2, Y2, "9"), det(DX, DY, "6"), det(DX + 40, DY, "K")])
    missed = kinds(f.events, CardMissed)
    assert [(m.seat, m.hand, m.position) for m in missed] == [(2, 0, 1)]
    assert_invalid(f, n_cards=3)


def test_hit_after_bust_is_impossible():
    f = Feed()
    _round(f, [det(X2, Y2, "K"), det(DX, DY, "6"), det(X2 + 32, Y2, "8"), det(X2 + 64, Y2, "9"), det(X2 + 96, Y2, "5"),
               det(DX + 40, DY, "T")])
    assert any("impossible" in e.reason for e in kinds(f.events, ConnectionLost))
    assert f.snap().status is CountStatus.INVALID


def test_legal_rounds_pass_the_structure_checks():
    # over-correction guard: a bust hand (K 8 9), a soft hand hitting (A 5 4 6), the hole card turned
    # over in view and a dealer drawing to 17 (6 4 7) - rules known, so every check runs
    f = Feed(rules=rules())
    x3, y3 = seat_xy(3)
    hole = det(DX + 40, DY, None, conf=0.95, face_up=False)
    players = [det(X2, Y2, "K"), det(x3, y3, "A"), det(DX, DY, "6"), det(X2 + 32, Y2, "8"), det(x3 + 32, y3, "5"), hole,
               det(X2 + 64, Y2, "9"), det(x3 + 64, y3, "4"), det(x3 + 96, y3, "6")]
    for n in range(1, len(players) + 1):
        f.run([players[:n]] * 4)
    table = players[:5] + players[6:] + [det(DX + 40, DY, "4")]
    f.run([table] * 4 + [table + [det(DX + 80, DY, "7")]] * 4 + [[]] * 6)
    assert not kinds(f.events, ConnectionLost, CardMissed)
    assert f.snap().cards_counted == 10


def test_dealer_drawing_after_standing_is_impossible_with_known_rules():
    # T 8 9: whichever card came last, the dealer had 17+ before it (the check ignores the dealing order)
    cards = [det(X2, Y2, "K"), det(DX, DY, "T"), det(X2 + 32, Y2, "9"), det(DX + 40, DY, "8"), det(DX + 80, DY, "9")]
    f = Feed(rules=rules())
    _round(f, cards)
    assert any("impossible" in e.reason for e in kinds(f.events, ConnectionLost))
    g = Feed()  # rules unknown: S17 / H17 unknown, the check is skipped
    _round(g, cards)
    assert g.snap().status is CountStatus.VALID


def test_dealer_stopping_below_17_with_a_live_hand_reports_a_missed_card():
    cards = [det(X2, Y2, "K"), det(DX, DY, "T"), det(X2 + 32, Y2, "8"), det(DX + 40, DY, "4")]
    f = Feed(rules=rules())
    _round(f, cards)
    assert [(m.seat, m.position) for m in kinds(f.events, CardMissed)] == [("dealer", 2)]
    g = Feed(rules=rules().model_copy(update={"surrender": SurrenderRule.LATE}))  # a surrendered hand looks live
    _round(g, cards)
    assert not kinds(g.events, CardMissed)


def test_hole_card_turned_over_unseen_is_missed():
    # SM-1: the dealer drew a third card, so the hole card was turned over - but never read face up
    hole = det(DX + 40, DY, None, conf=0.95, face_up=False)
    f = Feed()
    f.run([[det(X2, Y2, "K")]] * 4 + [[det(X2, Y2, "K"), det(DX, DY, "6")]] * 4
          + [[det(X2, Y2, "K"), det(X2 + 32, Y2, "7"), det(DX, DY, "6")]] * 4
          + [[det(X2, Y2, "K"), det(X2 + 32, Y2, "7"), det(DX, DY, "6"), hole]] * 4
          + [[det(X2, Y2, "K"), det(X2 + 32, Y2, "7"), det(DX, DY, "6"), det(DX + 80, DY, "5")]] * 4 + [[]] * 6)
    assert [(m.seat, m.position) for m in kinds(f.events, CardMissed)] == [("dealer", 1)]
    assert f.snap().status is CountStatus.INVALID


def test_hole_card_left_face_down_when_every_player_busted_is_fine():
    hole = det(DX + 40, DY, None, conf=0.95, face_up=False)
    f = Feed(rules=rules())
    seq = [det(X2, Y2, "K"), det(DX, DY, "6"), det(X2 + 32, Y2, "7"), hole, det(X2 + 64, Y2, "9")]
    _round(f, seq)
    assert not kinds(f.events, CardMissed, ConnectionLost)


@pytest.mark.parametrize("known_rules", [True, False])
def test_hole_card_left_face_down_with_a_live_hand_is_missed_when_rules_are_known(known_rules):
    # no surrender: the dealer must turn the hole card over while a player hand is live (K 7 = 17); it
    # was turned and collected unseen. Rules unknown (a surrendered hand looks live): not judged.
    hole = det(DX + 40, DY, None, conf=0.95, face_up=False)
    f = Feed(rules=rules()) if known_rules else Feed()
    _round(f, [det(X2, Y2, "K"), det(DX, DY, "6"), det(X2 + 32, Y2, "7"), hole])
    missed = [(m.seat, m.position) for m in kinds(f.events, CardMissed)]
    assert missed == ([("dealer", 1)] if known_rules else [])


def test_hole_card_left_face_down_against_a_natural_is_fine():
    # a natural is paid at once: the dealer need not turn the hole card over (rules known, no surrender)
    hole = det(DX + 40, DY, None, conf=0.95, face_up=False)
    f = Feed(rules=rules())
    _round(f, [det(X2, Y2, "A"), det(DX, DY, "6"), det(X2 + 32, Y2, "K"), hole])
    assert not kinds(f.events, CardMissed, ConnectionLost)


def test_a_hand_that_hit_is_live_under_any_rules():
    # surrender is offered on the first two cards only: a hand that hit (K 2 5 = 17) stands, so the
    # dealer must turn his hole card over and draw to 17 - checked with unknown rules too
    hole = det(DX + 40, DY, None, conf=0.95, face_up=False)
    hand = [det(X2, Y2, "K"), det(DX, DY, "6"), det(X2 + 32, Y2, "2")]
    f = Feed()
    _round(f, hand + [hole, det(X2 + 64, Y2, "5")])
    assert [(m.seat, m.position) for m in kinds(f.events, CardMissed)] == [("dealer", 1)]
    g = Feed()
    _round(g, hand + [det(DX + 40, DY, "8"), det(X2 + 64, Y2, "5")])  # dealer 6 8 = 14 stopped
    assert [(m.seat, m.position) for m in kinds(g.events, CardMissed)] == [("dealer", 2)]
    h = Feed()  # bust (K 2 Q): not live - nothing missed
    _round(h, hand + [hole, det(X2 + 64, Y2, "Q")])
    assert not kinds(h.events, CardMissed, ConnectionLost)


# ------------------------------------------------------------------ fans (P5, K1)
def test_gap_in_a_fan_reports_the_card_in_between_missed():
    x3, y3 = seat_xy(3)
    step = 0.5 * W
    f = Feed()
    _round(f, [det(x3, y3, "2"), det(DX, DY, "6"), det(x3 + step, y3, "3"), det(x3 + 3 * step, y3, "4")])
    assert [(m.seat, m.position) for m in kinds(f.events, CardMissed)] == [(3, 3)]


def test_fan_gaps_are_measured_within_one_frame():
    # over-correction guard: camera shake moves the whole hand; one card was not detected in the frame
    # that moved the others' anchors, so the anchors mix two framings (21 / 43 px apart) - the gaps
    # measured within one frame are regular
    x3, y3 = seat_xy(3)

    def table(o: float, skip: bool = False) -> list:
        hand = [det(x3 + o, y3, "2"), det(x3 + 32 + o, y3, "3"), det(x3 + 64 + o, y3, "4")]
        return [det(DX + o, DY, "6")] + [d for i, d in enumerate(hand) if not (skip and i == 1)]

    f = Feed()
    f.run([table(0)[:2]] * 4 + [table(0)[:3]] * 4 + [table(0)] * 4)
    f.run([table(-5), table(6), table(6, skip=True), table(6, skip=True)] + [[]] * 6)
    assert_exact_valid(f, ["6", "2", "3", "4"])


def test_reported_card_seen_off_its_place_without_its_value_is_suspect():
    # K1: a fan tighter than the detector can separate - the detector reports the covered neighbour
    # (unreadable) where the reported 7 was; the 7 itself is no longer seen
    x3, y3 = seat_xy(3)
    f = Feed()
    f.run([[det(DX, DY, "9"), det(x3, y3, "7")]] * 6)
    f.run([[det(DX, DY, "9"), det(x3 - 13, y3, None, conf=0.05), det(x3 + 13, y3, "4")]] * 8 + [[]] * 6)
    assert any("off its place" in m.reason for m in kinds(f.events, CardMissed))
    assert f.snap().status is CountStatus.INVALID


def test_hole_card_turned_over_off_its_place_is_not_suspect():
    # over-correction guard (slow suite, long session seed 2 heavy): the dealer turns the hole card and
    # it lands ~11 px off its face-down spot, unreadable for a few frames before its value is read
    x3, y3 = seat_xy(3)
    up, hole = det(DX, DY, "9"), det(DX + 44, DY + 6, None, conf=0.0, face_up=False)
    seat = [det(x3, y3, "T"), det(x3 + 32, y3, "8")]
    f = Feed()
    f.run([[up] + seat[:1]] * 4 + [[up, hole] + seat[:1]] * 4 + [[up, hole] + seat] * 4)
    f.run([[up, det(DX + 55, DY + 6, None, conf=0.0)] + seat] * 4 + [[up, det(DX + 55, DY + 6, "8")] + seat] * 6 + [[]] * 6)
    assert_exact_valid(f, ["9", "T", "8", "8"])


def test_reported_card_misdetected_off_its_place_briefly_is_not_suspect():
    # over-correction guard (``displaced_frames``): two frames of an unreadable, misplaced detection
    x3, y3 = seat_xy(3)
    f = Feed()
    f.run([[det(DX, DY, "9"), det(x3, y3, "7")]] * 6)
    f.run([[det(DX, DY, "9"), det(x3 + 14, y3, None, conf=0.05)]] * 2 + [[det(DX, DY, "9"), det(x3, y3, "7")]] * 6 + [[]] * 6)
    assert_exact_valid(f, ["9", "7"])


def test_uneven_fan_steps_are_not_a_gap():
    # over-correction guard (``fan_gap_ratio``): steps of 0.4 / 0.65 / 0.45 card widths (ratio < 1.7)
    x3, y3 = seat_xy(3)
    f = Feed()
    _round(f, [det(x3, y3, "2"), det(DX, DY, "6"), det(x3 + 26, y3, "3"), det(x3 + 68, y3, "4"), det(x3 + 97, y3, "5")])
    assert_exact_valid(f, ["2", "6", "3", "4", "5"])


def test_card_jumping_along_the_fan_alone_invalidates():
    # K1: a same-value card put on a reported card in a fan tighter than the match radius: the detector
    # merges them and the merged detection sits on the top card, 0.2 card widths to the right
    x3, y3 = seat_xy(3)
    f = Feed()
    f.run([[det(DX, DY, "9"), det(x3, y3, "7")]] * 6)
    f.run([[det(DX, DY, "9"), det(x3 + 13, y3, "7")]] * 6 + [[]] * 6)
    assert any("jumped" in e.reason for e in kinds(f.events, ConnectionLost))
    assert f.snap().status is CountStatus.INVALID


@pytest.mark.parametrize("dx", [8.0, 10.0])
def test_card_nudged_into_place_is_not_a_fan_jump(dx):
    # over-correction guard (``fan_jump_min_frac``): the dealer straightens a card by 0.12 - 0.16 card
    # widths to the right; a fan the detector merges is 0.20+
    x3, y3 = seat_xy(3)
    f = Feed()
    f.run([[det(DX, DY, "9"), det(x3, y3, "7")]] * 6)
    f.run([[det(DX, DY, "9"), det(x3 + dx, y3 + 2, "7")]] * 6 + [[]] * 6)
    assert_exact_valid(f, ["9", "7"])


@pytest.mark.parametrize("split_frames", [1, 2])
def test_split_during_a_low_frame_rate_deal_is_not_a_view_event(split_frames):
    # a pair split and both split hands' second cards plus another hand's card land between two frames
    # (the split cards moved, the rest stayed): dealing seen at a low capture rate, not a view event
    x3, y3 = seat_xy(3)
    pair = [det(X2, Y2, "8"), det(X2 + 32, Y2, "8")]
    base = [det(DX, DY, "6"), det(x3, y3, "K"), det(x3 + 32, y3, "9")]
    split = [det(X2 - 46, Y2, "8"), det(X2 + 64, Y2, "8")]
    f = Feed()
    f.run([base[:1]] * 3 + [base[:2]] * 3 + [base[:2] + pair[:1]] * 3 + [base + pair[:1]] * 3 + [base + pair] * 4)
    f.run([base + split] * split_frames)  # the split seen in one or two frames before the next cards
    f.run([base + split + [det(X2 - 14, Y2, "3"), det(X2 + 96, Y2, "5"), det(x3 + 64, y3, "2")]] * 6 + [[]] * 6)
    assert len(kinds(f.events, HandSplit)) == 1
    assert_exact_valid(f, ["6", "K", "8", "9", "8", "3", "5", "2"])


def test_lone_card_jump_is_camera_jitter():
    # a single card on the table cannot be told from camera jitter (heavy shake moves an edge card by
    # 10+ px); in dealing order no card is put on a hand before the other spots got a card
    f = Feed()
    f.run([[det(X2, Y2, "K")]] * 4 + [[det(X2 + 13, Y2, "K")]] * 4)
    f.run([[det(X2 + 13, Y2, "K"), det(DX, DY, "6")]] * 4 + [[]] * 6)
    assert_exact_valid(f, ["K", "6"])


@pytest.mark.parametrize("dx", [10.0, 13.0])
def test_card_jump_shared_by_the_other_cards_is_camera_jitter(dx):
    # over-correction guard (heavy camera shake / zoom jitter): every card moves by the same amount
    x3, y3 = seat_xy(3)
    f = Feed()
    f.run([[det(DX, DY, "9"), det(x3, y3, "7")]] * 6)
    f.run([[det(DX + dx - 1, DY + 1, "9"), det(x3 + dx, y3, "7")]] * 6 + [[]] * 6)
    assert_exact_valid(f, ["9", "7"])


def test_card_nudged_and_read_at_its_new_place_is_not_suspect():
    # over-correction guard: the same card read at its new place moves its anchor (no miss)
    x3, y3 = seat_xy(3)
    f = Feed()
    f.run([[det(DX, DY, "9"), det(x3, y3, "7"), det(x3 + 32, y3, "8")]] * 6)
    f.run([[det(DX, DY, "9"), det(x3 + 12, y3, "7"), det(x3 + 44, y3, "8")]] * 8 + [[]] * 6)
    assert_exact_valid(f, ["9", "7", "8"])


@pytest.mark.parametrize("fan", [0.20, 0.22])
def test_tight_fan_below_detector_resolution_is_never_a_silent_count(fan):
    # K1: at 0.20-0.22 card widths the detector merges fanned cards; the count must not be VALID-wrong
    pipe = VisionPipeline("t1", use_tesseract=False)
    opts = preset("clean", seed=1, fan_dx=fan)
    c = ShoeTracker("t1", rules(), joined_at_shoe_start=True)
    s3 = ["7c", "7d", "7h", "7s"]
    steps = [(TableVisualState(), 3)] + [(TableVisualState(dealer=["9h"], seats={3: [HandVisual(s3[:n])]}), 5)
                                         for n in range(2, 5)] + [(TableVisualState(), 6)]
    i = 0
    for st, n in steps:
        for _ in range(n):
            for e in pipe.process_frame(render_table(st, opts, frame_index=i), i * 0.5):
                c.apply(e)
            i += 1
    s = c.snapshot()
    truth = ["9", "7", "7", "7", "7"]
    assert s.status is not CountStatus.VALID or (s.cards_counted == 5 and s.running_count == hilo_running_count(truth))


# ------------------------------------------------------------------ camera registration (P1)
def _affine(img: np.ndarray, s: float = 1.0, dx: float = 0.0, dy: float = 0.0) -> np.ndarray:
    h, w = img.shape[:2]
    m = np.float32([[s, 0, (1 - s) * w / 2 + dx], [0, s, (1 - s) * h / 2 + dy]])
    return cv2.warpAffine(img, m, (w, h), borderMode=cv2.BORDER_REPLICATE)


MID = TableVisualState(dealer=["5h", None], seats={2: [HandVisual(["6c", "4d"])], 5: [HandVisual(["3s", "2h"])]})


@pytest.mark.parametrize("noise", ["clean", "heavy"])
def test_registration_still_moved_and_lost(noise):
    opts = preset(noise, seed=1)
    reg = CameraRegistration(default_layout())
    reg.learn_initial(render_table(MID, opts, frame_index=0))
    for i in range(1, 6):  # per-frame jitter of the presets is "still"
        assert reg.register(render_table(MID, opts, frame_index=i)).status == "still"
    # tolerance: the heavy preset adds its own per-frame camera jitter (a few px) to the applied move
    tol = 2.0 if noise == "clean" else 10.0
    for s, dx, dy in [(1.0, 0.0, 12.0), (1.0, 60.0, 25.0), (1.05, 0.0, 0.0), (0.9, 0.0, 0.0), (1.1, 10.0, 5.0),
                      (0.85, -20.0, 10.0)]:
        r = reg.register(_affine(render_table(MID, opts, frame_index=7), s, dx, dy))
        assert r.status in ("moved", "lost"), (s, dx, dy, r)  # a weak first registration is held back
        r = reg.register(_affine(render_table(MID, opts, frame_index=8), s, dx, dy))  # the move persists
        assert r.status == "moved", (s, dx, dy, r)
        for p in [(300.0, 650.0), (1000.0, 650.0), (700.0, 120.0)]:
            ex = (s * p[0] + (1 - s) * 800 + dx, s * p[1] + (1 - s) * 450 + dy)
            got = r.to_frame(*p)
            assert abs(got[0] - ex[0]) < tol and abs(got[1] - ex[1]) < tol
        reg.register(render_table(MID, opts, frame_index=6))
    img = render_table(MID, opts, frame_index=9)
    closeup = cv2.resize(img[0:450, 400:1200], (1600, 900))
    assert reg.register(closeup).status == "lost"


def test_registration_of_a_view_showing_little_of_the_table_is_lost():
    opts = preset("clean", seed=1)
    reg = CameraRegistration(default_layout())
    reg.learn_initial(render_table(MID, opts, frame_index=0))
    # a pan that leaves most dealer / seat regions outside the frame (``max_hidden_frac``)
    r = reg.register(_affine(render_table(MID, opts, frame_index=1), 1.0, -700.0, 0.0))
    assert r.status == "lost" and len(r.hidden) > 4
    # a close-up is not the table even when moves are accepted at any response (``min_response``)
    weak = CameraRegistration(default_layout(), RegistrationConfig(moved_min_response=0.0, moved_confirm_response=0.0))
    weak.learn_initial(render_table(MID, opts, frame_index=0))
    img = render_table(MID, opts, frame_index=2)
    assert weak.register(cv2.resize(img[0:450, 400:1200], (1600, 900))).status == "lost"


def test_weak_registration_needs_a_second_frame():
    # heavy noise: the weakly textured, periodic felt gives isolated spurious registrations with the
    # response of true moves (~0.3); a weak move is used only when the next frame confirms it
    opts = preset("heavy", seed=3)
    reg = CameraRegistration(default_layout())
    reg.learn_initial(render_table(MID, opts, frame_index=0))
    for i in range(1, 12):
        reg.register(render_table(MID, opts, frame_index=i))
    first = reg.register(_affine(render_table(MID, opts, frame_index=20), 1.0, 0.0, 12.0))
    assert first.response < reg.config.moved_confirm_response and first.status == "lost"
    second = reg.register(_affine(render_table(MID, opts, frame_index=21), 1.0, 0.0, 12.0))
    assert second.status == "moved"
    assert reg.register(_affine(render_table(MID, opts, frame_index=22), 1.0, 60.0, 25.0)).status in ("lost", "moved")


def _run_frames(frames: list) -> tuple[ShoeTracker, list]:
    pipe = VisionPipeline("t1", use_tesseract=False)
    c = ShoeTracker("t1", rules(), joined_at_shoe_start=True)
    evs = []
    for i, img in enumerate(frames):
        for e in pipe.process_frame(img, i * 0.5):
            c.apply(e)
            evs.append(e)
    return c, evs


@pytest.mark.parametrize("zoom", [0.9, 1.1])
def test_zoom_mid_round_never_recounts(zoom):
    # S4: the camera zooms mid round and a hit is dealt in the zoomed view
    opts = preset("clean", seed=1)
    hit = TableVisualState(dealer=["5h", None], seats={2: [HandVisual(["6c", "4d"])], 5: [HandVisual(["3s", "2h", "Kd"])]})
    frames = [render_table(TableVisualState(), opts, frame_index=i) for i in range(3)]
    frames += [render_table(MID, opts, frame_index=3 + i) for i in range(6)]
    frames += [_affine(render_table(MID, opts, frame_index=9 + i), zoom) for i in range(6)]
    frames += [_affine(render_table(hit, opts, frame_index=15 + i), zoom) for i in range(6)]
    frames += [_affine(render_table(TableVisualState(), opts, frame_index=21 + i), zoom) for i in range(6)]
    c, evs = _run_frames(frames)
    s = c.snapshot()
    truth = ["5", "6", "4", "3", "2", "K"]
    assert s.cards_counted == len(truth) and s.running_count == hilo_running_count(truth)


@pytest.mark.parametrize("v", [(0.0, 20.0), (20.0, 0.0)])
def test_camera_panning_away_is_not_an_empty_table(v):
    # O1: the camera moves 20 px per frame for 8 frames, the cards leave the frame, a hit is dealt out of
    # view: the round may end, but never VALID
    opts = preset("clean", seed=1)
    hit = TableVisualState(dealer=["5h", None], seats={2: [HandVisual(["6c", "4d"])], 5: [HandVisual(["3s", "2h", "Kd"])]})
    frames = [render_table(TableVisualState(), opts, frame_index=i) for i in range(3)]
    frames += [render_table(MID, opts, frame_index=3 + i) for i in range(6)]
    for i in range(16):
        k = min(i + 1, 8)
        st = MID if i < 10 else hit
        frames.append(_affine(render_table(st, opts, frame_index=9 + i), 1.0, v[0] * k, v[1] * k))
    frames += [_affine(render_table(TableVisualState(), opts, frame_index=25 + i), 1.0, v[0] * 8, v[1] * 8) for i in range(6)]
    c, _ = _run_frames(frames)
    assert c.snapshot().status is CountStatus.INVALID
