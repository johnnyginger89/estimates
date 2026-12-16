"""Regression tests for the fourth robustness round (verify / hunt review of round 3).

* hunt F1: a card caught once (or twice) on its way to its spot - still in the dealer's hand, mid-slide from
  the shoe, a split card put down - was reported missed by the transient-miss rule (nearly every session
  INVALID): a track followed right after by a card of its rank close by, not on its fan side, is that card
  (``settle_frames``, ``settle_max_frac``, ``settle_fan_slope``, ``settle_max_hits``).
* hunt F2: hit gaps were not checked for a lost card until 8 hit gaps were learned (early rounds of a
  session: a never-detected middle card was a silent undercount): the reference fan step is the median
  of every other gap (``fan_step_min_samples``), the gaps of the own position only if clearly wider.
* verify R1: a hand squared by ~0.2 card widths as its second card was put down tripped the fan-jump
  rule (a hand getting a card seen apart from it is no tight-fan cover).
* K1 residual (0.28 card widths, heavy noise): a ten-value card read once and covered by another ten 15 px
  further along the fan continued as one track (no value conflict): read as two ranks of one value moving
  along the fan, a card of the hand is reported missed (``rank_jump_check``).
* verify R2 / R3 / R9: guards for the round-end reset of the partial-view flag, the transient confidence
  threshold, ``burst_min_cards`` and the tight same-value fan (counted exactly or invalidated).

Every rule has a guard that fails when it is removed or loosened, and over-correction guards.
"""

from __future__ import annotations

import pytest

from bjradar.core.events import CardMissed, ConnectionLost
from bjradar.core.shoe import CountStatus

from test_vision_robustness import (DX, DY, OLD, OLD_TRUTH, X2, X5, Y2, Y5, Feed, assert_exact_valid, assert_invalid,
                                    det, kinds, seat_xy)

HIT = (X5 + 64, Y5)  # a hit on seat 5 (third card of its hand)


def _settle(off, rank: str = "8", follower: str | None = None, delay: int = 1, frames: int = 1,
            target=HIT, conf: float = 0.99) -> Feed:
    """OLD on the table; a new card is seen ``frames`` frame(s) ``off`` its spot, then (``delay`` frames after
    it was last seen) a card ``follower`` (default: the same rank) lies on the spot."""
    f = Feed()
    tx, ty = target
    moving = det(tx + off[0], ty + off[1], rank, conf=conf)
    f.run([OLD] * 6 + [OLD + [moving]] * frames + [OLD] * (delay - 1)
          + [OLD + [det(tx, ty, follower or rank)]] * 8 + [[]] * 6)
    return f


# ------------------------------------------------------------------ hunt F1: a card caught on its way
@pytest.mark.parametrize("off", [(19, -14), (32, -24), (51, -38), (0, -40), (0, -64), (-20, -50)])
def test_card_caught_once_on_its_way_to_its_spot_is_one_card(off):
    # the dealer's hand still holds the card 24-64 px up / up-right of its spot (or up-left, steeper than the
    # fan) in its first captured frame: one card, counted - never "a card seen once, missed"
    assert_exact_valid(_settle(off), OLD_TRUTH + ["8"])


def test_card_caught_in_its_first_two_frames_off_its_spot_is_one_card():
    # ``settle_max_hits``: seen twice off its spot (not read stably there), then on its spot: one card
    assert_exact_valid(_settle((40, -30), frames=2), OLD_TRUTH + ["8"])


def test_card_placed_two_frames_after_it_was_last_seen_on_its_way_is_one_card():
    # ``settle_frames`` = 2: a frame without it in between (the hand over it)
    assert_exact_valid(_settle((40, -30), delay=2), OLD_TRUTH + ["8"])


def test_dealer_card_slid_from_the_shoe_is_one_card():
    # mid-slide 3.3 card widths towards the shoe (to the right of the dealer area: not the fan side)
    assert_exact_valid(_settle((210, 0), target=(DX + 35, DY)), OLD_TRUTH + ["8"])


def test_card_seen_once_far_from_a_card_of_its_rank_is_missed():
    # ``settle_max_frac``: a follower 3.8 card widths away is no card moved onto its spot
    f = _settle((245, 0), target=(DX + 35, DY))
    assert kinds(f.events, CardMissed)
    assert_invalid(f)


@pytest.mark.parametrize("off", [(-30, 0), (-30, -40), (-40, 20)])
def test_card_seen_once_on_the_fan_side_of_a_card_of_its_rank_is_missed(off):
    # ``settle_fan_slope``: the follower lies to the right of it (within 1.5 of the horizontal): a card of
    # the same rank put on it in a fan covers it there - two cards, the covered one is reported missed
    f = _settle(off)
    assert kinds(f.events, CardMissed)
    assert_invalid(f)


def test_card_followed_by_a_card_of_its_value_but_another_rank_is_missed():
    # the follower must have its rank, not only its value (four ranks are worth ten)
    f = _settle((40, -30), rank="K", follower="Q")
    assert kinds(f.events, CardMissed)
    assert_invalid(f)


def test_card_followed_three_frames_after_it_was_last_seen_is_missed():
    # ``settle_frames``: a card appearing later is another card
    f = _settle((40, -30), delay=3)
    assert kinds(f.events, CardMissed)
    assert_invalid(f)


def test_card_detected_together_with_its_follower_is_two_cards():
    # never together: two simultaneous detections of one rank are two cards (the one seen once is missed)
    tx, ty = HIT
    f = Feed()
    f.run([OLD] * 6 + [OLD + [det(tx + 40, ty - 30, "8"), det(tx, ty, "8")]] + [OLD + [det(tx, ty, "8")]] * 8 + [[]] * 6)
    assert kinds(f.events, CardMissed)
    assert_invalid(f)


def test_card_seen_once_next_to_a_card_of_its_rank_that_lay_there_before_is_missed():
    # the follower must arrive after it: a reported card of the same rank that was not detected in that
    # frame (dropout) and is seen at its old place again is another card (2 card widths away: no link)
    x5, y5 = X5 + 32, Y5  # the reported '2' of seat 5
    others = [d for d in OLD if (d.corner[0], d.corner[1]) != (x5, y5)]
    f = Feed()
    f.run([OLD] * 6 + [others + [det(x5 + 100, y5 - 80, "2")]] + [OLD] * 8 + [[]] * 6)
    assert kinds(f.events, CardMissed)
    assert_invalid(f)


def test_split_card_caught_on_its_way_to_the_new_hand_is_one_card():
    # a split: the second card of a pair is moved to the new hand and caught twice mid-way (up-right of its
    # new place: kept until the round end), then not seen for a frame: the split card is its follower (first seen two frames later as a
    # new track, taken over by the old card when the split is confirmed: the frames it was seen in go with it)
    x3, y3 = seat_xy(3)
    a, b = det(x3, y3, "8"), det(x3 + 32, y3, "8")
    a2, b2 = det(x3 - 70, y3, "8"), det(x3 + 70, y3, "8")
    d = det(DX, DY, "6")
    f = Feed()
    f.run([[a]] * 4 + [[a, d]] * 4 + [[a, b, d]] * 6)
    f.run([[a2, det(x3 + 120, y3 - 40, "8"), d]] * 2 + [[a2, d]] + [[a2, b2, d]] * 8)
    f.run([[a2, b2, d, det(x3 - 38, y3, "3"), det(x3 + 102, y3, "9")]] * 6 + [[]] * 6)
    assert_exact_valid(f, ["8", "6", "8", "3", "9"])


# ------------------------------------------------------------------ hunt F2: fan gaps in a session's first rounds
def _deal(f: Feed, cards: list) -> None:
    """Deal ``cards`` one per 4 frames (each stays), then clear the table."""
    for n in range(1, len(cards) + 1):
        f.run([cards[:n]] * 4)
    f.run([[]] * 6)


def test_middle_card_lost_in_the_first_round_of_a_session_is_found():
    # F2: seat 5's third card is never detected in the tracker's first round (one gap of two fan steps):
    # the four other gaps of the round are the reference (``fan_step_min_samples``) - no hit gap needed
    x3, y3 = seat_xy(3)
    f = Feed()
    _deal(f, [det(X2, Y2, "2"), det(x3, y3, "3"), det(X5, Y5, "4"), det(DX, DY, "9"), det(X2 + 32, Y2, "5"),
              det(x3 + 32, y3, "6"), det(X5 + 32, Y5, "2"), det(X5 + 96, Y5, "3"), det(DX + 35, DY, "8")])
    assert [(m.seat, m.position) for m in kinds(f.events, CardMissed)] == [(5, 3)]
    assert f.snap().status is CountStatus.INVALID


def test_three_uneven_gaps_are_no_reference_fan_step():
    # over-correction guard (``fan_step_min_samples`` = 4): a first round with 20 / 20 / 24 px gaps (placement
    # varies) and a 50 px one: three other gaps are no reference - nothing is reported
    x3, y3 = seat_xy(3)
    f = Feed()
    _deal(f, [det(X2, Y2, "2"), det(x3, y3, "3"), det(X5, Y5, "4"), det(DX, DY, "9"), det(X2 + 20, Y2, "5"),
              det(x3 + 20, y3, "6"), det(X5 + 24, Y5, "2"), det(X5 + 74, Y5, "3")])
    assert_exact_valid(f, ["2", "3", "4", "9", "5", "6", "2", "3"])


def test_hits_a_little_wider_than_pairs_do_not_hide_a_lost_card():
    # the step before a hit is the median of every gap unless the hit gaps are clearly wider (``fan_round_ratio``):
    # pairs at 32 px, hits at 35 px (one round), then a hand whose third card is lost (a 60 px gap: 1.88 x
    # the 32 px step, only 1.71 x the hit gaps)
    x3, y3 = seat_xy(3)
    f = Feed()
    _deal(f, [det(X2, Y2, "2"), det(x3, y3, "3"), det(X5, Y5, "4"), det(DX, DY, "9"), det(X2 + 32, Y2, "5"),
              det(x3 + 32, y3, "6"), det(X5 + 32, Y5, "2"), det(X2 + 67, Y2, "3"), det(x3 + 67, y3, "2"),
              det(X5 + 67, Y5, "5"), det(DX + 32, DY, "8")])
    assert_exact_valid(f, ["2", "3", "4", "9", "5", "6", "2", "3", "2", "5", "8"])
    _deal(f, [det(X2, Y2, "4"), det(x3, y3, "5"), det(X5, Y5, "6"), det(DX, DY, "T"), det(X2 + 32, Y2, "3"),
              det(x3 + 32, y3, "2"), det(X5 + 32, Y5, "2"), det(X5 + 92, Y5, "4"), det(DX + 32, DY, "7")])
    assert [(m.seat, m.position) for m in kinds(f.events, CardMissed)] == [(5, 3)]


# ------------------------------------------------------------------ verify R1: a hand squared as a card arrives
def _squared(jump: float, second_at: int = 0, other_seat: bool = False) -> Feed:
    """Seats 2 / 3 / 5 and the dealer get their first card; seat 3's first card moves ``jump`` px to the right
    in the frame its second card (``second_at`` frames earlier: 0 = the same frame) - or, ``other_seat``,
    seat 5's second card - is put down."""
    x3, y3 = seat_xy(3)
    first = [det(X2, Y2, "2"), det(x3, y3, "9"), det(X5, Y5, "4"), det(DX, DY, "6"), det(X2 + 32, Y2, "5")]
    f = Feed()
    for n in range(1, len(first) + 1):
        f.run([first[:n]] * 4)
    moved = [d for d in first if d.corner != (x3, y3)] + [det(x3 + jump, y3, "9")]
    if other_seat:
        f.run([first + [det(x3 + 32, y3, "7")]] * 4)
        f.run([moved + [det(x3 + 32, y3, "7"), det(X5 + 32, Y5, "3")]] * 6)
    else:
        f.run([first + [det(x3 + 32 + jump, y3, "7")]] * second_at)
        f.run([moved + [det(x3 + 32 + jump, y3, "7")]] * 6 + [moved + [det(x3 + 32 + jump, y3, "7"), det(X5 + 32, Y5, "3")]] * 6)
    f.run([[]] * 6)
    return f


@pytest.mark.parametrize("jump", [12.0, 15.0])
def test_hand_squared_as_its_second_card_is_put_down_stays_valid(jump):
    # R1: the first card moves 0.19 - 0.23 card widths along the fan in the frame the second card lands
    # (seen apart from it): the dealer squared the hand - no tight-fan cover
    assert_exact_valid(_squared(jump), ["2", "9", "4", "6", "5", "7", "3"])


def test_card_jumping_alone_after_its_hand_got_a_card_invalidates():
    # the exemption is for the frames of the jump: a card already there before is no new card
    f = _squared(13.0, second_at=4, other_seat=True)
    assert any("jumped" in e.reason for e in kinds(f.events, ConnectionLost))


def test_card_reappearing_moved_frames_after_its_hand_got_a_card_invalidates():
    # the window is the two frames of the jump: the first card is not detected for five frames (covered)
    # while its second card arrives, then it is seen again 0.2 card widths to the right - a same-value card
    # may have been put on it meanwhile
    x3, y3 = seat_xy(3)
    first = [det(X2, Y2, "2"), det(x3, y3, "9"), det(X5, Y5, "4"), det(DX, DY, "6"), det(X2 + 32, Y2, "5")]
    f = Feed()
    for n in range(1, len(first) + 1):
        f.run([first[:n]] * 4)
    rest = [d for d in first if d.corner != (x3, y3)]
    second = det(x3 + 45, y3, "7")
    f.run([rest + [second]] * 5 + [rest + [second, det(x3 + 13, y3, "9")]] * 6 + [[]] * 6)
    assert any("jumped" in e.reason for e in kinds(f.events, ConnectionLost))


def test_card_jumping_alone_while_another_seat_gets_a_card_invalidates():
    # the card that arrived must be in the jumping card's hand (seat) - not anywhere on the table
    x3, y3 = seat_xy(3)
    first = [det(X2, Y2, "2"), det(x3, y3, "9"), det(X5, Y5, "4"), det(DX, DY, "6"), det(X2 + 32, Y2, "5")]
    f = Feed()
    for n in range(1, len(first) + 1):
        f.run([first[:n]] * 4)
    moved = [d for d in first if d.corner != (x3, y3)] + [det(x3 + 13, y3, "9")]
    f.run([moved + [det(X5 + 32, Y5, "3")]] * 6 + [[]] * 6)
    assert any("jumped" in e.reason for e in kinds(f.events, ConnectionLost))


# ------------------------------------------------------------------ verify R2: the partial-view flag per round
def test_partial_view_gap_in_a_later_round_is_reported_again():
    # R2: a partial-view gap (seat 5 out of view while it holds cards) invalidates once per round - the flag is
    # reset at the round end, so a later round's gap (a hit dealt unseen) is reported again
    f = Feed()
    f.run([OLD] * 6)
    f.run([OLD] * 6, hidden={("seat", 5)})
    f.run([OLD] * 3 + [[]] * 6)
    first = len(kinds(f.events, ConnectionLost))
    assert first == 1
    r2 = [det(DX, DY, "9"), det(X2, Y2, "K"), det(X5, Y5, "5"), det(X2 + 32, Y2, "Q"), det(X5 + 32, Y5, "4")]
    f.run([r2[1:2]] * 3 + [r2[1:3]] * 3 + [r2[:3]] * 3 + [r2[:4]] * 3 + [r2] * 6)
    f.run([r2[:4]] * 8, hidden={("seat", 5)})
    f.run([[]] * 8, hidden={("seat", 5)})
    f.run([[]] * 6)
    assert len(kinds(f.events, ConnectionLost)) >= first + 1


# ------------------------------------------------------------------ verify R3: thresholds pinned from above
def test_single_read_at_092_is_a_card_seen():
    # ``transient_min_confidence`` = 0.9: a hit read once at 0.92 and gone (covered) is reported missed
    f = Feed()
    f.run([OLD] * 6 + [OLD + [det(X5 + 64, Y5, "9", conf=0.92)]] + [OLD] * 6 + [[]] * 6)
    assert kinds(f.events, CardMissed)
    assert_invalid(f, truth=OLD_TRUTH)


def test_two_cards_dealt_between_frames_while_a_card_is_covered_stay_valid():
    # ``burst_min_cards`` = 3: two new cards in one frame (dealt between two captured frames) while a reported
    # card is covered by the dealer's hand for five frames: dealing, not a view event
    hidden2 = [d for d in OLD if d.corner != (X5 + 32, Y5)]
    new = [det(X2 + 64, Y2, "9"), det(X5 + 64, Y5, "K")]
    f = Feed()
    f.run([OLD] * 6 + [hidden2 + new] * 5 + [OLD + new] * 6 + [[]] * 6)
    assert_exact_valid(f, OLD_TRUTH + ["9", "K"])


# ------------------------------------------------------------------ K1 residual: a tight fan of ten-value cards
def _tens(second: list) -> Feed:
    """Seat 3: a K, then a T read once 20 px right of it (then covered), then ``second`` (detections of the
    card on top, 8 frames); the dealer has a 9."""
    x3, y3 = seat_xy(3)
    k, d9 = det(x3, y3, "K"), det(DX, DY, "9")
    f = Feed()
    f.run([[k]] * 4 + [[k, d9]] * 4 + [[k, d9, det(x3 + 20, y3, "T")]] + [[k, d9]] * 2)
    f.run([[k, d9] + second] * 8 + [[]] * 6)
    return f


def test_card_read_as_another_ten_further_along_the_fan_is_two_cards():
    # K1 (0.28 card widths, heavy noise): the T is read once, then covered by a Q 15 px further along the fan
    # whose detection continues the T's track (within the match radius): no value conflict, but two cards -
    # a card of the hand is reported missed (``rank_jump_check``), never VALID with the T lost
    x3, y3 = seat_xy(3)
    f = _tens([det(x3 + 35, y3, "Q")])
    assert kinds(f.events, CardMissed)
    assert f.snap().status is not CountStatus.VALID


def test_card_read_as_another_ten_in_place_is_one_card():
    # over-correction guard: another rank of the same value read at the card's own place (a misread) - or
    # less than ``fan_jump_min_frac`` along the fan - is the same card
    x3, y3 = seat_xy(3)
    f = _tens([det(x3 + 28, y3, "Q")])
    assert not kinds(f.events, CardMissed)
    assert f.snap().status is CountStatus.VALID
