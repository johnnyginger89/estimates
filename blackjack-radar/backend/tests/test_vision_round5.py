"""Regression tests for the fifth robustness round (verify / hunt review of round 4).

* R4-SETTLE: the settle rule (a card caught on its way to its spot is one card) took a same-rank card of
  ANOTHER seat - or of another hand of its seat - as the follower of a card seen once and then covered: a
  silent undercount. The follower must be in the transient's own seat / the dealer area, and a track that
  lay at rest in the next fan slot of a hand of its seat is a placed card, never "on its way".
* MUT-settle-*: guards for ``settle_max_hits`` (from above), one confident rank only, reads after the last
  face-down read only, burn cards never settle.
* R4-JUMPEX: the "dealer squared the hand" exemption of the fan-jump rule accepted a hand card arriving a
  frame after (or before) the jump: an exact same-rank cover 12-16 px along the fan with the hand's next
  card one frame later was VALID and wrong. The card must arrive in exactly the frame the moved card was
  first seen at its new place. The jump rule also covers moves up to the IoU match reach (~1/3 card width;
  a 20 px same-rank cover was VALID and wrong) and judges a jump once the card stayed there for
  ``fan_jump_hold_frames`` (a misplaced detection that returns is no cover).
* N1 / N2 / N3: the fan-gap reference. Hit gaps narrower than the first gaps hid a lost middle card (N1); a
  dealer putting the first hit further out was flagged in every early round (N2). Gaps are learned per
  position (first gap, before the first hit, later hits) and for the dealer / players apart; a gap two
  steps wide under its own position's step - or an earlier position's not clearly narrower - is a lost
  card.
* SM-1 (fan 0.33 card widths, medium noise): the last card's left edge on the face of the card below is lost
  and the card is never detected. NOT fixed in this round (the detector is unchanged): inferring the lost
  left edge from an unexplained outer right edge cannot be told apart from a sideways (doubled) card at that
  fan step and cost per-card recall on doubled hands. A known remaining detector limitation.
* MUT-other: rank-jump guards (``|dy| < dx``; the flag clears only on a read at the first place).
* FI-E: a re-deal of identical cards onto identical pixels after a long idle looks frame for frame like the
  ended round coming back into view (S1 / K2): documented as the safe reading (invalidated, never counted
  twice).
"""

from __future__ import annotations

import pytest

from bjradar.core.events import CardMissed, ConnectionLost
from bjradar.core.shoe import CountStatus

from test_vision_robustness import (DX, DY, OLD, OLD_TRUTH, X2, X5, Y2, Y5, Feed, assert_exact_valid, assert_invalid,
                                    det, kinds, seat_xy)

BURN_X, BURN_Y = 1400.0, 120.0
X3, Y3 = seat_xy(3)
X4, Y4 = seat_xy(4)


def _not_valid_wrong(f: Feed) -> None:
    assert kinds(f.events, CardMissed, ConnectionLost)
    assert f.snap().status is not CountStatus.VALID


# ------------------------------------------------------------------ R4-SETTLE: the follower's seat and hand
BASE = [det(DX, DY, "7"), det(X3, Y3, "2"), det(X3 + 32, Y3, "3"), det(X3 + 64, Y3, "4"), det(X3 + 96, Y3, "5"),
        det(X4, Y4, "9"), det(X4 + 32, Y4, "T")]


@pytest.mark.parametrize("hits", [1, 2])
@pytest.mark.parametrize("rank", ["8", "K"])
def test_card_of_another_seat_is_no_follower(hits, rank):
    # seat 4's hit is seen on its way (40 px above its spot: not at rest) and then covered for the rest of the
    # round; a card of its rank lands at seat 3 (to the left, ~2.6 card widths away, not on the fan side) one
    # frame later: another seat's card is another card - the hit is reported missed, never VALID with 8 cards
    moving = det(X4 + 64, Y4 - 40, rank)
    follower = det(X3 + 128, Y3, rank)
    f = Feed()
    f.run([BASE] * 6 + [BASE + [moving]] * hits + [BASE + [follower]] * 8 + [[]] * 6)
    _not_valid_wrong(f)


@pytest.mark.parametrize("hits,off", [(1, (0, 0)), (2, (0, 0)), (1, (10, 8))])
def test_card_at_rest_in_its_hands_next_slot_is_no_card_on_its_way(hits, off):
    # seat 4's hit lies in the next fan slot of its hand [9, T] (exactly, or 13 px off: placement varies -
    # within ``corner_match_frac``) - put there, not caught on its way - and is then covered; an 8 lands up
    # and to the left of it in the same seat (not on its fan side): two cards (R4-SETTLE)
    lying = det(X4 + 64 + off[0], Y4 + off[1], "8")
    follower = det(X4 + 20, Y4 - 70, "8")
    f = Feed()
    f.run([BASE] * 6 + [BASE + [lying]] * hits + [BASE + [follower]] * 8 + [[]] * 6)
    _not_valid_wrong(f)


def test_card_on_its_way_next_to_its_hand_is_still_one_card():
    # over-correction guard: caught 24 px off the next slot (moving in), then lying in it: one card
    f = Feed()
    moving = det(X5 + 64 + 19, Y5 - 14, "8")
    f.run([OLD] * 6 + [OLD + [moving]] + [OLD + [det(X5 + 64, Y5, "8")]] * 8 + [[]] * 6)
    assert_exact_valid(f, OLD_TRUTH + ["8"])


def _settle(frames: list, follower="8", at=(X5 + 64, Y5)) -> Feed:
    f = Feed()
    f.run([OLD] * 6 + [OLD + [d] for d in frames] + [OLD + [det(at[0], at[1], follower)]] * 8 + [[]] * 6)
    return f


def test_card_seen_three_frames_off_its_spot_is_not_settled():
    # ``settle_max_hits`` = 2 from above: a card seen in three frames (one confident read) is a card seen
    # there, not one caught passing by
    x, y = X5 + 64 + 40, Y5 - 30
    f = _settle([det(x, y, "8"), det(x, y, None, 0.4), det(x, y, None, 0.4)])
    _not_valid_wrong(f)


def test_card_read_as_two_ranks_is_not_settled():
    # one confident rank only: a track read 8 and then 9 is no card of the follower's rank
    x, y = X5 + 64 + 40, Y5 - 30
    f = _settle([det(x, y, "8"), det(x, y, "9")])
    _not_valid_wrong(f)


def test_only_reads_after_the_last_face_down_read_count_for_settling():
    # read as a 9 face up and then seen face down there: its face-up rank since is unknown, so a 9 landing
    # next to it is no proof it moved there (the face-down card is reported - or missed - never dropped)
    x, y = X5 + 64 + 40, Y5 - 30
    f = _settle([det(x, y, "9"), det(x, y, None, 0.95, face_up=False)], follower="9")
    _not_valid_wrong(f)


def test_burn_card_never_settles():
    # a burn card shown once and then a burn card of its rank on the burn spot: two burn cards (``settle``
    # applies to dealt cards only)
    f = Feed()
    f.run([OLD] * 6 + [OLD + [det(BURN_X + 30, BURN_Y + 30, "8")]]
          + [OLD + [det(BURN_X, BURN_Y, "8")]] * 6 + [[]] * 6)
    _not_valid_wrong(f)


# ------------------------------------------------------------------ R4-JUMPEX: the squared-hand exemption
def _cover(cover: float, rank: str, next_at: int) -> Feed:
    """Seat 5 gets a K (4 frames), then a ``rank`` card covers it ``cover`` px further along the fan (only the
    top card is detected); the hand's next card (a 9, seen apart) first appears ``next_at`` frames after the
    cover (negative: before it)."""
    a = det(X5 + 64, Y5, "K")
    b = det(X5 + 64 + cover, Y5, rank)
    c = det(X5 + 64 + cover + 32, Y5, "9")
    f = Feed()
    if next_at >= 0:
        f.run([OLD] * 4 + [OLD + [a]] * 4 + [OLD + [b]] * next_at + [OLD + [b, c]] * 8 + [[]] * 6)
    else:
        f.run([OLD] * 4 + [OLD + [a]] * 4 + [OLD + [a, c]] * (-next_at) + [OLD + [b, c]] * 8 + [[]] * 6)
    return f


@pytest.mark.parametrize("cover", [12, 14, 16])
def test_same_rank_cover_with_the_next_card_a_frame_later_invalidates(cover):
    # R4-JUMPEX: the 9 arrives one frame after the cover - two dealing steps, no squared hand
    f = _cover(cover, "K", 1)
    assert any("jumped" in e.reason for e in kinds(f.events, ConnectionLost))
    assert f.snap().status is CountStatus.INVALID


def test_same_rank_cover_with_the_next_card_a_frame_earlier_invalidates():
    # the window is the very frame of the move: a card seen a frame before it is no push of the dealer's hand
    f = _cover(14, "K", -1)
    assert any("jumped" in e.reason for e in kinds(f.events, ConnectionLost))
    assert f.snap().status is CountStatus.INVALID


def test_same_rank_cover_at_the_iou_match_reach_invalidates():
    # 20 px (0.31 card widths): beyond the index-corner radius but still matched by box overlap - the jump
    # rule covers every move the tracker takes as the same card
    f = _cover(20, "K", 3)
    assert any("jumped" in e.reason for e in kinds(f.events, ConnectionLost))
    assert f.snap().status is CountStatus.INVALID


def test_jump_before_the_round_ends_is_judged_at_the_round_end():
    # the cover is seen for two frames only, then the table clears: judged at the round end, not dropped
    a = det(X5 + 64, Y5, "K")
    b = det(X5 + 78, Y5, "K")
    f = Feed()
    f.run([OLD] * 4 + [OLD + [a]] * 4 + [OLD + [b]] * 2 + [[]] * 6)
    assert any("jumped" in e.reason for e in kinds(f.events, ConnectionLost))
    assert f.snap().status is CountStatus.INVALID


def test_jump_still_on_hold_when_the_round_ends_is_judged_then():
    # a round that ends while a jump is still on hold (here: a long hold) is judged at its end - never dropped
    a = det(X5 + 64, Y5, "K")
    b = det(X5 + 78, Y5, "K")
    f = Feed(fan_jump_hold_frames=50)
    f.run([OLD] * 4 + [OLD + [a]] * 4 + [OLD + [b]] * 2 + [[]] * 6)
    assert any("jumped" in e.reason for e in kinds(f.events, ConnectionLost))
    assert f.snap().status is CountStatus.INVALID


def test_cover_judged_after_the_hold_even_if_the_covered_card_shows_again():
    # ``fan_jump_hold_frames`` = 3 from above: the cover stays five frames - then the detector shows the
    # covered card's place again (a flicker): the verdict was due, two cards
    a = det(X5 + 64, Y5, "K")
    b = det(X5 + 82, Y5, "K")
    f = Feed()
    f.run([OLD] * 4 + [OLD + [a]] * 4 + [OLD + [b]] * 5 + [OLD + [a]] * 6 + [[]] * 6)
    assert any("jumped" in e.reason for e in kinds(f.events, ConnectionLost))
    assert f.snap().status is CountStatus.INVALID


def test_detection_off_its_place_for_four_frames_that_returns_is_no_cover():
    # ``fan_jump_hold_frames`` = 3 from below: one card detected 19 px off its place for four frames (its own
    # detection missing), then at its place again: a misplaced detection, not a cover
    off = det(X5 + 32 + 19, Y5, "2")
    f = Feed()
    f.run([OLD] * 6 + [OLD[:4] + [off]] * 4 + [OLD] * 4 + [[]] * 6)
    assert_exact_valid(f, OLD_TRUTH)


# ------------------------------------------------------------------ N1 / N2 / N3: fan-gap references
def _deal(f: Feed, cards: list) -> None:
    """Deal ``cards`` one per 4 frames (each stays), then clear the table."""
    for n in range(1, len(cards) + 1):
        f.run([cards[:n]] * 4)
    f.run([[]] * 6)


_SMALL = "23456"


def _round(f: Feed, n: int, pair: float, hit: float, lost: bool = False, hit_hands=(3, 5),
           first_hit: float | None = None, seat_hits: dict | None = None) -> list:
    """Round ``n``: seats 2 / 3 / 5 and the dealer; pairs ``pair`` px apart; each seat in ``hit_hands`` gets two
    hits (``first_hit`` px - default ``hit`` - then ``hit`` px further; ``seat_hits``: per seat). ``lost``: seat
    5's third card is never detected. Returns the truth."""
    fh = hit if first_hit is None else first_hit
    r = [_SMALL[(n + k) % 5] for k in range(12)]
    ten = "TJQK"[n % 4]
    seats = {2: X2, 3: X3, 5: X5}
    ys = {2: Y2, 3: Y3, 5: Y5}
    cards, truth, k = [], [], 0
    for s in (2, 3, 5):
        cards.append(det(seats[s], ys[s], r[k])); truth.append(r[k]); k += 1
    cards.append(det(DX, DY, ten)); truth.append(ten)
    for s in (2, 3, 5):
        cards.append(det(seats[s] + pair, ys[s], r[k])); truth.append(r[k]); k += 1
    for s in hit_hands:
        h1, h2 = (seat_hits or {}).get(s, (fh, hit))
        for j, x in enumerate((pair + h1, pair + h1 + h2)):
            truth.append(r[k])
            if not (lost and s == 5 and j == 0):
                cards.append(det(seats[s] + x, ys[s], r[k]))
            k += 1
    cards.append(det(DX + pair, DY, "7")); truth.append("7")
    _deal(f, cards)
    return truth


def test_lost_middle_card_between_hits_closer_than_pairs_is_found():
    # N1: pairs at 32 px, hits at 26 px (0.4 card widths): a lost middle hit leaves a 52 px gap - 1.6 pair
    # steps (no lost card by the pair step) but 2.0 hit steps: reported missed in round 3
    f = Feed()
    truth = []
    for n in range(2):
        truth += _round(f, n, 32, 26)
    assert_exact_valid(f, truth)
    _round(f, 2, 32, 26, lost=True)
    assert [(m.seat, m.position) for m in kinds(f.events, CardMissed)] == [(5, 3)]
    assert f.snap().status is CountStatus.INVALID


def test_first_hit_further_out_with_one_hit_hand_per_round_stays_valid():
    # N2: the dealer leaves 0.95 card widths before the first hit (61 px; later hits 32 px). Round 1 has two
    # hit hands (each the other's reference), then one hit hand per round: the learned first-hit step
    # (``fan_hit_min_samples``) is the reference - not the pair step
    f = Feed()
    truth = _round(f, 0, 32, 32, first_hit=61)
    for n in range(1, 4):
        truth += _round(f, n, 32, 32, first_hit=61, hit_hands=(5,))
    assert_exact_valid(f, truth)


def test_new_dealer_putting_first_hits_further_out_is_learned_in_his_first_round():
    # N2 (dealer change): three rounds with hits at 32 px, then a dealer leaving 58 px before the first hit
    # (1.8 pair steps) in a round with two hit hands: the other hand's gap of this round is the step
    f = Feed()
    truth = []
    for n in range(3):
        truth += _round(f, n, 32, 32)
    for n in range(3, 5):
        truth += _round(f, n, 32, 32, first_hit=58)
    assert_exact_valid(f, truth)


def test_another_hands_similar_hit_gap_does_not_replace_the_learned_hit_step():
    # the other hands' gaps of this round replace the learned step only when they differ from it by
    # ``fan_round_ratio`` (a new dealer): seat 3's hits at 30 px are placement variance around the learned
    # 26 px - seat 5's 52 px gap (a lost hit: 2.0 learned steps, 1.73 of seat 3's) is reported
    f = Feed()
    truth = []
    for n in range(2):
        truth += _round(f, n, 32, 26)
    assert_exact_valid(f, truth)
    _round(f, 2, 32, 26, lost=True, seat_hits={3: (30, 30)})
    assert [(m.seat, m.position) for m in kinds(f.events, CardMissed)] == [(5, 3)]


def test_hands_own_uneven_hit_gaps_are_no_reference():
    # over-correction guard: the session's first hit hand (six cards) lands 32 / 30 / 20 / 20 / 44 px apart
    # (placement varies) - its own 20 px later-hit gaps are no step for its 44 px one (never the hand's own
    # other gaps): nothing reported
    f = Feed()
    cards = [det(X2, Y2, "9"), det(X3, Y3, "8"), det(X5, Y5, "2"), det(DX, DY, "T"), det(X2 + 32, Y2, "9"),
             det(X3 + 32, Y3, "9"), det(X5 + 32, Y5, "2")]
    x = X5 + 32
    for g, r in zip((30, 20, 20, 44), "2334"):
        x += g
        cards.append(det(x, Y5, r))
    cards.append(det(DX + 32, DY, "7"))
    _deal(f, cards)
    assert_exact_valid(f, ["9", "8", "2", "T", "9", "9", "2", "2", "3", "3", "4", "7"])


def test_one_wide_hit_gap_in_the_first_hit_round_is_reported():
    # documented ambiguity (safe direction): the first hit gap seen in a session is 1.9 pair steps and no
    # other hit gap is known - a lost card or a dealer's wide hit cannot be told: reported, never assumed
    f = Feed()
    _round(f, 0, 32, 32, first_hit=61, hit_hands=(5,))
    assert kinds(f.events, CardMissed)


def test_hits_a_little_wider_than_pairs_still_judged_by_the_pair_step():
    # a hit step less than ``fan_round_ratio`` times the pair step does not replace it: hits at 35 px, a
    # lost hit leaving a 60 px gap (1.88 pair steps, 1.71 hit steps) is reported
    f = Feed()
    truth = []
    for n in range(2):
        truth += _round(f, n, 32, 35)
    assert_exact_valid(f, truth)
    _round(f, 2, 32, 25, first_hit=35, lost=True)
    assert [(m.seat, m.position) for m in kinds(f.events, CardMissed)] == [(5, 3)]


# ------------------------------------------------------------------ FI-E: documented ambiguity (safe direction)
@pytest.mark.parametrize("per_card", [1, 4])
def test_redeal_of_three_identical_cards_on_identical_spots_is_treated_as_the_old_round(per_card):
    # FI-E: after 20 idle frames the next round puts a 6, a 5 and a 4 on exactly the pixels where the ended
    # round's 6, 5 and 4 lay, in dealing order. That is frame for frame what the ended round's cards coming
    # back into view one at a time looks like (review S1 / K2: a staggered or partial ghost return, a silent
    # double count if taken as new cards). The tracker cannot tell them apart and takes the safe reading:
    # the old round resumed, the count invalidated - and never a card counted twice.
    old = [det(DX, DY, "5"), det(X2, Y2, "6"), det(X2 + 32, Y2, "4"), det(X5, Y5, "3"), det(X5 + 32, Y5, "2")]
    seq = [old[1], old[0], old[2]]
    f = Feed()
    f.run([old] * 6 + [[]] * 20)
    for n in range(1, 4):
        f.run([seq[:n]] * per_card)
    f.run([seq] * 6 + [[]] * 6)
    assert any("reappeared" in e.reason for e in kinds(f.events, ConnectionLost))
    assert_invalid(f, truth=["5", "6", "4", "3", "2"])



# ------------------------------------------------------------------ MUT-other: rank-jump guards
def _tens(second: list, later: list = ()) -> Feed:
    """Seat 3: a K, then a T read once 20 px right of it (then covered), then ``second`` (8 frames) and
    ``later`` (6 frames); the dealer has a 9."""
    k, d9 = det(X3, Y3, "K"), det(DX, DY, "9")
    f = Feed()
    f.run([[k]] * 4 + [[k, d9]] * 4 + [[k, d9, det(X3 + 20, Y3, "T")]] + [[k, d9]] * 2)
    f.run([[k, d9] + second] * 8 + ([[k, d9] + list(later)] * 6 if later else []) + [[]] * 6)
    return f


def test_rank_flip_slightly_off_the_horizontal_is_still_two_cards():
    # ``rank_jump_check``: the Q lies 15 px along the fan and 4 px lower (placement): along the fan
    # (|dy| < dx) - a card of the hand is reported missed
    f = _tens([det(X3 + 35, Y3 + 4, "Q")])
    assert kinds(f.events, CardMissed)
    assert f.snap().status is not CountStatus.VALID


def test_rank_flip_flag_clears_only_on_a_read_at_the_first_place():
    # the flag clears when the first rank is read at its own place again (the covered card got a track of
    # its own) - not when the covering card's detection is misread as that rank 18 px further along
    f = _tens([det(X3 + 38, Y3, "Q")], later=[det(X3 + 38, Y3, "T")])
    assert kinds(f.events, CardMissed)
    assert f.snap().status is not CountStatus.VALID


def test_second_burn_card_of_another_value_on_the_burn_spot_is_counted():
    """A later burn card of another value put on the remembered burn spot is a new card (H4-2)."""
    bx, by = 1400.0, 120.0
    f = Feed()
    rnd = [det(DX, DY, "9"), det(X3, Y3, "8"), det(X3 + 32, Y3, "7")]
    f.run([[det(bx, by, "5")]] * 6 + [[]] * 6 + [rnd] * 8 + [[]] * 8 + [[det(bx, by, "J")]] * 6 + [[]] * 6)
    assert_exact_valid(f, ["5", "9", "8", "7", "J"])


def test_burn_card_seen_again_after_a_dropout_is_not_counted_twice():
    bx, by = 1400.0, 120.0
    f = Feed()
    rnd = [det(DX, DY, "9"), det(X3, Y3, "8"), det(X3 + 32, Y3, "7")]
    f.run([[det(bx, by, "5")]] * 6 + [[]] * 6 + [rnd] * 8 + [[]] * 8 + [[det(bx, by, "5")]] * 6 + [[]] * 6)
    assert_exact_valid(f, ["5", "9", "8", "7"])


@pytest.mark.parametrize("hits", [1, 2])
@pytest.mark.parametrize("dxs", [20, 32, 50])
@pytest.mark.parametrize("fol", [(-20, -70), (10, -60)])
def test_dealer_card_seen_briefly_then_another_of_its_rank_off_its_spot_is_never_dropped(hits, dxs, fol):
    """A dealer card read for a frame or two next to the dealer's first card, then a card of the same rank
    elsewhere: the two may be different cards, so the brief one is never silently dropped as settled (it is
    counted or the count is invalidated - never VALID one card short)."""
    base = [det(DX, DY, "7"), det(X3, Y3, "2"), det(X3 + 32, Y3, "3"), det(X4, Y4, "9"), det(X4 + 32, Y4, "T")]
    lying, follower = det(DX + dxs, DY, "8"), det(DX + fol[0], DY + fol[1], "8")
    f = Feed()
    f.run([base] * 6 + [base + [lying]] * hits + [base + [follower]] * 8 + [[]] * 6)
    s = f.snap()
    if s.status is CountStatus.VALID:
        assert s.cards_counted == 7
    else:
        assert s.status is CountStatus.INVALID
