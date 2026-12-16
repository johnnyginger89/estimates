"""Regression tests for the third robustness round (verify / hunt review of round 2).

* F1 (verify): a card read confidently face up in only one or two frames was dropped as a transient
  (VALID undercount: burn card, revealed hole card, last hit, a tight-fan card) - it is reported missed.
* F2 (hunt): the deal-rate (burst) rule invalidated a capture hiccup when one reported card was covered
  for that frame - its verdict now waits for the covered card (``burst_confirm_frames``).
* F3 (hunt): the fan-gap check flagged legitimate wide hits / a new dealer's wider fan - fan steps are
  learned per position (first two cards / hits) from a recent window and a gap needs the round to show
  the short step too.
* F4 (verify): an empty edge seat cut off by a slow pan invalidated the shoe - a hidden region matters
  only while cards could come or go there unseen.
* F1 (hunt): a dealer's torso moving at the top of a static view was registered as a camera move -
  moves are verified on the seat areas, sheared fits are rejected, the seats anchor the still framing.
* F7: guards for ghost burst violation, in-order release, ``duplicate_corner_frac`` and ``link_max_frac``.
* hunt fanchange: a face-down hole card overlapping the up card took over its track in a frame the up card
  was not detected (a second up card was counted) - a face-down detection matches a face-up card only by
  its index corner.
* hunt F3 structure checks: exempting crowded hands hid real double counts - the checks stay on (guards).

Every rule has a guard that fails when it is removed or loosened, and over-correction guards.
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from bjradar.core.events import CardMissed, ConnectionLost, RoundEnded, RoundStarted
from bjradar.core.shoe import CountStatus
from bjradar.recognition.layout import default_layout
from bjradar.recognition.synth import TableVisualState, HandVisual, preset, render_table
from bjradar.recognition.view import CameraRegistration

from test_vision_robustness import (DX, DY, OLD, OLD_TRUTH, X2, X5, Y2, Y5, Feed, assert_exact_valid, assert_invalid,
                                    det, kinds, seat_xy)

BURN_X, BURN_Y = 1400.0, 120.0


# ------------------------------------------------------------------ F1: one-frame confident reads
def _onefr(kind: str, k: int) -> tuple[Feed, list[str]]:
    s6, d5, s4 = det(X2, Y2, "6"), det(DX, DY, "5"), det(X2 + 32, Y2, "4")
    hole = det(DX + 40, DY, None, 0.95, False)
    holeup = det(DX + 40, DY, "T")
    rnd = [[s6]] * 3 + [[s6, d5]] * 3 + [[s6, d5, s4]] * 3 + [[s6, d5, s4, hole]] * 4
    f = Feed()
    if kind == "burn":
        f.run([[]] * 3 + [[det(BURN_X, BURN_Y, "K")]] * k + [[]] * 4 + rnd + [[s6, d5, s4, holeup]] * 4 + [[]] * 6)
        return f, ["K", "6", "5", "4", "T"]
    if kind == "hole":
        f.run([[]] * 3 + rnd + [[s6, d5, s4, holeup]] * k + [[]] * 6)
        return f, ["6", "5", "4", "T"]
    f.run([[]] * 3 + rnd + [[s6, d5, s4, holeup]] * 4 + [[s6, d5, s4, holeup, det(X2 + 64, Y2, "9")]] * k + [[]] * 6)
    return f, ["6", "5", "4", "T", "9"]


@pytest.mark.parametrize("kind,k", [("burn", 1), ("burn", 2), ("hole", 1), ("hole", 2), ("hit", 1), ("hit", 2)])
def test_card_read_confidently_in_one_or_two_frames_is_reported_missed(kind, k):
    # F1: burn card shown face up 1-2 frames, the hole card turned over 1-2 frames before the table
    # cleared, the last hit seen 1-2 frames: a card that was seen, never dropped silently
    f, truth = _onefr(kind, k)
    assert kinds(f.events, CardMissed)
    assert_invalid(f)


@pytest.mark.parametrize("kind", ["burn", "hole"])
def test_card_read_stably_is_counted_not_missed(kind):
    # over-correction guard: read in 3 frames (``stable_frames``) the card is counted
    f, truth = _onefr(kind, 3)
    assert_exact_valid(f, truth)


def test_single_weak_read_is_noise():
    # ``transient_min_confidence``: one read at 0.7 (a misplaced detection of a covered fan card) is noise
    f = Feed()
    f.run([OLD] * 6 + [OLD + [det(X5 + 90, Y5 + 20, "9", conf=0.7)]] + [OLD] * 6 + [[]] * 6)
    assert_exact_valid(f, OLD_TRUTH)


def test_misplaced_first_detection_of_a_card_is_not_a_second_card():
    # ``transient_miss`` duplicate exclusion: a card's first detection lands a third of a card width off its
    # place (a separate track: beyond the corner match radius, IoU < 0.5; never detected together with it),
    # then it is seen at its place: one card
    new = det(X5 + 64, Y5, "8")
    off = det(X5 + 64 + 15, Y5 + 15, "8")
    f = Feed()
    f.run([OLD] * 6 + [OLD + [off]] + [OLD + [new]] * 8 + [[]] * 6)
    assert_exact_valid(f, OLD_TRUTH + ["8"])


def test_card_seen_once_at_two_nearby_places_is_still_missed():
    # of two unreported near-duplicates of one card (seen once each: two tracks) one stands for the card:
    # reported missed
    a, b = det(X5 + 64, Y5, "8"), det(X5 + 64 + 15, Y5 + 15, "8")
    f = Feed()
    f.run([OLD] * 6 + [OLD + [a]] + [OLD + [b]] + [OLD] * 6 + [[]] * 6)
    assert len(kinds(f.events, CardMissed)) == 1
    assert_invalid(f, truth=OLD_TRUTH)


def test_two_burn_cards_of_one_value_each_seen_once_are_two_missed_cards():
    # burn cards are placed on one spot one after the other: a burn card already reported missed is no
    # duplicate of the next one of the same value (the duplicate memory is for table cards)
    # (shown while a round is on the table: an idle table clears the memory anyway)
    burn = det(BURN_X, BURN_Y, "K")
    f = Feed()
    f.run([OLD] * 6 + [OLD + [burn]] + [OLD] * 5 + [OLD + [burn]] + [OLD] * 5 + [[]] * 6)
    assert len(kinds(f.events, CardMissed)) == 2


def test_two_near_duplicates_left_at_the_round_end_are_one_missed_card():
    # both one-frame near-duplicates are still tracked when the round ends (``drop_after`` longer than
    # ``clear_frames``): resolved together, the better seen one (the first) stands for the card - neither
    # excludes the other
    a, b = det(X5 + 64, Y5, "8"), det(X5 + 64 + 15, Y5 + 15, "8")
    f = Feed(drop_after=12)
    f.run([OLD] * 6 + [OLD + [a]] + [OLD + [b]] + [[]] * 6)
    assert len(kinds(f.events, CardMissed)) == 1
    assert_invalid(f, truth=OLD_TRUTH)


# ------------------------------------------------------------------ F2: burst with a covered card
X1, Y1 = seat_xy(1)
X3, Y3 = seat_xy(3)
_B_UP = det(DX, DY, "9")
_B_A = [det(X1, Y1, "5"), det(X3, Y3, "Q"), det(X5, Y5, "2")]
_B_B = [det(X1 + 32, Y1, "7"), det(X3 + 32, Y3, "3"), det(X5 + 32, Y5, "K")]
_B_HOLE = det(DX + 35, DY, None, 0.9, face_up=False)
_B_TRUTH = ["5", "Q", "2", "9", "7", "3", "K"]


def _burst_round(covered: list, cover_frames: int, **cfg) -> Feed:
    """Seats 1/3/5 and the dealer get their first cards; a capture hiccup delivers the three second cards
    in one frame while ``covered`` cards are not detected for ``cover_frames`` frames."""
    after = _B_A + [_B_UP] + _B_B
    seen = [d for d in after if d not in covered]
    f = Feed(**cfg)
    f.run([[]] * 4 + [_B_A[:1]] * 4 + [_B_A[:2]] * 4 + [_B_A] * 4 + [_B_A + [_B_UP]] * 4)
    f.run([seen] * cover_frames)
    f.run([after] * 4 + [after + [_B_HOLE]] * 6)
    return f


@pytest.mark.parametrize("covered", [[_B_A[0]], [_B_UP]])
def test_burst_with_a_card_covered_for_a_frame_is_dealing(covered):
    # F2: the covered card is back at its place the next frame with the burst cards still there: the cards
    # were dealt between two captured frames
    f = _burst_round(covered, 1)
    f.run([[]] * 6)
    assert_exact_valid(f, _B_TRUTH)


def test_burst_with_a_card_absent_past_the_window_invalidates_before_the_round_ends():
    # ``burst_confirm_frames``: the absent card is not back within 3 frames: a view event (the verdict comes
    # during the round, not only at its end)
    f = _burst_round([_B_A[0]], 5)
    assert any("at once" in e.reason for e in kinds(f.events, ConnectionLost))
    assert not kinds(f.events, RoundEnded)
    f.run([[]] * 6)
    assert_invalid(f, truth=_B_TRUTH)


def test_burst_cards_vanishing_when_the_old_cards_return_invalidate():
    # the burst cards were the old cards seen elsewhere (an unregistered view change that came back): they
    # vanish when the old cards are seen at their places again - not dealing
    elsewhere = [det(X1 + 200, Y1 - 40, None, 0.2), det(X3 + 200, Y3 - 40, None, 0.2), det(X5 + 200, Y5 - 40, None, 0.2)]
    f = Feed()
    f.run([[]] * 4 + [_B_A[:1]] * 4 + [_B_A[:2]] * 4 + [_B_A] * 4 + [_B_A + [_B_UP]] * 4)
    f.run([[_B_UP] + elsewhere])
    f.run([_B_A + [_B_UP]] * 6 + [[]] * 6)
    assert any("at once" in e.reason for e in kinds(f.events, ConnectionLost))
    assert f.snap().status is CountStatus.INVALID


def test_burst_verdict_still_open_at_the_round_end_invalidates():
    # (a window longer than the round's remaining frames: the round end decides)
    after = _B_A + [_B_UP] + _B_B
    f = Feed(burst_confirm_frames=50)
    f.run([[]] * 4 + [_B_A[:1]] * 4 + [_B_A[:2]] * 4 + [_B_A] * 4 + [_B_A + [_B_UP]] * 4)
    f.run([after[1:]] * 4 + [[]] * 6)
    assert any("at once" in e.reason for e in kinds(f.events, ConnectionLost))
    assert f.snap().status is CountStatus.INVALID


# ------------------------------------------------------------------ F3: fan spacing
_RANKS = ["2", "3", "4", "5", "6", "7", "8", "9", "T", "J", "Q", "K", "A"]


def _wide_round(f: Feed, n: int, pair: float, hit: float, missing: bool = False) -> list:
    """Round ``n``: seats 3 and 5 get two cards ``pair`` card widths apart and a hit ``hit`` further (small
    cards: live hands), the dealer a ten and a seven fanned at ``pair`` (stands on 17). Ranks change every
    round (no ghost of the previous round). ``missing``: the dealer's 7 lands two steps out (a card in
    between never seen). Returns the ranks dealt."""
    small = [_RANKS[(n + k) % 5] for k in range(6)]  # 2..6: three of them never bust
    x3, y3 = seat_xy(3)
    ten = ["T", "J", "Q", "K"][n % 4]
    cards = [det(x3, y3, small[0]), det(X5, Y5, small[1]), det(DX, DY, ten),
             det(x3 + pair * 64, y3, small[2]), det(X5 + pair * 64, Y5, small[3]),
             det(x3 + pair * 64 + hit * 64, y3, small[4]),
             det(X5 + pair * 64 + hit * 64, Y5, small[5]), det(DX + pair * 64 * (2 if missing else 1), DY, "7")]
    for k in range(1, len(cards) + 1):
        f.run([cards[:k]] * 4)
    f.run([[]] * 6)
    return small[:2] + [ten] + small[2:] + ["7"]


def test_hits_placed_wider_than_the_first_two_cards_are_no_fan_gap():
    # F3 fanhit: the dealer leaves 0.9 card widths before the hits after a 0.5 pair (6 rounds): the step
    # before a hit is learned on its own - not two steps of the pair
    f = Feed()
    truth = []
    for n in range(6):
        truth += _wide_round(f, n, 0.5, 0.9)
    assert_exact_valid(f, truth)


def test_new_dealer_fanning_wider_is_no_fan_gap():
    # F3 fanchange: after 12 rounds at 0.5 card widths the next dealer fans at 1.0 (every hand): no lost
    # card - the round itself shows no short step - and the new step is learned within a few rounds
    f = Feed()
    truth = []
    for n in range(12):
        truth += _wide_round(f, n, 0.5, 0.5)
    for n in range(12, 18):
        truth += _wide_round(f, n, 1.0, 1.0)
    assert_exact_valid(f, truth)
    # ... a card lost in the new dealer's fan is still found (``fan_step_samples``: the recent step, not the
    # long history of the old dealer's)
    _wide_round(f, 18, 1.0, 1.0, missing=True)
    assert [(m.seat, m.position) for m in kinds(f.events, CardMissed)] == [("dealer", 2)]


# ------------------------------------------------------------------ F4: hidden regions (see also test_vision_robustness)
def test_slow_pan_cutting_off_an_empty_edge_seat_mid_round_is_no_gap():
    f = Feed()
    f.run([OLD] * 6)
    for k in range(1, 9):
        f.run([OLD], hidden={("seat", 7)} if k > 2 else ())
    hit = OLD + [det(X5 + 64, Y5, "K")]
    f.run([hit] * 6, hidden={("seat", 7)})
    f.run([[]] * 6, hidden={("seat", 7)})
    assert_exact_valid(f, OLD_TRUTH + ["K"])


# ------------------------------------------------------------------ hunt F1: a torso in a static view
def _torso(img: np.ndarray, x_off: float) -> np.ndarray:
    out = img.copy()
    Hh, Ww = out.shape[:2]
    cx, yb = 0.5 * Ww + x_off, int(0.11 * Hh)
    cv2.fillConvexPoly(out, np.array([[cx - 230, yb], [cx + 230, yb], [cx + 170, 0], [cx - 170, 0]], np.int32), (35, 30, 30))
    cv2.fillConvexPoly(out, np.array([[cx - 60, 0], [cx + 60, 0], [cx, yb - 5]], np.int32), (235, 235, 240))
    cv2.fillConvexPoly(out, np.array([[cx - 12, 0], [cx + 12, 0], [cx, yb - 18]], np.int32), (40, 40, 170))
    cv2.rectangle(out, (int(cx - 200), yb - 30), (int(cx - 120), yb - 22), (200, 200, 200), -1)
    return out


MID = TableVisualState(dealer=["5h", None], seats={2: [HandVisual(["6c", "4d"])], 5: [HandVisual(["3s", "2h"])]})


@pytest.mark.parametrize("noise", ["clean", "medium"])
def test_torso_moving_in_front_of_a_static_camera_is_not_a_camera_move(noise):
    # hunt F1: the dealer's torso (learned into the reference) sways by up to 60 px: the camera did not
    # move - the seats say so (``verify``), and an affine fit shearing the top against the seats is no
    # camera transform (``max_shear``)
    opts = preset(noise, seed=1)
    reg = CameraRegistration(default_layout())
    reg.learn_initial(_torso(render_table(MID, opts, frame_index=0), 0.0))
    for i in range(1, 6):
        reg.register(_torso(render_table(MID, opts, frame_index=i), 0.0))
    stat = [reg.register(_torso(render_table(MID, opts, frame_index=6 + i), x)).status
            for i, x in enumerate((-20, -35, -50, -60, -45, -25, 0, 25, 40, 60))]
    assert stat == ["still"] * 10


def test_torso_move_refuted_by_the_seats_under_heavy_noise_is_still():
    # a strong global match for the torso's move (heavy noise: no early anchor) is refuted by the seat
    # bands, which anchor the canonical framing: still - not a view gap
    opts = preset("heavy", seed=1)
    reg = CameraRegistration(default_layout())
    reg.learn_initial(_torso(render_table(MID, opts, frame_index=0), 0.0))
    for i in range(1, 6):
        reg.register(_torso(render_table(MID, opts, frame_index=i), 0.0))
    offs = list(range(-100, 101, 20)) + list(range(100, -101, -30))
    stat = [reg.register(_torso(render_table(MID, opts, frame_index=6 + i), x)).status for i, x in enumerate(offs)]
    assert "moved" not in stat and stat.count("still") >= len(offs) - 2


def test_real_pan_is_still_registered_with_a_torso_in_view():
    # over-correction guard: a genuine pan moves the seats too - registered as moved
    opts = preset("medium", seed=1)
    reg = CameraRegistration(default_layout())
    reg.learn_initial(_torso(render_table(MID, opts, frame_index=0), 0.0))
    for i in range(1, 6):
        reg.register(_torso(render_table(MID, opts, frame_index=i), 0.0))
    M = np.float32([[1, 0, 40], [0, 1, 20]])
    stat = [reg.register(cv2.warpAffine(_torso(render_table(MID, opts, frame_index=6 + i), 0.0), M, (1600, 900),
                                        borderMode=cv2.BORDER_REFLECT)) for i in range(3)]
    assert stat[-1].status == "moved" and abs(stat[-1].matrix[0, 2] - 40) < 6 and abs(stat[-1].matrix[1, 2] - 20) < 6


def test_seats_anchor_the_still_view_when_the_top_is_covered():
    # ``anchor_response``: the dealer's body covers the top third of the frame: the seats are in place -
    # still, at once (no scale search / recovery)
    opts = preset("medium", seed=1)
    reg = CameraRegistration(default_layout())
    reg.learn_initial(render_table(MID, opts, frame_index=0))
    for i in range(1, 6):
        reg.register(render_table(MID, opts, frame_index=i))
    calls = []
    orig = reg._correlate
    reg._correlate = lambda feat, s: calls.append(s) or orig(feat, s)
    for i in range(4):
        img = render_table(MID, opts, frame_index=10 + i)
        cv2.rectangle(img, (200 + 40 * i, 0), (1400 + 40 * i, 330), (40, 60, 120), -1)
        assert reg.register(img).status == "still"
    assert set(calls) == {1.0}


def _still_reg(noise: str, **cfg) -> tuple[CameraRegistration, object]:
    from bjradar.recognition.view import RegistrationConfig
    opts = preset(noise, seed=1)
    reg = CameraRegistration(default_layout(), RegistrationConfig(**cfg))
    reg.learn_initial(render_table(MID, opts, frame_index=0))
    for i in range(1, 6):
        reg.register(render_table(MID, opts, frame_index=i))
    return reg, opts


def test_a_move_is_verified_on_the_seat_bands():
    # ``verify_tol_px`` / ``verify_min_response``: a 25 px move claimed for a frame whose seats did not move
    # is refuted (the bands match clearly, ~0.8 under medium noise, 25 px off); the true transform of a
    # frame that did move 25 px - and the canonical framing of a still one - hold
    reg, opts = _still_reg("medium")
    img = render_table(MID, opts, frame_index=7)
    feat, _ = reg._features(img)
    move = np.float64([[1, 0, 25], [0, 1, 0]])
    assert not reg._verified(feat, move)
    assert reg._verified(feat, None)
    moved, _ = reg._features(cv2.warpAffine(img, np.float32(move), (1600, 900), borderMode=cv2.BORDER_REFLECT))
    assert reg._verified(moved, move)


def test_weak_seat_evidence_does_not_anchor_the_still_view():
    # ``anchor_response``: with 70 % of the seat areas covered the bands still peak near their place, but
    # weakly (~0.3): no evidence that the view is the canonical one; the uncovered frame is
    reg, opts = _still_reg("medium")
    img = render_table(MID, opts, frame_index=7)
    assert reg._anchored(reg._features(img)[0])
    cv2.rectangle(img, (0, 450), (1600, 450 + int(450 * 0.7)), (40, 60, 120), -1)
    assert not reg._anchored(reg._features(img)[0])


def test_registration_never_returns_a_sheared_transform():
    # ``max_shear``: a camera pans, zooms and rolls - it does not shear; an image sheared by 0.1 (as an
    # affine fit following a moving body against still seats is) gets no sheared transform
    reg, opts = _still_reg("clean")
    for k, sh in enumerate((0.03, 0.06, 0.1)):
        sheared = np.float32([[1, sh, -sh * 450], [0, 1, 0]])
        img = cv2.warpAffine(render_table(MID, opts, frame_index=7 + k), sheared, (1600, 900),
                             borderMode=cv2.BORDER_REFLECT)
        for _ in range(2):
            r = reg.register(img)
            if r.matrix is not None:
                assert abs(float(r.matrix[0, 1]) + float(r.matrix[1, 0])) <= reg.config.max_shear


# ------------------------------------------------------------------ F7: untested ghost / duplicate / link rules
def test_ghosts_returning_together_after_a_cut_resume_with_only_two_read():
    # ghost burst violation (``ghost_confirm_cards`` with ``burst_min_cards`` appearing together): after a cut
    # the dealer's and both seats' first cards come back in one frame, two of them read - the old round
    # is resumed at once (not left pending until the table clears)
    f = Feed()
    f.run([OLD] * 6 + [[]] * 6 + [None] * 2)
    back = f.run([[OLD[0], OLD[1], det(X5, Y5, None, 0.2)]] * 3)
    assert any("reappeared" in e.reason for e in kinds(back, ConnectionLost))
    f.run([[]] * 6)
    assert len(kinds(f.events, RoundStarted)) == 1
    assert_invalid(f, truth=OLD_TRUTH)


def test_new_round_dealt_in_order_with_two_matching_cards_is_released():
    # in-order release: a new round on the old spots - seat 2 gets 6 then (after the dealer's card) 4, the
    # same as the ended round; the dealer's K is a ten like the old T but another rank (neutral). Two
    # matches dealt in order are a new round, counted
    old = [det(DX, DY, "T"), det(X2, Y2, "6"), det(X2 + 32, Y2, "4")]
    f = Feed()
    f.run([old] * 6 + [[]] * 8)
    new = [det(X2, Y2, "6"), det(DX, DY, "K"), det(X2 + 32, Y2, "4")]
    f.run([new[:1]] * 4 + [new[:2]] * 4 + [new] * 6 + [[]] * 6)
    assert len(kinds(f.events, RoundStarted)) == 2
    assert_exact_valid(f, ["T", "6", "4", "6", "K", "4"])


def test_duplicate_detection_off_by_a_third_of_a_card_merges():
    # ``duplicate_corner_frac``: seat 5's 2 is detected 0.3 card widths off its place for two frames while
    # its own detection is missing: the same card, not a second one
    off = det(X5 + 32 + 19, Y5, "2")
    f = Feed()
    f.run([OLD] * 6 + [OLD[:4] + [off]] * 2 + [OLD] * 4 + [[]] * 6)
    assert_exact_valid(f, OLD_TRUTH)


def test_same_value_card_two_card_widths_from_a_covered_card_is_a_new_card():
    # ``link_max_frac``: seat 5's 3 is covered (not detected) for the rest of the round; a 3 placed two card
    # widths away is another card (counted), not the covered one moved
    hit = det(X5 + 128, Y5, "3")
    f = Feed()
    f.run([OLD] * 6 + [OLD[:3] + [OLD[4]]] * 2 + [OLD[:3] + [OLD[4], hit]] * 6 + [[]] * 6)
    assert_exact_valid(f, OLD_TRUTH + ["3"])


def test_hole_card_overlapping_the_up_card_does_not_take_over_its_track():
    # hunt fanchange (tight dealer fan, dropouts): in a frame where the up card is not detected, the face-down
    # hole card 20 px to its right overlaps it enough for the IoU test - it must not continue the up card's
    # track (cards are not turned face down), or the up card's next detection becomes a second up card
    hole = det(DX + 20, DY, None, 0.9, face_up=False)
    up = [det(DX + 2, DY + 1, "5")] + OLD[1:]  # (the up card's detection jitters by a pixel or two)
    f = Feed()
    f.run([OLD] * 6 + [OLD[1:] + [hole]] + [up + [hole]] * 6 + [up + [det(DX + 20, DY, "T")]] * 6 + [[]] * 6)
    assert_exact_valid(f, OLD_TRUTH + ["T"])


# ------------------------------------------------------------------ hunt F3: structure checks stay on for crowded hands
# A wide fan reaching the next seat can be grouped into that seat's hand (a false "single card" / "hit after a
# bust"). Exempting such hands (or counting a split seat's cards over its hands) hid real double counts and lost
# cards in the hunt fan scenarios (VALID and wrong): the checks stay on - these over-correction guards pin that.
def test_wide_fan_grouped_into_the_next_seat_still_trips_the_bust_check():
    x3, y3 = seat_xy(3)
    x4, y4 = seat_xy(4)
    step = 0.95 * 64
    cards = [det(x3, y3, "2"), det(x4, y4, "K"), det(DX, DY, "T"), det(x3 + step, y3, "2"), det(x4 + 32, y4, "Q"),
             det(x3 + 2 * step, y3, "2"), det(x3 + 3 * step, y3, "9"), det(x3 + 4 * step, y3, "5"), det(DX + 40, DY, "8")]
    f = Feed()
    for n in range(1, len(cards) + 1):
        f.run([cards[:n]] * 4)
    assert [t.seat for t in f.tr.tracks if t.emitted_rank in ("9", "5")] == [4, 4]  # (the grouping artefact)
    f.run([[]] * 6)
    assert any("impossible cards (seat 4" in e.reason for e in kinds(f.events, ConnectionLost))
    assert_invalid(f, truth=["2", "K", "T", "2", "Q", "2", "9", "5", "8"])


def test_split_hand_left_with_one_card_is_a_lost_card_even_if_the_other_hand_has_three():
    # hands 8 3 2 / 8: the second hand's hit may have been grouped with the first hand - or the first hand hit
    # and the second hand's card was never seen: reported missed (never assumed)
    x, y = seat_xy(4)
    a, b, d1, d2 = det(x, y, "8"), det(x + 29, y - 4, "8"), det(DX, DY, "9"), det(DX + 40, DY, "8")
    a2, b2, a3, b3 = det(x - 60, y, "8"), det(x + 75, y, "8"), det(x - 31, y - 4, "3"), det(x + 10, y - 4, "2")
    f = Feed()
    f.run([[a]] * 4 + [[a, d1]] * 4 + [[a, b, d1]] * 4 + [[a2, b2, d1]] * 5 + [[a2, a3, b2, d1]] * 4
          + [[a2, a3, b2, b3, d1]] * 4 + [[a2, a3, b2, b3, d1, d2]] * 4)
    assert sorted((t.hand, t.position) for t in f.tr.tracks if t.seat == 4) == [(0, 0), (0, 1), (0, 2), (1, 0)]
    f.run([[]] * 6)
    assert [(m.seat, m.hand, m.position) for m in kinds(f.events, CardMissed)] == [(4, 1, 1)]
    assert_invalid(f, truth=["8", "9", "8", "3", "2", "8"])
