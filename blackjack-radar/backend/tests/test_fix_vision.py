"""Regression tests for the vision review findings (vision#0 - vision#7).

Principle under test: when the tracker cannot be sure what happened on the table it invalidates
(``CardMissed`` / ``ConnectionLost`` + ``ConnectionRestored(gap_free=False)``) instead of silently
dropping or double counting cards.
"""

from __future__ import annotations

import asyncio
from typing import Optional

import numpy as np
import pytest

from bjradar.core.events import (
    CardMissed,
    CardObserved,
    ConnectionLost,
    ConnectionRestored,
    RoundEnded,
    RoundStarted,
)
from bjradar.core.rules import ShuffleMethod, TableRules
from bjradar.core.shoe import CountStatus, ShoeTracker
from bjradar.recognition import VisionPipeline
from bjradar.recognition.detector import Detection
from bjradar.recognition.evaluate import evaluate_session
from bjradar.recognition.layout import TableLayout, default_layout
from bjradar.recognition.screen_source import PlaywrightFrameSource, ScreenSourceUnavailable
from bjradar.recognition.synth import (
    HandVisual,
    Occlusion,
    TableVisualState,
    generate_session,
    hilo_running_count,
    preset,
    render_table,
)
from bjradar.recognition.tracker import FrameTracker, TrackerConfig
from bjradar.recognition.view import TableViewCheck

SHAPE = (900, 1600, 3)
W, H = 64, 90
DEALER = (700.0, 100.0)
BURN = (1400.0, 120.0)


# ------------------------------------------------------------------ helpers
def det(x: float, y: float, rank: Optional[str] = None, conf: float = 0.99, face_up: bool = True) -> Detection:
    return Detection(bbox=(int(x), int(y), W, H), rank=rank, confidence=conf, face_up=face_up,
                     center=(x + W / 2, y + H / 2), corner=(x, y), orientation="portrait", card_size=(W, H))


def seat_xy(seat: int) -> tuple[float, float]:
    cx, cy = default_layout().seats[seat].center
    return cx * 1600 - 0.75 * W, cy * 900 - 0.55 * H


def make(layout: Optional[TableLayout] = None, **cfg) -> FrameTracker:
    return FrameTracker("t1", layout or default_layout(), TrackerConfig(round_prefix="r", **cfg), frame_shape=SHAPE)


class Clock:
    """Feeds frames with a regular 0.5 s interval (2 fps) across several calls."""

    def __init__(self) -> None:
        self.ts = 0.0

    def run(self, tr: FrameTracker, frames: list, view_ok: bool = True) -> list:
        out = []
        for dets in frames:
            self.ts += 0.5
            out.extend(tr.process(dets, ts=self.ts) if view_ok else tr.process(dets, ts=self.ts, view_ok=False))
        return out


def core() -> ShoeTracker:
    return ShoeTracker("t1", TableRules(decks=6, shuffle_method=ShuffleMethod.SHOE, rules_confirmed=True),
                       joined_at_shoe_start=True)


def feed(evs: list) -> ShoeTracker:
    c = core()
    for e in evs:
        c.apply(e)
    return c


def observed(evs: list) -> list[CardObserved]:
    return [e for e in evs if isinstance(e, CardObserved)]


def kinds(evs: list, *types) -> list:
    return [e for e in evs if isinstance(e, types)]


def run_states(steps: list, noise: str = "clean", seed: int = 1, **opt_overrides):
    pipe = VisionPipeline("t1", use_tesseract=False)
    c = core()
    opts = preset(noise, seed=seed, **opt_overrides)
    evs: list = []
    i = 0
    for st, n in steps:
        for _ in range(n):
            img = st if isinstance(st, np.ndarray) else render_table(st, opts, frame_index=i)
            for e in pipe.process_frame(img, i * 0.5):
                c.apply(e)
                evs.append(e)
            i += 1
    return pipe, c, evs


def table_round(x2, y2, dx, dy):
    return [det(dx, dy, "5"), det(dx + 40, dy, None, conf=0.95, face_up=False), det(x2, y2, "6"), det(x2 + 32, y2, "4")]


# ------------------------------------------------------------------ vision#0: no view is not a clear table
def test_no_view_frames_never_end_the_round_and_are_a_capture_gap():
    tr = make()
    clk = Clock()
    x2, y2 = seat_xy(2)
    dx, dy = DEALER
    cards = table_round(x2, y2, dx, dy)
    evs = clk.run(tr, [cards] * 6)
    assert len(observed(evs)) == 4
    # 4 frames that do not show the table at all (black / camera cut): longer than clear_frames
    gap = clk.run(tr, [[]] * 4, view_ok=False)
    assert not kinds(gap, RoundEnded, CardObserved, CardMissed)
    assert [type(e) for e in gap] == [ConnectionLost]
    back = clk.run(tr, [cards] * 6)
    assert isinstance(back[0], ConnectionRestored) and back[0].gap_free is False
    assert not kinds(back, RoundStarted, RoundEnded, CardObserved), "the same cards are not reported again"
    end = clk.run(tr, [[]] * 4)
    assert len(kinds(end, RoundEnded)) == 1
    c = feed(evs + gap + back + end)
    snap = c.snapshot()
    assert snap.cards_counted == 3 and snap.running_count == 3 and snap.status is CountStatus.INVALID


def test_short_no_view_run_is_neutral():
    tr = make()
    clk = Clock()
    x2, y2 = seat_xy(2)
    cards = [det(x2, y2, "6"), det(x2 + 32, y2, "4")]
    evs = clk.run(tr, [cards] * 5) + clk.run(tr, [[]] * 3, view_ok=False) + clk.run(tr, [cards] * 3) + clk.run(tr, [[]] * 4)
    assert not kinds(evs, ConnectionLost, ConnectionRestored)
    assert len(observed(evs)) == 2 and len(kinds(evs, RoundEnded)) == 1
    assert feed(evs).snapshot().status is CountStatus.VALID


def test_long_no_view_run_while_idle_is_a_gap_too():
    tr = make()
    clk = Clock()
    evs = clk.run(tr, [[]] * 3) + clk.run(tr, [[]] * 20, view_ok=False) + clk.run(tr, [[]] * 2)
    assert [type(e) for e in evs] == [ConnectionLost, ConnectionRestored]


def test_timestamp_gap_is_a_capture_gap():
    tr = make()
    x2, y2 = seat_xy(2)
    cards = [det(x2, y2, "6"), det(x2 + 32, y2, "4")]
    evs = []
    for i in range(6):
        evs += tr.process(cards, ts=i * 0.5)
    assert not kinds(evs, ConnectionLost)
    later = tr.process(cards, ts=2.5 + 5.0)  # capture stalled for 5 s mid-round
    assert [type(e) for e in later] == [ConnectionLost, ConnectionRestored]
    assert feed(evs + later).snapshot().status is CountStatus.INVALID


def test_black_frames_mid_round_do_not_double_count():
    # r1b: 4 black frames mid-round at the medium preset used to end the round and count every card twice
    mid = TableVisualState(dealer=["5h", None], seats={2: [HandVisual(["6c", "4d"])], 5: [HandVisual(["3s", "2h"])]})
    black = np.zeros((900, 1600, 3), np.uint8)
    _, c, evs = run_states([(TableVisualState(), 3), (mid, 6), (black, 4), (mid, 6), (TableVisualState(), 6)], noise="medium")
    assert len(kinds(evs, RoundStarted)) == 1 and len(kinds(evs, RoundEnded)) == 1
    snap = c.snapshot()
    assert snap.cards_counted == 5 and snap.running_count == 5
    assert snap.status is CountStatus.INVALID  # the 2 s gap is not trusted


def test_camera_cut_to_empty_looking_table_is_not_a_new_round():
    # r1: the table area looks empty for clear_frames frames, then the very same cards are back
    mid = TableVisualState(dealer=["5h", None], seats={2: [HandVisual(["6c", "4d"])], 5: [HandVisual(["3s", "2h"])]})
    _, c, evs = run_states([(TableVisualState(), 3), (mid, 6), (TableVisualState(), 4), (mid, 6), (TableVisualState(), 6)])
    assert len(kinds(evs, RoundStarted)) == 1
    assert len(observed(evs)) == 6, "each card reported once"
    snap = c.snapshot()
    assert snap.cards_counted == 5 and snap.running_count == 5
    assert snap.status is CountStatus.INVALID


def _closeup(img: np.ndarray) -> np.ndarray:
    """A felt-coloured close-up (the dealer area scaled up): passes the view check, shows no cards."""
    import cv2
    h, w = img.shape[:2]
    return cv2.resize(img[0:h // 2, w // 4:3 * w // 4], (w, h))


@pytest.mark.parametrize("n_closeup", [4, 8, 12, 30])
def test_long_felt_closeup_is_never_a_new_round(n_closeup):
    # vision#0 residual: a close-up longer than the ghost window (~4 s at 2 fps) re-reported every card
    mid = TableVisualState(dealer=["5h", None], seats={2: [HandVisual(["6c", "4d"])], 5: [HandVisual(["3s", "2h"])]})
    opts = preset("clean", seed=1)
    close = [_closeup(render_table(mid, opts, frame_index=100 + i)) for i in range(n_closeup)]
    steps = [(TableVisualState(), 3), (mid, 6)] + [(f, 1) for f in close] + [(mid, 6), (TableVisualState(), 6)]
    _, c, evs = run_states(steps)
    assert len(observed(evs)) == 6, "each card reported once"
    assert len(kinds(evs, RoundStarted)) == 1
    ended = [e.round_id for e in kinds(evs, RoundEnded)]
    assert len(ended) == len(set(ended)) == 1, "one RoundEnded per round id"
    snap = c.snapshot()
    assert snap.cards_counted == 5 and snap.running_count == 5
    assert snap.status is CountStatus.INVALID


@pytest.mark.parametrize("n_empty", [6, 9, 20, 60])
def test_ghosts_outlive_any_empty_run_and_round_end_is_not_repeated(n_empty):
    tr = make()
    clk = Clock()
    x2, y2 = seat_xy(2)
    x5, y5 = seat_xy(5)
    dx, dy = DEALER
    cards = table_round(x2, y2, dx, dy) + [det(x5, y5, "3"), det(x5 + 32, y5, "2")]
    evs = clk.run(tr, [cards] * 6) + clk.run(tr, [[]] * n_empty)
    assert len(kinds(evs, RoundEnded)) == 1
    back = clk.run(tr, [cards] * 6)
    assert kinds(back, ConnectionLost) and kinds(back, ConnectionRestored)
    assert all(r.gap_free is False for r in kinds(back, ConnectionRestored))
    assert not kinds(back, RoundStarted, CardObserved), "the same cards are not reported again"
    end = clk.run(tr, [[]] * 6)
    all_evs = evs + back + end
    assert len(kinds(all_evs, RoundEnded)) == 1, "the resumed round does not end twice"
    snap = feed(all_evs).snapshot()
    assert snap.cards_counted == 5 and snap.running_count == 5 and snap.status is CountStatus.INVALID


def test_new_round_dealt_one_card_at_a_time_after_long_idle_is_not_a_ghost():
    # the next round's first two cards land on the old spots with the same values, one card at a time
    # (in dealing order); its third card differs. (Three or more same-value cards back on their spots
    # are the old round coming back into view: see test_vision_robustness, ``ghost_match_cards``.)
    tr = make()
    clk = Clock()
    x2, y2 = seat_xy(2)
    dx, dy = DEALER
    cards = [det(dx, dy, "5"), det(x2, y2, "6"), det(x2 + 32, y2, "4")]
    evs = clk.run(tr, [cards] * 6) + clk.run(tr, [[]] * 20)
    order = [cards[1], cards[0], det(x2 + 32, y2, "9")]
    for n in range(1, 4):
        evs += clk.run(tr, [order[:n]] * 4)
    evs += clk.run(tr, [[]] * 6)
    assert not kinds(evs, ConnectionLost, CardMissed)
    assert len(observed(evs)) == 6 and len(kinds(evs, RoundStarted)) == 2 and len(kinds(evs, RoundEnded)) == 2
    snap = feed(evs).snapshot()
    assert snap.cards_counted == 6 and snap.running_count == 5 and snap.status is CountStatus.VALID


def test_camera_pan_mid_round_does_not_recount_the_cards():
    import cv2
    mid = TableVisualState(dealer=["5h", None], seats={2: [HandVisual(["6c", "4d"])], 5: [HandVisual(["3s", "2h"])]})
    opts = preset("clean", seed=1)
    shift = np.float32([[1, 0, 60], [0, 1, 25]])
    panned = [cv2.warpAffine(render_table(mid, opts, frame_index=50 + i), shift, (1600, 900),
                             borderMode=cv2.BORDER_REPLICATE) for i in range(6)]
    _, c, evs = run_states([(TableVisualState(), 3), (mid, 6)] + [(f, 1) for f in panned]
                           + [(mid, 6), (TableVisualState(), 6)])
    assert len(observed(evs)) == 6, "each card reported once"
    snap = c.snapshot()
    assert snap.cards_counted == 5 and snap.running_count == 5
    # the pan is registered: only the empty seat 7 is cut off, after the dealer got his card - it can
    # receive no card this round, so the count stays valid (it was invalidated before the F4 fix)
    assert snap.status is CountStatus.VALID


def test_view_check_tells_empty_table_from_no_table():
    layout = default_layout()
    opts = preset("heavy", seed=4)
    check = TableViewCheck(layout)
    pipe = VisionPipeline("v", layout=layout, use_tesseract=False)
    empty = render_table(TableVisualState(), opts, frame_index=0)
    assert check.check(empty, []) is True  # no reference yet: only blank frames are rejected
    assert check.check(np.zeros_like(empty), []) is False
    with_cards = render_table(TableVisualState(dealer=["5h", "9c"], seats={3: [HandVisual(["6c", "Kd"])]}), opts, frame_index=1)
    assert check.check(with_cards, pipe.detector.detect(with_cards, layout.roi_rects_px(1600, 900), layout.card_height_px(900)))
    assert check.has_reference
    for i, st in enumerate([TableVisualState(), TableVisualState(chips=(1, 2, 3, 4, 5, 6, 7)),
                            TableVisualState(banner="SHUFFLING"), TableVisualState(cut_card=True)]):
        assert check.check(render_table(st, opts, frame_index=10 + i), []) is True
    other_scene = np.full_like(empty, (40, 60, 150))  # e.g. a close-up of the dealer: no felt
    other_scene[::7] = 200
    assert check.check(other_scene, []) is False
    grey = np.full_like(empty, 128)  # buffering screen
    assert check.check(grey, []) is False


def test_synthetic_session_has_no_false_capture_gaps():
    session = generate_session(seed=11, n_rounds=3, seats=(1, 4, 7), burn="face_up", frames_per_step=3, clear_frames=4)
    ev = evaluate_session(session, preset("medium", seed=11), use_tesseract=False)
    assert not kinds(ev.events, ConnectionLost, ConnectionRestored)
    assert ev.exact and ev.snapshot.status is CountStatus.VALID


# ------------------------------------------------------------------ vision#1: neighbouring seat merge
def test_fanned_hand_reaching_neighbour_seat_does_not_recount_its_cards():
    s3 = ["2c", "3d", "2h", "Ac", "3s", "2d", "Ad"]
    steps = [(TableVisualState(), 3)]
    for n in range(2, 8):
        steps.append((TableVisualState(dealer=["9h"], seats={3: [HandVisual(s3[:n])], 4: [HandVisual(["Kc", "9d"])]}), 5))
    steps.append((TableVisualState(), 6))
    _, c, evs = run_states(steps)
    obs = observed(evs)
    assert sorted((str(o.seat), o.rank) for o in obs if o.rank in ("K", "9")) == [("4", "9"), ("4", "K"), ("dealer", "9")]
    truth = ["9"] + [x[0] for x in s3] + ["K", "9"]
    snap = c.snapshot()
    assert snap.cards_counted == len(truth) and snap.running_count == hilo_running_count(truth)
    assert snap.status is CountStatus.VALID


def test_card_regrouped_into_other_seat_keeps_its_track():
    tr = make()
    clk = Clock()
    x4, y4 = seat_xy(4)
    evs = clk.run(tr, [[det(x4, y4, "K"), det(x4 + 32, y4, "9")]] * 5)
    assert len(observed(evs)) == 2
    # seat 3 hits until its fan ends right at seat 4's first card: the layout then groups both hands
    # together (and gives the group to seat 3)
    ranks = ["2", "3", "2", "A", "3", "2", "A", "3"]
    fan = [det(470 + 32 * i, y4, r) for i, r in enumerate(ranks)]
    assert 752 - (fan[-1].bbox[0] + W) <= default_layout().hand_gap_rel * W
    merged = default_layout().assign(fan + [det(x4, y4, "K")], SHAPE)
    assert {a.seat for a in merged} == {3}
    evs2 = []
    for n in range(2, len(fan) + 1):
        evs2 += clk.run(tr, [fan[:n] + [det(x4, y4, "K"), det(x4 + 32, y4, "9")]] * 4)
    obs = observed(evs2)
    assert sorted(o.rank for o in obs) == sorted(ranks)
    assert {o.seat for o in obs} == {3}


# ------------------------------------------------------------------ vision#2: tight fans
@pytest.mark.parametrize("fan", [0.33, 0.30])
def test_tightly_fanned_cards_are_all_reported(fan):
    s3 = ["2c", "3d", "5h", "4c"]
    steps = [(TableVisualState(), 3)] + [
        (TableVisualState(dealer=["9h"], seats={3: [HandVisual(s3[:n])]}), 5) for n in range(2, 5)
    ] + [(TableVisualState(), 6)]
    _, c, evs = run_states(steps, fan_dx=fan)
    assert [o.rank for o in observed(evs) if o.seat == 3] == ["2", "3", "5", "4"]
    snap = c.snapshot()
    assert snap.running_count == 4 and snap.status is CountStatus.VALID


def test_confident_different_card_next_to_reported_card_is_kept():
    tr = make()
    clk = Clock()
    x, y = seat_xy(3)
    off = 0.3 * W
    evs = clk.run(tr, [[det(x, y, "2")]] * 4 + [[det(x, y, "2"), det(x + off, y, "3", conf=0.9)]] * 5)
    assert [o.rank for o in observed(evs)] == ["2", "3"]


def test_same_value_tight_fan_is_two_cards_without_measured_fan_offset():
    # two simultaneous distinct detections are two cards, even of the same value and without a measured
    # fan offset (layout.fan_offset_rel defaults to None and nothing sets it)
    x, y = seat_xy(3)
    off = 0.3 * W
    frames = [[det(x, y, "5")]] * 4 + [[det(x, y, "5"), det(x + off, y, "5")]] * 5
    assert default_layout().fan_offset_rel is None
    assert [o.rank for o in observed(Clock().run(make(), frames))] == ["5", "5"]
    layout = default_layout()
    layout.fan_offset_rel = 0.3
    assert TableLayout.from_json(layout.to_json()).fan_offset_rel == 0.3
    assert [o.rank for o in observed(Clock().run(make(layout), frames))] == ["5", "5"]


def test_same_value_card_placed_while_first_is_undetected_is_still_reported():
    # the second ten lands while the first is not detected (dealer's hand): its first detection is taken
    # for the first card, but as soon as both are seen together the second card is a card of its own
    x, y = seat_xy(3)
    off = 0.3 * W
    frames = [[det(x, y, "K")]] * 4 + [[det(x + off, y, "T")]] + [[det(x, y, "K"), det(x + off, y, "T")]] * 5
    frames += [[]] * 4
    evs = Clock().run(make(), frames)
    assert sorted(o.rank for o in observed(evs)) == ["K", "T"]
    snap = feed(evs).snapshot()
    assert snap.cards_counted == 2 and snap.running_count == -2 and snap.status is CountStatus.VALID


def test_stray_duplicate_never_seen_together_is_still_merged():
    # a misplaced detection of the reported card (never detected together with it) is the same card
    x, y = seat_xy(3)
    off = 0.3 * W
    frames = [[det(x, y, "5")]] * 4 + ([[det(x + off, y, "5")]] + [[det(x, y, "5")]] * 2) * 3 + [[]] * 4
    evs = Clock().run(make(), frames)
    assert [o.rank for o in observed(evs)] == ["5"]
    assert not kinds(evs, CardMissed, ConnectionLost)


def test_unreadable_same_value_neighbour_seen_together_is_missed_not_dropped():
    # a distinct detection next to a reported card that is never read stably: invalidate, never drop
    x, y = seat_xy(3)
    off = 0.3 * W
    frames = [[det(x, y, "5")]] * 4 + [[det(x, y, "5"), det(x + off, y, None, conf=0.1)]] * 5 + [[]] * 4
    evs = Clock().run(make(), frames)
    assert [o.rank for o in observed(evs)] == ["5"]
    assert len(kinds(evs, CardMissed)) == 1
    assert feed(evs).snapshot().status is CountStatus.INVALID


@pytest.mark.parametrize("s3", [["2c", "2d", "2h", "2s"], ["5c", "5d", "6h", "6c"]])
@pytest.mark.parametrize("fan,noise,seed", [(0.30, "clean", 1), (0.28, "heavy", 1), (0.28, "heavy", 2)])
def test_tight_fan_of_same_values_is_counted_or_invalidated(s3, fan, noise, seed):
    # vision#2 residual: same-value cards fanned at 0.28 - 0.30 card widths, default layout (no fan offset):
    # counted exactly - or invalidated, never VALID with a wrong count (at 0.30 on a clean image: counted).
    # (The hand must be one blackjack allows: four ten-value cards - a hit after a bust - invalidate.)
    steps = [(TableVisualState(), 3)] + [
        (TableVisualState(dealer=["9h"], seats={3: [HandVisual(s3[:n])]}), 5) for n in range(2, 5)
    ] + [(TableVisualState(), 6)]
    _, c, evs = run_states(steps, noise=noise, seed=seed, fan_dx=fan)
    truth = ["9"] + [x[0] for x in s3]
    snap = c.snapshot()
    if noise == "clean":
        assert snap.status is CountStatus.VALID
    if snap.status is CountStatus.VALID:
        assert snap.cards_counted == len(truth) and snap.running_count == hilo_running_count(truth)


# ------------------------------------------------------------------ vision#3: burn card reappearing
def test_burn_card_reappearing_after_long_dropout_is_not_recounted():
    tr = make()
    clk = Clock()
    bx, by = BURN
    evs = clk.run(tr, [[det(bx, by, "5")]] * 6 + [[]] * 12 + [[det(bx, by, "5")]] * 6)
    assert [(o.seat, o.position, o.rank) for o in observed(evs)] == [("burn", 0, "5")]
    snap = feed(evs).snapshot()
    assert snap.cards_counted == 1 and snap.running_count == 1


def test_forget_burn_cards_restarts_burn_positions():
    tr = make()
    clk = Clock()
    bx, by = BURN
    evs = clk.run(tr, [[det(bx, by, "5")]] * 4)
    tr.forget_burn_cards()
    # a false new-shoe signal: the same burn card is reported again - on its old slot, so the core
    # de-duplicates it instead of counting it twice
    evs += clk.run(tr, [[det(bx, by, "5")]] * 4)
    assert [(o.position, o.rank) for o in observed(evs)] == [(0, "5"), (0, "5")]
    snap = feed(evs).snapshot()
    assert snap.cards_counted == 1 and snap.duplicates_suppressed == 1


# ------------------------------------------------------------------ vision#4: stale unresolved tracks
def test_stale_unread_card_is_reported_missed_not_dropped():
    tr = make()
    clk = Clock()
    x2, y2 = seat_xy(2)
    x5, y5 = seat_xy(5)
    known = [det(x2, y2, "6"), det(x2 + 32, y2, "4")]
    evs = clk.run(tr, [known + [det(x5, y5, None, conf=0.1)]] * 5 + [known] * 45 + [[]] * 5)
    missed = kinds(evs, CardMissed)
    assert [(m.seat, m.position) for m in missed] == [(5, 0)]
    assert feed(evs).snapshot().status is CountStatus.INVALID


def test_stale_face_down_card_is_reported_face_down():
    tr = make()
    clk = Clock()
    x2, y2 = seat_xy(2)
    x5, y5 = seat_xy(5)
    known = [det(x2, y2, "6"), det(x2 + 32, y2, "4")]
    # seen face down twice (not long enough to be reported), then hidden for longer than stale_after
    evs = clk.run(tr, [known + [det(x5, y5, None, conf=0.9, face_up=False)]] * 2 + [known] * 45)
    down = [o for o in observed(evs) if o.seat == 5]
    assert len(down) == 1 and down[0].rank is None
    assert not kinds(evs, CardMissed)


def test_stale_occluded_index_card_with_pipeline():
    base = dict(dealer=["5h"], seats={2: [HandVisual(["6c", "4d"])], 5: [HandVisual(["Kd"])]})
    idx_cov = TableVisualState(**base, occlusions=[Occlusion(target=(5, 0, 0), part="index")])
    gone = TableVisualState(dealer=["5h"], seats={2: [HandVisual(["6c", "4d"])]})
    _, c, evs = run_states([(TableVisualState(), 3), (idx_cov, 5), (gone, 41), (TableVisualState(), 6)])
    assert [(m.seat, m.position) for m in kinds(evs, CardMissed)] == [(5, 0)]
    assert c.snapshot().status is CountStatus.INVALID


# ------------------------------------------------------------------ vision#5: screenshot failures
class _FailingSource(PlaywrightFrameSource):
    def __init__(self, pattern, **kw) -> None:
        super().__init__("http://127.0.0.1:1/", fps=1000, **kw)
        self.pattern = pattern
        self.calls = 0

    async def start(self) -> None:
        self._page = object()

    async def capture(self) -> np.ndarray:
        self.calls += 1
        if self.pattern(self.calls):
            raise RuntimeError("Target page, context or browser has been closed")
        self.frames_captured += 1
        return np.zeros((10, 10, 3), np.uint8)


async def _collect(src: PlaywrightFrameSource, n: int) -> int:
    got = 0
    async for _ts, _f in src.frames(max_frames=n):
        got += 1
    return got


def test_repeated_screenshot_failures_raise():
    src = _FailingSource(lambda k: 2 <= k <= 61)
    with pytest.raises(ScreenSourceUnavailable):
        asyncio.run(_collect(src, 3))
    assert src.calls == 4 and src.consecutive_errors == 3


def test_isolated_screenshot_failures_are_tolerated():
    src = _FailingSource(lambda k: k % 2 == 0)
    assert asyncio.run(_collect(src, 5)) == 5
    assert src.capture_errors == 4


def test_failure_gap_bound_raises_on_a_slow_source():
    src = _FailingSource(lambda k: k >= 2, max_consecutive_failures=100, max_failure_gap_s=0.05)

    async def main() -> None:
        async for _ts, _f in src.frames(max_frames=5):
            await asyncio.sleep(0.06)  # consumer / capture slower than the gap bound

    with pytest.raises(ScreenSourceUnavailable):
        asyncio.run(main())


# ------------------------------------------------------------------ vision#6: quick next round
def test_cards_reappearing_after_short_blank_invalidate():
    # r2: next round dealt onto the same spots with the same values after only 2 empty frames
    r1 = TableVisualState(dealer=["5h", "9c"], seats={2: [HandVisual(["6c", "Kd"])]})
    r2 = TableVisualState(dealer=["5s", "9d"], seats={2: [HandVisual(["6h", "Qs"])]})
    _, c, evs = run_states([(TableVisualState(), 3), (r1, 6), (TableVisualState(), 2), (r2, 6), (TableVisualState(), 6)])
    assert kinds(evs, ConnectionLost) and kinds(evs, ConnectionRestored)
    assert c.snapshot().status is CountStatus.INVALID


def test_single_empty_frame_flicker_is_tolerated():
    tr = make()
    clk = Clock()
    x2, y2 = seat_xy(2)
    cards = [det(x2, y2, "6"), det(x2 + 32, y2, "4")]
    evs = clk.run(tr, [cards] * 5 + [[]] + [cards] * 5 + [[]] * 4)
    assert not kinds(evs, ConnectionLost)
    assert feed(evs).snapshot().status is CountStatus.VALID


# ------------------------------------------------------------------ vision#7: revealed hole card cleared early
def test_hole_card_revealed_briefly_then_cleared_is_missed():
    down = TableVisualState(dealer=["5h", None], seats={2: [HandVisual(["6c", "Kd"])]})
    up = TableVisualState(dealer=["5h", "Ac"], seats={2: [HandVisual(["6c", "Kd"])]})
    _, c, evs = run_states([(TableVisualState(), 3), (down, 6), (up, 2), (TableVisualState(), 6)])
    assert [(m.seat, m.position) for m in kinds(evs, CardMissed)] == [("dealer", 1)]
    snap = c.snapshot()
    assert snap.cards_missed == 1 and snap.cards_unseen == 0 and snap.status is CountStatus.INVALID


def test_hole_card_with_one_noisy_frame_stays_unseen():
    tr = make()
    clk = Clock()
    dx, dy = DEALER
    up = det(dx, dy, "9")
    hole = det(dx + 40, dy, None, conf=0.95, face_up=False)
    noisy = det(dx + 40, dy, None, conf=0.1)  # back texture lost in noise for one frame
    evs = clk.run(tr, [[up, hole]] * 6 + [[up, noisy]] + [[]] * 4)
    assert not kinds(evs, CardMissed)
    snap = feed(evs).snapshot()
    assert snap.cards_unseen == 1 and snap.status is CountStatus.VALID
