"""End-to-end tests: synthetic frames -> VisionPipeline -> core ShoeTracker.

Every test compares what the core tracker ends up with (card log, running count,
status) against the ground truth of the synthetic session: the card list must be
identical, with zero duplicates, and anything the pipeline cannot read must surface
as ``CardMissed`` (count invalidated) rather than a guess.
"""

from __future__ import annotations

import numpy as np
import pytest

from bjradar.core.events import CardMissed, CardObserved, EventSource, HandSplit, RoundEnded, RoundStarted
from bjradar.core.shoe import CountStatus, ShoeTracker
from bjradar.recognition import VisionPipeline, benchmark, default_layout
from bjradar.recognition.evaluate import SessionEvaluation, default_rules, evaluate_session
from bjradar.recognition.synth import (
    HandVisual,
    Occlusion,
    TableVisualState,
    generate_session,
    hilo_running_count,
    preset,
    render_table,
)


def _assert_exact(ev: SessionEvaluation) -> None:
    snap = ev.snapshot
    detail = (f"wrong={ev.wrong} missing={ev.missing} extra={ev.extra} missed={ev.missed} "
              f"dups={ev.duplicate_slots} issues={snap.issues}")
    assert ev.duplicate_slots == [], detail
    assert ev.exact, detail
    assert snap.running_count == ev.expected_running_count, detail
    assert snap.status == CountStatus.VALID, detail


def _run_states(steps: list[tuple[TableVisualState, int]], noise: str = "medium", seed: int = 0):
    pipe = VisionPipeline("hand-made", use_tesseract=False)
    core = ShoeTracker("hand-made", default_rules(), joined_at_shoe_start=True)
    opts = preset(noise, seed=seed)
    events = []
    i = 0
    for state, n in steps:
        for _ in range(n):
            for e in pipe.process_frame(render_table(state, opts, frame_index=i), i * 0.5):
                core.apply(e)
                events.append(e)
            i += 1
    return pipe, core, events


# Two seats: seat 3 gets a pair of eights (split), seat 5 gets 5+4 = 9 against a dealer 6 (double),
# dealer has a hole card (6 + K = 16 -> draws). The first forced card is the burn card.
SPLIT_DOUBLE_CARDS = ["3s", "8c", "5d", "6h", "8d", "4s", "Kc"]


def test_session_with_split_double_hole_card_and_visible_burn():
    session = generate_session(seed=11, n_rounds=2, seats=(3, 5), forced_cards=SPLIT_DOUBLE_CARDS,
                               burn="face_up", frames_per_step=3, clear_frames=4)
    roles = {t.role for t in session.truth}
    assert {"split_draw", "double", "hole", "burn"} <= roles
    ev = evaluate_session(session, preset("medium", seed=11))
    _assert_exact(ev)
    # the split was reported to the core, every card event comes from the vision source
    assert any(isinstance(e, HandSplit) for e in ev.events)
    obs = [e for e in ev.events if isinstance(e, CardObserved)]
    assert obs and all(e.source == EventSource.VISION for e in obs)
    # the hole card was first reported face down, then revealed in the same slot
    first_round = next(e.round_id for e in ev.events if isinstance(e, RoundStarted))
    hole = [e for e in obs if e.seat == "dealer" and e.position == 1 and e.round_id == first_round]
    assert len(hole) == 2
    assert hole[0].face_up is False and hole[0].rank is None
    assert hole[1].face_up and hole[1].rank is not None
    # rounds: started and ended once each
    assert sum(isinstance(e, RoundStarted) for e in ev.events) == 2
    assert sum(isinstance(e, RoundEnded) for e in ev.events) == 2
    assert ev.expected_running_count == hilo_running_count(session.exposed_ranks())


def test_session_with_face_down_burn_and_no_hole_card():
    session = generate_session(seed=4, n_rounds=2, seats=(1, 7), burn="face_down", hole_card=False,
                               frames_per_step=3, clear_frames=4)
    ev = evaluate_session(session, preset("clean", seed=4))
    _assert_exact(ev)
    burn = [e for e in ev.events if isinstance(e, CardObserved) and e.seat == "burn"]
    assert len(burn) == 1 and burn[0].rank is None and burn[0].face_up is False
    assert ev.snapshot.cards_unseen == 1


def test_shoe_change_session_counts_only_the_new_shoe():
    session = generate_session(seed=6, n_rounds=2, seats=(2, 4), burn="face_up", shoe_change_after=1,
                               frames_per_step=3, clear_frames=4)
    ev = evaluate_session(session, preset("medium", seed=6), use_tesseract=False)
    assert ev.snapshot.shoe_number >= 2
    _assert_exact(ev)
    assert ev.expected_running_count == hilo_running_count(session.exposed_ranks(shoe=session.shoe_changes))


def test_occluded_card_index_is_reported_missed_not_guessed():
    occ = [Occlusion(target=(4, 0, 1), part="index")]
    seat = lambda cards: {4: [HandVisual(cards)]}  # noqa: E731
    steps = [
        (TableVisualState(), 4),
        (TableVisualState(seats=seat(["9h"])), 4),
        (TableVisualState(seats=seat(["9h"]), dealer=["5c"]), 4),
        (TableVisualState(seats=seat(["9h", "Kd"]), dealer=["5c"], occlusions=occ), 4),
        (TableVisualState(seats=seat(["9h", "Kd"]), dealer=["5c", None], occlusions=occ), 6),
        (TableVisualState(seats=seat(["9h", "Kd"]), dealer=["5c", "6d"], occlusions=occ), 5),
        (TableVisualState(seats=seat(["9h", "Kd"]), dealer=["5c", "6d", "2s"], occlusions=occ), 5),
        (TableVisualState(), 6),
    ]
    _, core, events = _run_states(steps)
    missed = [e for e in events if isinstance(e, CardMissed)]
    assert [(e.seat, e.hand, e.position) for e in missed] == [(4, 0, 1)]
    # never a guess for the occluded slot
    assert not any(isinstance(e, CardObserved) and e.seat == 4 and e.position == 1 for e in events)
    snap = core.snapshot()
    assert snap.status == CountStatus.INVALID
    assert snap.cards_missed == 1
    # the visible cards were still counted correctly: 9 (0), 5 (+1), 6 (+1), 2 (+1)
    assert snap.running_count == 3
    ranks = sorted(c["rank"] for c in core.card_history() if c["state"] == "counted")
    assert ranks == sorted(["9", "5", "6", "2"])


def test_unrevealed_hole_card_stays_unseen():
    # dealer's hole card is collected face down (e.g. everybody busted): it must never be counted
    seat = {2: [HandVisual(["Kh", "6c", "9d"])]}
    steps = [
        (TableVisualState(), 4),
        (TableVisualState(seats={2: [HandVisual(["Kh"])]}), 4),
        (TableVisualState(seats={2: [HandVisual(["Kh"])]}, dealer=["Ah"]), 4),
        (TableVisualState(seats={2: [HandVisual(["Kh", "6c"])]}, dealer=["Ah"]), 4),
        (TableVisualState(seats={2: [HandVisual(["Kh", "6c"])]}, dealer=["Ah", None]), 5),
        (TableVisualState(seats=seat, dealer=["Ah", None]), 6),
        (TableVisualState(), 6),
    ]
    _, core, events = _run_states(steps, noise="medium", seed=2)
    assert not any(isinstance(e, CardMissed) for e in events)
    snap = core.snapshot()
    assert snap.status == CountStatus.VALID
    # K (-1), A (-1), 6 (+1), 9 (0)
    assert snap.running_count == -1
    hole = [c for c in core.card_history() if c["seat"] == "dealer" and c["position"] == 1]
    assert len(hole) == 1 and hole[0]["rank"] is None and hole[0]["state"] == "unseen"


def test_pipeline_validates_input_and_reports_stats():
    pipe = VisionPipeline("stats", use_tesseract=False)
    with pytest.raises(ValueError):
        pipe.process_frame(np.zeros((90, 160), np.uint8), 0.0)
    session = generate_session(seed=2, n_rounds=1, seats=(4,), frames_per_step=2, clear_frames=3, burn=None)
    opts = preset("medium", seed=2)
    n = 0
    for idx, state in session.frames():
        pipe.process_frame(render_table(state, opts, frame_index=idx), idx * 0.5)
        n += 1
    st = pipe.stats
    assert st.frames == n
    assert st.fps > 0 and st.ms_per_frame > 0 and st.ms_per_frame_p95 >= st.ms_per_frame * 0.5
    assert st.cards_reported == len(session.exposed_ranks())  # one per card slot (hole card included)
    assert st.cards_missed == 0
    assert st.last_ts == pytest.approx((n - 1) * 0.5)
    d = st.to_dict()
    assert d["frames"] == n and "banner_engine" in d
    # custom layout object is used as given
    assert VisionPipeline("x", layout=default_layout(), use_tesseract=False).layout.seats


def test_benchmark_smoke():
    res = benchmark(n_frames=12, banners=False)
    assert set(res) >= {"fps", "ms_per_frame", "ms_p95", "n_frames", "frame_size", "detections_per_frame"}
    assert res["n_frames"] == 12 and res["fps"] > 0 and res["frame_size"] == [1600, 900]
    assert res["detections_per_frame"] > 0
    with pytest.raises(ValueError):
        benchmark(n_frames=0)


@pytest.mark.slow
@pytest.mark.parametrize("noise", ["clean", "medium", "heavy"])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_long_sessions_exact(noise, seed):
    burn = ["face_up", "face_down", None][seed % 3]
    seats = [(1, 3, 4, 6), (2, 4, 5, 7), (1, 2, 3, 4, 5, 6, 7)][seed % 3]
    session = generate_session(seed=100 + seed, n_rounds=4, seats=seats, burn=burn, chips=seed % 2 == 0,
                               shoe_change_after=2 if seed == 1 else None)
    ev = evaluate_session(session, preset(noise, seed=seed))
    _assert_exact(ev)
