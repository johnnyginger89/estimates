"""Tests for the synthetic table renderer and scripted sessions (bjradar.recognition.synth)."""

from __future__ import annotations

from collections import Counter

import numpy as np
import pytest

from bjradar.core.cards import RANKS
from bjradar.recognition.layout import default_layout
from bjradar.recognition.synth import (
    NOISE_PRESETS,
    STYLES,
    HandVisual,
    Occlusion,
    RenderOptions,
    TableVisualState,
    generate_session,
    hilo_running_count,
    preset,
    random_table_state,
    render_card,
    render_table,
    write_html_player,
)


def test_render_card_shapes_and_cache():
    for style in STYLES:
        img, alpha = render_card("Qh", 64, style)
        assert img.shape == (90, 64, 3) and alpha.shape == (90, 64)
        assert alpha.max() == pytest.approx(1.0) and alpha[0, 0] < 0.5  # rounded corner
    back, _ = render_card(None, 64)
    face, _ = render_card("2c", 64)
    assert not np.array_equal(back, face)
    assert render_card("Qh", 64)[0] is render_card("Qh", 64)[0]


def test_render_is_deterministic_and_noise_varies_per_frame():
    st = TableVisualState(dealer=["Ah", None], seats={2: [["Tc", "5d"]]}, banner="NEW SHOE")
    a = render_table(st, preset("medium", seed=3), frame_index=7)
    b = render_table(st, preset("medium", seed=3), frame_index=7)
    c = render_table(st, preset("medium", seed=3), frame_index=8)
    assert a.shape == (900, 1600, 3) and a.dtype == np.uint8
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_render_options_size_and_layout_scaling():
    st = TableVisualState(seats={4: [["9s", "9h"]]})
    rf = render_table(st, RenderOptions(width=1280, height=720, noise_sigma=0, jpeg_quality=100),
                      with_annotations=True)
    assert rf.image.shape == (720, 1280, 3)
    # card height = 10 % of the frame height (default layout); width rounded to whole pixels
    assert all(a.size[1] == pytest.approx(72.0, abs=3) and a.size[1] / a.size[0] == pytest.approx(1.4, abs=0.05)
               for a in rf.annotations)


def test_annotations_describe_every_card():
    st = TableVisualState(
        dealer=["Kh", None, "4c"],
        seats={1: [["8s", "8d"]], 3: [HandVisual(["5h", "6c", "Td"], doubled=True)], 5: [["Ah"], ["Ad", "3s"]]},
        burn=["2c", None],
        occlusions=[Occlusion(target=(5, 1, 1))],
    )
    rf = render_table(st, preset("clean"), with_annotations=True)
    keys = Counter((a.region, a.seat, a.hand, a.position) for a in rf.annotations)
    assert len(rf.annotations) == 3 + 2 + 3 + 3 + 2
    assert max(keys.values()) == 1
    doubled = [a for a in rf.annotations if a.landscape]
    assert len(doubled) == 1 and doubled[0].rank == "T"
    down = [a for a in rf.annotations if not a.face_up]
    assert {(a.region, a.position) for a in down} == {("dealer", 1), ("burn", 1)}
    occluded = [a for a in rf.annotations if a.occluded]
    assert [(a.seat, a.hand, a.position) for a in occluded] == [(5, 1, 1)]
    H, W = rf.image.shape[:2]
    lay = default_layout()
    for a in rf.annotations:
        assert 0 <= a.center[0] < W and 0 <= a.center[1] < H
        reg = lay.region_of(a.center[0], a.center[1], W, H)
        assert reg is not None and reg[0] == a.region


def test_state_helpers():
    st = TableVisualState(dealer=["Ah"], seats={2: [["Tc", "5d"]]}, occlusions=[Occlusion(target=("dealer", 0, 0))])
    cp = st.copy()
    cp.seats[2][0].cards.append("9h")
    assert st.hands(2)[0].cards == ["Tc", "5d"]
    d = st.to_dict()
    assert d["seats"]["2"][0]["cards"] == ["Tc", "5d"] and d["occlusions"][0]["target"] == ["dealer", 0, 0]
    assert TableVisualState().is_empty() and not st.is_empty()


def test_presets():
    assert set(NOISE_PRESETS) == {"clean", "medium", "heavy"}
    assert preset("heavy", seed=5).seed == 5
    assert preset("heavy").noise_sigma > preset("medium").noise_sigma > preset("clean").noise_sigma
    with pytest.raises(KeyError):
        preset("extreme")


def test_hilo_helper():
    assert hilo_running_count(["2", "3", "4", "5", "6", "7", "8", "9", "T", "J", "Q", "K", "A", None]) == 0
    assert hilo_running_count(["2", "2", "K"]) == 1


def test_session_truth_is_consistent():
    s = generate_session(seed=5, n_rounds=6, seats=(1, 2, 3, 4, 5, 6, 7), burn="face_down")
    ranks = [c.rank for c in s.truth]
    exposed = s.exposed_ranks()
    assert len(exposed) == len([r for r in ranks if r is not None])
    assert all(r in RANKS for r in exposed)
    # identities are unique
    keys = Counter((c.round_index, str(c.seat), c.hand, c.position) for c in s.truth)
    assert max(keys.values()) == 1
    assert s.truth[0].seat == "burn" and s.truth[0].rank is None
    # every round has a dealer up card and two cards per seat (before splits)
    for r in range(6):
        cards = [c for c in s.truth if c.round_index == r]
        assert any(c.seat == "dealer" and c.position == 0 for c in cards)
        for seat in range(1, 8):
            assert sum(1 for c in cards if c.seat == seat) >= 2
    # frames: empty table at start and between rounds
    assert s.steps[0].state.is_empty()
    assert s.n_frames == sum(st.frames for st in s.steps)


def test_session_covers_splits_doubles_and_hole_reveal():
    found = Counter()
    for seed in range(12):
        s = generate_session(seed=seed, n_rounds=5, seats=(2, 3, 4, 5, 6))
        found["split"] += sum(1 for c in s.truth if c.hand > 0)
        found["double"] += sum(1 for c in s.truth if c.role == "double")
        found["hole"] += sum(1 for c in s.truth if c.role == "hole" and c.rank is not None)
        notes = {st.note for st in s.steps}
        assert "hole revealed" in notes
    assert found["split"] > 0 and found["double"] > 0 and found["hole"] == 12 * 5


def test_forced_cards_and_split_truth_follow_core_semantics():
    # seat 3 gets a pair of 8s -> split; the moved 8 becomes (hand 1, position 0)
    s = generate_session(seed=1, n_rounds=1, seats=(3,), forced_cards=["4c", "8s", "Kd", "8h", "7c"],
                         burn="face_up")
    seat3 = sorted((c.hand, c.position, c.rank) for c in s.truth if c.seat == 3)
    assert (0, 0, "8") in seat3 and (1, 0, "8") in seat3
    assert any(h == 0 and p == 1 and r != "8" for h, p, r in seat3)
    assert any(h == 1 and p == 1 for h, p, _ in seat3)


def test_shoe_change_session():
    s = generate_session(seed=2, n_rounds=3, shoe_change_after=1)
    assert s.shoe_changes == 1
    assert {st.state.banner for st in s.steps if st.state.banner} == {"SHUFFLING", "NEW SHOE"}
    assert {c.shoe for c in s.truth} == {0, 1}
    burns = [c for c in s.truth if c.seat == "burn"]
    # burn slots are per shoe (the core keys slots by shoe; the tracker restarts burn positions on a new shoe)
    assert [c.shoe for c in burns] == [0, 1] and [c.position for c in burns] == [0, 0]
    assert len(s.exposed_ranks(1)) < len(s.exposed_ranks())


def test_random_table_state_is_deterministic():
    a = random_table_state(42)
    b = random_table_state(42)
    assert a.to_dict() == b.to_dict()
    assert 1 <= len(a.seats) <= 7 and 1 <= len(a.dealer) <= 4


def test_html_player(tmp_path):
    frames = [render_table(TableVisualState(seats={1: [["Ah"]]}), preset("clean"), frame_index=i) for i in range(3)]
    page = write_html_player(frames, tmp_path, frame_ms=[100, 200, 300])
    html = page.read_text()
    assert page.name == "index.html" and 'id="table"' in html and "SIMULATED" in html
    assert "window.playerState" in html
    assert sorted(p.name for p in tmp_path.glob("frame_*.png")) == ["frame_0000.png", "frame_0001.png", "frame_0002.png"]
    with pytest.raises(ValueError):
        write_html_player(frames, tmp_path / "x", frame_ms=[1, 2])
