"""SIMULATED Pragmatic-style test bed (bjradar.recognition.pragmatic_synth) and the two Pragmatic profiles.

Nothing here touches a real Pragmatic Play stream: these tests check the synthetic renderer's
determinism, the internal consistency of its ground truth, and that the profiles load / validate.
"""

from __future__ import annotations

import json
import shutil
from collections import Counter

import numpy as np
import pytest

from bjradar.core.cards import hand_total, rank_index
from bjradar.core.rules import HoleCardRule, ShuffleMethod
from bjradar.recognition.desktop_fake import PragmaticStyleWindow, SyntheticScreen, default_fake_screen
from bjradar.recognition.digital_layout import DigitalLayout, DigitalLayoutError
from bjradar.recognition.pragmatic_synth import (
    PPRender,
    PPScript,
    badge_label,
    frame_truth,
    generate_pp_session,
    hilo_value,
    iter_pp_frames,
    pp_layout,
    pp_rules,
    render_pp_frame,
    render_pp_recording,
)
from bjradar.recognition.profiles import ProfileError, builtin_profiles_dir, list_profiles, load_profile, resolve_profile

PROFILES = {"x": "pragmatic-blackjack-x", "one": "pragmatic-one-blackjack"}


@pytest.fixture(scope="module")
def sessions():
    return {(v, seed): generate_pp_session(v, seed=seed, n_rounds=12) for v in ("x", "one") for seed in (1, 2, 3)}


# ============================================================================ badge text conventions
def test_badge_label_conventions():
    assert badge_label([1, 6]).text == "7/17" and badge_label([1, 6]).soft
    assert badge_label([1, 10]).text == "BJ" and badge_label([1, 10]).kind == "blackjack"
    assert badge_label([1, 10], natural_allowed=False).text == "21"  # split hand: not a natural
    assert badge_label([1, 5, 5]).text == "21"  # soft 21 is shown as 21
    assert badge_label([10, 6, 8]).text == "24" and badge_label([10, 6, 8]).kind == "bust"
    assert badge_label([10, 6, 8], bust_style="BUST").text == "BUST"
    assert badge_label([1, 1]).text == "2/12"
    assert badge_label([1]).text == "1/11"
    assert badge_label([1, 6, 10]).text == "17" and not badge_label([1, 6, 10]).soft
    assert [hilo_value(v) for v in range(1, 11)] == [-1, 1, 1, 1, 1, 1, 0, 0, 0, -1]


# ============================================================================ determinism
@pytest.mark.parametrize("variant", ["x", "one"])
def test_session_and_render_are_deterministic(variant):
    a = generate_pp_session(variant, seed=11, n_rounds=3, script=PPScript(p_popup=0.1, p_dropout=0.02))
    b = generate_pp_session(variant, seed=11, n_rounds=3, script=PPScript(p_popup=0.1, p_dropout=0.02))
    assert [frame_truth(f) for f in a.frames] == [frame_truth(f) for f in b.frames]
    assert [r.to_dict() for r in a.rounds] == [r.to_dict() for r in b.rounds]
    opts = PPRender(width=1280, noise="heavy", seed=11)
    for i in (0, len(a.frames) // 2, len(a.frames) - 1):
        ia, ta = render_pp_frame(a.frames[i], opts, with_truth=True)
        ib, tb = render_pp_frame(b.frames[i], opts, with_truth=True)
        assert np.array_equal(ia, ib) and ta == tb
    c = generate_pp_session(variant, seed=12, n_rounds=3)
    assert [r.to_dict()["cards"] for r in c.rounds] != [r.to_dict()["cards"] for r in a.rounds]


def test_endless_stream_matches_session():
    s = generate_pp_session("x", seed=5, n_rounds=2)
    it = iter_pp_frames("x", seed=5)
    for f in s.frames:
        assert frame_truth(next(it)) == frame_truth(f)


# ============================================================================ ground truth consistency
def _round_hands(r):
    hands: dict = {}
    for c in r.cards:
        hands.setdefault((c["seat"], c["hand"]), {})[c["position"]] = c
    return hands


def test_round_truth_is_legal_and_consistent(sessions):
    for (variant, _), s in sessions.items():
        assert s.rules.decks == 8 and not s.rules.dealer_hits_soft17 and s.rules.blackjack_payout == 1.5
        rc_prev = None
        for r in s.rounds:
            slots = [(c["seat"], c["hand"], c["position"]) for c in r.cards]
            assert len(slots) == len(set(slots))
            assert len({c["shoe_pos"] for c in r.cards}) == len(r.cards)
            hands = _round_hands(r)
            for h in r.hands:
                cards = hands[(h["seat"], h["hand"])]
                assert sorted(cards) == list(range(len(cards)))  # positions 0..n-1
                ranks = [cards[p]["rank"] for p in sorted(cards)]
                assert h["values"] == [rank_index(x) for x in ranks]
                total, soft = hand_total(ranks)
                assert h["total"] == total and h["soft"] == (soft and h["kind"] != "bust")
                assert h["label"] == badge_label(h["values"], natural_allowed=not h["from_split"],
                                                 bust_style="number" if variant == "x" else "BUST").text
                if h["from_split"]:
                    assert h["label"] != "BJ"
            dealer = [hands[("dealer", 0)][p]["rank"] for p in sorted(hands[("dealer", 0)])]
            dt, _ = hand_total(dealer)
            assert r.dealer["total"] == dt
            # S17 / no hole card: the dealer never draws on 17+, and stands on 17+ once it has two cards
            for k in range(3, len(dealer) + 1):
                assert hand_total(dealer[:k - 1])[0] < 17
            assert len(dealer) == 1 or dt >= 17
            for c in r.cards:
                assert c["value"] == rank_index(c["rank"]) and c["hilo"] == hilo_value(c["value"])
            # Hi-Lo bookkeeping: running count moves by exactly the exposed cards of the round
            if r.running_count_before is not None:
                assert r.running_count_after == r.running_count_before + sum(c["hilo"] for c in r.cards)
                if rc_prev is not None and r.shoe == rc_shoe:
                    assert r.running_count_before == rc_prev
            rc_prev, rc_shoe = r.running_count_after, r.shoe
            if variant == "one":
                assert r.seats == [1]
                assert all(len(h["values"]) <= 6 or sum(h["values"]) > 21 for h in r.hands)  # six card charlie


def test_frame_badges_match_visible_cards(sessions):
    for (variant, _), s in sessions.items():
        prev_text: dict = {}
        for f in s.frames:
            t = frame_truth(f)
            assert t["simulated"] is True
            expected = {}
            dealer_up = [c["rank"] for c in t["dealer"] if c["face_up"]]
            if dealer_up:
                expected[("dealer", 0)] = dealer_up
            for seat, hs in t["seats"].items():
                for h in hs:
                    ranks = [c["rank"] for c in h["cards"]]
                    if ranks:
                        expected[("player" if variant == "one" else int(seat), h["hand"])] = ranks
            got = {(b["owner"], b["hand"]): b for b in t["badges"]}
            assert set(got) == set(expected), f.index
            for k, b in got.items():
                total, soft = hand_total(expected[k])
                hard = sum(rank_index(x) for x in expected[k])
                assert b["hard"] == hard and b["total"] == total
                if b["kind"] == "soft":
                    assert soft and b["text"] == f"{hard}/{total}" and total != 21
                elif b["kind"] == "blackjack":
                    assert len(expected[k]) == 2 and total == 21
                elif b["kind"] == "bust":
                    assert hard > 21 and b["text"] == (str(hard) if variant == "x" else "BUST")
                else:
                    assert b["text"] == str(total)
                if b["alpha"] < 1.0 and b["prev_text"] is not None:
                    assert prev_text.get(k) == b["prev_text"], (f.index, k)
            if not t["in_flight"]:
                prev_text = {k: b["text"] for k, b in got.items()}


def test_flight_frames_show_the_hand_before_the_card_lands(sessions):
    s = sessions[("x", 1)]
    n = 0
    for i, f in enumerate(s.frames[:-1]):
        if f.flight is None:
            continue
        n += 1
        t, nxt = frame_truth(f), frame_truth(s.frames[i + 1])
        fl = t["in_flight"]
        assert 0 < fl["progress"] < 1
        if nxt["in_flight"] is None:
            if fl["seat"] == "dealer":
                assert len(nxt["dealer"]) == len(t["dealer"]) + 1
            else:
                count = lambda tt: sum(len(h["cards"]) for h in tt["seats"][str(fl["seat"])])  # noqa: E731
                assert count(nxt) == count(t) + 1
    assert n > 20


def test_shoes_cut_card_and_burn():
    s = generate_pp_session("x", seed=4, n_rounds=8, script=PPScript(cut_decks_left=(7.6, 7.7)))
    assert len(s.shoes) >= 2  # the cut card came out after a few rounds -> shuffle screen + new shoe
    assert all(len(sh.burn) == 1 and sh.burn[0]["seen"] is False for sh in s.shoes if sh.observed_from_start)
    assert any(frame_truth(f)["banner"] == "SHUFFLING" for f in s.frames)
    assert any(frame_truth(f)["banner"] == "NEW SHOE" for f in s.frames)
    assert any(frame_truth(f)["cut_card_out"] for f in s.frames)
    shoes_of_rounds = [r.shoe for r in s.rounds]
    assert shoes_of_rounds == sorted(shoes_of_rounds) and len(set(shoes_of_rounds)) >= 2
    # realistic default: cut card 1.0-1.5 decks from the end of 8 decks
    d = generate_pp_session("x", seed=4, n_rounds=1)
    assert 416 - 78 <= d.shoes[0].cut_after_cards <= 416 - 52


def test_forced_split_soft_and_blackjack_one():
    # ONE (single seat): deal order player, dealer up, player -> 8, 6, 8 = pair of eights vs 6 -> split
    s = generate_pp_session("one", seed=1, n_rounds=1, script=PPScript(forced_cards=("8", "6", "8")))
    r = s.rounds[0]
    assert {(h["seat"], h["hand"]) for h in r.hands} == {(1, 0), (1, 1)} and all(h["from_split"] for h in r.hands)
    two = [f for f in s.frames if len([b for b in frame_truth(f)["badges"] if b["owner"] == "player"]) == 2]
    assert two
    img, t = render_pp_frame(two[-1], PPRender(width=1600, noise="clean"), with_truth=True)
    assert len(t["icons"]["player"]) == 2 and len(t["icons"]["player_boxes"]) == sum(len(g) for g in t["icons"]["player"])
    s = generate_pp_session("one", seed=1, n_rounds=1, script=PPScript(forced_cards=("A", "9", "6")))
    texts = [b["text"] for f in s.frames for b in frame_truth(f)["badges"] if b["owner"] == "player"]
    assert "7/17" in texts
    s = generate_pp_session("one", seed=1, n_rounds=1, script=PPScript(forced_cards=("A", "5", "K")))
    texts = [b["text"] for f in s.frames for b in frame_truth(f)["badges"] if b["owner"] == "player"]
    assert texts[-1] == "BJ"


def test_split_badges_x_two_per_seat():
    found = False
    for seed in range(1, 40):
        s = generate_pp_session("x", seed=seed, n_rounds=3)
        split = [h for r in s.rounds for h in r.hands if h["from_split"]]
        if not split:
            continue
        seat = split[0]["seat"]
        frames = [f for f in s.frames if len([b for b in frame_truth(f)["badges"] if b["owner"] == seat]) == 2]
        assert frames
        img, t = render_pp_frame(frames[-1], PPRender(width=1600, noise="clean"), with_truth=True)
        boxes = [b["bbox"] for b in t["badges"] if b["owner"] == seat]
        assert boxes[0][0] + boxes[0][2] <= boxes[1][0]  # side by side, left hand first
        found = True
        break
    assert found


def test_hidden_hole_card_option():
    s = generate_pp_session("x", seed=2, n_rounds=4, script=PPScript(hole_card=True))
    assert s.rules.hole_card is HoleCardRule.PEEK
    hidden = [f for f in s.frames if any(not c["face_up"] for c in frame_truth(f)["dealer"])]
    assert hidden
    for f in hidden:
        t = frame_truth(f)
        d = [b for b in t["badges"] if b["owner"] == "dealer"][0]
        up = [c["rank"] for c in t["dealer"] if c["face_up"]]
        assert d["total"] == hand_total(up)[0]  # the badge never includes the hidden card
    for r in s.rounds:
        hole = [c for c in r.cards if c["seat"] == "dealer" and c["position"] == 1]
        assert hole and hole[0]["rank"] is not None  # revealed by the end of every round


def test_dropouts_popups_and_viewer_mode():
    s = generate_pp_session("x", seed=3, n_rounds=4, script=PPScript(p_dropout=0.03, p_popup=0.08))
    drops = [f for f in s.frames if f.dropout]
    assert drops
    img = render_pp_frame(drops[0], PPRender(width=1200))
    assert img.std() < 1.0  # a blank frame
    occluded = 0
    for f in s.frames:
        if f.popup and not f.dropout:
            _, t = render_pp_frame(f, PPRender(width=1200, noise="clean"), with_truth=True)
            occluded += sum(b["occluded"] for b in t["badges"])
    assert occluded > 0
    # ONE, viewer auto-stands: the "your hand" row stops at two cards while the shared hand goes on
    incomplete = 0
    for seed in range(1, 6):
        s = generate_pp_session("one", seed=seed, n_rounds=4, script=PPScript(one_hand_mode="viewer_autostand"))
        for f in s.frames:
            t = frame_truth(f)
            if t["icons"]["player"]:
                assert len(t["icons"]["player"][0]) <= 2
            incomplete += not t["icons"]["player_complete"]
    assert incomplete > 0


@pytest.mark.parametrize("variant", ["x", "one"])
@pytest.mark.parametrize("width", [1200, 1920])
def test_rendered_badges_and_icons_lie_in_profile_regions(variant, width):
    prof = resolve_profile(PROFILES[variant])
    dl = prof.digital()
    s = generate_pp_session(variant, seed=6, n_rounds=3, script=PPScript(p_popup=0.0))
    opts = PPRender(width=width, noise="medium", seed=6)
    W, H = opts.size
    regs = {}
    for kind, owner, (x0, y0, x1, y1) in dl.regions_px(W, H):
        regs[(kind, owner)] = (x0 - 1, y0 - 1, x1 + 1, y1 + 1)

    def inside(bb, r):
        return r[0] <= bb[0] and r[1] <= bb[1] and bb[0] + bb[2] <= r[2] and bb[1] + bb[3] <= r[3]

    n = 0
    for f in s.frames[::3]:
        img, t = render_pp_frame(f, opts, layout=prof.layout, with_truth=True)
        assert img.shape == (H, W, 3)
        for b in t["badges"]:
            key = ("badge", "dealer") if b["owner"] == "dealer" else (
                ("player_badges", "player") if b["owner"] == "player" else ("badge", b["owner"]))
            assert inside(b["bbox"], regs[key]), (f.index, b)
            n += 1
        for name in ("dealer", "player"):
            for ic in t.get("icons", {}).get(name + "_boxes", []):
                assert inside(ic["bbox"], regs[("icons", name)])
    assert n > 10


# ============================================================================ profiles
@pytest.mark.parametrize("variant", ["x", "one"])
def test_pragmatic_profiles_load_and_validate(variant):
    p = resolve_profile(PROFILES[variant])
    assert p.builtin and p.calibrated is False and p.calibration_mode == "earned_per_table"
    assert p.extra["tested_on_real_stream"] is False
    r = p.rules
    assert r.decks == 8 and r.dealer_hits_soft17 is False and r.blackjack_payout == 1.5 and r.rules_confirmed is False
    assert r.shuffle_method is (ShuffleMethod.SHOE if variant == "x" else ShuffleMethod.UNKNOWN)
    assert any(v.startswith("SOURCE (public)") for v in r.variations)
    assert any("UNCONFIRMED" in v for v in r.variations)
    dl = p.digital()
    assert isinstance(dl, DigitalLayout) and dl.variant == variant and dl.measured is False
    # the shipped layout is exactly the renderer's (single source of truth)
    assert p.layout.to_dict() == pp_layout(variant).to_dict()
    assert r.model_dump(exclude={"variations"}) == pp_rules(variant).model_dump(exclude={"variations"})
    if variant == "x":
        assert set(dl.seat_badges) == set(range(1, 8)) and dl.badge_text["bust"] == "number"
    else:
        assert dl.dealer_icons and dl.player_icons and dl.player_badges and dl.badge_text["bust"] == "BUST"
    # normalised: pixel regions scale with the window size
    small = {(k, o): px for k, o, px in dl.regions_px(1200, 675)}
    big = {(k, o): px for k, o, px in dl.regions_px(1920, 1080)}
    for key in small:
        assert abs(big[key][0] - small[key][0] * 1.6) <= 2
    summ = {s["key"]: s for s in list_profiles()}[PROFILES[variant]]
    assert summ["calibrated"] is False and summ["digital_ui"] == variant and summ["tested_on_real_stream"] is False


def test_legacy_pragmatic_profile_still_loads():
    p = resolve_profile("pragmatic-UNCALIBRATED")
    assert p.calibrated is False and p.digital() is None and p.calibration_mode == "manual"
    assert "pragmatic-blackjack-x" in p.extra["superseded_by"]


def test_profile_digital_validation(tmp_path):
    src = builtin_profiles_dir() / "pragmatic-blackjack-x"
    d = tmp_path / "bad"
    shutil.copytree(src, d)
    lay = json.loads((d / "layout.json").read_text())
    lay["extra"]["digital"]["dealer_badge"] = [0.9, 0.9, 0.2, 0.2]  # leaves the table region
    (d / "layout.json").write_text(json.dumps(lay))
    with pytest.raises(ProfileError, match="extra.digital"):
        load_profile(d)
    shutil.rmtree(d)
    shutil.copytree(src, d)
    meta = json.loads((d / "profile.json").read_text())
    meta["calibrated"] = True  # an earned-per-table profile may never claim calibration in the file
    (d / "profile.json").write_text(json.dumps(meta))
    with pytest.raises(ProfileError, match="earned_per_table"):
        load_profile(d)
    with pytest.raises(DigitalLayoutError):
        DigitalLayout.from_dict({"version": 1, "variant": "one", "dealer_badge": [0, 0, 0.1, 0.1]})
    with pytest.raises(DigitalLayoutError):
        DigitalLayout.from_dict({"version": 1, "variant": "x", "dealer_badge": [0, 0, 0.1, 0.1],
                                 "seat_badges": {"1": [0, 0, 0.1, 0.1]}, "badge_text": {"bust": "?"}})


# ============================================================================ fake screen + recordings
def test_fake_screen_has_simulated_pragmatic_windows():
    sc = default_fake_screen()
    pw = [w for w in sc.windows if isinstance(w, PragmaticStyleWindow)]
    assert {w.variant for w in pw} == {"x", "one"} and all("SIMULATED" in w.name for w in pw)
    desc = {d["name"]: d for d in sc.describe()}
    assert desc[pw[0].name]["profile_hint"] in PROFILES.values() and desc[pw[0].name]["fake"] is True
    mons = {m.index: m for m in sc.monitors()}
    for w in sc.windows:  # every window fully on its monitor and no two windows overlapping
        x, y, ww, hh = w.content_region
        m = mons[w.monitor]
        assert x + ww <= m.width and y + hh <= m.height
    boxes = [(w.monitor, w.x, w.y, w.width, w.height + 28) for w in sc.windows]
    for i, a in enumerate(boxes):
        for b in boxes[i + 1:]:
            assert a[0] != b[0] or not (a[1] < b[1] + b[3] and b[1] < a[1] + a[3] and a[2] < b[2] + b[4] and b[2] < a[2] + a[4])
    # lockstep: each grab advances the window by one scripted frame
    win = PragmaticStyleWindow("FAKE Pragmatic-style X (SIMULATED)", 1, 0, 0, 640, 360, seed=3, variant="x", noise="clean")
    lock = SyntheticScreen({1: (800, 600)}, [win], mode="lockstep")
    f0 = lock.grab(1, win.content_region)
    lock.grab(1, win.content_region)
    assert f0.shape == (360, 640, 3) and win.frame_index == 2


def test_render_pp_recording(tmp_path):
    meta = render_pp_recording(tmp_path / "rec", "one", seed=2, n_rounds=2, render=PPRender(width=640, noise="clean"),
                               image_format="jpg")
    d = tmp_path / "rec"
    assert meta["simulated"] is True and meta["frames"] > 0 and meta["profile_hint"] == "pragmatic-one-blackjack"
    truth = [json.loads(x) for x in (d / "truth.jsonl").read_text().splitlines()]
    rounds = [json.loads(x) for x in (d / "pp_rounds.jsonl").read_text().splitlines()]
    frames = (d / "pp_frames.jsonl").read_text().splitlines()
    assert len(truth) == len(rounds) == 2 and len(frames) == meta["frames"]
    assert Counter(c["seat"] for c in truth[0]["cards"])["dealer"] >= 1
    assert json.loads((d / "pp_shoes.json").read_text())[0]["burn"][0]["seen"] is False
