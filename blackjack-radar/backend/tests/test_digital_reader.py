"""Stage 2 of the Pragmatic-style tables: digital UI reader, value-only events, per-round self-check.

Everything here runs on the SIMULATED look-alike renderer (bjradar.recognition.pragmatic_synth).
Nothing has been tested on a real Pragmatic Play stream.

The safety property checked over many seeds and adversity options: at every round end the count is
either not VALID, or VALID and equal to the true running count. It may be INVALID; it must never be
VALID-and-wrong.
"""

from __future__ import annotations

import asyncio
import json
from collections import Counter

import numpy as np
import pytest

from bjradar.core.events import CardMissed, CardObserved, RoundEnded, RoundStarted, ShoeStarted
from bjradar.core.rules import ShuffleMethod, TableRules
from bjradar.core.shoe import CountStatus, Issue, ShoeTracker
from bjradar.recognition.digital_events import (
    DigitalTableTracker,
    TrackerSettings,
    badge_text_for,
    explain_change,
)
from bjradar.recognition.digital_layout import DigitalLayout
from bjradar.recognition.digital_pipeline import (
    DigitalPipeline,
    evaluate_digital_recording,
    settings_from_profile,
    uses_digital_reader,
)
from bjradar.recognition.digital_reader import (
    BadgeRegionRead,
    DigitalReader,
    FrameRead,
    GlyphBank,
    LearnedTemplates,
    Pill,
    Stabilizer,
    parse_badge,
    read_banner_word,
)
from bjradar.recognition.pragmatic_synth import (
    PPRender,
    PPScript,
    badge_label,
    generate_pp_session,
    pp_layout,
    render_pp_frame,
    render_pp_recording,
)
from bjradar.providers.base import TableDescriptor
from bjradar.recognition.profiles import resolve_profile

PROFILES = {"x": "pragmatic-blackjack-x", "one": "pragmatic-one-blackjack"}
T = "t"


# ============================================================================ value-only core events
def _rules():
    return TableRules(decks=6, shuffle_method=ShuffleMethod.SHOE, rules_confirmed=True)


def test_card_observed_value_only_and_rank_value_agreement():
    c = CardObserved(table_id=T, round_id="r", seat=1, position=0, value=10)
    assert c.value_only and c.face_up and c.value_index == 10 and c.rank is None
    r = CardObserved(table_id=T, round_id="r", seat=1, position=0, rank="K", value=10)
    assert not r.value_only and r.value_index == 10
    with pytest.raises(ValueError):
        CardObserved(table_id=T, round_id="r", seat=1, position=0, rank="K", value=9)
    hole = CardObserved(table_id=T, round_id="r", seat="dealer", position=1, face_up=False)
    assert not hole.face_up and hole.value_index is None


def test_shoe_tracker_counts_value_only_cards_and_composition():
    t = ShoeTracker(T, _rules())
    t.apply(ShoeStarted(table_id=T))
    t.apply(RoundStarted(table_id=T, round_id="r1"))
    for pos, v in enumerate([10, 5, 1, 8]):
        t.apply(CardObserved(table_id=T, round_id="r1", seat=1, position=pos, value=v))
    t.apply(RoundEnded(table_id=T, round_id="r1"))
    snap = t.snapshot()
    assert snap.status is CountStatus.VALID
    assert snap.running_count == -1 + 1 - 1 + 0
    assert t.removed_by_index[10] == 1 and t.removed_by_index[5] == 1 and t.removed_by_index[1] == 1
    assert t.removed_by_index[8] == 1 and sum(t.removed_by_index.values()) == 4


def test_value_only_slot_refined_by_rank_and_conflict_invalidates():
    t = ShoeTracker(T, _rules())
    t.apply(ShoeStarted(table_id=T))
    t.apply(RoundStarted(table_id=T, round_id="r1"))
    t.apply(CardObserved(table_id=T, round_id="r1", seat=1, position=0, value=10))
    # the same slot read later with a rank of the same value: refinement, counted once
    t.apply(CardObserved(table_id=T, round_id="r1", seat=1, position=0, rank="Q"))
    assert t.snapshot().running_count == -1 and t.status is CountStatus.VALID
    assert sum(t.removed_by_index.values()) == 1
    # a different value for the same slot: conflict -> INVALID
    t.apply(CardObserved(table_id=T, round_id="r1", seat=1, position=0, value=4))
    assert t.status is CountStatus.INVALID


# ============================================================================ badge text / explanation
def test_badge_text_matches_renderer_convention():
    rng = np.random.default_rng(0)
    for _ in range(3000):
        n = int(rng.integers(1, 7))
        vals = [int(v) for v in rng.integers(1, 11, n)]
        for nat in (True, False):
            for bs in ("number", "BUST"):
                assert badge_text_for(vals, natural_allowed=nat, bust_style=bs) == \
                    badge_label(vals, natural_allowed=nat, bust_style=bs).text, (vals, nat, bs)


def test_parse_badge():
    assert parse_badge("7/17").kind == "soft" and parse_badge("7/17").hard == 7
    assert parse_badge("BJ").total == 21 and parse_badge("BUST").hard is None
    assert parse_badge("24").kind == "bust"
    for bad in ("7/18", "0", "1", "31", "07", "11/21", "B", "SU", "/", "8/10", ""):
        assert parse_badge(bad) is None, bad


def test_explain_change_unique_and_ambiguous():
    # 10 -> BJ: exactly one ace
    assert explain_change([10], "BJ", max_cards=4) == [(1,)]
    # 2/12 is only A,A from nothing
    assert explain_change([], "2/12", max_cards=4) == [(1, 1)]
    # 10 -> 20: one ten, or 2+8, 5+5, ... -> ambiguous unless seen as a single card
    many = explain_change([10], "20", max_cards=4)
    assert (10,) in many and len(many) > 1
    # soft/hard: 6/16 + ? -> "17" can be one 1? no - 6/16 + A = 7/17; + 10 = 16 (hard) ...
    assert explain_change([1, 5], "16", max_cards=1) == [(10,)]
    # a decrease is impossible
    assert explain_change([10, 8], "15", max_cards=4) == []
    # no card after 21
    assert explain_change([10, 1], "22", max_cards=4) == []  # BJ hand never draws
    # dealer stops on 17
    assert explain_change([10, 7], "20", max_cards=4, dealer=True) == []


# ============================================================================ tracker on scripted reads
def _layout(v):
    return DigitalLayout.from_layout(pp_layout(v))


def _fr(dl, badges: dict) -> FrameRead:
    out = {}
    for o in ["dealer", 1, 2, 3, 4, 5, 6, 7]:
        texts = badges.get(o)
        if texts is None:
            out[o] = BadgeRegionRead(o, "empty")
        elif texts == "?":
            out[o] = BadgeRegionRead(o, "unreadable", reason="test")
        else:
            out[o] = BadgeRegionRead(o, "read", [Pill(t, 0.95, (0, 0, 1, 1)) for t in texts])
    return FrameRead(False, out, {})


def _run(dl, script, dt=0.5, settings=None):
    """script: list of badge dicts, each repeated for 2 frames (stable)."""
    s = settings or TrackerSettings()
    tr = DigitalTableTracker(T, dl, _rules(), s)
    evs, ts = [], 100.0
    for b in script:
        for _ in range(s.stable_frames):
            evs += tr.process(_fr(dl, b), ts)
            ts += dt
    return tr, evs


def test_tracker_counts_single_cards_by_cadence_and_reconciles():
    dl = _layout("x")
    script = [{}, {1: ["9"]}, {1: ["9"], "dealer": ["10"]}, {1: ["19"], "dealer": ["10"]},
              {1: ["19"], "dealer": ["17"]}, {}]
    tr, evs = _run(dl, script)
    cards = [e for e in evs if isinstance(e, CardObserved)]
    assert [(e.seat, e.value, e.rank) for e in cards] == [(1, 9, None), ("dealer", 10, None), (1, 10, None),
                                                          ("dealer", 7, None)]
    assert not [e for e in evs if isinstance(e, CardMissed)]
    assert tr.last_report.result == "reconciled"


def test_ambiguous_jump_invalidates():
    dl = _layout("x")
    # 10 -> 20 seen only after a long gap (badge unreadable meanwhile): could be one ten or several cards
    tr = DigitalTableTracker(T, dl, _rules(), TrackerSettings())
    evs, ts = [], 0.0
    for b, n in (({}, 3), ({1: ["10"]}, 3), ({1: "?"}, 8), ({1: ["20"]}, 3), ({}, 3)):
        for _ in range(n):
            evs += tr.process(_fr(dl, b), ts)
            ts += 0.5
    missed = [e for e in evs if isinstance(e, CardMissed)]
    assert missed and "ambiguous" in missed[0].reason
    assert [e.value for e in evs if isinstance(e, CardObserved)] == [10]
    core = ShoeTracker(T, _rules())
    core.apply(ShoeStarted(table_id=T, ts=-1.0))
    for e in evs:
        core.apply(e)
    assert core.status is CountStatus.INVALID


@pytest.mark.parametrize("seq,reason", [
    ([{1: ["5"]}, {1: ["15"]}, {1: ["12"]}], "impossible"),  # a total that went down
    ([{1: ["8"]}, {1: ["16"]}, {1: ["8", "9"]}], "split"),  # a split that does not show the pair
    ([{1: ["8"]}, {1: ["8", "8", "8"]}], "anomaly"),
    ([{1: ["5"]}, {1: ["15"]}, {1: ["15"]}, {1: "?"}, {1: "?"}, {1: "?"}, {1: ["21"]}], "ambiguous"),
])
def test_impossible_or_unclear_changes_invalidate(seq, reason):
    dl = _layout("x")
    tr, evs = _run(dl, [{}] + seq + [{}])
    assert [e.value for e in evs if isinstance(e, CardObserved)] == [5, 10] or reason in ("split", "anomaly")
    missed = [e for e in evs if isinstance(e, CardMissed)]
    assert missed, evs
    assert any(reason in m.reason for m in missed), [m.reason for m in missed]


def test_clean_split_is_followed():
    dl = _layout("x")
    script = [{}, {1: ["8"]}, {1: ["16"]}, {1: ["8", "8"]}, {1: ["18", "8"]}, {1: ["18", "11"]},
              {1: ["18", "11"], "dealer": ["10"]}, {1: ["18", "11"], "dealer": ["20"]}, {}]
    tr, evs = _run(dl, script)
    assert tr.counters["split:clean"] == 1
    assert not [e for e in evs if isinstance(e, CardMissed)]
    assert [e.value for e in evs if isinstance(e, CardObserved)] == [8, 8, 10, 3, 10, 10]
    assert tr.last_report.result == "reconciled"


def test_dealer_drawing_on_17_is_a_mismatch():
    dl = _layout("x")
    # a dealer that draws on hard 17 breaks the S17 rule the profile declares
    tr2 = DigitalTableTracker(T, dl, _rules(), TrackerSettings())
    tr2._open_round(0.0, [])
    from bjradar.recognition.digital_events import CardRec, HandTrack

    tr2.hands = {"dealer": [HandTrack(0, [CardRec(10, None, "single"), CardRec(7, None, "single"),
                                          CardRec(4, None, "single")])]}
    rep = tr2.reconcile(1.0)
    assert rep.result == "mismatch" and any("drew a card on 17" in m for m in rep.mismatches)
    assert rep.notes_missed and "self-check mismatch" in rep.notes_missed[0][2]


def test_stabilizer_needs_k_frames():
    st = Stabilizer(3)
    assert st.update({("badge", 1): ("9",)}, 0) == {}
    assert st.update({("badge", 1): ("9",)}, 1) == {}
    assert st.update({("badge", 1): ("9",)}, 2) == {("badge", 1): (("9",), 0)}
    assert st.update({("badge", 1): None}, 3) == {}  # unreadable frames break the run
    assert st.update({("badge", 1): ("19",)}, 4) == {}


# ============================================================================ reader on rendered frames
@pytest.fixture(scope="module")
def frames():
    out = {}
    for v in ("x", "one"):
        sess = generate_pp_session(v, seed=5, n_rounds=4)
        out[v] = [render_pp_frame(fr, PPRender(width=1200), with_truth=True) for fr in sess.frames]
    return out


@pytest.mark.parametrize("variant", ["x", "one"])
def test_reader_reads_stable_badges_and_icons_exactly(frames, variant):
    dl = _layout(variant)
    rd = DigitalReader(dl)
    stats = Counter()
    for img, truth in frames[variant]:
        read = rd.read(img)
        for b in truth["badges"]:
            if b["alpha"] < 1 or b.get("occluded"):
                continue
            br = read.badges.get(b["owner"])
            texts = [p.text for p in br.pills] if br is not None and br.state == "read" else None
            if texts is None:
                stats["unreadable"] += 1
            elif b["text"] in texts:
                stats["ok"] += 1
            else:
                stats["WRONG"] += 1
        if variant == "one":
            for name in ("dealer", "player"):
                want = [ic["rank"] for ic in truth["icons"].get(name + "_boxes", [])]
                row = read.icons.get(name)
                if not want:
                    continue
                got = [ic.rank for ic in row.icons] if row is not None and row.state == "read" else None
                stats["icon_ok" if got == [("T" if r == "10" else r) for r in want] else
                      ("icon_unreadable" if got is None else "ICON_WRONG")] += 1
    assert stats["WRONG"] == 0 and stats["ICON_WRONG"] == 0, stats
    assert stats["ok"] >= 0.97 * (stats["ok"] + stats["unreadable"]), stats


def test_learned_bank_needs_full_coverage_and_disagreement_is_unreadable(tmp_path):
    lt = LearnedTemplates(tmp_path / "t.npz")
    bank = GlyphBank("badge", lt)
    rng = np.random.default_rng(0)
    g = rng.normal(size=(24, 16)).astype(np.float32)
    g /= np.linalg.norm(g)
    font = bank.classify(g, 0.6, allowed=frozenset("0123456789/"))
    # a learnt bank that only knows one label is ignored (it would pick that label with confidence)
    for _ in range(5):
        lt.add("badge", "7", g, 0.6)
    assert bank.classify(g, 0.6, allowed=frozenset("0123456789/")) == font
    lt.save()
    assert LearnedTemplates(tmp_path / "t.npz").counts()["badge"]["7"] == 5


def test_banner_words_read(frames):
    # the synthetic session starts with a shuffle / new shoe screen
    sess = generate_pp_session("x", seed=5, n_rounds=1)
    prof = resolve_profile(PROFILES["x"])
    words = set()
    for fr in sess.frames[:12]:
        img = render_pp_frame(fr, PPRender(width=1200))
        w, _ = read_banner_word(img, prof.layout.banner)
        if w:
            words.add(w)
    assert words, "no banner word read on the shuffle screen"


# ============================================================================ end to end (exact counts)
def run_session(variant, seed, n_rounds, script=None, render=None, required=10 ** 9, state_dir=None, all_visible=False):
    prof = resolve_profile(PROFILES[variant])
    sess = generate_pp_session(variant, seed=seed, n_rounds=n_rounds, script=script or PPScript())
    settings = settings_from_profile(prof)
    settings.one_all_cards_visible = all_visible
    pipe = DigitalPipeline(T, prof, required=required, state_dir=state_dir, settings=settings)
    core = ShoeTracker(T, prof.rules)
    res = Counter()
    wrong = []
    for fr in sess.frames:
        img = render_pp_frame(fr, render or PPRender(width=1200))
        for e in pipe.process_frame(img, 1000 + fr.index * 0.5):
            core.apply(e)
            if isinstance(e, RoundEnded):
                done = [r for r in sess.rounds if r.last_frame < fr.index]
                if not done:
                    continue
                tr = done[-1]
                snap = core.snapshot()
                res["rounds_" + snap.status.value] += 1
                if snap.status is CountStatus.VALID:
                    if tr.running_count_after is None or snap.running_count != tr.running_count_after:
                        res["VALID_WRONG"] += 1
                        wrong.append((seed, fr.index, snap.running_count, tr.running_count_after))
                    else:
                        res["valid_right"] += 1
    for k, v in pipe.stats()["counters"].items():
        res["c:" + k] += v
    pipe.close()
    return res, wrong, pipe


@pytest.mark.parametrize("variant", ["x", "one"])
def test_exact_count_on_clean_frames(variant):
    # ONE: under the (UNCONFIRMED, off by default) assumption that the view shows every card drawn
    res, wrong, pipe = run_session(variant, seed=3, n_rounds=12, all_visible=True)
    assert not wrong, wrong
    assert res["valid_right"] >= 11, res  # every (or all but one) round end is VALID and exact
    assert res["c:round:mismatch"] == 0


def test_one_default_does_not_trust_hidden_draws():
    # the viewer's row stops after two cards while other players keep drawing: never VALID-and-wrong
    script = PPScript(one_hand_mode="viewer_autostand")
    res, wrong, _ = run_session("one", seed=5, n_rounds=12, script=script)
    assert not wrong, (wrong, res)
    assert res["c:check:one_hidden_draws"] >= 1
    # the same session with the unsafe assumption switched on is VALID and wrong: why it stays off
    res2, wrong2, _ = run_session("one", seed=5, n_rounds=12, script=script, all_visible=True)
    assert wrong2


ADVERSITY = {
    "popup": (PPScript(p_popup=0.15), PPRender(width=1200)),
    "dropout": (PPScript(p_dropout=0.1), PPRender(width=1200)),
    "fade2": (PPScript(badge_fade_frames=2), PPRender(width=1200)),
    "hole_card": (PPScript(hole_card=True), PPRender(width=1200)),
    "mid_shoe": (PPScript(start_mid_shoe=True), PPRender(width=1200)),
    "ui_degrade_960": (PPScript(), PPRender(width=960, ui_degrade=True)),
    "heavy_noise": (PPScript(), PPRender(width=1200, noise="heavy")),
}


@pytest.mark.parametrize("variant", ["x", "one"])
@pytest.mark.parametrize("name", sorted(ADVERSITY))
def test_adversity_never_valid_and_wrong(variant, name):
    script, render = ADVERSITY[name]
    res, wrong, _ = run_session(variant, seed=11, n_rounds=6, script=script, render=render)
    assert not wrong, (name, wrong, res)


@pytest.mark.slow
@pytest.mark.parametrize("variant", ["x", "one"])
@pytest.mark.parametrize("name", sorted(ADVERSITY) + ["viewer_autostand", "combined"])
def test_adversity_never_valid_and_wrong_many_seeds(variant, name):
    if name == "viewer_autostand":
        if variant != "one":
            pytest.skip("ONE only")
        script, render = PPScript(one_hand_mode="viewer_autostand"), PPRender(width=1200)
    elif name == "combined":
        script = PPScript(p_popup=0.1, p_dropout=0.05, badge_fade_frames=2, hole_card=True)
        render = PPRender(width=960, noise="heavy", ui_degrade=True)
    else:
        script, render = ADVERSITY[name]
    for seed in range(4):
        res, wrong, _ = run_session(variant, seed=100 + seed, n_rounds=25, script=script, render=render)
        assert not wrong, (name, wrong, res)


# ============================================================================ learning and the gate
def test_pipeline_gate_unlocks_and_persists(tmp_path):
    res, wrong, pipe = run_session("x", seed=4, n_rounds=8, required=5, state_dir=tmp_path)
    assert not wrong
    assert pipe.gate.calibrated, pipe.gate.to_dict()
    files = sorted(p.name for p in tmp_path.iterdir())
    assert any(f.endswith(".json") for f in files) and any(f.endswith(".templates.npz") for f in files)
    prof = resolve_profile(PROFILES["x"])
    again = DigitalPipeline(T, prof, required=5, state_dir=tmp_path)
    assert again.gate.calibrated and again.gate.verified == pipe.gate.verified
    assert sum(again.learned.counts()["badge"].values()) > 0


def test_uses_digital_reader():
    assert uses_digital_reader(resolve_profile(PROFILES["x"]))
    assert uses_digital_reader(resolve_profile(PROFILES["one"]))
    demo = resolve_profile("synthetic-demo")
    assert not uses_digital_reader(demo) and demo.calibrated  # the demo profile stays calibrated


# ============================================================================ evaluate-recording
def test_evaluate_recording_digital_profile_reports_self_check(tmp_path, capsys):
    from bjradar.cli import main

    out = tmp_path / "rec"
    render_pp_recording(out, "x", seed=2, n_rounds=4, render=PPRender(width=1200))
    rep = evaluate_digital_recording(out, resolve_profile(PROFILES["x"]), joined_at_shoe_start=True)
    assert rep["mode"] == "digital_ui" and rep["tested_on_real_stream"] is False
    assert rep["rounds"].get("mismatch", 0) == 0 and rep["self_check_agreement"] == 1.0
    assert rep["vs_truth"].get("VALID_AND_WRONG", 0) == 0 and rep["vs_truth"].get("valid_and_right", 0) >= 3
    assert main(["evaluate-recording", str(out), "--profile", PROFILES["x"], "--joined-at-shoe-start",
                 "--json"]) == 0
    j = json.loads(capsys.readouterr().out)
    assert j["mode"] == "digital_ui" and j["gate"]["status"] == "learning"
    assert main(["evaluate-recording", str(out), "--profile", PROFILES["x"], "--max-frames", "40"]) == 0
    assert "self-check agreement" in capsys.readouterr().out


# ============================================================================ desktop adapter wiring
async def _stream_until(adapter, desc, pred, max_items=20000):
    descs = []
    n = 0
    async for item in adapter.stream(desc):
        n += 1
        if isinstance(item, TableDescriptor):
            descs.append(item)
            if pred(item):
                break
        if n > max_items:
            break
    return descs


@pytest.mark.parametrize("variant", ["x", "one"])
async def test_desktop_table_learns_then_self_calibrates_and_persists(tmp_path, variant):
    from bjradar.providers.desktop import DesktopAdapter, DesktopTableConfig, save_desktop_config
    from bjradar.recognition.desktop_fake import PragmaticStyleWindow, SyntheticScreen

    win = PragmaticStyleWindow(f"FAKE {variant} (SIMULATED)", 1, 0, 0, 1200, 675, seed=7, variant=variant, noise="clean")
    screen = SyntheticScreen({1: (1300, 800)}, [win], mode="lockstep")
    cfg = tmp_path / "desktop_tables.json"
    save_desktop_config(cfg, [DesktopTableConfig.model_validate(
        {"id": "pp", "name": "PP", "monitor": 1, "region": list(win.content_region), "profile": PROFILES[variant]})])

    def make():
        return DesktopAdapter(config_path=cfg, grabber=screen, authorized=True, fps=200.0, use_tesseract=False,
                              state_dir=tmp_path / "selfcal", self_calibration_hands=3, max_frozen_frames=10 ** 6)

    a = make()
    (desc,) = await a.discover()
    # learning == uncalibrated: grey, no advantage / recommendation / alerts
    assert desc.uncalibrated and desc.self_calibration["status"] == "learning"
    assert any("LEARNING 0/3" in n for n in desc.notes) and any("Not tested on a real" in n for n in desc.notes)
    view = {t["id"]: t for t in a.tables_view()}["pp"]
    assert view["calibration_mode"] == "earned_per_table" and view["calibrated"] is False
    pv = a.preview("pp")
    kinds = {r["kind"] for r in pv["digital_reading"]["regions"]}
    assert ("icons" in kinds) == (variant == "one") and "badge" in kinds
    descs = await asyncio.wait_for(_stream_until(a, desc, lambda d: not d.uncalibrated), 300)
    assert descs and descs[0].uncalibrated  # every self-checked round refreshes the row
    last = descs[-1]
    assert not last.uncalibrated and last.self_calibration["status"] == "calibrated"
    assert last.self_calibration["streak"] >= 3 and last.self_calibration["mismatches"] == 0
    assert any("SELF-CALIBRATED" in n for n in last.notes)
    # persisted per table + profile: a restart starts calibrated
    b = make()
    (desc2,) = await b.discover()
    assert not desc2.uncalibrated and desc2.self_calibration["status"] == "calibrated"
    v2 = {t["id"]: t for t in b.tables_view()}["pp"]
    assert v2["calibrated"] is True and v2["self_calibration"]["verified"] >= 3
    files = sorted(p.name for p in (tmp_path / "selfcal").iterdir())
    assert f"pp__{PROFILES[variant]}.json" in files


def test_gate_lock_unlock_relock_and_persistence(tmp_path):
    from bjradar.recognition.self_calibration import SelfCalibrationGate, state_paths

    path, _ = state_paths(tmp_path, "tbl", "pragmatic-blackjack-x")
    g = SelfCalibrationGate(path, required=3, table_key="tbl", profile_key="pragmatic-blackjack-x", region_size=(1200, 675))
    assert g.status == "learning" and not g.calibrated
    assert not g.record("reconciled") and not g.record("unverified") and not g.record("empty")
    assert g.streak == 1 and g.unverified == 1 and g.rounds == 2  # empty rounds are ignored
    g.record("reconciled")
    assert g.record("reconciled") and g.calibrated and g.streak == 3
    g.save()
    g2 = SelfCalibrationGate(path, required=3, region_size=(1200, 675))
    assert g2.calibrated and g2.verified == 3 and g2.accuracy == 1.0
    assert g2.record("mismatch", "badge 18 but icons add up to 17")  # relock
    assert g2.status == "learning" and g2.streak == 0 and g2.mismatches == 1 and g2.verified == 3
    kinds = [h["kind"] for h in g2.history]
    assert kinds[-3:] == ["unlock", "mismatch", "relock"]
    assert g2.to_dict()["accuracy"] == 0.75 and g2.to_dict()["tested_on_real_stream"] is False
    g2.save()
    assert not SelfCalibrationGate(path, required=3, region_size=(1200, 675)).calibrated
    # a higher threshold on restart re-derives the status from the streak
    for _ in range(3):
        g2.record("reconciled")
    g2.save()
    assert SelfCalibrationGate(path, required=3, region_size=(1200, 675)).calibrated
    assert not SelfCalibrationGate(path, required=10, region_size=(1200, 675)).calibrated
    # a marked region of another size relocks
    g3 = SelfCalibrationGate(path, required=3, region_size=(1000, 562))
    assert not g3.calibrated and g3.history[-1]["kind"] == "relock"


def test_settings_self_calibration_hands(monkeypatch):
    from bjradar.config import Settings

    monkeypatch.setenv("BJR_SELF_CALIBRATION_HANDS", "42")
    assert Settings().self_calibration_hands == 42
