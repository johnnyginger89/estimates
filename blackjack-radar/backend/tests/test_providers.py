"""Provider adapters: simulated dealing engine, dedupe keys, replay, disabled providers, registry."""

from __future__ import annotations

import asyncio
import json
from collections import Counter

import pytest

from bjradar.config import Settings
from bjradar.core.events import (
    CardMissed,
    CardObserved,
    CardRole,
    EventSource,
    HandSplit,
    RoundEnded,
    RoundStarted,
    ShoeStarted,
)
from bjradar.core.rules import HoleCardRule as HoleCard, ShuffleMethod, TableRules
from bjradar.core.shoe import ShoeTracker
from bjradar.providers import build_registry
from bjradar.providers.base import (
    ProviderConnectionError,
    ProviderRegistry,
    ProviderUnavailable,
    TableDescriptor,
    canonical_physical_key,
)
from bjradar.providers.evolution import EvolutionAdapter
from bjradar.providers.game import BlackjackGame, GameProfile
from bjradar.providers.playtech import PlaytechAdapter
from bjradar.providers.pragmatic import PragmaticPlayAdapter
from bjradar.providers.replay import EventRecorder, ReplayAdapter, read_replay
from bjradar.providers.screen import ScreenAdapter
from bjradar.providers.simulated import MAX_SPEED, SimulatedAdapter, _base_specs, default_catalog


def _rounds(game: BlackjackGame, n_rounds: int) -> list:
    """The first events of ``game`` up to (and including) the ``n_rounds``-th RoundEnded."""
    out = []
    done = 0
    for _, ev in game.events():
        if ev is None:
            continue
        out.append(ev)
        if isinstance(ev, RoundEnded):
            done += 1
            if done >= n_rounds:
                break
    return out


def _spec(game_id: str):
    return next(s for s in _base_specs() if s.game_id == game_id)


# ---------------------------------------------------------------------------- keys / catalog
@pytest.mark.parametrize(
    "a,b",
    [
        ("Simulated Studio Riga / Blackjack 7", "simulated studio riga - blackjack 7 "),
        ("Evo:Speed  BJ #3", "evo speed bj 3"),
        ("  A__B  ", "a-b"),
    ],
)
def test_canonical_physical_key_ignores_case_and_punctuation(a, b):
    assert canonical_physical_key(a) == canonical_physical_key(b)
    assert canonical_physical_key(a) == canonical_physical_key(a).strip("-")


def test_canonical_physical_key_distinguishes_tables():
    assert canonical_physical_key("Studio Riga BJ 7") != canonical_physical_key("Studio Riga BJ 17")


def test_default_catalog_is_varied():
    specs = default_catalog(12)
    assert len(specs) == 12
    rules = [s.profile.rules for s in specs]
    assert any(r.blackjack_payout == 1.2 for r in rules), "a 6:5 table"
    assert any(r.dealer_hits_soft17 and r.surrender.value == "late" for r in rules), "an H17 LS table"
    assert any(r.hole_card == HoleCard.ENHC for r in rules), "an ENHC table"
    assert any(r.shuffle_method == ShuffleMethod.CSM for r in rules), "a CSM table"
    assert any(r.shuffle_method == ShuffleMethod.UNKNOWN for r in rules), "an unknown-shuffle table"
    assert any(not r.rules_confirmed for r in rules), "a table with unconfirmed rules"
    assert any(s.start_mid_shoe for s in specs) and any(not s.start_mid_shoe for s in specs)
    assert any(s.profile.noise == "noisy" for s in specs)
    assert sum(1 for s in specs if s.offerings) == 2, "two physical tables offered by two casinos"


def test_catalog_scales_with_unique_ids():
    specs = default_catalog(100)
    ids = [s.game_id for s in specs]
    assert len(ids) == 100 and len(set(ids)) == 100


async def test_simulated_descriptors_are_labelled():
    sim = SimulatedAdapter(12, speed=MAX_SPEED, seed=1)
    descs = await sim.discover()
    assert len(descs) == 14  # 10 base + 2 physical tables offered twice
    assert all(d.is_simulated and d.source == EventSource.SIMULATED and d.provider == "simulated" for d in descs)
    keys = Counter(canonical_physical_key(d.physical_key) for d in descs)
    assert keys.most_common(1)[0][1] == 2, "riga7 offerings share a canonical physical key"
    assert len({d.table_id for d in descs}) == 14
    await sim.close()


# ---------------------------------------------------------------------------- dealing engine
def _shoe_segments(events: list) -> list[list]:
    segs: list[list] = [[]]
    for ev in events:
        if isinstance(ev, ShoeStarted):
            segs.append([])
        segs[-1].append(ev)
    return [s for s in segs if s]


def test_game_deals_real_shoes_and_tracks_valid():
    spec = _spec("sim-7")  # exact feed, fresh start, VIP rules with splits/resplits
    game = BlackjackGame(spec.game_id, spec.profile, seed=5, start_mid_shoe=False)
    events = _rounds(game, 400)
    decks = spec.profile.rules.decks
    tracker = ShoeTracker("sim-7", spec.profile.rules)
    statuses = []
    for ev in events:
        tracker.apply(ev)
        if isinstance(ev, RoundEnded):
            statuses.append(tracker.snapshot().status)
    assert isinstance(events[0], ShoeStarted) or any(isinstance(e, ShoeStarted) for e in events[:3])
    # no rank ever appears more often within one shoe than the shoe contains
    for seg in _shoe_segments(events):
        seen = Counter(e.rank for e in seg if isinstance(e, CardObserved) and e.rank is not None and e.face_up)
        assert all(n <= 4 * decks for n in seen.values()), seen
    assert tracker.n_missed == 0
    assert statuses.count("valid") / len(statuses) > 0.95
    assert len(tracker.shoes) >= 3, "several shoes completed (cut card -> shuffle -> new shoe)"
    assert any(isinstance(e, HandSplit) for e in events), "players split pairs"
    assert any(isinstance(e, CardObserved) and e.role == CardRole.DOUBLE for e in events), "players double"


def test_peek_game_deals_face_down_hole_card():
    spec = _spec("sim-1")
    game = BlackjackGame("g", spec.profile, seed=3, start_mid_shoe=False)
    events = _rounds(game, 30)
    holes = [e for e in events if isinstance(e, CardObserved) and e.role == CardRole.HOLE]
    assert any(not e.face_up and e.rank is None for e in holes), "hole card dealt face down"
    assert any(e.face_up and e.rank is not None for e in holes), "hole card revealed later"


def test_enhc_game_has_no_hole_card():
    rules = TableRules(decks=6, hole_card=HoleCard.ENHC)
    game = BlackjackGame("g", GameProfile(rules, mean_players=3), seed=3, start_mid_shoe=False)
    events = _rounds(game, 40)
    assert not any(isinstance(e, CardObserved) and not e.face_up for e in events)
    tracker = ShoeTracker("g", rules)
    for ev in events:
        tracker.apply(ev)
    assert tracker.snapshot().status == "valid"


def test_every_round_reshuffle_is_detected_as_unsupported():
    spec = _spec("sim-6")
    assert spec.profile.rules.shuffle_method == ShuffleMethod.UNKNOWN
    game = BlackjackGame("g", spec.profile, seed=1, start_mid_shoe=spec.start_mid_shoe)
    tracker = ShoeTracker("g", spec.profile.rules)
    for ev in _rounds(game, 8):
        tracker.apply(ev)
    assert tracker.snapshot().status == "unsupported"


def test_csm_table_is_unsupported():
    spec = _spec("sim-5")
    game = BlackjackGame("g", spec.profile, seed=1, start_mid_shoe=spec.start_mid_shoe)
    tracker = ShoeTracker("g", spec.profile.rules)
    for ev in _rounds(game, 5):
        tracker.apply(ev)
    assert tracker.snapshot().status == "unsupported"


def test_mid_shoe_join_starts_incomplete_and_becomes_valid():
    spec = _spec("sim-1")
    assert spec.start_mid_shoe
    game = BlackjackGame("g", spec.profile, seed=11, start_mid_shoe=True)
    tracker = ShoeTracker("g", spec.profile.rules)
    first_status = None
    saw_valid = False
    for ev in _rounds(game, 120):
        tracker.apply(ev)
        if isinstance(ev, RoundEnded):
            st = tracker.snapshot().status
            first_status = first_status or st
            saw_valid = saw_valid or st == "valid"
    assert first_status == "incomplete"
    assert saw_valid, "count becomes valid at the first confirmed shoe"


def test_noisy_game_emits_missed_and_low_confidence_cards():
    spec = _spec("sim-8")
    spec.profile.p_miss = 0.05
    game = BlackjackGame("g", spec.profile, seed=2, start_mid_shoe=False)
    events = _rounds(game, 200)
    assert any(isinstance(e, CardMissed) for e in events)
    assert any(isinstance(e, CardObserved) and e.confidence < 0.9 for e in events)


def test_skip_round_reports_event_count():
    spec = _spec("sim-10")
    game = BlackjackGame("g", spec.profile, seed=4, start_mid_shoe=False)
    gen = game.events()
    for _, ev in gen:  # consume the shoe start
        if isinstance(ev, ShoeStarted):
            break
    pos = game.pos
    n = game.skip_round()
    assert n >= 6 and game.pos > pos and game.silent_rounds == 1


# ---------------------------------------------------------------------------- simulated adapter
async def _take(agen, n: int, timeout: float = 10.0) -> list:
    out = []

    async def run():
        async for item in agen:
            out.append(item)
            if len(out) >= n:
                break

    await asyncio.wait_for(run(), timeout)
    return out


async def test_simulated_stream_sequence_numbers():
    sim = SimulatedAdapter(10, speed=MAX_SPEED, seed=7, p_disconnect=0.0)
    d = (await sim.discover())[0]
    agen = sim.stream(d)
    items = await _take(agen, 300)
    await agen.aclose()
    seqs = [e.seq for e in items]
    assert seqs == list(range(seqs[0], seqs[0] + len(seqs)))
    assert all(e.table_id == d.table_id and e.source == EventSource.SIMULATED for e in items)
    assert any(isinstance(e, RoundStarted) for e in items)
    await sim.close()


async def test_same_physical_table_streams_identical_cards():
    sim = SimulatedAdapter(12, speed=MAX_SPEED, seed=7, p_disconnect=0.0)
    descs = {d.table_id: d for d in await sim.discover()}
    a, b = sim.stream(descs["sim-alpha-bj7"]), sim.stream(descs["sim-beta-bj7"])
    # subscribe both before the game produces events
    ta = asyncio.create_task(_take(a, 200))
    tb = asyncio.create_task(_take(b, 200))
    ra, rb = await asyncio.gather(ta, tb)
    await a.aclose()
    await b.aclose()
    ca = [(e.seq, e.rank) for e in ra if isinstance(e, CardObserved)]
    cb = [(e.seq, e.rank) for e in rb if isinstance(e, CardObserved)]
    common = set(ca) & set(cb)
    assert len(common) >= 20
    assert {e.table_id for e in ra} == {"sim-alpha-bj7"} and {e.table_id for e in rb} == {"sim-beta-bj7"}
    await sim.close()


async def test_simulated_disconnect_creates_sequence_gap():
    sim = SimulatedAdapter(10, speed=MAX_SPEED, seed=3, p_disconnect=1.0)
    d = (await sim.discover())[0]
    got = []
    with pytest.raises(ProviderConnectionError):
        async for item in sim.stream(d):
            got.append(item)
    assert isinstance(got[-1], RoundEnded)
    last = got[-1].seq
    agen = sim.stream(d)
    nxt = await _take(agen, 1)
    await agen.aclose()
    assert nxt[0].seq > last + 1, "rounds dealt during the outage leave a detectable sequence gap"
    await sim.close()


async def test_unknown_simulated_table():
    sim = SimulatedAdapter(10, speed=MAX_SPEED)
    bogus = TableDescriptor(table_id="nope", provider="simulated", provider_table_id="nope", physical_key="x", table_name="x")
    with pytest.raises(ProviderConnectionError):
        async for _ in sim.stream(bogus):
            pass
    with pytest.raises(ValueError):
        SimulatedAdapter(1, speed=0)


# ---------------------------------------------------------------------------- replay
async def test_replay_roundtrip(tmp_path):
    spec = _spec("sim-10")
    game = BlackjackGame("sim-10", spec.profile, seed=9, start_mid_shoe=False)
    events = _rounds(game, 25)
    desc = TableDescriptor(
        table_id="sim-10", provider="simulated", provider_table_id="sim-10", physical_key="simulated:sim-10",
        table_name="Rec", rules=spec.profile.rules, is_simulated=True, source=EventSource.SIMULATED,
    )
    path = tmp_path / "rec.jsonl"
    rec = EventRecorder(path)
    rec.describe(desc)
    for i, ev in enumerate(events):
        ev.seq = i + 1
        rec.record(ev, desc)
    rec.close()
    assert rec.lines == len(events) + 1

    descs, evs = read_replay(path)
    assert list(descs) == ["sim-10"] and descs["sim-10"].rules == spec.profile.rules
    assert [e.type for e in evs] == [e.type for e in events]

    adapter = ReplayAdapter([path], speed=MAX_SPEED)
    assert adapter.enabled and not adapter.supports_reconnect
    (d,) = await adapter.discover()
    assert d.is_simulated, "a replay of simulated data stays labelled simulated"
    out = [item async for item in adapter.stream(d)]
    assert len(out) == len(events)
    assert all(e.source == EventSource.REPLAY for e in out)
    assert [getattr(e, "rank", None) for e in out] == [getattr(e, "rank", None) for e in events]

    tracker = ShoeTracker("sim-10", spec.profile.rules)
    for e in out:
        tracker.apply(e)
    assert tracker.snapshot().status == "valid"


async def test_replay_without_descriptor_has_unconfirmed_rules(tmp_path):
    path = tmp_path / "bare.jsonl"
    ev = RoundStarted(table_id="t9", round_id="r1", seq=1)
    path.write_text(ev.model_dump_json() + "\n", encoding="utf-8")
    descs, evs = read_replay(path)
    assert descs["t9"].rules.rules_confirmed is False and len(evs) == 1


def test_replay_disabled_without_files():
    a = ReplayAdapter([])
    assert not a.enabled and a.blocker


# ---------------------------------------------------------------------------- disabled / gated providers
@pytest.mark.parametrize("cls", [PragmaticPlayAdapter, EvolutionAdapter, PlaytechAdapter])
async def test_real_studios_are_disabled_with_blocker(cls):
    a = cls()
    assert a.enabled is False and a.status() == "disabled"
    assert "authorised" in a.blocker and "bypass" in a.blocker
    assert await a.discover() == []
    d = TableDescriptor(table_id="x", provider=a.key, provider_table_id="x", physical_key="x", table_name="x")
    with pytest.raises(ProviderUnavailable):
        async for _ in a.stream(d):
            pass
    info = a.info()
    assert info["enabled"] is False and info["blocker"] == a.blocker and info["simulated"] is False


async def test_screen_requires_url_and_authorisation():
    assert not ScreenAdapter().enabled
    a = ScreenAdapter("https://example.invalid/table", authorized=False)
    assert not a.enabled and "BJR_SCREEN_AUTHORIZED" in a.blocker
    assert await a.discover() == []
    b = ScreenAdapter("https://example.invalid/table", authorized=True)
    assert b.enabled
    (d,) = await b.discover()
    assert d.source == EventSource.VISION and not d.is_simulated
    assert not d.rules.rules_confirmed, "rules of a screen table are unconfirmed until configured"


def test_build_registry_lists_every_provider():
    s = Settings(providers_enabled=["simulated"], database_url="none", sim_tables=4)
    reg = build_registry(s)
    keys = [a.key for a in reg.all()]
    assert set(keys) == {"simulated", "vision_sim", "replay", "structured_feed", "screen", "desktop", "pragmatic", "evolution", "playtech"}
    assert [a.key for a in reg.enabled()] == ["simulated"]
    vis = reg.get("vision_sim")
    assert not vis.enabled and "BJR_PROVIDERS_ENABLED" in vis.blocker
    assert "pragmatic" in reg and "nope" not in reg


def test_registry_rejects_duplicates():
    reg = ProviderRegistry()
    reg.register(PlaytechAdapter())
    with pytest.raises(ValueError):
        reg.register(PlaytechAdapter())


def test_settings_parse_provider_list(monkeypatch):
    monkeypatch.setenv("BJR_PROVIDERS_ENABLED", "simulated, replay")
    assert Settings().providers_enabled == ["simulated", "replay"]
    monkeypatch.setenv("BJR_PROVIDERS_ENABLED", json.dumps(["vision_sim"]))
    assert Settings().providers_enabled == ["vision_sim"]
    monkeypatch.setenv("BJR_PROVIDERS_ENABLED", "simulated,bogus")
    with pytest.raises(Exception):
        Settings()
