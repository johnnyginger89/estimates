"""TableManager: high-speed monitoring, isolation, worker limit, reconnection, staleness, recovery."""

from __future__ import annotations

import asyncio
import time
from typing import AsyncIterator, Optional

import pytest

from bjradar.alerts.channels import BrowserChannel
from bjradar.alerts.engine import AlertConfig, AlertEngine
from bjradar.config import Settings
from bjradar.core.events import EventSource, RoundEnded, ShoeStarted
from bjradar.monitor.manager import TableManager, WorkerLimiter
from bjradar.providers.base import ProviderAdapter, ProviderConnectionError, ProviderRegistry, TableDescriptor
from bjradar.providers.game import BlackjackGame
from bjradar.providers.replay import ReplayAdapter, EventRecorder
from bjradar.providers.simulated import MAX_SPEED, SimulatedAdapter, _base_specs
from bjradar.storage import Store

FAIL = "FAIL"
HANG = "HANG"


def settings(**kw) -> Settings:
    base = dict(
        database_url="none",
        providers_enabled=["simulated"],
        reconnect_base_s=0.01,
        reconnect_max_s=0.05,
        stale_after_s=30.0,
        persist_interval_s=0.05,
        broadcast_hz=4,
    )
    base.update(kw)
    return Settings(**base)


def game_events(n_rounds: int, *, seed: int = 1, game_id: str = "sim-10", seq0: int = 1) -> list:
    """Real dealt events of a fresh-start exact table (starts with a confirmed ShoeStarted)."""
    spec = next(s for s in _base_specs() if s.game_id == game_id)
    game = BlackjackGame(game_id, spec.profile, seed=seed, start_mid_shoe=False)
    out, done = [], 0
    for _, ev in game.events():
        if ev is None:
            continue
        ev.seq = seq0 + len(out)
        ev.ts = time.time()
        out.append(ev)
        if isinstance(ev, RoundEnded):
            done += 1
            if done >= n_rounds:
                break
    return out


def descriptor(table_id: str, *, physical_key: Optional[str] = None, rules=None, simulated: bool = True) -> TableDescriptor:
    spec = next(s for s in _base_specs() if s.game_id == "sim-10")
    return TableDescriptor(
        table_id=table_id,
        provider="fake",
        provider_table_id=table_id,
        physical_key=physical_key or f"fake:{table_id}",
        table_name=f"Fake {table_id}",
        casino="Fake casino",
        url=f"https://fake.invalid/{table_id}",
        rules=rules or spec.profile.rules,
        is_simulated=simulated,
        source=EventSource.SIMULATED,
        min_bet=10,
        max_bet=1000,
        seats_total=7,
    )


class ScriptedAdapter(ProviderAdapter):
    """Each ``stream()`` call plays the next scripted connection: items, then FAIL / HANG / end."""

    key = "fake"
    name = "Fake provider"
    simulated = True

    def __init__(self, descs: list[TableDescriptor], connections: dict[str, list[list]]) -> None:
        super().__init__()
        self.descs = descs
        self.connections = {k: list(v) for k, v in connections.items()}
        self.calls: dict[str, int] = {}
        self.open_streams = 0

    async def discover(self) -> list[TableDescriptor]:
        return [d.model_copy(deep=True) for d in self.descs]

    async def stream(self, table: TableDescriptor) -> AsyncIterator:
        n = self.calls.get(table.table_id, 0)
        self.calls[table.table_id] = n + 1
        script = self.connections.get(table.table_id, [])
        items = script[n] if n < len(script) else [HANG]
        self.open_streams += 1
        try:
            for item in items:
                if item == FAIL:
                    raise ProviderConnectionError("scripted drop")
                if item == HANG:
                    await asyncio.Event().wait()
                if not isinstance(item, (str, TableDescriptor)):
                    item = item.model_copy(update={"table_id": table.table_id, "ts": time.time()})
                yield item
                await asyncio.sleep(0)
            await asyncio.Event().wait()
        finally:
            self.open_streams -= 1


def registry(*adapters: ProviderAdapter) -> ProviderRegistry:
    reg = ProviderRegistry()
    for a in adapters:
        reg.register(a)
    return reg


async def wait_for(pred, timeout: float = 5.0, interval: float = 0.01) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if pred():
            return
        await asyncio.sleep(interval)
    raise AssertionError("condition not reached in time")


# ---------------------------------------------------------------------------- limiter
async def test_worker_limiter_resizes():
    lim = WorkerLimiter(1)
    await lim.acquire()
    waiter = asyncio.create_task(lim.acquire())
    await asyncio.sleep(0.01)
    assert not waiter.done() and lim.waiting == 1
    await lim.set_limit(2)
    await asyncio.wait_for(waiter, 1)
    assert lim.active == 2
    await lim.release()
    await lim.release()
    assert lim.active == 0


# ---------------------------------------------------------------------------- high speed
async def test_many_tables_at_high_speed_are_independent():
    reg = registry(SimulatedAdapter(10, speed=MAX_SPEED, seed=21, p_disconnect=0.0, p_miss=0.0))
    m = TableManager(settings(), reg)
    await m.start()
    try:
        await wait_for(lambda: all(st.events_total > 400 for st in m.tables.values()), timeout=20)
        assert len(m.tables) == 10
        for tid, st in m.tables.items():
            assert st.tracker.table_id == tid
            assert st.monitor_state == "active" and st.connection == "connected"
        rows = {r["table_id"]: r for r in m.rows()}
        assert rows["sim-5"]["count"]["status"] == "unsupported"  # CSM
        assert rows["sim-7"]["count"]["status"] == "valid"  # fresh start, exact feed
        # every table has its own shoe state
        dealt = {tid: st.tracker.n_counted for tid, st in m.tables.items()}
        assert len(set(dealt.values())) > 5
        info = m.system_info()
        assert info["tables_monitored"] == 10 and info["events_total"] >= 4000
        assert info["latency_ms_p95"] is not None and info["latency_ms_p95"] < 1000
        assert m.data_mode() == "simulated"
        for r in rows.values():
            assert r["is_simulated"] is True
            if r["count"]["status"] != "valid":
                assert r["condition"] == "grey" and r["wager"]["amount"] == 0
    finally:
        await m.stop()
        await reg.close()


async def test_one_table_failure_does_not_affect_another():
    a, b = descriptor("A"), descriptor("B")
    evs, evs_b = game_events(6, seed=1), game_events(6, seed=2)
    adapter = ScriptedAdapter([a, b], {"A": [evs + [FAIL]], "B": [evs_b + [HANG]]})
    adapter.supports_reconnect = False
    m = TableManager(settings(), registry(adapter))
    await m.start()
    try:
        await wait_for(lambda: m.tables["A"].monitor_state == "ended" and m.tables["B"].events_total == len(evs_b))
        ra, rb = m.row("A"), m.row("B")
        assert ra["count"]["status"] == "invalid" and ra["connection"] == "disconnected"
        assert rb["count"]["status"] == "valid" and rb["connection"] == "connected"
    finally:
        await m.stop()


# ---------------------------------------------------------------------------- worker limit
async def test_worker_limit_queues_tables():
    descs = [descriptor(f"T{i}") for i in range(5)]
    adapter = ScriptedAdapter(descs, {d.table_id: [game_events(1, seed=i) + [HANG]] for i, d in enumerate(descs)})
    m = TableManager(settings(worker_limit=2), registry(adapter))
    await m.start()
    try:
        await wait_for(lambda: sum(st.monitor_state == "active" for st in m.tables.values()) == 2)
        await asyncio.sleep(0.05)
        states = sorted(st.monitor_state for st in m.tables.values())
        assert states == ["active", "active", "queued", "queued", "queued"]
        assert adapter.open_streams == 2
        queued = [m.row(t) for t, st in m.tables.items() if st.monitor_state == "queued"]
        for r in queued:
            assert r["connection"] == "disconnected" and r["condition"] == "grey"
            assert "Queued" in r["condition_reason"] or any("Queued" in b for b in r["advantage"]["blockers"])
        assert m.system_info()["tables_queued"] == 3
        await m.set_worker_limit(5)
        await wait_for(lambda: all(st.monitor_state == "active" for st in m.tables.values()))
        assert adapter.open_streams == 5
    finally:
        await m.stop()


# ---------------------------------------------------------------------------- reconnection
async def test_reconnects_flaky_adapter_with_backoff():
    d = descriptor("F")
    evs = game_events(8)
    part1, part2 = evs[:30], evs[30:]
    # connection 1 drops after 30 events, connection 2 fails immediately, connection 3 resumes
    adapter = ScriptedAdapter([d], {"F": [part1 + [FAIL], [FAIL], part2 + [HANG]]})
    received: list[dict] = []
    alerts = AlertEngine(AlertConfig(cooldown_s=0), {"browser": BrowserChannel(received.append)})
    m = TableManager(settings(), registry(adapter), alerts=alerts)
    await m.start()
    try:
        await wait_for(lambda: m.tables["F"].events_total == len(evs))
        st = m.tables["F"]
        assert adapter.calls["F"] == 3
        assert st.reconnect_attempts == 2
        assert st.connection == "connected" and st.last_error is None
        row = m.row("F")
        # events of the outage may be missing: the count stays invalid until the next confirmed shoe
        assert row["count"]["status"] == "invalid"
        assert row["condition"] == "grey" and row["wager"]["amount"] == 0
        await asyncio.sleep(0.05)
        kinds = [a.get("alert", a)["kind"] for a in received]
        assert kinds.count("disconnect") == 1, kinds
    finally:
        await m.stop()
        await alerts.close()


async def test_count_recovers_at_next_confirmed_shoe_after_reconnect():
    d = descriptor("G")
    evs = game_events(80)  # spans several shoes
    first_shoe_end = next(i for i, e in enumerate(evs) if isinstance(e, ShoeStarted) and i > 5)
    adapter = ScriptedAdapter([d], {"G": [evs[:20] + [FAIL], evs[25:] + [HANG]]})  # 5 events lost
    m = TableManager(settings(), registry(adapter))
    await m.start()
    try:
        await wait_for(lambda: m.tables["G"].events_total == 20 + len(evs) - 25)
        assert first_shoe_end > 25
        snap = m.tables["G"].tracker.snapshot()
        assert snap.status == "valid", "a new confirmed shoe makes the count valid again"
    finally:
        await m.stop()


# ---------------------------------------------------------------------------- staleness
async def test_stale_table_is_grey():
    d = descriptor("S")
    adapter = ScriptedAdapter([d], {"S": [game_events(2) + [HANG]]})
    m = TableManager(settings(stale_after_s=0.2), registry(adapter))
    await m.start()
    try:
        await wait_for(lambda: m.tables["S"].events_total > 0)
        await asyncio.sleep(0.05)
        r = m.row("S")
        assert r["stale"] is False and r["count"]["status"] == "valid"
        await asyncio.sleep(0.35)
        r = m.row("S")
        assert r["stale"] is True and r["staleness_s"] > 0.2
        assert r["condition"] == "grey" and r["wager"]["amount"] == 0
        assert r["connection"] == "connected"
        # the broadcast loop re-evaluates on the stale transition too
        rows = {x["table_id"]: x for x in m.rows()}
        assert rows["S"]["stale"] is True
    finally:
        await m.stop()


# ---------------------------------------------------------------------------- dedupe
async def test_dedupe_by_key_and_by_card_fingerprint():
    reg = registry(SimulatedAdapter(12, speed=MAX_SPEED, seed=5, p_disconnect=0.0))
    m = TableManager(settings(), reg)
    await m.start()
    try:
        assert m.merged.get("sim-beta-bj7") == "sim-alpha-bj7", "canonical physical key match"
        await wait_for(lambda: "sim-delta-mirror" in m.merged or "sim-gamma-mirror" in m.merged, timeout=10)
        primary = m.merged.get("sim-delta-mirror") or m.merged.get("sim-gamma-mirror")
        assert primary in ("sim-gamma-mirror", "sim-delta-mirror")
        assert len(m.tables) == 12, "12 physical tables from 14 offerings"
        casinos = {s["casino"] for s in m.tables["sim-alpha-bj7"].sources}
        assert casinos == {"Simulated Casino Alpha", "Simulated Casino Beta"}
        casinos = {s["casino"] for s in m.tables[primary].sources}
        assert casinos == {"Simulated Casino Gamma", "Simulated Casino Delta"}
        assert m.resolve("sim-beta-bj7") is m.tables["sim-alpha-bj7"]
        assert len(m.row("sim-alpha-bj7")["sources"]) == 2
    finally:
        await m.stop()
        await reg.close()


# ---------------------------------------------------------------------------- settings
async def test_count_settings_restart_or_apply():
    d = descriptor("C")
    adapter = ScriptedAdapter([d], {"C": [game_events(5) + [HANG]]})
    m = TableManager(settings(), registry(adapter))
    await m.start()
    try:
        await wait_for(lambda: m.tables["C"].tracker.snapshot().status == "valid" and m.tables["C"].events_total > 30)
        run0 = m.run_id
        assert m.update_count_settings(rounding="floor") is False
        assert m.tables["C"].tracker.config.rounding.value == "floor"
        assert m.tables["C"].tracker.snapshot().status == "valid"
        assert m.update_count_settings(system="ko") is True
        assert m.run_id != run0
        snap = m.tables["C"].tracker.snapshot()
        assert snap.status == "incomplete", "a different counting system restarts the count"
        assert m.tables["C"].tracker.system.key == "ko"
    finally:
        await m.stop()


# ---------------------------------------------------------------------------- replay end
async def test_replay_source_ends(tmp_path):
    path = tmp_path / "r.jsonl"
    rec = EventRecorder(path)
    rec.describe(descriptor("R"))
    evs = game_events(3)
    for e in evs:
        rec.record(e.model_copy(update={"table_id": "R"}))
    rec.close()
    reg = registry(ReplayAdapter([path], speed=MAX_SPEED))
    m = TableManager(settings(providers_enabled=["replay"]), reg)
    await m.start()
    try:
        await wait_for(lambda: m.tables["R"].monitor_state == "ended")
        st = m.tables["R"]
        assert st.events_total == len(evs) and st.connection == "disconnected"
        r = m.row("R")
        assert r["condition"] == "grey" and r["source"] == "replay"
    finally:
        await m.stop()


# ---------------------------------------------------------------------------- crash recovery
async def test_crash_recovery_restarts_counts_incomplete(tmp_path):
    url = f"sqlite+aiosqlite:///{tmp_path / 'rec.db'}"
    d = descriptor("K")
    evs = game_events(12)

    store = Store(url)
    await store.init()
    m1 = TableManager(settings(), registry(ScriptedAdapter([d], {"K": [evs + [HANG]]})), store=store)
    await m1.start()
    await wait_for(lambda: m1.tables["K"].events_total == len(evs))
    assert m1.tables["K"].tracker.snapshot().status == "valid"
    await m1.flush()
    # simulate a crash: no orderly stop of the manager, only the DB handle goes away
    for st in m1.tables.values():
        st.task.cancel()
    for t in m1._tasks:
        t.cancel()
    await asyncio.sleep(0.01)
    await store.close()

    # restart; the source is now mid-shoe (no shoe start in the new connection)
    store2 = Store(url)
    await store2.init()
    mid = [e for e in game_events(20, seq0=1000)[60:] if not isinstance(e, ShoeStarted)][:30]
    adapter2 = ScriptedAdapter([d], {"K": [[HANG], mid + [HANG]]})
    m2 = TableManager(settings(), registry(adapter2), store=store2)
    await m2.start(discover=False)
    try:
        st = m2.tables["K"]
        assert st.monitor_state == "restored" and st.recovered
        r = m2.row("K")
        assert r["count"]["status"] == "incomplete" and r["recovered"] is True
        assert r["condition"] == "grey"
        assert any("restarted" in b for b in r["advantage"]["blockers"])
        shoes = await store2.load_shoes("K")
        assert shoes, "shoe history survives the restart"
        hist = await store2.load_history("K")
        assert hist
        await m2.discover()
        await wait_for(lambda: m2.tables["K"].monitor_state == "active")
        assert m2.tables["K"].tracker.snapshot().status == "incomplete", "never silently resumed"
    finally:
        await m2.stop()
        await store2.close()


async def test_persistence_writes_cards_and_history(tmp_path):
    url = f"sqlite+aiosqlite:///{tmp_path / 'p.db'}"
    store = Store(url)
    await store.init()
    d = descriptor("P")
    evs = game_events(10)
    m = TableManager(settings(), registry(ScriptedAdapter([d], {"P": [evs + [HANG]]})), store=store)
    await m.start()
    try:
        await wait_for(lambda: m.tables["P"].events_total == len(evs))
        await m.flush()
        cards = await store.load_cards("P")
        n_cards = m.tables["P"].tracker.n_counted
        assert len(cards) >= n_cards  # + burn-card slots (unseen)
        assert sum(1 for c in cards if c.get("rank")) == n_cards
        stats = await store.card_stats()
        assert stats["P"]["counted"] == n_cards and stats["P"]["missed"] == 0
        tables = await store.load_tables()
        assert tables[0]["table_id"] == "P" and tables[0]["descriptor"]["table_name"] == "Fake P"
        detail = await m.detail("P")
        assert detail["table_id"] == "P" and len(detail["cards"]) > 0 and detail["history"]
        assert detail["strategy_chart"] and detail["advantage_curve"] and detail["sources_detail"]
    finally:
        await m.stop()
        await store.close()
