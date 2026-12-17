"""TableManager: one ShoeTracker per physical table, one asyncio worker per table.

Responsibilities
----------------
* **Discovery & dedupe.** Tables from every enabled adapter are added once per
  *physical* table: descriptors whose canonicalised ``physical_key`` matches an
  existing table become extra ``sources`` of it (no second worker). Tables with
  different keys whose card sequences are identical for three consecutive
  rounds (>= 4 cards each) are merged at run time (card-sequence fingerprint);
  the secondary worker is stopped and its casino/URL kept in ``sources``.
* **Workers.** One asyncio task per table, admitted by a resizable limiter
  (``worker_limit``). Tables beyond the limit wait with ``monitor_state =
  "queued"`` (their ``connection`` is ``"disconnected"``).
* **Reconnection.** When a stream fails, ``ConnectionLost`` is applied to the
  tracker (count invalid until the next confirmed shoe unless the source
  re-delivers the gap) and - only where the adapter allows it - the stream is
  reopened after ``min(max, base * 2^n) * U(0.5, 1.5)`` seconds. After a
  reconnection ``ConnectionRestored(gap_free=False)`` is injected unless the
  adapter itself vouches for a gap-free resume.
* **Metrics.** Latency = local receipt time - source timestamp; staleness =
  now - last receipt; events/s per table and overall. A table is *stale* when
  nothing arrived for ``stale_after_s`` or when the median of its recent
  latencies (source lag) exceeds ``stale_after_s``.
* **Replay.** Tables whose source is a replayed recording are never live: their
  rows are grey (no wager, no opportunity alerts) and ``data_mode`` is never
  ``live`` while one is monitored.
* **Rows & broadcast.** ``TableRow`` dicts (see ARCHITECTURE.md) are computed
  with the advantage model and the betting module and pushed to subscribers at
  most ``broadcast_hz`` (<= 4) times per second per table.
* **Alerts & paper.** Rows and tracker notices go through the
  :class:`~bjradar.alerts.engine.AlertEngine`; at each round start a paper bet
  is recorded if paper mode is on and the hypothetical wager is positive (sized
  from the current paper bankroll). An open paper bet whose round cannot be
  observed to its end (disconnect, count invalidated, new shoe, count restart,
  next round without a round end, source ended, monitor stopped) is voided,
  never settled.
* **Persistence.** Tables, shoes, card slots (per completed round), history
  points, alerts and paper bets are written in batches every
  ``persist_interval_s`` seconds.
* **Crash recovery.** On start, table metadata is reloaded from the database;
  every tracker starts fresh in ``incomplete`` state (``recovered=True``) - the
  count never silently resumes and becomes valid only after the next confirmed
  shoe. Persisted shoe history / history points remain available.
"""

from __future__ import annotations

import asyncio
import logging
import random
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from bjradar.betting.strategy import BettingConfig
from bjradar.core.counting import CountConfig, DeckEstimation, TrueCountRounding
from bjradar.core.events import (
    CardMissed,
    CardObserved,
    ConnectionLost,
    ConnectionRestored,
    RoundEnded,
    RoundStarted,
)
from bjradar.core.shoe import ShoeTracker
from bjradar.ev.advantage import AdvantageModel
from bjradar.sim.strategy import compute_basic_strategy

from ..alerts.engine import AlertEngine
from ..config import Settings
from ..paper.ledger import PaperBet, PaperLedger
from ..providers.base import ProviderAdapter, ProviderRegistry, TableDescriptor, canonical_physical_key
from .health import HealthMonitor, LatencyStats, RateMeter
from .rows import condition_reason, derive_shoe_status, evaluate_table, is_replay

log = logging.getLogger(__name__)

__all__ = ["TableManager", "TableState", "WorkerLimiter"]

FINGERPRINT_ROUNDS = 3
#: per-kind cap of rows waiting to be written while the database is failing
MAX_PENDING_ROWS = 200_000
#: a worker yields to the event loop after this many consecutive items
YIELD_EVERY = 64
FINGERPRINT_MIN_CARDS = 4


class WorkerLimiter:
    """Counting limiter whose limit can be changed at run time."""

    def __init__(self, limit: int) -> None:
        self.limit = max(1, int(limit))
        self.active = 0
        self.waiting = 0
        self._cond = asyncio.Condition()

    async def acquire(self) -> None:
        async with self._cond:
            self.waiting += 1
            try:
                await self._cond.wait_for(lambda: self.active < self.limit)
            finally:
                self.waiting -= 1
            self.active += 1

    async def release(self) -> None:
        async with self._cond:
            self.active = max(0, self.active - 1)
            self._cond.notify_all()

    async def set_limit(self, limit: int) -> None:
        async with self._cond:
            self.limit = max(1, int(limit))
            self._cond.notify_all()


@dataclass
class TableState:
    table_id: str
    descriptor: TableDescriptor
    adapter_key: str
    canonical_key: str
    tracker: ShoeTracker
    run_id: str
    sources: list[dict] = field(default_factory=list)
    connection: str = "disconnected"
    monitor_state: str = "pending"  # pending | queued | active | ended | merged | restored | stopped
    started_ts: float = field(default_factory=time.time)
    last_event_local: Optional[float] = None
    last_latency_ms: Optional[float] = None
    latency: LatencyStats = field(default_factory=lambda: LatencyStats(500))
    rate: RateMeter = field(default_factory=RateMeter)
    events_total: int = 0
    task: Optional[asyncio.Task] = None
    reconnect_attempts: int = 0
    last_error: Optional[str] = None
    dirty: bool = True
    last_broadcast: float = 0.0
    last_row: Optional[dict] = None
    last_stale: Optional[bool] = None
    recovered: bool = False
    merged_into: Optional[str] = None
    # persistence cursors
    card_log_ref: Optional[list] = None
    card_log_done: int = 0
    hist_last: Any = None
    last_table_persist: float = 0.0
    # fingerprint
    fp_round: Optional[str] = None
    fp_cards: list = field(default_factory=list)
    fp_hashes: deque = field(default_factory=lambda: deque(maxlen=FINGERPRINT_ROUNDS))


def _table_key(desc: TableDescriptor) -> str:
    """Dedupe key of a table. A blank physical key identifies nothing: such a table is
    never merged with another one."""
    ckey = canonical_physical_key(desc.physical_key or "")
    if not ckey.strip():
        return f"__unkeyed__:{desc.provider}:{desc.table_id}"
    return ckey


def _source_entry(desc: TableDescriptor) -> dict:
    return {"casino": desc.casino, "url": desc.url, "table_id": desc.table_id, "provider": desc.provider}


class TableManager:
    """Owns every monitored table (see module docstring)."""

    def __init__(
        self,
        settings: Settings,
        registry: ProviderRegistry,
        *,
        store=None,
        alerts: Optional[AlertEngine] = None,
        paper: Optional[PaperLedger] = None,
        betting: Optional[BettingConfig] = None,
        recorder=None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.settings = settings
        self.registry = registry
        self.store = store
        self.alerts = alerts
        self.paper = paper or PaperLedger((betting or BettingConfig()).bankroll)
        self.betting = betting or BettingConfig()
        self.recorder = recorder
        self.clock = clock
        self.count_config: CountConfig = settings.count_config()
        self.stale_after_s = settings.stale_after_s
        self.limiter = WorkerLimiter(settings.worker_limit)
        self.boot_id = uuid.uuid4().hex[:8]
        self.epoch = 0
        self.tables: dict[str, TableState] = {}
        self.merged: dict[str, str] = {}
        self._by_pkey: dict[str, str] = {}
        self._fp_index: dict[int, str] = {}
        self._restored: dict[str, dict] = {}
        self.subscribers: set[asyncio.Queue] = set()
        self.health = HealthMonitor()
        self.rate = RateMeter()
        self.latency = LatencyStats(5000)
        self._tasks: list[asyncio.Task] = []
        self._stopping = False
        self.started_ts = clock()
        self.persist_errors = 0
        self.persist_dropped = 0
        self.persist_last_error: Optional[str] = None
        self._flush_lock = asyncio.Lock()
        self._pending: dict[str, list] = {k: [] for k in ("tables", "shoes", "cards", "history", "alerts", "paper_bets")}
        self._pnl_cache: tuple[float, float, Optional[float], float] = (0.0, 0.0, None, -1.0)
        self._pnl_key: tuple = ()
        self.rows_computed = 0
        self.row_time_s = 0.0
        if self.paper.on_change is None:
            self.paper.on_change = self._on_paper_change
        if self.alerts is not None and self.alerts.on_alert is None:
            self.alerts.on_alert = self._on_alert

    # ================================================================== lifecycle
    @property
    def run_id(self) -> str:
        return f"{self.boot_id}-e{self.epoch}"

    async def start(self, *, discover: bool = True) -> None:
        loop = asyncio.get_running_loop()
        if self.store is not None:
            await self._restore()
        if discover:
            await self.discover()
        self._tasks.append(loop.create_task(self._broadcast_loop(), name="bjr-broadcast"))
        self._tasks.append(loop.create_task(self._system_loop(), name="bjr-system"))
        if self.store is not None:
            self._tasks.append(loop.create_task(self._persist_loop(), name="bjr-persist"))

    async def discover(self) -> int:
        """Query every enabled adapter and start workers for new tables."""
        added = 0
        for adapter in self.registry.enabled():
            try:
                descs = await adapter.discover()
                adapter.last_error = None if adapter.last_error is None or descs else adapter.last_error
            except Exception as exc:
                adapter.last_error = f"discovery failed: {exc}"
                log.warning("discovery failed for %s: %s", adapter.key, exc)
                continue
            for d in descs:
                if self.add_table(d, adapter):
                    added += 1
        return added

    async def stop(self) -> None:
        self._stopping = True
        for st in self.tables.values():
            if st.task is not None and not st.task.done():
                st.task.cancel()
        for t in self._tasks:
            t.cancel()
        all_tasks = [st.task for st in self.tables.values() if st.task is not None] + self._tasks
        if all_tasks:
            await asyncio.gather(*all_tasks, return_exceptions=True)
        for st in self.tables.values():
            if st.monitor_state not in ("merged", "ended", "restored"):
                st.monitor_state = "stopped"
            self._void_paper(st, "monitoring stopped before the round end")
            self._collect(st, cards=True, force_table=True)
        if self.store is not None:
            await self._flush()
        if self.recorder is not None:
            self.recorder.flush()

    # ================================================================== tables
    def _new_tracker(self, desc: TableDescriptor) -> ShoeTracker:
        cfg = CountConfig(**{k: getattr(self.count_config, k) for k in CountConfig.__dataclass_fields__ if k != "extra"})
        return ShoeTracker(desc.table_id, desc.rules, cfg)

    def add_table(self, desc: TableDescriptor, adapter: ProviderAdapter, *, start: bool = True) -> bool:
        """Add a table (or record it as an extra source of an existing physical table)."""
        if desc.table_id in self.tables or desc.table_id in self.merged:
            existing = self.tables.get(desc.table_id)
            if existing is not None and existing.monitor_state == "restored":
                # rediscovered after a restart: attach the provider and start monitoring.
                # The tracker was built from the *persisted* descriptor; the rules (decks,
                # shuffle method) may have changed since, so it is rebuilt from the current
                # descriptor (it has seen no events: nothing is lost).
                existing.descriptor = desc
                existing.adapter_key = adapter.key
                existing.monitor_state = "pending"
                existing.tracker = self._new_tracker(desc)
                existing.run_id = self.run_id
                existing.card_log_ref = None
                existing.card_log_done = 0
                existing.hist_last = None
                entry = _source_entry(desc)
                if entry not in existing.sources:
                    existing.sources.append(entry)
                ckey = _table_key(desc)
                if ckey != existing.canonical_key:
                    if self._by_pkey.get(existing.canonical_key) == existing.table_id:
                        del self._by_pkey[existing.canonical_key]
                    existing.canonical_key = ckey
                    self._by_pkey.setdefault(ckey, existing.table_id)
                existing.dirty = True
                self._queue_table(existing)
                if self.recorder is not None:
                    self.recorder.describe(desc)
                if start:
                    self._start_worker(existing)
                return True
            return False
        ckey = _table_key(desc)
        primary_id = self._by_pkey.get(ckey)
        inherited_sources: list[dict] = []
        if primary_id is not None and primary_id in self.tables and self.tables[primary_id].monitor_state == "restored":
            # The primary is a restored entry without a worker or a live source (its own
            # offering was not rediscovered). Merging into it would leave the physical
            # table unmonitored: promote this offering to primary instead.
            dead = self.tables.pop(primary_id)
            inherited_sources = list(dead.sources)
            self.merged[primary_id] = desc.table_id
            for k, v in list(self.merged.items()):
                if v == primary_id:
                    self.merged[k] = desc.table_id
            if self._by_pkey.get(ckey) == primary_id:
                del self._by_pkey[ckey]
            self.paper.void(primary_id, "table replaced by another offering of the same physical table")
            log.info("restored table %s replaced by %s (same physical key %s)", primary_id, desc.table_id, ckey)
            primary_id = None
        if primary_id is not None and primary_id in self.tables:
            prim = self.tables[primary_id]
            entry = _source_entry(desc)
            if entry not in prim.sources:
                prim.sources.append(entry)
            self.merged[desc.table_id] = primary_id
            prim.dirty = True
            self._queue_table(prim)
            log.info("table %s merged into %s (same physical key %s)", desc.table_id, primary_id, ckey)
            return False
        st = TableState(
            table_id=desc.table_id,
            descriptor=desc,
            adapter_key=adapter.key,
            canonical_key=ckey,
            tracker=self._new_tracker(desc),
            run_id=self.run_id,
            sources=[*inherited_sources, *([] if _source_entry(desc) in inherited_sources else [_source_entry(desc)])],
            started_ts=self.clock(),
        )
        if desc.table_id in self._restored or inherited_sources:
            st.recovered = True
        self.tables[desc.table_id] = st
        self._by_pkey[ckey] = desc.table_id
        self._queue_table(st)
        if self.recorder is not None:
            self.recorder.describe(desc)
        if start:
            self._start_worker(st)
        return True

    async def remove_table(self, table_id: str, reason: str = "removed") -> bool:
        """Stop monitoring one table at run time (other tables are not touched).

        Its worker is cancelled, an open paper bet is voided, pending persistence is flushed for it and
        subscribers get a fresh snapshot. Re-adding the same ``table_id`` later starts a new count
        (incomplete until the next confirmed shoe)."""
        st = self.tables.get(table_id)
        if st is None:
            return False
        st.monitor_state = "stopped"
        task = st.task
        if task is not None and not task.done() and task is not asyncio.current_task():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        self._void_paper(st, f"table removed before the round end ({reason})")
        self._collect(st, cards=True, force_table=True)
        self.tables.pop(table_id, None)
        if self._by_pkey.get(st.canonical_key) == table_id:
            del self._by_pkey[st.canonical_key]
        for k, v in list(self.merged.items()):
            if v == table_id:
                del self.merged[k]
        log.info("table %s removed (%s)", table_id, reason)
        self._broadcast({"type": "snapshot", "tables": self.rows()})
        return True

    def replace_descriptor(self, table_id: str, desc: TableDescriptor) -> bool:
        """Metadata update of a running table (e.g. a new display name); the count restarts only if the
        shoe description (decks / shuffle method) changed."""
        st = self.tables.get(table_id)
        if st is None:
            return False
        self._update_descriptor(st, desc)
        return True

    def _start_worker(self, st: TableState) -> None:
        st.task = asyncio.get_running_loop().create_task(self._worker(st), name=f"bjr-table-{st.table_id}")

    async def _restore(self) -> None:
        """Crash recovery: reload table metadata; counts restart (incomplete) - never resumed."""
        try:
            rows = await self.store.load_tables()
        except Exception as exc:
            log.error("could not load persisted tables: %s", exc)
            return
        horizon = self.clock() - 6 * 3600
        for r in rows:
            self._restored[r["table_id"]] = r
            if r.get("last_seen", 0) < horizon or r["table_id"] in self.tables:
                continue
            try:
                desc = TableDescriptor.model_validate(r["descriptor"])
            except Exception:
                continue
            st = TableState(
                table_id=desc.table_id,
                descriptor=desc,
                adapter_key=desc.provider,
                canonical_key=_table_key(desc),
                tracker=self._new_tracker(desc),
                run_id=self.run_id,
                sources=list(r.get("sources") or [_source_entry(desc)]),
                monitor_state="restored",
                recovered=True,
                started_ts=self.clock(),
            )
            self.tables[desc.table_id] = st
            self._by_pkey[st.canonical_key] = desc.table_id
        log.info("restored metadata of %d tables (counts restart incomplete)", len(self._restored))

    # ================================================================== worker
    def _backoff(self, attempt: int) -> float:
        base = self.settings.reconnect_base_s * (2 ** min(attempt, 16))
        return min(self.settings.reconnect_max_s, base) * random.uniform(0.5, 1.5)

    def _set_connection(self, st: TableState, new: str, reason: str = "") -> None:
        old = st.connection
        if old == new:
            return
        st.connection = new
        st.dirty = True
        if self.alerts is not None and st.monitor_state != "ended":
            row = st.last_row or self._light_row(st)
            for a in self.alerts.on_connection(row, old, new, reason):
                self.alerts.submit(a)

    async def _worker(self, st: TableState) -> None:
        adapter = self.registry.get(st.adapter_key)
        st.monitor_state = "queued"
        st.dirty = True
        await self.limiter.acquire()
        try:
            st.monitor_state = "active"
            st.dirty = True
            attempt = 0
            resumed = False
            n_items = 0
            while not self._stopping and st.merged_into is None:
                if resumed:
                    self._set_connection(st, "reconnecting")
                agen = adapter.stream(st.descriptor)
                try:
                    first = True
                    async for item in agen:
                        if first:
                            first = False
                            attempt = 0
                            self._set_connection(st, "connected")
                            st.last_error = None
                            if resumed and not isinstance(item, ConnectionRestored):
                                self._apply(st, ConnectionRestored(table_id=st.table_id, gap_free=False, source=st.descriptor.source))
                        self._handle(st, item)
                        if st.merged_into is not None:
                            return
                        n_items += 1
                        if n_items % YIELD_EVERY == 0:
                            # a queue with items never suspends: let other tables / the API run
                            await asyncio.sleep(0)
                    if not adapter.supports_reconnect:
                        st.monitor_state = "ended"
                        st.dirty = True
                        st.connection = "disconnected"
                        self._void_paper(st, "source ended before the round end")
                        self._collect(st, cards=True, force_table=True)
                        return
                    raise ConnectionError("stream ended unexpectedly")
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    reason = f"{type(exc).__name__}: {exc}"
                    st.last_error = reason
                    if st.tracker.connected:
                        self._apply(st, ConnectionLost(table_id=st.table_id, reason=reason, source=st.descriptor.source))
                    self._void_paper(st, "disconnected before the round end")
                    resumed = True
                    if not adapter.supports_reconnect:
                        st.monitor_state = "ended"
                        self._set_connection(st, "disconnected", reason)
                        return
                    self._set_connection(st, "reconnecting", reason)
                    delay = self._backoff(attempt)
                    attempt += 1
                    st.reconnect_attempts += 1
                    await asyncio.sleep(delay)
                finally:
                    aclose = getattr(agen, "aclose", None)
                    if aclose is not None:
                        try:
                            await aclose()
                        except Exception:  # pragma: no cover - generator already failed
                            pass
        finally:
            await self.limiter.release()

    # ================================================================== event handling
    def _apply(self, st: TableState, ev) -> list:
        """Apply an event generated by the manager itself (``ConnectionLost`` /
        ``ConnectionRestored(gap_free=False)``). It is recorded like adapter events so
        that a replay of the recording sees the outage (and invalidates the count)."""
        if self.recorder is not None:
            self.recorder.record(ev, st.descriptor)
        notices = st.tracker.apply(ev)
        st.dirty = True
        self._void_on_notices(st, notices)
        self._after_apply(st, notices)
        return notices

    def _handle(self, st: TableState, item) -> None:
        if isinstance(item, TableDescriptor):
            self._update_descriptor(st, item)
            return
        ev = item
        if ev.table_id != st.table_id:
            ev = ev.model_copy(update={"table_id": st.table_id})
        now = self.clock()
        ev.received_ts = now
        lat = (now - ev.ts) * 1000.0
        st.last_latency_ms = lat
        st.latency.add(lat)
        self.latency.add(lat)
        st.rate.add(1, now)
        self.rate.add(1, now)
        st.events_total += 1
        st.last_event_local = now
        if self.recorder is not None:
            self.recorder.record(ev, st.descriptor)

        notices = st.tracker.apply(ev)
        st.dirty = True
        # before a paper bet may be opened for this event (RoundStarted). A shoe
        # confirmed *by* a RoundEnded follows a fully observed round: that bet settles.
        self._void_on_notices(
            st, [n for n in notices if not (isinstance(ev, RoundEnded) and n.kind == "new_shoe")]
        )

        if isinstance(ev, (CardObserved, CardMissed)):
            if st.fp_round != ev.round_id:
                st.fp_round, st.fp_cards = ev.round_id, []
            if isinstance(ev, CardMissed):
                st.fp_cards.append("?")
            elif ev.rank is not None:
                st.fp_cards.append(ev.rank)
            elif ev.value is not None:  # value-only observation (no rank)
                st.fp_cards.append(f"v{ev.value}")
        elif isinstance(ev, RoundStarted):
            st.fp_round, st.fp_cards = ev.round_id, []
            if ev.players is not None:
                st.descriptor.players = ev.players
                if st.descriptor.seats_total:
                    st.descriptor.seats_available = max(st.descriptor.seats_total - ev.players, 0)
            self._paper_round_start(st, ev)
        elif isinstance(ev, RoundEnded):
            if self.paper.enabled or self.paper._open:
                if self.paper.settle(st.table_id, ev.round_id) is not None:
                    self._pnl_cache = (0.0, 0.0, None, -1.0)  # bankroll changed: re-read now
            self._collect(st, cards=True)
            self._fingerprint(st, ev.round_id)
        self._after_apply(st, notices)

    def _after_apply(self, st: TableState, notices: list) -> None:
        if not notices:
            self._collect(st)
            return
        row = None
        for n in notices:
            if n.kind == "new_shoe":
                self._collect(st, cards=True)
            if self.alerts is not None and n.kind in ("new_shoe", "count_invalidated", "unsupported_detected"):
                row = row or self._light_row(st)
                for a in self.alerts.on_notice(row, n.kind, n.detail):
                    self.alerts.submit(a)
        self._collect(st)

    def _void_on_notices(self, st: TableState, notices: list) -> None:
        """An open paper bet whose round can no longer be observed to its end on a
        valid count (count invalidated, new shoe, unsupported shuffle) is voided."""
        for n in notices:
            if n.kind in ("count_invalidated", "new_shoe", "unsupported_detected"):
                self._void_paper(st, f"{n.kind.replace('_', ' ')} before the round end")

    def _void_paper(self, st: TableState, reason: str) -> None:
        """Void the open paper bet of a table whose round can no longer be observed to its end."""
        if self.paper._open.get(st.table_id) is not None:
            self.paper.void(st.table_id, reason)
            self._pnl_cache = (0.0, 0.0, None, -1.0)

    def _light_row(self, st: TableState) -> dict:
        """Identity + count of a table (enough for notice-driven alerts; cheaper than a full row)."""
        d = st.descriptor
        return {
            "table_id": st.table_id,
            "table_name": d.table_name,
            "url": d.url,
            "is_simulated": d.is_simulated,
            "source": d.source.value,
            "is_replay": is_replay(d),
            "uncalibrated": d.uncalibrated,
            "currency": d.currency,
            "count": st.tracker.snapshot().to_dict(),
        }

    def _update_descriptor(self, st: TableState, d: TableDescriptor) -> None:
        old_rules = st.descriptor.rules
        d = d.model_copy(update={"table_id": st.table_id})
        st.descriptor = d
        if d.rules.decks != old_rules.decks or d.rules.shuffle_method != old_rules.shuffle_method:
            # the shoe description changed: the count cannot continue
            self._reset_tracker(st)
        else:
            st.tracker.rules = d.rules
        st.dirty = True
        self._queue_table(st)

    def _paper_round_start(self, st: TableState, ev: RoundStarted) -> None:
        prev = self.paper._open.get(st.table_id)
        if prev is not None and prev.round_id != ev.round_id:
            # the previous round's end was never observed: no outcome is booked for it
            self.paper.void(st.table_id, "round end not observed before the next round")
        if not self.paper.enabled:
            return
        row = self._compute_row(st)
        wager = row["wager"]
        if wager["amount"] <= 0:
            return
        snap = row["count"]
        self.paper.open_bet(
            table_id=st.table_id,
            table_name=st.descriptor.table_name,
            round_id=ev.round_id,
            amount=wager["amount"],
            units=wager["units"],
            advantage=row["advantage"]["mean"],
            true_count=snap.get("true_count"),
            composition=snap.get("composition_remaining"),
            rules=st.descriptor.rules,
            is_simulated=st.descriptor.is_simulated,
        )

    # ------------------------------------------------------------------ fingerprint dedupe
    def _fingerprint(self, st: TableState, round_id: str) -> None:
        cards = st.fp_cards if st.fp_round == round_id else []
        st.fp_round, st.fp_cards = None, []
        if len(cards) < FINGERPRINT_MIN_CARDS or "?" in cards:
            st.fp_hashes.clear()
            return
        st.fp_hashes.append(hash(tuple(cards)))
        if len(st.fp_hashes) < FINGERPRINT_ROUNDS:
            return
        key = hash(tuple(st.fp_hashes))
        other_id = self._fp_index.get(key)
        if other_id is not None and other_id != st.table_id:
            other = self.tables.get(other_id)
            if other is not None and other.merged_into is None and other.monitor_state == "active":
                self._merge(primary=other, secondary=st)
                return
        self._fp_index[key] = st.table_id
        if len(self._fp_index) > 20000:
            for k in list(self._fp_index)[:5000]:
                del self._fp_index[k]

    def _merge(self, *, primary: TableState, secondary: TableState) -> None:
        secondary.merged_into = primary.table_id
        secondary.monitor_state = "merged"
        for s in secondary.sources:
            if s not in primary.sources:
                primary.sources.append(s)
        self.merged[secondary.table_id] = primary.table_id
        self.tables.pop(secondary.table_id, None)
        self.paper.void(secondary.table_id, "table merged into a duplicate")
        primary.dirty = True
        self._queue_table(primary)
        cur = asyncio.current_task()
        if secondary.task is not None and secondary.task is not cur and not secondary.task.done():
            secondary.task.cancel()
        log.info("table %s merged into %s (identical card sequences)", secondary.table_id, primary.table_id)
        self._broadcast({"type": "snapshot", "tables": self.rows()})

    # ================================================================== settings
    async def set_worker_limit(self, n: int) -> None:
        self.settings.worker_limit = int(n)
        await self.limiter.set_limit(n)

    def _reset_tracker(self, st: TableState) -> None:
        self._void_paper(st, "count restarted before the round end")
        self._collect(st, cards=True, force_table=True)
        st.tracker = self._new_tracker(st.descriptor)
        st.run_id = self.run_id
        st.card_log_ref = None
        st.card_log_done = 0
        st.hist_last = None
        st.dirty = True

    def update_count_settings(self, **kw: Any) -> bool:
        """Apply counting settings. Display-only settings (rounding, deck estimation) apply
        immediately; settings that change how cards are counted (system, confidence
        thresholds, shuffle threshold) restart every count (incomplete until the next
        confirmed shoe). Returns whether the counts were restarted."""
        cfg = self.count_config
        restart_keys = {"system", "min_card_confidence", "flag_card_confidence", "shuffle_confirm_threshold"}
        restart = any(k in restart_keys and getattr(cfg, k) != v for k, v in kw.items())
        for k, v in kw.items():
            if k == "rounding":
                v = TrueCountRounding(v)
            elif k == "deck_estimation":
                v = DeckEstimation(v)
            setattr(cfg, k, v)
        if restart:
            self.epoch += 1
            for st in self.tables.values():
                self._reset_tracker(st)
        else:
            for st in self.tables.values():
                st.tracker.config.rounding = cfg.rounding
                st.tracker.config.deck_estimation = cfg.deck_estimation
                st.dirty = True
        return restart

    # ================================================================== rows
    def _pnl(self) -> tuple[float, float, Optional[float]]:
        """Session / daily paper P&L and the effective bankroll for sizing.

        In paper mode the bankroll used for sizing is the *current* paper bankroll
        (start + settled net), never more than the configured bankroll: losses
        reduce sizing and an exhausted paper bankroll blocks the wager. ``None``
        means ``BettingConfig.bankroll``.
        """
        s, d, b, t = self._pnl_cache
        now = self.clock()
        # cached for 0.5 s, but never across a change of the ledger
        key = (self.paper.revision, len(self.paper.bets), self.paper.enabled, self.paper.bankroll_start)
        if now - t > 0.5 or key != self._pnl_key:
            self._pnl_key = key
            if self.paper.enabled:
                s, d = self.paper.session_pnl, self.paper.daily_pnl
                net = sum(x.outcome_net or 0.0 for x in self.paper.settled())
                b = min(float(self.betting.bankroll), self.paper.bankroll_start + net)
            else:
                s, d, b = 0.0, 0.0, None
            self._pnl_cache = (s, d, b, now)
        return s, d, b

    def _source_lag_s(self, st: TableState) -> Optional[float]:
        """Robust delay of the source data (median of the recent latencies, seconds)."""
        m = st.latency.recent_median(9)
        return None if m is None else m / 1000.0

    def _staleness(self, st: TableState, now: float) -> tuple[Optional[float], bool]:
        """Seconds since the last receipt and whether the data is stale.

        Data is stale when nothing arrived for ``stale_after_s`` *or* when the source
        delivers it late: the median recent latency (receipt - source timestamp)
        exceeds ``stale_after_s`` (a lagging / backlogged feed shows rounds that are
        already over).
        """
        if st.last_event_local is None:
            return now - st.started_ts, True
        s = now - st.last_event_local
        lag = self._source_lag_s(st)
        return s, s > self.stale_after_s or (lag is not None and lag > self.stale_after_s)

    def _compute_row(self, st: TableState, now: Optional[float] = None) -> dict:
        t0 = time.perf_counter()
        now = self.clock() if now is None else now
        desc = st.descriptor
        snap = st.tracker.snapshot()
        staleness, stale = self._staleness(st, now)
        connected = st.connection == "connected"
        extra: list[str] = []
        if st.monitor_state == "queued":
            extra.append(f"Queued: worker limit reached ({self.limiter.limit} tables)")
        elif st.monitor_state in ("restored", "ended", "stopped"):
            extra.append({"restored": "Restored after restart: no live source yet", "ended": "Source ended", "stopped": "Monitoring stopped"}[st.monitor_state])
        if st.recovered and snap.status.value != "valid":
            extra.append("Monitor restarted: count restarts at the next confirmed shoe (never resumed)")
        lag = self._source_lag_s(st)
        if lag is not None and lag > self.stale_after_s:
            extra.append(f"Source data delayed {lag:.0f} s (more than {self.stale_after_s:g} s)")
        session_pnl, daily_pnl, bankroll = self._pnl()
        est, wager = evaluate_table(
            desc, st.tracker, snap, stale=stale, connected=connected, betting=self.betting,
            session_pnl=session_pnl, daily_pnl=daily_pnl, extra_blockers=extra, bankroll=bankroll,
        )
        provider = self.registry.get(st.adapter_key) if st.adapter_key in self.registry else None
        row = {
            "table_id": st.table_id,
            "physical_key": desc.physical_key,
            "provider": desc.provider,
            "provider_name": provider.name if provider is not None else desc.provider,
            "table_name": desc.table_name,
            "casino": desc.casino,
            "url": desc.url,
            "is_simulated": desc.is_simulated,
            "min_bet": desc.min_bet,
            "max_bet": desc.max_bet,
            "currency": desc.currency,
            "players": desc.players,
            "seats_total": desc.seats_total,
            "seats_available": desc.seats_available,
            "variant": desc.variant,
            "rules": desc.rules.model_dump(mode="json"),
            "rules_label": desc.rules.short_label(),
            "phase": snap.phase,
            "shuffle_method": desc.rules.shuffle_method.value,
            "shoe_status": derive_shoe_status(snap, desc),
            "connection": st.connection,
            "last_update_ts": st.last_event_local,
            "staleness_s": staleness,
            "stale": stale,
            "latency_ms": st.last_latency_ms,
            "count": snap.to_dict(),
            # an uncalibrated recogniser's count is unverified: no advantage figure at all (only the grey reason)
            "advantage": None if desc.uncalibrated else est.model_dump(mode="json"),
            "wager": wager.model_dump(mode="json"),
            "condition": est.classification,
            "condition_reason": condition_reason(est),
            "sources": [{"casino": s.get("casino"), "url": s.get("url")} for s in st.sources],
            # additive fields
            "monitor_state": st.monitor_state,
            "recovered": st.recovered,
            "events_per_s": st.rate.rate(now),
            "events_total": st.events_total,
            "reconnect_attempts": st.reconnect_attempts,
            "last_error": st.last_error,
            "source": desc.source.value,
            "is_replay": is_replay(desc),
            "source_lag_s": lag,
            "profile": desc.profile,
            "uncalibrated": desc.uncalibrated,
            "self_calibration": desc.self_calibration,
        }
        self.rows_computed += 1
        self.row_time_s += time.perf_counter() - t0
        return row

    def row(self, table_id: str) -> Optional[dict]:
        st = self.tables.get(table_id)
        if st is None:
            return None
        row = self._compute_row(st)
        st.last_row = row
        return row

    def rows(self) -> list[dict]:
        now = self.clock()
        out = []
        for st in list(self.tables.values()):
            if st.last_row is None or st.dirty or st.last_stale is None:
                st.last_row = self._compute_row(st, now)
            else:
                # refresh time-dependent fields only
                staleness, stale = self._staleness(st, now)
                if stale != st.last_row["stale"]:
                    st.last_row = self._compute_row(st, now)
                else:
                    st.last_row["staleness_s"] = staleness
            out.append(st.last_row)
        return out

    def resolve(self, table_id: str) -> Optional[TableState]:
        st = self.tables.get(table_id)
        if st is None and table_id in self.merged:
            st = self.tables.get(self.merged[table_id])
        return st

    async def detail(self, table_id: str, *, history_limit: int = 2000, cards_limit: int = 500) -> Optional[dict]:
        st = self.resolve(table_id)
        if st is None:
            return None
        row = self._compute_row(st)
        st.last_row = row
        tr = st.tracker
        rules = st.descriptor.rules
        history = list(tr.history[-history_limit:])
        shoes = tr.shoe_history()
        if self.store is not None:
            try:
                first_ts = history[0]["ts"] if history else None
                persisted = await self.store.load_history(st.table_id, limit=history_limit)
                older = [
                    {k: p[k] for k in ("ts", "shoe_id", "round_id", "kind", "running_count", "true_count", "true_count_raw", "decks_remaining", "penetration_pct", "status", "confidence")}
                    for p in persisted
                    if p["run_id"] != st.run_id and (first_ts is None or p["ts"] < first_ts)
                ]
                history = (older + history)[-history_limit:]
                prev_shoes = [s for s in await self.store.load_shoes(st.table_id, limit=200) if s["run_id"] != st.run_id]
                shoes = [{k: v for k, v in s.items() if k not in ("id", "table_id")} for s in prev_shoes] + shoes
            except Exception as exc:  # pragma: no cover - DB problems must not break the live view
                log.warning("detail: could not load persisted history for %s: %s", table_id, exc)
        model = AdvantageModel.get(rules, tr.system.key)
        try:
            chart = compute_basic_strategy(rules).chart()
        except Exception as exc:  # pragma: no cover - unsupported rule combination
            chart = {"error": str(exc)}
        return {
            **row,
            "history": history,
            "cards": tr.card_history(cards_limit),
            "shoes": shoes,
            "errors": tr.error_log(200),
            "advantage_curve": model.curve(),
            "strategy_chart": chart,
            "notes": st.descriptor.notes,
            "latency": st.latency.summary(),
            "sources_detail": st.sources,
        }

    # ================================================================== subscribers
    def subscribe(self, maxsize: int = 1000) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=maxsize)
        self.subscribers.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue) -> None:
        self.subscribers.discard(q)

    def _broadcast(self, msg: dict) -> None:
        for q in list(self.subscribers):
            try:
                q.put_nowait(msg)
            except asyncio.QueueFull:
                # slow client: drop its backlog and resynchronise with a full snapshot
                while not q.empty():
                    try:
                        q.get_nowait()
                    except asyncio.QueueEmpty:  # pragma: no cover
                        break
                try:
                    q.put_nowait({"type": "snapshot", "tables": self.rows()})
                except asyncio.QueueFull:  # pragma: no cover
                    pass

    async def _broadcast_loop(self) -> None:
        period = 1.0 / min(self.settings.broadcast_hz, 4.0)
        while True:
            await asyncio.sleep(period / 2)
            now = self.clock()
            for st in list(self.tables.values()):
                if now - st.last_broadcast < period:
                    continue
                staleness, stale = self._staleness(st, now)
                if not st.dirty and stale == st.last_stale:
                    continue
                try:
                    row = self._compute_row(st, now)
                except Exception:  # pragma: no cover - never let one table break the loop
                    log.exception("row computation failed for %s", st.table_id)
                    continue
                st.last_row = row
                st.dirty = False
                st.last_stale = row["stale"]
                st.last_broadcast = now
                if self.alerts is not None:
                    for a in self.alerts.evaluate_row(row):
                        self.alerts.submit(a)
                if self.subscribers:
                    self._broadcast({"type": "table_update", "table": row})

    async def _system_loop(self) -> None:
        while True:
            await asyncio.sleep(self.settings.system_broadcast_s)
            if self.subscribers:
                self._broadcast({"type": "system", "system": self.system_info()})

    # ================================================================== system / health
    def system_info(self, ws_clients: Optional[int] = None) -> dict:
        h = self.health.sample()
        lat = self.latency.summary()
        states = [st.monitor_state for st in self.tables.values()]
        return {
            "cpu_pct": h["cpu_pct"],
            "ram_pct": h["ram_pct"],
            "process_rss_mb": h["process_rss_mb"],
            "process_cpu_pct": h["process_cpu_pct"],
            "cpu_count": h["cpu_count"],
            "workers_active": self.limiter.active,
            "worker_limit": self.limiter.limit,
            "tables_monitored": len(self.tables),
            "tables_queued": states.count("queued"),
            "tables_connected": sum(1 for st in self.tables.values() if st.connection == "connected"),
            "tables_merged": len(self.merged),
            "events_per_s": self.rate.rate(),
            "events_total": self.rate.total,
            "latency_ms_avg": lat["avg"],
            "latency_ms_p50": lat["p50"],
            "latency_ms_p95": lat["p95"],
            "ws_clients": len(self.subscribers) if ws_clients is None else ws_clients,
            "db_url_kind": self.settings.db_url_kind if self.store is not None else "none",
            "persist_errors": self.persist_errors,
            "persist_dropped_rows": self.persist_dropped,
            "uptime_s": self.clock() - self.started_ts,
        }

    def data_mode(self) -> str:
        """``simulated`` | ``live`` | ``mixed`` | ``none``.

        ``live`` only when every monitored table is a non-simulated live source. A
        replayed recording is never live: any replay table makes the mode ``mixed``
        (the documented non-live value; rows carry ``source="replay"`` /
        ``is_replay``), unless every table is simulated.
        """
        live = [st for st in self.tables.values() if st.monitor_state not in ("restored",)]
        if not live:
            return "none"
        kinds = {"simulated" if st.descriptor.is_simulated else ("replay" if is_replay(st.descriptor) else "live") for st in live}
        if kinds == {"simulated"}:
            return "simulated"
        if kinds == {"live"}:
            return "live"
        return "mixed"

    # ================================================================== persistence
    def _queue_table(self, st: TableState) -> None:
        if self.store is None:
            return
        snap = st.tracker.snapshot().to_dict()
        now = self.clock()
        st.last_table_persist = now
        d = st.descriptor
        self._pending["tables"].append(
            {
                "table_id": st.table_id,
                "physical_key": d.physical_key,
                "provider": d.provider,
                "provider_table_id": d.provider_table_id,
                "table_name": d.table_name,
                "casino": d.casino,
                "url": d.url,
                "is_simulated": d.is_simulated,
                "descriptor": d.model_dump(mode="json"),
                "sources": list(st.sources),
                "first_seen": float(self._restored.get(st.table_id, {}).get("first_seen") or st.started_ts),
                "last_seen": now,
                "last_snapshot": snap,
                "last_snapshot_ts": now,
            }
        )

    def _collect(self, st: TableState, *, cards: bool = False, force_table: bool = False) -> None:
        """Move new tracker output (history points, shoes, completed cards) to the write queue."""
        if self.store is None:
            return
        tr = st.tracker
        # history points (identity cursor: tracker.history is capped from the front)
        hist = tr.history
        if hist and hist[-1] is not st.hist_last:
            start = 0
            if st.hist_last is not None:
                for i in range(len(hist) - 1, -1, -1):
                    if hist[i] is st.hist_last:
                        start = i + 1
                        break
            model = None
            for p in hist[start:]:
                adv = None
                if (p.get("status") == "valid" and p.get("true_count_raw") is not None
                        and not st.descriptor.uncalibrated):
                    model = model or AdvantageModel.get(st.descriptor.rules, tr.system.key)
                    adv = model.ev(p["true_count_raw"])
                self._pending["history"].append(
                    {
                        "run_id": st.run_id,
                        "table_id": st.table_id,
                        "shoe_id": p["shoe_id"],
                        "round_id": p.get("round_id"),
                        "kind": p["kind"],
                        "ts": p["ts"],
                        "running_count": p["running_count"],
                        "true_count": p.get("true_count"),
                        "true_count_raw": p.get("true_count_raw"),
                        "decks_remaining": p["decks_remaining"],
                        "penetration_pct": p["penetration_pct"],
                        "status": p["status"],
                        "confidence": p["confidence"],
                        "advantage": adv,
                    }
                )
                if p["kind"] in ("round_end", "new_shoe"):
                    cards = True
            st.hist_last = hist[-1]
        if cards:
            rows: list = []
            if st.card_log_ref is not None and tr.card_log is not st.card_log_ref:
                rows.extend(st.card_log_ref[st.card_log_done :])
                st.card_log_ref, st.card_log_done = tr.card_log, 0
            if st.card_log_ref is None:
                st.card_log_ref, st.card_log_done = tr.card_log, 0
            rows.extend(tr.card_log[st.card_log_done :])
            st.card_log_done = len(tr.card_log)
            for slot in rows:
                d = slot.to_dict()
                # the card_events table has no value column: a value-only card is stored with rank NULL
                # and its count tag (``tag``), which is all the exports / analytics use
                d.pop("value", None)
                d["run_id"] = st.run_id
                d["table_id"] = st.table_id
                self._pending["cards"].append(d)
            for rec in tr.shoes[-2:]:
                d = rec.to_dict()
                d["run_id"] = st.run_id
                d["table_id"] = st.table_id
                self._pending["shoes"].append(d)
        if force_table or self.clock() - st.last_table_persist > 15.0:
            self._queue_table(st)

    def _on_alert(self, alert: dict) -> None:
        if self.store is not None:
            self._pending["alerts"].append({k: alert.get(k) for k in ("id", "ts", "kind", "table_id", "table_name", "severity", "message", "url", "is_simulated", "channels")})

    def _on_paper_change(self, bet: PaperBet) -> None:
        if self.store is not None:
            self._pending["paper_bets"].append(bet.to_row())

    async def _flush(self) -> None:
        """Write the queued rows in one transaction. Writes are serialised (one writer at a
        time - SQLite allows a single writer); a failed batch is re-queued, bounded by
        ``MAX_PENDING_ROWS`` (beyond that the oldest rows are dropped and counted)."""
        if self.store is None:
            return
        async with self._flush_lock:
            batch, self._pending = self._pending, {k: [] for k in self._pending}
            if not any(batch.values()):
                return
            try:
                await self.store.write_batch(
                    tables=batch["tables"], shoes=batch["shoes"], cards=batch["cards"], history=batch["history"],
                    alerts=batch["alerts"], paper_bets=batch["paper_bets"],
                )
            except Exception as exc:
                self.persist_errors += 1
                self.persist_last_error = f"{type(exc).__name__}: {exc}"[:300]
                for k, rows in batch.items():
                    merged = rows + self._pending[k]
                    if len(merged) > MAX_PENDING_ROWS:
                        self.persist_dropped += len(merged) - MAX_PENDING_ROWS
                        merged = merged[-MAX_PENDING_ROWS:]
                    self._pending[k] = merged
                log.error("persistence batch failed (%s); will retry", self.persist_last_error)

    async def _persist_loop(self) -> None:
        while True:
            await asyncio.sleep(self.settings.persist_interval_s)
            await self._flush()

    async def flush(self) -> None:
        """Write everything collected so far (tests / shutdown)."""
        for st in list(self.tables.values()):
            self._collect(st, cards=True, force_table=True)
        await self._flush()
