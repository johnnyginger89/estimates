"""Persistence (SQLite by default, PostgreSQL via ``postgresql+asyncpg://``).

:class:`Store` exposes the async repository functions used by the monitor,
alerts, paper ledger, analytics and API. Writes from the monitor are batched by
the caller (one transaction per flush); upserts use the dialect's
``INSERT .. ON CONFLICT`` so that a row can be re-written when a card or shoe
record changes (e.g. a hole card revealed, a shoe closed).

Execution model
---------------
Every repository operation is written once as a *synchronous* function over a
SQLAlchemy ``Session`` and executed off the caller's event loop:

* **SQLite** (``sqlite://`` / ``sqlite+aiosqlite://`` URLs): a synchronous engine
  (stdlib ``sqlite3``). Writes are short ``executemany`` upserts (a few ms for
  thousands of rows) executed inline; reads run on one dedicated thread. Any
  thread hand-off per protocol step (aiosqlite, or a writer thread binding rows
  one by one) suffers a GIL convoy when the monitor's event loop is CPU-bound
  (hundreds of tables, max-speed benchmarks): a 0.2 s write was measured to
  stretch to 25-50 s.
* **PostgreSQL** (``postgresql+asyncpg://``): an ``AsyncEngine`` running on a
  dedicated event-loop thread; the operation runs through
  ``AsyncSession.run_sync``. The caller's loop awaits one completion per call.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import logging
import threading
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Optional, Sequence, TypeVar

from sqlalchemy import Integer, cast, create_engine, delete, event, func, select
from sqlalchemy.engine import Engine, make_url
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, create_async_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from .models import AlertRow, Base, CardEventRow, HistoryPointRow, PaperBetRow, SettingRow, ShoeRow, SimRunRow, TableRecord

log = logging.getLogger(__name__)

__all__ = ["Store", "redact_url"]

T = TypeVar("T")


def redact_url(url: str) -> str:
    """Hide the password of a database URL for display / logs."""
    try:
        return make_url(url).render_as_string(hide_password=True)
    except Exception:  # pragma: no cover - malformed URL
        return url.split("@")[-1]


def _row_dict(obj: Any) -> dict:
    return {c.key: getattr(obj, c.key) for c in obj.__table__.columns}


class _LoopThread:
    """A daemon thread running an event loop (used for the PostgreSQL async engine)."""

    def __init__(self, name: str) -> None:
        self.loop = asyncio.new_event_loop()
        ready = threading.Event()

        def run() -> None:
            asyncio.set_event_loop(self.loop)
            self.loop.call_soon(ready.set)
            try:
                self.loop.run_forever()
            finally:
                self.loop.close()

        self.thread = threading.Thread(target=run, name=name, daemon=True)
        self.thread.start()
        ready.wait()

    def submit(self, coro) -> concurrent.futures.Future:
        return asyncio.run_coroutine_threadsafe(coro, self.loop)

    def stop(self) -> None:
        if self.loop.is_running():
            self.loop.call_soon_threadsafe(self.loop.stop)
        self.thread.join(timeout=10)


class Store:
    """Repository over SQLite or PostgreSQL (see module docstring)."""

    def __init__(self, url: str, *, echo: bool = False) -> None:
        self.url = url
        self.dialect = "sqlite" if url.startswith("sqlite") else ("postgresql" if url.startswith("postgres") else url.split(":")[0])
        self._lock = threading.Lock()
        self._sync_engine: Optional[Engine] = None
        self._async_engine: Optional[AsyncEngine] = None
        self._executor: Optional[concurrent.futures.ThreadPoolExecutor] = None
        self._loop_thread: Optional[_LoopThread] = None
        #: in-memory SQLite: one shared connection, every operation inline (see below)
        self._memory = False
        if self.dialect == "sqlite":
            u = make_url(url)
            db = u.database or ""
            if db and db != ":memory:" and not db.startswith("file:"):
                Path(db).parent.mkdir(parents=True, exist_ok=True)
            if db in ("", ":memory:"):
                # A private in-memory database exists per *connection*; the default pool gives each
                # thread its own connection, so reads (on the reader thread) would see an empty DB.
                # Use a single shared connection and run every operation inline on the caller's thread.
                self._memory = True
                self._sync_engine = create_engine(
                    u.set(drivername="sqlite"), echo=echo, connect_args={"check_same_thread": False}, poolclass=StaticPool
                )
            else:
                self._sync_engine = create_engine(u.set(drivername="sqlite"), echo=echo, connect_args={"check_same_thread": False})

            @event.listens_for(self._sync_engine, "connect")
            def _pragmas(dbapi_conn, _rec):  # pragma: no cover - trivial
                cur = dbapi_conn.cursor()
                cur.execute("PRAGMA journal_mode=WAL")
                cur.execute("PRAGMA synchronous=NORMAL")
                cur.execute("PRAGMA busy_timeout=5000")
                cur.close()

        elif self.dialect == "postgresql":
            self._async_engine = create_async_engine(url, echo=echo, pool_size=5, max_overflow=5, pool_pre_ping=True)
        else:
            raise ValueError(f"unsupported database URL {redact_url(url)!r} (use sqlite:// or postgresql+asyncpg://)")

    # ------------------------------------------------------------------ execution
    async def _run(self, fn: Callable[..., T], *args: Any, write: bool = False) -> T:
        """Run ``fn(session, *args)`` in one transaction.

        SQLite writes run inline on the caller's thread: they are short executemany
        transactions (a few ms for thousands of rows) and inline execution avoids GIL
        convoys with a CPU-bound event loop. SQLite reads run on a dedicated thread.
        PostgreSQL operations run on the database event-loop thread.
        """
        if self._sync_engine is not None and (write or self._memory):
            return self._sync_call(fn, args)
        if self._sync_engine is not None:
            with self._lock:
                if self._executor is None:
                    self._executor = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="bjr-sqlite")
            fut = self._executor.submit(self._sync_call, fn, args)
        else:
            with self._lock:
                if self._loop_thread is None:
                    self._loop_thread = _LoopThread("bjr-db")
            fut = self._loop_thread.submit(self._async_call(fn, args))
        return await asyncio.wrap_future(fut)

    def _sync_call(self, fn: Callable[..., T], args: tuple) -> T:
        with Session(self._sync_engine, expire_on_commit=False) as s, s.begin():
            return fn(s, *args)

    async def _async_call(self, fn: Callable[..., T], args: tuple) -> T:
        async with AsyncSession(self._async_engine, expire_on_commit=False) as s, s.begin():
            return await s.run_sync(fn, *args)

    # ------------------------------------------------------------------ lifecycle
    async def init(self) -> None:
        await self._run(lambda s: Base.metadata.create_all(s.connection()), write=True)

    async def drop_all(self) -> None:
        """Drop every Blackjack Radar table (tests / maintenance)."""
        await self._run(lambda s: Base.metadata.drop_all(s.connection()), write=True)

    async def close(self) -> None:
        if self._executor is not None:
            ex, self._executor = self._executor, None
            await asyncio.to_thread(ex.shutdown, True)
        if self._sync_engine is not None:
            self._sync_engine.dispose()
        if self._loop_thread is not None:
            lt, self._loop_thread = self._loop_thread, None
            try:
                await asyncio.wrap_future(lt.submit(self._async_engine.dispose()))
            finally:
                await asyncio.to_thread(lt.stop)

    @property
    def display_url(self) -> str:
        return redact_url(self.url)

    # ------------------------------------------------------------------ upsert helper
    def _insert(self, model):
        if self.dialect == "sqlite":
            from sqlalchemy.dialects.sqlite import insert
        else:
            from sqlalchemy.dialects.postgresql import insert
        return insert(model)

    def _upsert(self, session: Session, model, rows: Sequence[dict], keys: Sequence[str]) -> None:
        """``INSERT .. ON CONFLICT (keys) DO UPDATE`` of homogeneous rows as one executemany
        (the statement is compiled once and cached; binding happens in the driver)."""
        if not rows:
            return
        stmt = self._insert(model)
        update = {c: stmt.excluded[c] for c in rows[0].keys() if c not in keys and c != "id"}
        stmt = stmt.on_conflict_do_update(index_elements=list(keys), set_=update) if update else stmt.on_conflict_do_nothing(index_elements=list(keys))
        session.execute(stmt, list(rows))

    # ------------------------------------------------------------------ batched monitor writes
    async def write_batch(
        self,
        *,
        tables: Sequence[dict] = (),
        shoes: Sequence[dict] = (),
        cards: Sequence[dict] = (),
        history: Sequence[dict] = (),
        alerts: Sequence[dict] = (),
        paper_bets: Sequence[dict] = (),
    ) -> None:
        """Write one batch in a single transaction (rows are dicts of column values)."""
        t = _dedupe(tables, ("table_id",))
        sh = _dedupe(shoes, ("run_id", "shoe_id"))
        c = _dedupe(cards, ("run_id", "uid"))
        h = list(history)
        a = _dedupe(alerts, ("id",))
        p = _dedupe(paper_bets, ("id",))

        def op(s: Session) -> None:
            self._upsert(s, TableRecord, t, ("table_id",))
            self._upsert(s, ShoeRow, sh, ("run_id", "shoe_id"))
            self._upsert(s, CardEventRow, c, ("run_id", "uid"))
            if h:
                s.execute(HistoryPointRow.__table__.insert(), h)
            self._upsert(s, AlertRow, a, ("id",))
            self._upsert(s, PaperBetRow, p, ("id",))

        await self._run(op, write=True)

    # ------------------------------------------------------------------ reads
    @staticmethod
    def _all(s: Session, q) -> list[dict]:
        return [_row_dict(r) for r in s.execute(q).scalars().all()]

    async def load_tables(self) -> list[dict]:
        return await self._run(lambda s: self._all(s, select(TableRecord).order_by(TableRecord.table_id)))

    async def load_shoes(self, table_id: Optional[str] = None, limit: Optional[int] = None) -> list[dict]:
        q = select(ShoeRow)
        if table_id is not None:
            q = q.where(ShoeRow.table_id == table_id)
        q = q.order_by(ShoeRow.id.desc())
        if limit:
            q = q.limit(limit)
        return list(reversed(await self._run(lambda s: self._all(s, q))))

    async def load_history(self, table_id: Optional[str] = None, limit: Optional[int] = None, since: Optional[float] = None) -> list[dict]:
        q = select(HistoryPointRow)
        if table_id is not None:
            q = q.where(HistoryPointRow.table_id == table_id)
        if since is not None:
            q = q.where(HistoryPointRow.ts >= since)
        q = q.order_by(HistoryPointRow.id.desc())
        if limit:
            q = q.limit(limit)
        return list(reversed(await self._run(lambda s: self._all(s, q))))

    async def load_cards(self, table_id: Optional[str] = None, limit: Optional[int] = None) -> list[dict]:
        q = select(CardEventRow)
        if table_id is not None:
            q = q.where(CardEventRow.table_id == table_id)
        q = q.order_by(CardEventRow.id.desc())
        if limit:
            q = q.limit(limit)
        return list(reversed(await self._run(lambda s: self._all(s, q))))

    async def card_stats(self) -> dict[str, dict[str, int]]:
        """Per table: number of card slots by state and the number of flagged cards."""
        q = select(CardEventRow.table_id, CardEventRow.state, func.count(), func.sum(cast(CardEventRow.flagged, Integer))).group_by(
            CardEventRow.table_id, CardEventRow.state
        )

        def op(s: Session) -> dict[str, dict[str, int]]:
            out: dict[str, dict[str, int]] = {}
            for table_id, state, n, flagged in s.execute(q).all():
                d = out.setdefault(table_id, {"counted": 0, "unseen": 0, "missed": 0, "flagged": 0})
                d[state] = int(n)
                d["flagged"] += int(flagged or 0)
            return out

        return await self._run(op)

    # ------------------------------------------------------------------ alerts / paper
    async def list_alerts(self, limit: int = 200) -> list[dict]:
        return await self._run(lambda s: self._all(s, select(AlertRow).order_by(AlertRow.ts.desc()).limit(limit)))

    async def list_paper_bets(self, limit: Optional[int] = None) -> list[dict]:
        q = select(PaperBetRow).order_by(PaperBetRow.ts.desc())
        if limit:
            q = q.limit(limit)
        return await self._run(lambda s: self._all(s, q))

    async def delete_paper_bets(self) -> None:
        def op(s: Session) -> None:
            s.execute(delete(PaperBetRow))

        await self._run(op, write=True)

    # ------------------------------------------------------------------ sim runs
    async def save_sim_run(self, row: dict) -> None:
        await self._run(lambda s: self._upsert(s, SimRunRow, [row], ("run_id",)), write=True)

    async def list_sim_runs(self, limit: int = 100) -> list[dict]:
        return await self._run(lambda s: self._all(s, select(SimRunRow).order_by(SimRunRow.created_ts.desc()).limit(limit)))

    async def get_sim_run(self, run_id: str) -> Optional[dict]:
        def op(s: Session) -> Optional[dict]:
            r = s.get(SimRunRow, run_id)
            return _row_dict(r) if r is not None else None

        return await self._run(op)

    # ------------------------------------------------------------------ settings kv
    async def get_setting(self, key: str, default: Any = None) -> Any:
        def op(s: Session) -> Any:
            r = s.get(SettingRow, key)
            return r.value if r is not None else default

        return await self._run(op)

    async def set_setting(self, key: str, value: Any) -> None:
        row = {"key": key, "value": value, "updated_ts": time.time()}
        await self._run(lambda s: self._upsert(s, SettingRow, [row], ("key",)), write=True)

    async def all_settings(self) -> dict[str, Any]:
        return await self._run(lambda s: {r.key: r.value for r in s.execute(select(SettingRow)).scalars().all()})


def _dedupe(rows: Iterable[dict], keys: tuple[str, ...]) -> list[dict]:
    """Keep the last row per key (a batch may contain several versions of one row)."""
    out: dict[tuple, dict] = {}
    for r in rows:
        out[tuple(r[k] for k in keys)] = r
    return list(out.values())
