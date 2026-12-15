"""Async persistence (SQLite by default, PostgreSQL via ``postgresql+asyncpg://``).

:class:`Store` wraps an ``AsyncEngine`` and exposes the repository functions
used by the monitor, alerts, paper ledger, analytics and API. Writes from the
monitor are batched by the caller (one transaction per flush); upserts use the
dialect's ``INSERT .. ON CONFLICT`` so that a row can be re-written when a card
or shoe record changes (e.g. a hole card revealed, a shoe closed).
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

from sqlalchemy import Integer, cast, delete, event, func, select
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker, create_async_engine

from .models import AlertRow, Base, CardEventRow, HistoryPointRow, PaperBetRow, SettingRow, ShoeRow, SimRunRow, TableRecord

log = logging.getLogger(__name__)

__all__ = ["Store", "redact_url"]


def redact_url(url: str) -> str:
    """Hide the password of a database URL for display / logs."""
    try:
        from sqlalchemy.engine import make_url

        return make_url(url).render_as_string(hide_password=True)
    except Exception:  # pragma: no cover - malformed URL
        return url.split("@")[-1]


def _row_dict(obj: Any) -> dict:
    return {c.key: getattr(obj, c.key) for c in obj.__table__.columns}


class Store:
    """Repository over an async SQLAlchemy engine."""

    def __init__(self, url: str, *, echo: bool = False) -> None:
        self.url = url
        self.dialect = "sqlite" if url.startswith("sqlite") else ("postgresql" if url.startswith("postgres") else url.split(":")[0])
        if self.dialect == "sqlite":
            path = url.split("///", 1)[-1]
            if path and path != ":memory:" and not path.startswith(":"):
                Path(path).parent.mkdir(parents=True, exist_ok=True)
        kwargs: dict[str, Any] = {"echo": echo}
        if self.dialect != "sqlite":
            kwargs.update(pool_size=5, max_overflow=5, pool_pre_ping=True)
        self.engine: AsyncEngine = create_async_engine(url, **kwargs)
        if self.dialect == "sqlite":

            @event.listens_for(self.engine.sync_engine, "connect")
            def _pragmas(dbapi_conn, _rec):  # pragma: no cover - trivial
                cur = dbapi_conn.cursor()
                cur.execute("PRAGMA journal_mode=WAL")
                cur.execute("PRAGMA synchronous=NORMAL")
                cur.execute("PRAGMA busy_timeout=5000")
                cur.close()

        self.session: async_sessionmaker[AsyncSession] = async_sessionmaker(self.engine, expire_on_commit=False)

    # ------------------------------------------------------------------ lifecycle
    async def init(self) -> None:
        async with self.engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)

    async def close(self) -> None:
        await self.engine.dispose()

    @property
    def display_url(self) -> str:
        return redact_url(self.url)

    # ------------------------------------------------------------------ upsert helper
    def _insert(self, model):
        if self.dialect == "sqlite":
            from sqlalchemy.dialects.sqlite import insert
        elif self.dialect == "postgresql":
            from sqlalchemy.dialects.postgresql import insert
        else:  # pragma: no cover - other dialects are not supported
            raise RuntimeError(f"unsupported database dialect {self.dialect!r}")
        return insert(model)

    async def _upsert(self, session: AsyncSession, model, rows: Sequence[dict], keys: Sequence[str]) -> None:
        if not rows:
            return
        cols = [c.key for c in model.__table__.columns if c.key != "id" or "id" in keys]
        chunk = max(1, 30000 // max(len(cols), 1))  # stay below SQLite's bound-parameter limit
        for i in range(0, len(rows), chunk):
            part = rows[i : i + chunk]
            stmt = self._insert(model).values(list(part))
            update = {c: stmt.excluded[c] for c in part[0].keys() if c not in keys and c != "id"}
            stmt = stmt.on_conflict_do_update(index_elements=list(keys), set_=update) if update else stmt.on_conflict_do_nothing(index_elements=list(keys))
            await session.execute(stmt)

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
        async with self.session() as s, s.begin():
            await self._upsert(s, TableRecord, _dedupe(tables, ("table_id",)), ("table_id",))
            await self._upsert(s, ShoeRow, _dedupe(shoes, ("run_id", "shoe_id")), ("run_id", "shoe_id"))
            await self._upsert(s, CardEventRow, _dedupe(cards, ("run_id", "uid")), ("run_id", "uid"))
            if history:
                await s.execute(HistoryPointRow.__table__.insert(), list(history))
            await self._upsert(s, AlertRow, _dedupe(alerts, ("id",)), ("id",))
            await self._upsert(s, PaperBetRow, _dedupe(paper_bets, ("id",)), ("id",))

    # ------------------------------------------------------------------ tables
    async def load_tables(self) -> list[dict]:
        async with self.session() as s:
            rows = (await s.execute(select(TableRecord).order_by(TableRecord.table_id))).scalars().all()
            return [_row_dict(r) for r in rows]

    async def load_shoes(self, table_id: Optional[str] = None, limit: Optional[int] = None) -> list[dict]:
        async with self.session() as s:
            q = select(ShoeRow)
            if table_id is not None:
                q = q.where(ShoeRow.table_id == table_id)
            q = q.order_by(ShoeRow.id.desc())
            if limit:
                q = q.limit(limit)
            rows = (await s.execute(q)).scalars().all()
            return [_row_dict(r) for r in reversed(rows)]

    async def load_history(self, table_id: Optional[str] = None, limit: Optional[int] = None, since: Optional[float] = None) -> list[dict]:
        async with self.session() as s:
            q = select(HistoryPointRow)
            if table_id is not None:
                q = q.where(HistoryPointRow.table_id == table_id)
            if since is not None:
                q = q.where(HistoryPointRow.ts >= since)
            q = q.order_by(HistoryPointRow.id.desc())
            if limit:
                q = q.limit(limit)
            rows = (await s.execute(q)).scalars().all()
            return [_row_dict(r) for r in reversed(rows)]

    async def load_cards(self, table_id: Optional[str] = None, limit: Optional[int] = None) -> list[dict]:
        async with self.session() as s:
            q = select(CardEventRow)
            if table_id is not None:
                q = q.where(CardEventRow.table_id == table_id)
            q = q.order_by(CardEventRow.id.desc())
            if limit:
                q = q.limit(limit)
            rows = (await s.execute(q)).scalars().all()
            return [_row_dict(r) for r in reversed(rows)]

    async def card_stats(self) -> dict[str, dict[str, int]]:
        """Per table: number of card slots by state and the number of flagged cards."""
        async with self.session() as s:
            q = select(CardEventRow.table_id, CardEventRow.state, func.count(), func.sum(cast(CardEventRow.flagged, Integer))).group_by(
                CardEventRow.table_id, CardEventRow.state
            )
            out: dict[str, dict[str, int]] = {}
            for table_id, state, n, flagged in (await s.execute(q)).all():
                d = out.setdefault(table_id, {"counted": 0, "unseen": 0, "missed": 0, "flagged": 0})
                d[state] = int(n)
                d["flagged"] += int(flagged or 0)
            return out

    # ------------------------------------------------------------------ alerts / paper
    async def list_alerts(self, limit: int = 200) -> list[dict]:
        async with self.session() as s:
            rows = (await s.execute(select(AlertRow).order_by(AlertRow.ts.desc()).limit(limit))).scalars().all()
            return [_row_dict(r) for r in rows]

    async def list_paper_bets(self, limit: Optional[int] = None) -> list[dict]:
        async with self.session() as s:
            q = select(PaperBetRow).order_by(PaperBetRow.ts.desc())
            if limit:
                q = q.limit(limit)
            rows = (await s.execute(q)).scalars().all()
            return [_row_dict(r) for r in rows]

    async def delete_paper_bets(self) -> None:
        async with self.session() as s, s.begin():
            await s.execute(delete(PaperBetRow))

    # ------------------------------------------------------------------ sim runs
    async def save_sim_run(self, row: dict) -> None:
        async with self.session() as s, s.begin():
            await self._upsert(s, SimRunRow, [row], ("run_id",))

    async def list_sim_runs(self, limit: int = 100) -> list[dict]:
        async with self.session() as s:
            rows = (await s.execute(select(SimRunRow).order_by(SimRunRow.created_ts.desc()).limit(limit))).scalars().all()
            return [_row_dict(r) for r in rows]

    async def get_sim_run(self, run_id: str) -> Optional[dict]:
        async with self.session() as s:
            r = await s.get(SimRunRow, run_id)
            return _row_dict(r) if r is not None else None

    # ------------------------------------------------------------------ settings kv
    async def get_setting(self, key: str, default: Any = None) -> Any:
        async with self.session() as s:
            r = await s.get(SettingRow, key)
            return r.value if r is not None else default

    async def set_setting(self, key: str, value: Any) -> None:
        async with self.session() as s, s.begin():
            await self._upsert(s, SettingRow, [{"key": key, "value": value, "updated_ts": time.time()}], ("key",))

    async def all_settings(self) -> dict[str, Any]:
        async with self.session() as s:
            rows = (await s.execute(select(SettingRow))).scalars().all()
            return {r.key: r.value for r in rows}


def _dedupe(rows: Iterable[dict], keys: tuple[str, ...]) -> list[dict]:
    """Keep the last row per key (a batch may contain several versions of one row)."""
    out: dict[tuple, dict] = {}
    for r in rows:
        out[tuple(r[k] for k in keys)] = r
    return list(out.values())

