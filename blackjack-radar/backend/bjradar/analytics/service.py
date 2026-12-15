"""Gathers analytics inputs from the database (or, without one, from live tracker memory) and CSV export."""

from __future__ import annotations

import csv
import io
import json
import time
from typing import Any, Optional

from bjradar.core.rules import TableRules

from .aggregates import overall_analytics, table_analytics

__all__ = ["analytics_summary", "export_rows", "rows_to_csv", "EXPORT_KINDS"]

EXPORT_KINDS = ("shoes", "cards", "history", "paper", "alerts", "tables")
HISTORY_DAYS = 30


def _group(rows: list[dict], key: str = "table_id") -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for r in rows:
        out.setdefault(r.get(key), []).append(r)
    return out


def _rules_of(desc: dict | None) -> TableRules:
    try:
        return TableRules.model_validate((desc or {}).get("rules") or {})
    except Exception:
        return TableRules()


async def analytics_summary(manager, store=None) -> dict:
    """``{"tables": [TableAnalytics], "overall": {...}, "source": "database"|"memory"}``."""
    live = {st.table_id: st for st in manager.tables.values()} if manager is not None else {}
    merged = set(manager.merged) if manager is not None else set()
    out: list[dict] = []
    if store is not None:
        if manager is not None:
            await manager.flush()
        since = time.time() - HISTORY_DAYS * 86400
        tables = [t for t in await store.load_tables() if t["table_id"] not in merged]
        shoes = _group(await store.load_shoes())
        history = _group(await store.load_history(since=since))
        cards = await store.card_stats()
        paper = _group(await store.list_paper_bets())
        for t in tables:
            st = live.get(t["table_id"])
            rules = st.descriptor.rules if st is not None else _rules_of(t.get("descriptor"))
            status = st.tracker.status.value if st is not None else None
            system = st.tracker.system.key if st is not None else "hilo"
            out.append(
                table_analytics(
                    t, shoes.get(t["table_id"], []), history.get(t["table_id"], []), cards.get(t["table_id"]),
                    paper.get(t["table_id"], []), rules=rules, system=system, live_status=status,
                )
            )
        source = "database"
    else:
        bets = _group(manager.paper.list()) if manager is not None else {}
        for st in live.values():
            tr = st.tracker
            meta = {
                "table_id": st.table_id, "table_name": st.descriptor.table_name, "provider": st.descriptor.provider,
                "casino": st.descriptor.casino, "is_simulated": st.descriptor.is_simulated,
            }
            stats = {"counted": tr.n_counted, "missed": tr.n_missed, "flagged": tr.n_flagged}
            out.append(
                table_analytics(
                    meta, tr.shoe_history(), tr.history, stats, bets.get(st.table_id, []),
                    rules=st.descriptor.rules, system=tr.system.key, live_status=tr.status.value,
                )
            )
        source = "memory"
    return {"tables": out, "overall": overall_analytics(out), "source": source}


async def export_rows(kind: str, manager, store=None, *, limit: Optional[int] = None) -> list[dict]:
    """Rows for ``GET /api/analytics/export.csv?kind=...``."""
    if kind not in EXPORT_KINDS:
        raise ValueError(f"kind must be one of {EXPORT_KINDS}")
    if store is not None:
        if manager is not None:
            await manager.flush()
        if kind == "shoes":
            return await store.load_shoes(limit=limit)
        if kind == "cards":
            return await store.load_cards(limit=limit)
        if kind == "history":
            return await store.load_history(limit=limit)
        if kind == "paper":
            return await store.list_paper_bets(limit=limit)
        if kind == "alerts":
            return await store.list_alerts(limit=limit or 100_000)
        rows = await store.load_tables()
        return [{k: v for k, v in r.items() if k not in ("descriptor", "last_snapshot")} for r in rows]
    # memory fallback
    sts = list(manager.tables.values()) if manager is not None else []
    if kind == "shoes":
        rows = [dict(s, table_id=st.table_id) for st in sts for s in st.tracker.shoe_history()]
    elif kind == "cards":
        rows = [dict(c, table_id=st.table_id) for st in sts for c in st.tracker.card_history()]
    elif kind == "history":
        rows = [dict(p, table_id=st.table_id) for st in sts for p in st.tracker.history]
    elif kind == "paper":
        rows = manager.paper.list() if manager is not None else []
    elif kind == "alerts":
        rows = list(manager.alerts.recent) if manager is not None and manager.alerts is not None else []
    else:
        rows = [{k: v for k, v in r.items() if k not in ("count", "advantage", "wager", "rules")} for r in manager.rows()] if manager is not None else []
    return rows[-limit:] if limit else rows


#: leading characters that make a spreadsheet treat a cell as a formula (CSV / formula injection)
_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r", "\n")


def _cell(v: Any) -> Any:
    if isinstance(v, (dict, list, tuple)):
        v = json.dumps(v, separators=(",", ":"), default=str)
    if isinstance(v, str) and v.startswith(_FORMULA_PREFIXES):
        # table / casino names and URLs come from external feeds and replay files: neutralise
        # anything a spreadsheet would evaluate (numbers are written as numbers, untouched)
        return "'" + v
    return v


def rows_to_csv(rows: list[dict]) -> str:
    buf = io.StringIO()
    if not rows:
        return ""
    cols: list[str] = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    w = csv.DictWriter(buf, fieldnames=cols, extrasaction="ignore")
    w.writeheader()
    for r in rows:
        w.writerow({k: _cell(r.get(k)) for k in cols})
    return buf.getvalue()
