"""Analytics aggregates, verdicts, summary (database and memory) and CSV export."""

from __future__ import annotations

import asyncio
import csv
import io
import json
import time

import pytest

from bjradar.analytics import analytics_summary, export_rows, overall_analytics, rows_to_csv, table_analytics
from bjradar.analytics.aggregates import MIN_SHOES, MIN_VALID_ROUNDS
from bjradar.analytics.service import EXPORT_KINDS
from bjradar.config import Settings
from bjradar.core.rules import ShuffleMethod, TableRules
from bjradar.monitor.manager import TableManager
from bjradar.paper.ledger import PaperLedger
from bjradar.providers.base import ProviderRegistry
from bjradar.providers.simulated import MAX_SPEED, SimulatedAdapter
from bjradar.storage import Store

RULES = TableRules(decks=6, penetration=0.75)
META = {"table_id": "t1", "table_name": "T1", "provider": "simulated", "casino": None, "is_simulated": True}


def shoes(n: int, pen: float = 75.0) -> list[dict]:
    return [
        {"shoe_id": f"S{i}", "confirmed_start": True, "started_ts": 1000.0 + i * 600, "ended_ts": 1500.0 + i * 600, "penetration_pct": pen}
        for i in range(n)
    ]


def history(n: int, *, pos_every: int = 5, t0: float = 1000.0, dt: float = 30.0, status: str = "valid") -> list[dict]:
    out = []
    for i in range(n):
        tc = 2.5 if i % pos_every == 0 else -0.5
        out.append({"kind": "round_end", "ts": t0 + i * dt, "true_count_raw": tc, "status": status, "advantage": 0.006 if tc > 0 else -0.008})
    return out


def test_worth_studying_with_enough_good_data():
    hist = history(400) + [{"kind": "new_shoe", "ts": 1000.0 + 15 * i} for i in range(5)]
    # a positive verdict needs confirmed rules and a known (shoe) shuffle method
    confirmed = RULES.model_copy(update={"rules_confirmed": True, "shuffle_method": ShuffleMethod.SHOE})
    r = table_analytics(META, shoes(5), hist, {"counted": 5000, "missed": 5, "flagged": 10}, rules=confirmed)
    assert r["verdict"] == "worth_studying", r["verdict_reasons"]
    assert r["valid_rounds"] == 400 and r["rounds_observed"] == 400
    assert r["freq_tc_positive"] == pytest.approx(0.2) and r["freq_positive_advantage"] == pytest.approx(0.2)
    assert r["avg_penetration_pct"] == pytest.approx(75.0)
    assert r["avg_shoe_duration_s"] == pytest.approx(500.0)
    assert r["observed_hours"] == pytest.approx(399 * 30 / 3600)
    assert r["hands_per_hour"] == pytest.approx(400 / (399 * 30 / 3600))
    assert r["recognition_accuracy_proxy"] == pytest.approx((5000 - 10) / 5005)
    hist_map = {b["tc"]: b["count"] for b in r["tc_histogram"]}
    assert hist_map[2] == 80 and hist_map[-1] == 320 and sum(hist_map.values()) == 400
    assert any("Simulated" in x for x in r["verdict_reasons"])
    assert any("no profit" in x for x in r["verdict_reasons"])


def test_insufficient_data():
    r = table_analytics(META, shoes(1), history(50), rules=RULES)
    assert r["verdict"] == "insufficient_data"
    assert str(MIN_VALID_ROUNDS) in r["verdict_reasons"][0] and str(MIN_SHOES) in r["verdict_reasons"][0]


def test_unfavourable_reasons():
    r = table_analytics(META, shoes(5, pen=50.0), history(400), {"counted": 1000, "missed": 100, "flagged": 0}, rules=RULES)
    assert r["verdict"] == "unfavourable"
    text = " ".join(r["verdict_reasons"])
    assert "penetration" in text and "Recognition proxy" in text
    rare = table_analytics(META, shoes(5), history(400, pos_every=100), rules=RULES)
    assert rare["verdict"] == "unfavourable" and "rare" in " ".join(rare["verdict_reasons"])
    csm = table_analytics(META, [], [], rules=RULES.model_copy(update={"shuffle_method": ShuffleMethod.CSM}))
    assert csm["verdict"] == "unfavourable" and "not applicable" in csm["verdict_reasons"][0]
    detected = table_analytics(META, [], [], rules=RULES, live_status="unsupported")
    assert detected["verdict"] == "unfavourable"


def test_invalid_points_and_gaps_are_excluded():
    hist = history(10) + history(10, status="invalid", t0=1300.0)
    hist += [{"kind": "round_end", "ts": 1e6, "true_count_raw": 20.0, "status": "valid"}]  # long gap, clipped TC
    r = table_analytics(META, [], hist, rules=RULES)
    assert r["valid_rounds"] == 11 and r["rounds_observed"] == 21
    assert {b["tc"]: b["count"] for b in r["tc_histogram"]}[8] == 1, "clipped to +8"
    assert r["observed_hours"] < 0.2, "gaps >= 10 min are not counted as observed time"
    assert r["recognition_accuracy_proxy"] is None


def test_missing_advantage_uses_model():
    hist = [{"kind": "round_end", "ts": 1000.0 + i, "true_count_raw": 6.0, "status": "valid"} for i in range(10)]
    r = table_analytics(META, [], hist, rules=RULES)
    assert r["freq_positive_advantage"] == 1.0


def test_paper_section():
    bets = [
        {"status": "settled", "amount": 10.0, "expected_value": 0.1, "outcome_net": 10.0},
        {"status": "settled", "amount": 30.0, "expected_value": 0.3, "outcome_net": -30.0},
        {"status": "void", "amount": 99.0, "expected_value": 1.0, "outcome_net": None},
    ]
    p = table_analytics(META, [], [], paper_bets=bets, rules=RULES)["paper"]
    assert p["bets"] == 2 and p["wagered"] == 40.0 and p["realised"] == -20.0
    assert p["roi"] == pytest.approx(-0.5) and p["estimated_roi"] == pytest.approx(0.01)
    assert p["outcome_basis"] == "simulated outcome"


def test_overall():
    a = table_analytics(META, shoes(5), history(400), {"counted": 100, "missed": 0, "flagged": 0}, rules=RULES)
    b = table_analytics({**META, "table_id": "t2"}, [], history(100), {"counted": 50, "missed": 50, "flagged": 0}, rules=RULES)
    o = overall_analytics([a, b])
    assert o["tables"] == 2 and o["valid_rounds"] == 500
    assert o["freq_positive_advantage"] == pytest.approx(100 / 500)
    assert o["recognition_accuracy_proxy"] == pytest.approx(150 / 200)
    assert sum(o["verdicts"].values()) == 2


# ---------------------------------------------------------------------------- CSV
def test_rows_to_csv():
    assert rows_to_csv([]) == ""
    text = rows_to_csv([{"a": 1, "b": {"x": [1, 2]}}, {"a": 2, "c": "z,y"}])
    rows = list(csv.DictReader(io.StringIO(text)))
    assert list(rows[0]) == ["a", "b", "c"]
    assert json.loads(rows[0]["b"]) == {"x": [1, 2]} and rows[1]["c"] == "z,y" and rows[1]["b"] == ""


# ---------------------------------------------------------------------------- service (live manager)
async def _run_manager(store=None, seconds: float = 1.5) -> TableManager:
    reg = ProviderRegistry()
    reg.register(SimulatedAdapter(10, speed=MAX_SPEED, seed=8, p_disconnect=0.0))
    settings = Settings(database_url="none", persist_interval_s=0.1)
    m = TableManager(settings, reg, store=store, paper=PaperLedger(10_000, enabled=True, seed=1))
    await m.start()
    await asyncio.sleep(seconds)
    return m


@pytest.mark.parametrize("use_db", [False, True], ids=["memory", "database"])
async def test_summary_and_exports(tmp_path, use_db):
    store = None
    if use_db:
        store = Store(f"sqlite+aiosqlite:///{tmp_path / 'a.db'}")
        await store.init()
    m = await _run_manager(store)
    try:
        summ = await analytics_summary(m, store)
        assert summ["source"] == ("database" if use_db else "memory")
        assert len(summ["tables"]) == 10
        by = {t["table_id"]: t for t in summ["tables"]}
        assert by["sim-5"]["verdict"] == "unfavourable", "CSM table"
        assert by["sim-7"]["rounds_observed"] > 10 and by["sim-7"]["shoes_observed"] >= 1
        assert summ["overall"]["tables"] == 10 and summ["overall"]["cards_counted"] > 0
        for kind in EXPORT_KINDS:
            rows = await export_rows(kind, m, store, limit=500)
            if kind != "alerts":
                assert rows, kind
            text = rows_to_csv(rows)
            if rows:
                parsed = list(csv.DictReader(io.StringIO(text)))
                assert len(parsed) == len(rows)
                assert "table_id" in parsed[0] or kind == "alerts"
        cards = await export_rows("cards", m, store, limit=5)
        assert len(cards) == 5
        with pytest.raises(ValueError):
            await export_rows("bogus", m, store)
    finally:
        await m.stop()
        if store is not None:
            await store.close()
