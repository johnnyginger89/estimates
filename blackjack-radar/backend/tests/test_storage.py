"""Storage roundtrip on SQLite (always) and PostgreSQL (when BJR_TEST_POSTGRES_URL points at a server)."""

from __future__ import annotations

import os
import time

import pytest

from bjradar.storage import Store, redact_url

PG_URL = os.environ.get("BJR_TEST_POSTGRES_URL")  # e.g. postgresql+asyncpg://bjr:bjr@127.0.0.1:55432/bjradar


def _pg_params():
    if not PG_URL:
        return pytest.param(None, marks=pytest.mark.skip(reason="BJR_TEST_POSTGRES_URL not set"))
    try:
        import asyncpg  # noqa: F401
    except ImportError:
        return pytest.param(None, marks=pytest.mark.skip(reason="asyncpg not installed"))
    return pytest.param(PG_URL, id="postgresql")


@pytest.fixture(params=[pytest.param("sqlite", id="sqlite"), _pg_params()])
async def store(request, tmp_path):
    url = request.param
    if url == "sqlite":
        url = f"sqlite+aiosqlite:///{tmp_path / 'db' / 'test.db'}"
    s = Store(url)
    if s.dialect == "postgresql":
        try:
            await s.drop_all()
        except OSError as exc:  # server not reachable
            await s.close()
            pytest.skip(f"PostgreSQL not reachable: {exc}")
    await s.init()
    yield s
    if s.dialect == "postgresql":
        await s.drop_all()
    await s.close()


def table_row(tid: str, last_seen: float, **kw) -> dict:
    d = dict(
        table_id=tid,
        physical_key=f"pk:{tid}",
        provider="simulated",
        provider_table_id=tid,
        table_name=f"Table {tid}",
        casino="Sim",
        url=None,
        is_simulated=True,
        descriptor={"table_id": tid, "table_name": f"Table {tid}", "rules": {"decks": 6}},
        sources=[{"casino": "Sim", "url": None}],
        first_seen=1000.0,
        last_seen=last_seen,
        last_snapshot={"status": "valid", "running_count": 3},
        last_snapshot_ts=last_seen,
    )
    d.update(kw)
    return d


def card_row(run: str, tid: str, i: int, state: str = "counted", rank: str | None = "K", flagged: bool = False) -> dict:
    return dict(
        run_id=run, uid=f"{tid}:S1:R{i // 4}:{i}", table_id=tid, shoe_id="S1", round_id=f"R{i // 4}", seat="1",
        hand=0, position=i % 4, state=state, rank=rank, confidence=0.99, role="initial", ts=1000.0 + i,
        flagged=flagged, tag=-1.0,
    )


def shoe_row(run: str, tid: str, sid: str, rounds: int) -> dict:
    return dict(
        run_id=run, table_id=tid, shoe_id=sid, number=1, started_ts=1000.0, ended_ts=None, confirmed_start=True,
        start_evidence=["announcement"], rounds=rounds, cards_removed=rounds * 6, cards_counted=rounds * 6,
        penetration_pct=rounds * 1.5, max_true_count=2.5, min_true_count=-1.0, final_status=None,
    )


def hist_row(run: str, tid: str, ts: float, rc: float) -> dict:
    return dict(
        run_id=run, table_id=tid, shoe_id="S1", round_id="R1", kind="round_end", ts=ts, running_count=rc,
        true_count=rc / 4, true_count_raw=rc / 4, decks_remaining=4.0, penetration_pct=30.0, status="valid",
        confidence=1.0, advantage=0.001,
    )


async def test_tables_upsert_roundtrip(store):
    await store.write_batch(tables=[table_row("t1", 2000.0), table_row("t2", 2000.0)])
    await store.write_batch(tables=[table_row("t1", 3000.0, sources=[{"casino": "A"}, {"casino": "B"}])])
    rows = {r["table_id"]: r for r in await store.load_tables()}
    assert set(rows) == {"t1", "t2"}
    assert rows["t1"]["last_seen"] == 3000.0 and len(rows["t1"]["sources"]) == 2
    assert rows["t1"]["descriptor"]["rules"] == {"decks": 6}
    assert rows["t1"]["last_snapshot"]["running_count"] == 3


async def test_shoes_cards_history(store):
    run = "boot-e0"
    cards = [card_row(run, "t1", i) for i in range(10)]
    cards.append(card_row(run, "t1", 10, state="missed", rank=None))
    cards.append(card_row(run, "t1", 11, flagged=True))
    cards.append(card_row(run, "t1", 11, flagged=True))  # duplicate in one batch
    await store.write_batch(
        shoes=[shoe_row(run, "t1", "S1", 3)],
        cards=cards,
        history=[hist_row(run, "t1", 1000.0 + i, i) for i in range(5)],
    )
    # the same slots written again (e.g. after a reconnect) must not duplicate
    await store.write_batch(shoes=[shoe_row(run, "t1", "S1", 7)], cards=cards[:5])
    # another run (after a restart) is stored separately
    await store.write_batch(shoes=[shoe_row("boot2-e0", "t1", "S1", 1)], cards=[card_row("boot2-e0", "t1", 0)])

    shoes = await store.load_shoes("t1")
    assert [(s["run_id"], s["rounds"]) for s in shoes] == [(run, 7), ("boot2-e0", 1)]
    assert (await store.load_shoes("t1", limit=1))[0]["run_id"] == "boot2-e0"

    stored = await store.load_cards("t1")
    assert len(stored) == 13
    stats = await store.card_stats()
    assert stats["t1"] == {"counted": 12, "unseen": 0, "missed": 1, "flagged": 1}

    hist = await store.load_history("t1")
    assert [h["running_count"] for h in hist] == [0, 1, 2, 3, 4]
    assert [h["running_count"] for h in await store.load_history("t1", limit=2)] == [3, 4]
    assert [h["running_count"] for h in await store.load_history("t1", since=1003.0)] == [3, 4]
    assert await store.load_history("other") == []


async def test_alerts_and_paper_bets(store):
    now = time.time()
    alert = dict(id="a1", ts=now, kind="true_count", table_id="t1", table_name="T", severity="opportunity",
                 message="TC +3", url=None, is_simulated=True, channels=["browser"])
    bet = dict(id="b1", ts=now, table_id="t1", table_name="T", round_id="R1", amount=20.0, units=2.0, true_count=3.0,
               advantage=0.01, expected_value=0.2, status="open", outcome_net=None, settled_ts=None,
               outcome_basis="simulated outcome", is_simulated=True, detail={"composition": {"A": 3}})
    await store.write_batch(alerts=[alert], paper_bets=[bet])
    await store.write_batch(paper_bets=[{**bet, "status": "settled", "outcome_net": -20.0, "settled_ts": now + 1}])
    alerts = await store.list_alerts()
    assert alerts[0]["message"] == "TC +3" and alerts[0]["channels"] == ["browser"]
    bets = await store.list_paper_bets()
    assert len(bets) == 1 and bets[0]["status"] == "settled" and bets[0]["outcome_net"] == -20.0
    assert bets[0]["detail"] == {"composition": {"A": 3}}
    await store.delete_paper_bets()
    assert await store.list_paper_bets() == []


async def test_sim_runs_and_settings(store):
    rec = dict(run_id="r1", kind="simulation", status="running", progress=0.5, config={"rounds": 1000},
               result=None, error=None, created_ts=1.0, finished_ts=None)
    await store.save_sim_run(rec)
    await store.save_sim_run({**rec, "status": "done", "progress": 1.0, "result": {"ev": -0.005}, "finished_ts": 2.0})
    await store.save_sim_run({**rec, "run_id": "r2", "created_ts": 3.0})
    runs = await store.list_sim_runs()
    assert [r["run_id"] for r in runs] == ["r2", "r1"]
    got = await store.get_sim_run("r1")
    assert got["status"] == "done" and got["result"] == {"ev": -0.005}
    assert await store.get_sim_run("nope") is None

    assert await store.get_setting("x", "default") == "default"
    await store.set_setting("x", {"a": 1})
    await store.set_setting("x", {"a": 2})
    await store.set_setting("y", [1, 2])
    assert await store.get_setting("x") == {"a": 2}
    assert await store.all_settings() == {"x": {"a": 2}, "y": [1, 2]}


async def test_large_batch_is_chunked(store):
    run = "big"
    cards = [card_row(run, "t9", i) for i in range(5000)]
    await store.write_batch(cards=cards)
    assert (await store.card_stats())["t9"]["counted"] == 5000


def test_redact_url():
    assert redact_url("postgresql+asyncpg://user:secret@db:5432/bj") == "postgresql+asyncpg://user:***@db:5432/bj"
    assert "secret" not in redact_url("postgresql://u:secret@h/d")
    assert redact_url("sqlite+aiosqlite:///x.db") == "sqlite+aiosqlite:///x.db"
