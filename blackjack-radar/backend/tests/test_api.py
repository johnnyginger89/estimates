"""REST + WebSocket API (FastAPI TestClient and httpx ASGI transport), SPA serving, settings persistence."""

from __future__ import annotations

import asyncio
import csv
import io
import json
import time

import httpx
import pytest
from fastapi.testclient import TestClient

from bjradar.api import create_app
from bjradar.config import Settings

TABLE_ROW_KEYS = {
    "table_id", "physical_key", "provider", "provider_name", "table_name", "casino", "url", "is_simulated",
    "min_bet", "max_bet", "currency", "players", "seats_total", "seats_available", "variant", "rules", "rules_label",
    "phase", "shuffle_method", "shoe_status", "connection", "last_update_ts", "staleness_s", "stale", "latency_ms",
    "count", "advantage", "wager", "condition", "condition_reason", "sources",
}
ALERT_KEYS = {"id", "ts", "kind", "table_id", "table_name", "severity", "message", "url", "is_simulated", "channels"}
TOKEN = "987654:SECRET-telegram-token"


def make_settings(tmp_path, **kw) -> Settings:
    base = dict(
        database_url="none",
        providers_enabled=["simulated"],
        sim_tables=12,
        sim_speed=40.0,
        sim_disconnect_prob=0.0,
        frontend_dist=tmp_path / "no-dist",
        data_dir=tmp_path / "data",
    )
    base.update(kw)
    return Settings(**base)


def wait_until(client: TestClient, path: str, pred, timeout: float = 15.0):
    deadline = time.monotonic() + timeout
    while True:
        r = client.get(path)
        if pred(r.json()):
            return r.json()
        if time.monotonic() > deadline:
            raise AssertionError(f"{path}: condition not reached: {r.json()}")
        time.sleep(0.05)


@pytest.fixture
def client(tmp_path):
    app = create_app(make_settings(tmp_path))
    with TestClient(app) as c:
        yield c


# ---------------------------------------------------------------------------- basics
def test_health_system_providers(client):
    h = client.get("/api/health").json()
    assert h["status"] == "ok" and h["data_mode"] == "simulated" and h["version"] and h["uptime_s"] >= 0
    s = client.get("/api/system").json()
    for k in ("cpu_pct", "ram_pct", "workers_active", "worker_limit", "tables_monitored", "events_per_s", "latency_ms_p95", "ws_clients", "db_url_kind"):
        assert k in s
    assert s["db_url_kind"] == "none"
    provs = {p["key"]: p for p in client.get("/api/providers").json()}
    assert set(provs) == {"simulated", "vision_sim", "replay", "structured_feed", "screen", "desktop", "pragmatic", "evolution", "playtech"}
    for p in provs.values():
        assert set(p) >= {"key", "name", "enabled", "simulated", "status", "blocker", "tables"}
    # 14 offerings: one merged at discovery (same physical key), one later by card fingerprint
    assert provs["simulated"]["enabled"] and provs["simulated"]["tables"] in (12, 13)
    for k in ("pragmatic", "evolution", "playtech"):
        assert provs[k]["enabled"] is False and provs[k]["status"] == "disabled" and provs[k]["blocker"]


def test_tables_and_detail(client):
    rows = wait_until(client, "/api/tables", lambda rows: len(rows) == 12 and sum(r["count"]["cards_counted"] > 0 for r in rows) >= 10, timeout=30)
    for r in rows:
        assert TABLE_ROW_KEYS <= set(r), TABLE_ROW_KEYS - set(r)
        assert r["is_simulated"] is True
        assert r["connection"] in ("connected", "reconnecting", "disconnected")
        assert r["condition"] in ("green", "yellow", "red", "grey")
        if r["count"]["status"] != "valid" or r["stale"] or r["connection"] != "connected":
            assert r["condition"] == "grey" and r["wager"]["amount"] == 0
    ids = {r["table_id"] for r in rows}
    assert "sim-beta-bj7" not in ids and "sim-alpha-bj7" in ids
    alpha = next(r for r in rows if r["table_id"] == "sim-alpha-bj7")
    assert {s["casino"] for s in alpha["sources"]} == {"Simulated Casino Alpha", "Simulated Casino Beta"}

    d = client.get("/api/tables/sim-1").json()
    assert TABLE_ROW_KEYS <= set(d)
    for k in ("history", "cards", "shoes", "errors", "advantage_curve", "strategy_chart"):
        assert k in d
    assert client.get("/api/tables/sim-beta-bj7").json()["table_id"] == "sim-alpha-bj7", "merged ids resolve"
    assert client.get("/api/tables/nope").status_code == 404


# ---------------------------------------------------------------------------- settings
def test_settings_roundtrip(client):
    s = client.get("/api/settings").json()
    assert s["counting_system"] == "hilo" and s["tc_rounding"] == "exact"
    r = client.put("/api/settings", json={"tc_rounding": "floor", "worker_limit": 20}).json()
    assert r["tc_rounding"] == "floor" and r["worker_limit"] == 20 and r["counts_restarted"] is False
    assert client.get("/api/system").json()["worker_limit"] == 20
    r = client.put("/api/settings", json={"counting_system": "KO"}).json()
    assert r["counting_system"] == "ko" and r["counts_restarted"] is True
    rows = client.get("/api/tables").json()
    assert all(x["count"]["status"] in ("incomplete", "unsupported") or x["count"]["system"] == "ko" for x in rows)
    assert client.put("/api/settings", json={"counting_system": "nonsense"}).status_code == 422
    assert client.put("/api/settings", json={"bogus": 1}).status_code == 422
    assert client.put("/api/settings", json={"min_card_confidence": 0.95, "flag_card_confidence": 0.9}).status_code == 422
    assert client.put("/api/settings", json={"worker_limit": 0}).status_code == 422


def test_betting_config(client):
    b = client.get("/api/betting/config").json()
    assert "bankroll" in b
    r = client.put("/api/betting/config", json={"bankroll": 5000})
    assert r.status_code == 200 and r.json()["bankroll"] == 5000
    assert client.put("/api/betting/config", json={"bankroll": -5}).status_code == 422


# ---------------------------------------------------------------------------- alerts / websocket
def test_alert_config_and_test_alert_over_websocket(client):
    cfg = client.get("/api/alerts/config").json()
    assert cfg["channels"]["browser"] is True and "channel_status" in cfg
    assert "not configured" in cfg["channel_status"]["telegram"]
    r = client.put("/api/alerts/config", json={"true_count_threshold": 3.0, "channel_status": {"ignored": 1}}).json()
    assert r["true_count_threshold"] == 3.0
    assert client.put("/api/alerts/config", json={"cooldown_s": -1}).status_code == 422

    with client.websocket_connect("/ws") as ws:
        snap = ws.receive_json()
        assert snap["type"] == "snapshot" and len(snap["tables"]) in (12, 13)
        assert ws.receive_json()["type"] == "system"
        alert = client.post("/api/alerts/test", json={}).json()
        assert ALERT_KEYS <= set(alert) and alert["kind"] == "test" and alert["delivery"] == {"browser": True}
        seen = set()
        got_alert = None
        ws.send_text("ping")
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and not (got_alert and {"pong", "table_update"} <= seen):
            msg = ws.receive_json()
            seen.add(msg["type"])
            if msg["type"] == "alert" and msg["alert"]["id"] == alert["id"]:
                got_alert = msg["alert"]
            if msg["type"] == "table_update":
                assert TABLE_ROW_KEYS <= set(msg["table"])
        assert got_alert is not None and {"pong", "table_update"} <= seen
    alerts = client.get("/api/alerts?limit=50").json()
    assert alerts[0]["id"] == alert["id"]


def test_telegram_channel_through_api(tmp_path):
    sent: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return httpx.Response(200, json={"ok": True})

    settings = make_settings(tmp_path, telegram_bot_token=TOKEN, telegram_chat_id="1234", sim_tables=2)
    app = create_app(settings, telegram_transport=httpx.MockTransport(handler))
    with TestClient(app) as c:
        cfg = c.get("/api/alerts/config").json()
        assert cfg["channel_status"]["telegram"] == "ready"
        c.put("/api/alerts/config", json={"channels": {"browser": True, "desktop": False, "telegram": True}})
        a = c.post("/api/alerts/test", json={}).json()
        assert a["delivery"] == {"browser": True, "telegram": True}
        assert sent and sent[0]["chat_id"] == "1234"
        for path in ("/api/alerts/config", "/api/system", "/api/providers", "/api/settings", "/api/health"):
            assert TOKEN not in c.get(path).text


# ---------------------------------------------------------------------------- simulations
def test_sim_runs(client):
    body = {
        "rules": {"decks": 6},
        "rounds": 4000,
        "seed": 3,
        "bet_ramp": {"1": 1, "2": 2, "3": 4},
        "engine": "python",
        "ror_paths": 50,
        "ror_horizon_rounds": 1000,
    }
    rid = client.post("/api/sim/run", json=body).json()["run_id"]
    run = wait_until(client, f"/api/sim/runs/{rid}", lambda r: r["status"] in ("done", "error"), timeout=60)
    assert run["status"] == "done", run["error"]
    assert run["result"]["rounds"] == 4000 and run["kind"] == "simulation"
    cmp_ = client.post("/api/sim/compare-penetration", json={"config": body, "penetrations": [0.6, 0.8]}).json()["run_id"]
    res = wait_until(client, f"/api/sim/runs/{cmp_}", lambda r: r["status"] in ("done", "error"), timeout=60)
    assert res["status"] == "done" and [x["penetration"] for x in res["result"]] == [0.6, 0.8]
    runs = client.get("/api/sim/runs").json()
    assert {r["run_id"] for r in runs} >= {rid, cmp_} and runs[0]["summary"] is not None
    assert client.post("/api/sim/run", json={**body, "rounds": 10**12}).status_code == 422
    assert client.post("/api/sim/run", json={"rules": {"decks": 99}}).status_code == 422
    assert client.post("/api/sim/compare-penetration", json={"config": body, "penetrations": []}).status_code == 422
    assert client.get("/api/sim/runs/nope").status_code == 404


# ---------------------------------------------------------------------------- paper / analytics / ev
def test_paper_endpoints(client):
    s = client.get("/api/paper/summary").json()
    assert s["enabled"] is False and s["is_hypothetical"] is True
    s = client.post("/api/paper/enable", json={"enabled": True}).json()
    assert s["enabled"] is True
    assert isinstance(client.get("/api/paper/bets?limit=10").json(), list)
    s = client.post("/api/paper/reset", json={}).json()
    assert s["bets"] == 0
    assert client.post("/api/paper/enable", json={}).status_code == 422


def test_analytics_and_export(client):
    wait_until(client, "/api/tables", lambda rows: len(rows) == 12 and sum(r["count"]["cards_counted"] > 0 for r in rows) >= 10, timeout=30)
    summ = client.get("/api/analytics/summary").json()
    assert summ["source"] == "memory" and len(summ["tables"]) == 12 and "overall" in summ
    t = summ["tables"][0]
    for k in ("avg_penetration_pct", "tc_histogram", "freq_tc_positive", "freq_positive_advantage", "observed_hours",
              "hands_per_hour", "shuffles_per_hour", "recognition_accuracy_proxy", "paper", "verdict", "verdict_reasons"):
        assert k in t
    r = client.get("/api/analytics/export.csv?kind=tables")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/csv")
    assert "attachment" in r.headers["content-disposition"]
    rows = list(csv.DictReader(io.StringIO(r.text)))
    assert len(rows) == 12 and "table_id" in rows[0]
    assert client.get("/api/analytics/export.csv?kind=history&limit=5").status_code == 200
    assert client.get("/api/analytics/export.csv?kind=bogus").status_code == 422
    models = client.get("/api/ev/models").json()
    assert isinstance(models, list)


# ---------------------------------------------------------------------------- persistence across restarts
def test_settings_and_tables_persist_across_restart(tmp_path):
    db = f"sqlite+aiosqlite:///{tmp_path / 'api.db'}"
    settings = make_settings(tmp_path, database_url=db, sim_tables=3)
    with TestClient(create_app(settings)) as c:
        c.put("/api/settings", json={"tc_rounding": "half", "stale_after_s": 12})
        c.post("/api/paper/enable", json={"enabled": True})
        c.put("/api/alerts/config", json={"true_count_threshold": 2.5})
        wait_until(c, "/api/tables", lambda rows: all(r["count"]["cards_counted"] > 0 for r in rows))
        rid = c.post("/api/sim/run", json={"rules": {"decks": 2}, "rounds": 500, "bet_ramp": {"1": 1}, "engine": "python", "ror_paths": 10, "ror_horizon_rounds": 100}).json()["run_id"]
        wait_until(c, f"/api/sim/runs/{rid}", lambda r: r["status"] == "done", timeout=60)
        assert c.get("/api/system").json()["db_url_kind"] == "sqlite"
    settings2 = make_settings(tmp_path, database_url=db, sim_tables=3)
    with TestClient(create_app(settings2)) as c:
        s = c.get("/api/settings").json()
        assert s["tc_rounding"] == "half" and s["stale_after_s"] == 12
        assert c.get("/api/paper/summary").json()["enabled"] is True
        assert c.get("/api/alerts/config").json()["true_count_threshold"] == 2.5
        assert c.get(f"/api/sim/runs/{rid}").json()["status"] == "done"
        rows = c.get("/api/tables").json()
        assert len(rows) == 3
        assert all(r["count"]["status"] in ("incomplete", "unsupported") for r in rows), "counts never resume after a restart"
        summ = c.get("/api/analytics/summary").json()
        assert summ["source"] == "database" and len(summ["tables"]) == 3


# ---------------------------------------------------------------------------- SPA
def test_spa_fallback(tmp_path):
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<!doctype html><title>BJR</title>")
    (dist / "assets" / "app.js").write_text("console.log(1)")
    (tmp_path / "secret.txt").write_text("nope")
    app = create_app(make_settings(tmp_path, frontend_dist=dist, sim_tables=2))
    with TestClient(app) as c:
        assert "BJR" in c.get("/").text
        assert "BJR" in c.get("/tables/sim-1").text, "client-side routes fall back to index.html"
        r = c.get("/assets/app.js")
        assert r.status_code == 200 and "console.log" in r.text
        assert c.get("/api/does-not-exist").status_code == 404
        assert c.get("/..%2Fsecret.txt").status_code in (200, 404)
        assert "nope" not in c.get("/..%2Fsecret.txt").text


def test_spa_missing_dist(client):
    r = client.get("/")
    assert r.status_code == 404 and "frontend not built" in r.json()["detail"]


def test_cors_for_dev_frontend(client):
    r = client.options("/api/health", headers={"Origin": "http://localhost:5173", "Access-Control-Request-Method": "GET"})
    assert r.headers.get("access-control-allow-origin") == "http://localhost:5173"


# ---------------------------------------------------------------------------- async client
async def test_async_client_with_lifespan(tmp_path):
    app = create_app(make_settings(tmp_path, sim_tables=4))
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:
            deadline = time.monotonic() + 10
            while True:
                rows = (await ac.get("/api/tables")).json()
                if all(r["count"]["cards_counted"] > 0 for r in rows) or time.monotonic() > deadline:
                    break
                await asyncio.sleep(0.05)
            assert len(rows) == 4 and all(r["count"]["cards_counted"] > 0 for r in rows)
            assert (await ac.get("/api/health")).json()["status"] == "ok"
