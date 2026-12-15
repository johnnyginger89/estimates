"""Alert rules (crossing / hysteresis / cooldown / suppression) and delivery channels."""

from __future__ import annotations

import json
import logging

import httpx
import pytest

from bjradar.alerts.channels import BrowserChannel, DesktopChannel, TelegramChannel, format_alert_text
from bjradar.alerts.engine import AlertConfig, AlertEngine

TOKEN = "123456:ABC-very-secret-token"


class Clock:
    def __init__(self, t: float = 1_000_000.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t


def row(tc: float = 0.0, adv: float = -0.005, *, condition: str = "grey", status: str = "valid", table: str = "t1", **kw) -> dict:
    r = {
        "table_id": table,
        "table_name": f"Table {table}",
        "url": "https://casino.invalid/t1",
        "is_simulated": True,
        "currency": "EUR",
        "condition": condition,
        "count": {"true_count_raw": tc, "true_count": tc, "running_count": tc * 4, "decks_remaining": 4.0, "status": status},
        "advantage": {"mean": adv, "lo": adv - 0.01, "hi": adv + 0.01, "classification": condition},
        "wager": {"amount": 50.0 if condition == "green" else 0.0},
    }
    r.update(kw)
    return r


def engine(clock=None, **cfg) -> AlertEngine:
    return AlertEngine(AlertConfig(**cfg), {}, clock=clock or Clock())


# ---------------------------------------------------------------------------- opportunity rules
def test_true_count_alert_fires_once_per_crossing():
    clk = Clock()
    e = engine(clk, cooldown_s=0)
    assert e.evaluate_row(row(1.0, 0.004, condition="green")) == []
    fired = e.evaluate_row(row(2.4, 0.004, condition="green"))
    assert [a["kind"] for a in fired] == ["true_count"]
    a = fired[0]
    assert a["table_id"] == "t1" and a["is_simulated"] is True and a["url"] == "https://casino.invalid/t1"
    assert "+2.4" in a["message"] and a["severity"] == "opportunity"
    # still above the threshold: no repeat
    assert e.evaluate_row(row(3.0, 0.004, condition="green")) == []
    # dips only slightly below (inside the re-arm band): no re-arm
    e.evaluate_row(row(1.8, 0.004, condition="green"))
    assert e.evaluate_row(row(2.2, 0.004, condition="green")) == []
    # falls below threshold - rearm: re-armed, next crossing fires again
    e.evaluate_row(row(1.2, 0.004, condition="green"))
    assert [a["kind"] for a in e.evaluate_row(row(2.1, 0.004, condition="green"))] == ["true_count"]


def test_advantage_alert_requires_green():
    e = engine(cooldown_s=0)
    assert e.evaluate_row(row(1.0, 0.01, condition="yellow")) == []
    fired = e.evaluate_row(row(3.0, 0.01, condition="green"))
    assert sorted(a["kind"] for a in fired) == ["advantage", "true_count"]
    adv = next(a for a in fired if a["kind"] == "advantage")
    assert "+1.00%" in adv["message"]
    assert "hypothetical wager" in next(a for a in fired if a["kind"] == "true_count")["message"]


def test_grey_rows_never_alert():
    """Stale / invalid / incomplete / unsupported / disconnected tables are grey: no opportunity alert."""
    e = engine(cooldown_s=0)
    for status in ("invalid", "incomplete", "unsupported"):
        assert e.evaluate_row(row(5.0, 0.03, condition="grey", status=status)) == []
    assert e.evaluate_row(row(5.0, 0.03, condition="grey", stale=True)) == []
    assert e.evaluate_row(row(5.0, 0.03, condition="grey", connection="disconnected")) == []
    # grey does not consume the crossing either: the first non-grey row above threshold fires
    assert [a["kind"] for a in e.evaluate_row(row(5.0, 0.004, condition="green"))] == ["true_count"]


def test_cooldown_per_table_and_kind():
    clk = Clock()
    e = engine(clk, cooldown_s=300)
    assert e.evaluate_row(row(3.0, 0.004, condition="green"))
    e.evaluate_row(row(0.0, 0.004, condition="green"))  # re-arm
    assert e.evaluate_row(row(3.0, 0.004, condition="green")) == [], "within cooldown"
    assert e.suppressed == 1
    assert e.evaluate_row(row(3.0, 0.004, condition="green", table="t2")), "other tables are independent"
    clk.t += 301
    e.evaluate_row(row(0.0, 0.004, condition="green"))
    assert e.evaluate_row(row(3.0, 0.004, condition="green")), "after the cooldown"


def test_kinds_simulated_and_master_switch():
    e = engine(cooldown_s=0, kinds={"true_count": False, "advantage": True})
    assert e.evaluate_row(row(3.0, 0.004, condition="green")) == []
    e = engine(cooldown_s=0, include_simulated=False)
    assert e.evaluate_row(row(3.0, 0.004, condition="green")) == []
    assert [a["kind"] for a in e.evaluate_row(row(3.0, 0.004, condition="green", is_simulated=False, table="real"))] == ["true_count"]
    e = engine(cooldown_s=0, enabled=False)
    assert e.evaluate_row(row(3.0, 0.004, condition="green")) == []


# ---------------------------------------------------------------------------- notices / connection
def test_new_shoe_rearms_and_unsupported_is_quiet():
    e = engine(cooldown_s=0)
    assert e.evaluate_row(row(3.0, 0.004, condition="green"))
    assert e.evaluate_row(row(3.0, 0.004, condition="green")) == []
    (a,) = e.on_notice(row(0.0), "new_shoe", "cut card + announcement")
    assert a["kind"] == "new_shoe" and a["severity"] == "info"
    assert e.evaluate_row(row(3.0, 0.004, condition="green")), "re-armed by the new shoe"
    assert e.on_notice(row(0.0, status="unsupported"), "new_shoe") == []


def test_count_invalid_and_disconnect_alerts():
    e = engine(cooldown_s=0)
    (a,) = e.on_notice(row(), "count_invalidated", "sequence gap")
    assert a["kind"] == "count_invalid" and "sequence gap" in a["message"] and a["severity"] == "warning"
    (u,) = e.on_notice(row(), "unsupported_detected")
    assert u["kind"] == "count_invalid" and "Counting not applicable" in u["message"]
    assert e.on_notice(row(), "cut_card") == []
    (d,) = e.on_connection(row(), "connected", "reconnecting", "socket closed")
    assert d["kind"] == "disconnect" and "socket closed" in d["message"]
    assert e.on_connection(row(), "reconnecting", "reconnecting") == []
    assert e.on_connection(row(), "reconnecting", "connected") == []


def test_alert_config_validation_ignores_unknown_fields():
    cfg = AlertConfig.model_validate({"true_count_threshold": 3, "bogus": 1})
    assert cfg.true_count_threshold == 3.0
    with pytest.raises(Exception):
        AlertConfig.model_validate({"cooldown_s": -1})


# ---------------------------------------------------------------------------- dispatch / channels
async def test_dispatch_to_enabled_channels_only():
    sent: list[dict] = []
    calls: list[dict] = []
    e = AlertEngine(
        AlertConfig(cooldown_s=0, channels={"browser": True, "desktop": False, "telegram": False}),
        {"browser": BrowserChannel(sent.append), "desktop": DesktopChannel(command="/bin/true")},
        on_alert=calls.append,
    )
    (a,) = e.evaluate_row(row(3.0, 0.004, condition="green"))
    assert a["channels"] == ["browser"]
    await e.dispatch(a)
    assert sent == [{"type": "alert", "alert": a}]
    assert a["delivery"] == {"browser": True}
    assert calls == [a] and list(e.recent) == [a]
    e.submit(e.test_alert())
    await e.close()
    assert e.recent[0]["kind"] == "test"


async def test_desktop_channel():
    ok = DesktopChannel(command="/bin/true")
    assert ok.available and await ok.send({"message": "x"}) is True
    bad = DesktopChannel(command="/bin/false")
    assert await bad.send({"message": "x"}) is False
    missing = DesktopChannel(command="")
    assert not missing.available and "unavailable" in missing.status
    assert await missing.send({"message": "x"}) is False


async def test_telegram_channel_posts_bot_api(caplog):
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"ok": True, "result": {"message_id": 1}})

    ch = TelegramChannel(TOKEN, "42", transport=httpx.MockTransport(handler))
    assert ch.available and ch.status == "ready"
    alert = {"table_name": "Riga 7", "message": "True count +3.0", "url": "https://c.invalid/x", "is_simulated": True}
    with caplog.at_level(logging.DEBUG):
        assert await ch.send(alert) is True
    (req,) = seen
    assert req.method == "POST" and req.url.path == f"/bot{TOKEN}/sendMessage" and req.url.host == "api.telegram.org"
    body = json.loads(req.content)
    assert body["chat_id"] == "42"
    assert body["text"].startswith("[SIMULATED] Riga 7") and "no wager is placed" in body["text"]
    assert TOKEN not in caplog.text
    await ch.close()


async def test_telegram_errors_are_redacted(caplog):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"ok": False, "description": f"Unauthorized for bot{TOKEN}"})

    ch = TelegramChannel(TOKEN, "42", transport=httpx.MockTransport(handler))
    assert await ch.send({"message": "x"}) is False
    assert TOKEN not in ch.last_error and "***" in ch.last_error
    assert ch.status.startswith("error")

    def boom(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError(f"cannot connect to {request.url}")

    ch2 = TelegramChannel(TOKEN, "42", transport=httpx.MockTransport(boom))
    with caplog.at_level(logging.DEBUG):
        assert await ch2.send({"message": "x"}) is False
    assert TOKEN not in ch2.last_error and TOKEN not in caplog.text

    def http500(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500)

    ch3 = TelegramChannel(TOKEN, "42", transport=httpx.MockTransport(http500))
    assert await ch3.send({"message": "x"}) is False and ch3.last_error == "HTTP 500"
    for c in (ch, ch2, ch3):
        await c.close()


async def test_telegram_not_configured():
    ch = TelegramChannel(None, "42")
    assert not ch.available and "BJR_TELEGRAM_BOT_TOKEN" in ch.status
    assert await ch.send({"message": "x"}) is False
    assert TelegramChannel(TOKEN, None).available is False


def test_format_alert_text():
    t = format_alert_text({"table_id": "t1", "message": "m", "is_simulated": False})
    assert t.splitlines()[0] == "t1" and "[SIMULATED]" not in t
