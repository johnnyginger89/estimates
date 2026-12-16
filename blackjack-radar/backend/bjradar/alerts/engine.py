"""Alert rules, de-duplication and dispatch.

Rules
-----
* ``true_count`` (opportunity): the true count is at/above ``true_count_threshold``
  *and* the modelled advantage qualifies as an opportunity (mean > 0 and the
  estimate is ``green``; ``yellow`` is accepted too when ``require_green`` is
  off). A positive true count alone is never reported: at e.g. a 6:5 table the
  house edge may not be overcome (a red row never produces an opportunity
  alert). After firing it re-arms only once the true count fell below
  ``true_count_threshold - true_count_rearm`` (hysteresis), so a count that
  hovers around the threshold does not produce a stream of alerts.
* ``advantage`` (opportunity): the estimated advantage crosses
  ``advantage_threshold`` (> 0) upwards and qualifies as above. Re-arms when the
  condition is no longer met.
* ``new_shoe`` (info): the tracker confirmed a new shoe (not for tables whose
  counting is unsupported).
* ``count_invalid`` (warning): the count became invalid, or counting was found
  to be unsupported (continuous shuffle / reshuffle every round).
* ``disconnect`` (warning): a table's connection dropped.

Suppression: opportunity alerts are evaluated only when the table row is not
``grey`` - i.e. the count is valid, the data is fresh, the table is connected
and its rules are confirmed and supported. While suppressed the crossing state
is frozen (a stale/disconnected period neither fires nor re-arms).

De-duplication: crossing-based (above), plus a per ``(table, kind)`` cooldown.
"""

from __future__ import annotations

import asyncio
import logging
import math
import time
import uuid
from collections import deque
from typing import Callable, Optional

from pydantic import BaseModel, Field

from .channels import AlertChannel

log = logging.getLogger(__name__)

__all__ = ["AlertConfig", "AlertEngine", "ALERT_KINDS"]

ALERT_KINDS = ("true_count", "advantage", "new_shoe", "count_invalid", "disconnect", "test")
OPPORTUNITY = ("true_count", "advantage")


class AlertConfig(BaseModel):
    """User-editable alert configuration (``GET|PUT /api/alerts/config``)."""

    # non-finite numbers are rejected (NaN would silently disable a rule, inf is not JSON)
    model_config = {"extra": "ignore", "allow_inf_nan": False}

    enabled: bool = True
    true_count_threshold: float = Field(2.0, ge=-20, le=20)
    true_count_rearm: float = Field(0.5, ge=0, le=20)
    #: must be positive: an "opportunity" always requires a positive estimated advantage
    advantage_threshold: float = Field(0.005, gt=0, le=1, description="fraction, 0.005 = +0.5%")
    #: opportunity alerts require a ``green`` estimate (off: ``yellow`` - mean > 0 but uncertain - qualifies too)
    require_green: bool = True
    cooldown_s: float = Field(300.0, ge=0, le=7 * 86400)
    include_simulated: bool = True
    kinds: dict[str, bool] = Field(
        default_factory=lambda: {"true_count": True, "advantage": True, "new_shoe": True, "count_invalid": True, "disconnect": True}
    )
    channels: dict[str, bool] = Field(default_factory=lambda: {"browser": True, "desktop": False, "telegram": False})


def _fmt_pct(x: Optional[float]) -> str:
    return "n/a" if x is None else f"{x * 100:+.2f}%"


class AlertEngine:
    """Evaluates rows / tracker notices into alerts and dispatches them to channels."""

    def __init__(
        self,
        config: Optional[AlertConfig] = None,
        channels: Optional[dict[str, AlertChannel]] = None,
        *,
        on_alert: Optional[Callable[[dict], None]] = None,
        clock: Callable[[], float] = time.time,
        history: int = 1000,
    ) -> None:
        self.config = config or AlertConfig()
        self.channels: dict[str, AlertChannel] = channels or {}
        self.on_alert = on_alert
        self.clock = clock
        self.recent: deque[dict] = deque(maxlen=history)
        self._last_fired: dict[tuple[str, str], float] = {}
        self._armed: dict[tuple[str, str], bool] = {}
        self._tasks: set[asyncio.Task] = set()
        self.suppressed = 0

    # ------------------------------------------------------------------ helpers
    def _kind_on(self, kind: str) -> bool:
        return self.config.enabled and self.config.kinds.get(kind, False)

    def _cooldown_ok(self, table_id: str, kind: str) -> bool:
        last = self._last_fired.get((table_id, kind))
        return last is None or self.clock() - last >= self.config.cooldown_s

    def _make(self, kind: str, row: Optional[dict], severity: str, message: str) -> dict:
        row = row or {}
        enabled = [name for name, on in self.config.channels.items() if on and name in self.channels]
        return {
            "id": uuid.uuid4().hex[:16],
            "ts": self.clock(),
            "kind": kind,
            "table_id": row.get("table_id"),
            "table_name": row.get("table_name"),
            "severity": severity,
            "message": message,
            "url": row.get("url") or None,
            "is_simulated": bool(row.get("is_simulated", False)),
            "channels": enabled,
        }

    def _emit(self, kind: str, row: dict, severity: str, message: str) -> Optional[dict]:
        table_id = row.get("table_id") or ""
        if row.get("is_simulated") and not self.config.include_simulated:
            return None
        if row.get("is_replay") or row.get("source") == "replay":
            # A replayed recording is historical: never notify as if a table were live
            # (and never send its original casino link).
            self.suppressed += 1
            return None
        if row.get("uncalibrated"):
            # read with an uncalibrated recognition profile: its cards (and so its count) are unverified
            self.suppressed += 1
            return None
        if not self._cooldown_ok(table_id, kind):
            self.suppressed += 1
            return None
        self._last_fired[(table_id, kind)] = self.clock()
        return self._make(kind, row, severity, message)

    def _qualifies(self, row: dict, adv: dict) -> bool:
        """Is the row an *opportunity*? Positive finite mean advantage and a green (or, with
        ``require_green`` off, yellow) estimate/condition. Red / grey / unknown never qualify."""
        mean = adv.get("mean")
        if not isinstance(mean, (int, float)) or isinstance(mean, bool) or not math.isfinite(mean) or mean <= 0:
            return False
        allowed = ("green",) if self.config.require_green else ("green", "yellow")
        cls = adv.get("classification")
        cond = row.get("condition")
        # both the estimate's classification and the row condition (when present) must agree
        return cls in allowed and (cond is None or cond in allowed)

    # ------------------------------------------------------------------ rules
    def evaluate_row(self, row: dict) -> list[dict]:
        """Opportunity rules on a freshly computed TableRow (crossing-based)."""
        out: list[dict] = []
        if row.get("condition") == "grey":
            return out  # suppressed: stale / incomplete / invalid / unsupported / disconnected
        table_id = row.get("table_id") or ""
        count = row.get("count") or {}
        adv = row.get("advantage") or {}
        wager = row.get("wager") or {}
        tc = count.get("true_count_raw", count.get("true_count"))
        cfg = self.config
        mean = adv.get("mean")
        qualifies = self._qualifies(row, adv)

        if tc is not None:
            key = (table_id, "true_count")
            armed = self._armed.get(key, True)
            if armed and tc >= cfg.true_count_threshold and qualifies:
                # the crossing is consumed only by a qualifying row: a red/house-edge row above the
                # threshold neither alerts nor disarms (it fires once the estimate becomes positive)
                self._armed[key] = False
                if self._kind_on("true_count"):
                    msg = (
                        f"True count {tc:+.1f} crossed {cfg.true_count_threshold:+.1f} "
                        f"(RC {count.get('running_count', 0):+g}, {count.get('decks_remaining', 0):.1f} decks left). "
                        f"Estimated advantage {_fmt_pct(adv.get('mean'))} (95% {_fmt_pct(adv.get('lo'))}..{_fmt_pct(adv.get('hi'))})"
                    )
                    if wager.get("amount"):
                        msg += f"; hypothetical wager {wager['amount']:.2f} {row.get('currency', '')}".rstrip()
                    a = self._emit("true_count", row, "opportunity", msg)
                    if a:
                        out.append(a)
            elif not armed and tc < cfg.true_count_threshold - cfg.true_count_rearm:
                self._armed[key] = True

        if mean is not None:
            key = (table_id, "advantage")
            level = qualifies and mean >= cfg.advantage_threshold
            armed = self._armed.get(key, True)
            if armed and level:
                self._armed[key] = False
                if self._kind_on("advantage"):
                    msg = (
                        f"Estimated advantage {_fmt_pct(mean)} (95% {_fmt_pct(adv.get('lo'))}..{_fmt_pct(adv.get('hi'))}) "
                        f"at true count {tc:+.1f}" if tc is not None else f"Estimated advantage {_fmt_pct(mean)}"
                    )
                    a = self._emit("advantage", row, "opportunity", msg)
                    if a:
                        out.append(a)
            elif not armed and not level:
                self._armed[key] = True
        return out

    def on_notice(self, row: dict, kind: str, detail: str = "") -> list[dict]:
        """Tracker notices (``new_shoe``, ``count_invalidated``, ``unsupported_detected``)."""
        count = row.get("count") or {}
        if kind == "new_shoe":
            if count.get("status") == "unsupported" or not self._kind_on("new_shoe"):
                return []
            # a new shoe resets the true count: re-arm the opportunity rules
            tid = row.get("table_id") or ""
            self._armed[(tid, "true_count")] = True
            self._armed[(tid, "advantage")] = True
            a = self._emit("new_shoe", row, "info", f"New shoe confirmed. {detail}".strip())
            return [a] if a else []
        if kind in ("count_invalidated", "unsupported_detected"):
            if not self._kind_on("count_invalid"):
                return []
            if kind == "unsupported_detected":
                msg = "Counting not applicable: continuous shuffling / reshuffle every round detected"
            else:
                msg = f"Count invalid until the next confirmed shoe: {detail}" if detail else "Count invalid until the next confirmed shoe"
            a = self._emit("count_invalid", row, "warning", msg)
            return [a] if a else []
        return []

    def on_connection(self, row: dict, old: str, new: str, reason: str = "") -> list[dict]:
        if old == "connected" and new in ("reconnecting", "disconnected") and self._kind_on("disconnect"):
            msg = f"Connection {'lost, reconnecting' if new == 'reconnecting' else 'closed'}" + (f": {reason}" if reason else "")
            a = self._emit("disconnect", row, "warning", msg)
            return [a] if a else []
        return []

    def test_alert(self) -> dict:
        return self._make("test", {"table_name": "Blackjack Radar", "is_simulated": False}, "info", "Test alert: channels are working.")

    # ------------------------------------------------------------------ dispatch
    async def dispatch(self, alert: dict) -> dict:
        """Deliver ``alert`` to its channels; record the result; return the alert."""
        results: dict[str, bool] = {}
        for name in list(alert.get("channels", [])):
            ch = self.channels.get(name)
            if ch is None:
                continue
            try:
                results[name] = await ch.send(alert)
            except Exception as exc:  # pragma: no cover - channels handle their own errors
                log.warning("alert channel %s failed: %s", name, exc)
                results[name] = False
        alert["delivery"] = results
        self.recent.appendleft(alert)
        if self.on_alert is not None:
            self.on_alert(alert)
        return alert

    def submit(self, alert: dict) -> None:
        """Dispatch in the background (fire-and-forget, tracked for shutdown)."""
        task = asyncio.get_running_loop().create_task(self.dispatch(alert))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    def channel_status(self) -> dict[str, str]:
        return {name: ch.status for name, ch in self.channels.items()}

    async def close(self) -> None:
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)
        for ch in self.channels.values():
            await ch.close()
