"""Alert delivery channels: browser (WebSocket broadcast), desktop (notify-send), Telegram.

Telegram uses the public Bot API (``https://api.telegram.org/bot<token>/sendMessage``)
and is active only when both ``BJR_TELEGRAM_BOT_TOKEN`` and
``BJR_TELEGRAM_CHAT_ID`` are set. The token is never logged or returned; error
messages are redacted before they are stored.
"""

from __future__ import annotations

import asyncio
import logging
import re
import shutil
from typing import Awaitable, Callable, Iterable, Optional
from urllib.parse import quote

import httpx

log = logging.getLogger(__name__)

__all__ = ["AlertChannel", "BrowserChannel", "DesktopChannel", "TelegramChannel", "format_alert_text"]


def format_alert_text(alert: dict) -> str:
    """Plain-text rendering of an alert (Telegram / desktop)."""
    prefix = "[SIMULATED] " if alert.get("is_simulated") else ""
    lines = [f"{prefix}{alert.get('table_name') or alert.get('table_id') or 'Blackjack Radar'}", str(alert.get("message", ""))]
    if alert.get("url"):
        lines.append(str(alert["url"]))
    lines.append("Hypothetical analytics only - no wager is placed.")
    return "\n".join(lines)


class AlertChannel:
    """Base channel. ``status`` is a short human-readable availability string."""

    name = "base"

    @property
    def available(self) -> bool:
        return True

    @property
    def status(self) -> str:
        return "ready" if self.available else "unavailable"

    async def send(self, alert: dict) -> bool:  # pragma: no cover - interface
        raise NotImplementedError

    async def close(self) -> None:
        """Release resources."""


class BrowserChannel(AlertChannel):
    """Broadcasts ``{"type": "alert", "alert": ...}`` to WebSocket clients (the frontend
    shows it and may raise a browser ``Notification``)."""

    name = "browser"

    def __init__(self, broadcast: Optional[Callable[[dict], None]] = None) -> None:
        self.broadcast = broadcast

    @property
    def available(self) -> bool:
        return self.broadcast is not None

    async def send(self, alert: dict) -> bool:
        if self.broadcast is None:
            return False
        self.broadcast({"type": "alert", "alert": alert})
        return True


class DesktopChannel(AlertChannel):
    """Server-side desktop notification via ``notify-send`` (Linux, when installed)."""

    name = "desktop"

    def __init__(self, command: Optional[str] = None) -> None:
        self.command = command if command is not None else shutil.which("notify-send")

    @property
    def available(self) -> bool:
        return bool(self.command)

    @property
    def status(self) -> str:
        return "ready (notify-send)" if self.available else "unavailable: notify-send not found on the server (browser notifications still work)"

    async def send(self, alert: dict) -> bool:
        if not self.command:
            return False
        title = ("[SIMULATED] " if alert.get("is_simulated") else "") + "Blackjack Radar"
        try:
            proc = await asyncio.create_subprocess_exec(
                self.command, "--app-name=Blackjack Radar", title, format_alert_text(alert),
                stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL,
            )
            rc = await asyncio.wait_for(proc.wait(), timeout=5)
            return rc == 0
        except (OSError, asyncio.TimeoutError) as exc:
            log.warning("desktop notification failed: %s", exc)
            return False


#: ``bot<token>`` as it appears in a Bot API URL, raw or percent-encoded (e.g. a
#: trailing ``%20``), up to the next path separator / quote / whitespace
_BOT_PATH_RE = re.compile(r"bot\d+(?::|%3[aA])[^/\s\"'?#]*")
#: a well-formed Bot API token: ``<numeric bot id>:<secret>``
_TOKEN_FORMAT = re.compile(r"^\d+:[A-Za-z0-9_-]+$")


def _secret_variants(secrets: Iterable[Optional[str]]) -> list[str]:
    out: set[str] = set()
    for sec in secrets:
        if not sec:
            continue
        for v in (sec, sec.strip()):
            if v:
                out.add(v)
                out.add(quote(v, safe=":"))
                out.add(quote(v, safe=""))
    # longest first, so a longer variant is not left half-redacted by a shorter one
    return sorted(out, key=len, reverse=True)


def _redact_text(text: str, variants: list[str]) -> str:
    for v in variants:
        if v in text:
            text = text.replace(v, "***")
    return _BOT_PATH_RE.sub("bot***", text)


class _RedactFilter(logging.Filter):
    """Removes a secret from log records of third-party loggers (httpx logs request URLs,
    and the Telegram Bot API puts the bot token in the URL path).

    The raw token, its stripped and percent-encoded forms and any ``bot<id>:<...>`` URL
    path segment are redacted (httpx logs the *encoded* URL, so a token with a character
    that gets percent-encoded would otherwise slip through)."""

    def __init__(self, *secrets: Optional[str]) -> None:
        super().__init__()
        self.variants = _secret_variants(secrets)

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            msg = record.getMessage()
        except Exception:  # pragma: no cover - malformed record
            return True
        red = _redact_text(msg, self.variants)
        if red != msg:
            record.msg = red
            record.args = None
        return True


_HTTP_LOGGERS = ("httpx", "httpcore", "httpcore.connection", "httpcore.http11", "httpcore.http2", "httpcore.proxy")


class TelegramChannel(AlertChannel):
    """Telegram Bot API ``sendMessage`` (only when token and chat id are configured)."""

    name = "telegram"
    API = "https://api.telegram.org"

    def __init__(
        self,
        token: Optional[str],
        chat_id: Optional[str],
        *,
        transport: Optional[httpx.AsyncBaseTransport] = None,
        timeout: float = 10.0,
    ) -> None:
        # a token copied from a .env file may carry surrounding whitespace: strip it
        # (it would otherwise be percent-encoded into the URL or make the URL invalid)
        self._token = token.strip() if token and token.strip() else None
        self.chat_id = (chat_id.strip() if isinstance(chat_id, str) else chat_id) or None
        self._token_invalid = bool(self._token) and not _TOKEN_FORMAT.match(self._token or "")
        self._client = httpx.AsyncClient(transport=transport, timeout=timeout) if self.available else None
        self.last_error: Optional[str] = None
        self._log_filter: Optional[_RedactFilter] = None
        self._variants = _secret_variants([token, self._token])
        if self._token:
            self._log_filter = _RedactFilter(token, self._token)
            for name in _HTTP_LOGGERS:
                logging.getLogger(name).addFilter(self._log_filter)

    @property
    def available(self) -> bool:
        return bool(self._token and self.chat_id and not self._token_invalid)

    @property
    def status(self) -> str:
        if not (self._token and self.chat_id):
            return "not configured (set BJR_TELEGRAM_BOT_TOKEN and BJR_TELEGRAM_CHAT_ID)"
        if self._token_invalid:
            return "unavailable: invalid bot token format (expected <bot id>:<secret>; check BJR_TELEGRAM_BOT_TOKEN)"
        return f"error: {self.last_error}" if self.last_error else "ready"

    def _redact(self, text: str) -> str:
        return _redact_text(text, self._variants)

    async def send(self, alert: dict) -> bool:
        if not self.available or self._client is None:
            return False
        url = f"{self.API}/bot{self._token}/sendMessage"
        payload = {"chat_id": self.chat_id, "text": format_alert_text(alert), "disable_web_page_preview": True}
        try:
            resp = await self._client.post(url, json=payload)
            if resp.status_code != 200:
                self.last_error = f"HTTP {resp.status_code}"
                log.warning("telegram alert failed: HTTP %s", resp.status_code)
                return False
            data = resp.json()
            if not data.get("ok", False):
                self.last_error = self._redact(str(data.get("description", "not ok")))[:200]
                return False
            self.last_error = None
            return True
        except Exception as exc:  # any failure (incl. httpx.InvalidURL) must surface in the status
            self.last_error = self._redact(f"{type(exc).__name__}: {exc}")[:200]
            log.warning("telegram alert failed: %s", self.last_error)
            return False

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None
        if self._log_filter is not None:
            for name in _HTTP_LOGGERS:
                logging.getLogger(name).removeFilter(self._log_filter)
            self._log_filter = None


SendFn = Callable[[dict], Awaitable[bool]]
