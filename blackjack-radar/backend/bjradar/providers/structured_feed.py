"""Generic *authorised* structured JSON feed (WebSocket or HTTP polling).

Disabled unless a feed configuration file is given (``BJR_FEEDS_CONFIG``) **and**
the feed is marked ``"authorised": true`` - i.e. the user confirms they receive
this data under an agreement with the operator / data owner. Blackjack Radar
does not discover, reverse-engineer or assume any provider endpoint: the URL,
headers and message layout come entirely from the user's configuration.

Configuration (JSON: ``{"feeds": [FeedConfig, ...]}`` or a list)::

    {
      "key": "acme", "name": "ACME authorised feed", "authorised": true,
      "authorisation_note": "data licence #123 with ACME Live",
      "transport": "websocket",                    # or "http_poll"
      "url": "wss://feed.example/stream",
      "headers": {"Authorization": "Bearer ..."},   # never logged or returned by the API
      "subscribe_message": {"op": "subscribe", "table": "{table}", "from_seq": "{last_seq}"},
      "resume_supported": true,                    # feed re-delivers from last_seq on reconnect
      "poll_interval_s": 1.0,                      # http_poll only
      "poll_params": {"table": "{table}", "since": "{last_seq}"},
      "tables": [{"feed_table_id": "bj-7", "table_name": "Blackjack 7", "rules": {...TableRules...}}],
      "mapping": {
        "events_path": null, "type_path": "type", "table_path": "table",
        "seq_path": "seq", "ts_path": "ts", "ts_unit": "ms",
        "type_map": {"card": "card_observed", "round_start": "round_started"},
        "fields": {"round_id": "round", "rank": "card.rank", "seat": "seat", "position": "pos"},
        "seat_map": {"D": "dealer"}, "constants": {"card_observed": {"confidence": 1.0}}
      }
    }

Mapping: each message (or each element of ``events_path``) is translated into a
core event: ``type_map`` maps the feed's type value to a core event ``type``
(unmapped values that are already core types are accepted; anything else is
ignored and counted). Each core field is read from ``fields[name]`` (a dotted
path) or, by default, from a top-level key of the same name.

Sequence numbers / gaps: ``seq_path`` must point to a **per-table** monotonically
increasing sequence. Messages at or below the last processed position (re-delivered
after a resume) are skipped. Non-game messages that were *received* (chat, lobby
updates, ...) are renumbered away, so the events passed on carry a contiguous
sequence unless feed messages were really lost - the core tracker invalidates the
count on such a gap. After a reconnection the adapter yields
``ConnectionRestored(gap_free=True)`` only when ``resume_supported`` is set and
the first re-delivered sequence number is ``last_seq`` or ``last_seq + 1``
(nothing was lost); otherwise the count stays invalid until the next confirmed
shoe.

Sequence restarts: if the source restarts its numbering (server restart, new
session, per-connection numbering) the adapter re-bases instead of dropping every
later message as a "re-delivery". A restart is recognised when the first message
after a reconnection is below the last position (or at/below it for a feed
without ``resume_supported``), or when a whole payload mid-connection lies below
the last position. The re-based events keep a monotonic sequence with a
deliberate gap, so the tracker invalidates the count until the next confirmed shoe.

A card message that cannot be translated is treated as a protocol error (the
stream fails and the count is invalidated) - a card is never silently dropped.
A card message that explicitly says ``face_up: true`` but carries no rank is
passed on as ``card_missed`` (an exposed card that was not identified), never as
a face-down card.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from collections import OrderedDict
from pathlib import Path
from typing import Any, AsyncIterator, Iterable, Literal, Optional, Union

import httpx
from pydantic import BaseModel, Field, TypeAdapter, ValidationError

from bjradar.core.events import ConnectionRestored, EventSource, parse_event
from bjradar.core.rules import TableRules

from .base import ProviderAdapter, ProviderConnectionError, StreamItem, TableDescriptor

log = logging.getLogger(__name__)

__all__ = ["FieldMapping", "FeedTable", "FeedConfig", "StructuredFeedAdapter", "load_feed_configs", "translate_message"]

CORE_TYPES = {
    "shoe_started",
    "shuffle_evidence",
    "round_started",
    "card_observed",
    "card_missed",
    "hand_split",
    "round_ended",
    "round_reconciled",
    "phase_changed",
    "connection_lost",
    "connection_restored",
    "shoe_progress",
}
_SKIP_FIELDS = {"type", "table_id", "ts", "received_ts", "seq", "source"}


class FieldMapping(BaseModel):
    events_path: Optional[str] = None
    type_path: str = "type"
    table_path: str = "table_id"
    seq_path: Optional[str] = "seq"
    ts_path: Optional[str] = "ts"
    ts_unit: Literal["s", "ms"] = "s"
    type_map: dict[str, str] = Field(default_factory=dict)
    fields: dict[str, str] = Field(default_factory=dict)
    seat_map: dict[str, Union[int, str]] = Field(default_factory=dict)
    constants: dict[str, dict[str, Any]] = Field(default_factory=dict)


class FeedTable(BaseModel):
    feed_table_id: str
    table_name: str
    physical_key: Optional[str] = None
    casino: Optional[str] = None
    url: Optional[str] = None
    min_bet: float = 0.0
    max_bet: Optional[float] = None
    currency: str = "EUR"
    seats_total: Optional[int] = None
    variant: str = "Classic"
    rules: TableRules = Field(default_factory=TableRules)


class FeedConfig(BaseModel):
    key: str = Field(..., pattern=r"^[A-Za-z0-9_.-]+$")
    name: str
    authorised: bool = False
    authorisation_note: str = ""
    transport: Literal["websocket", "http_poll"] = "websocket"
    url: str
    headers: dict[str, str] = Field(default_factory=dict, repr=False)
    subscribe_message: Optional[dict[str, Any]] = None
    resume_supported: bool = False
    poll_interval_s: float = Field(1.0, gt=0)
    poll_params: dict[str, Any] = Field(default_factory=lambda: {"table": "{table}", "since": "{last_seq}"})
    open_timeout_s: float = Field(10.0, gt=0)
    tables: list[FeedTable] = Field(default_factory=list)
    mapping: FieldMapping = Field(default_factory=FieldMapping)
    #: a test / demo feed producing synthetic data (labelled SIMULATED)
    simulated: bool = False


def load_feed_configs(path: Union[str, Path]) -> list[FeedConfig]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    items = data.get("feeds", []) if isinstance(data, dict) else data
    return [FeedConfig.model_validate(x) for x in items]


def _get(obj: Any, path: Optional[str]) -> Any:
    if not path:
        return None
    cur = obj
    for part in path.split("."):
        if isinstance(cur, dict):
            cur = cur.get(part)
        elif isinstance(cur, list) and part.isdigit() and int(part) < len(cur):
            cur = cur[int(part)]
        else:
            return None
        if cur is None:
            return None
    return cur


def _render(template: Any, **values: Any) -> Any:
    if isinstance(template, dict):
        return {k: _render(v, **values) for k, v in template.items()}
    if isinstance(template, list):
        return [_render(v, **values) for v in template]
    if isinstance(template, str):
        for k, v in values.items():
            if template == "{" + k + "}":
                return v
            template = template.replace("{" + k + "}", str(v))
    return template


class FeedProtocolError(ProviderConnectionError):
    """A message that must not be ignored (e.g. a card) could not be translated."""


def translate_message(msg: dict, mapping: FieldMapping, table_id: str):
    """Translate one feed message into a core event (``None`` = not a game event)."""
    raw_type = _get(msg, mapping.type_path)
    if raw_type is None:
        return None
    core = mapping.type_map.get(str(raw_type), str(raw_type))
    if core not in CORE_TYPES:
        return None
    d: dict[str, Any] = {"type": core, "table_id": table_id, "source": EventSource.STRUCTURED.value}
    seq = _get(msg, mapping.seq_path)
    if seq is not None:
        d["seq"] = int(seq)
    ts = _get(msg, mapping.ts_path)
    if ts is not None:
        d["ts"] = float(ts) / (1000.0 if mapping.ts_unit == "ms" else 1.0)
    for name in _FIELDS.get(core, ()):
        val = _get(msg, mapping.fields.get(name, name))
        if val is None:
            continue
        if name == "seat":
            val = mapping.seat_map.get(str(val), val)
            if isinstance(val, str) and val.isdigit():
                val = int(val)
        d[name] = val
    d.update(mapping.constants.get(core, {}))
    if core == "card_observed" and d.get("rank") is None and _explicitly_face_up(d.get("face_up")):
        # An exposed card whose rank was not delivered (renamed field, mapping error,
        # partial message) is a *missed* card, never a face-down UNSEEN one: it must
        # invalidate the count instead of silently dropping out of it.
        core = "card_missed"
        d = {k: v for k, v in d.items() if k in _CARD_MISSED_KEEP}
        d["type"] = core
        d["reason"] = "feed card is face up but has no rank"
    try:
        return parse_event(d)
    except ValidationError as exc:
        if core in ("card_observed", "card_missed", "hand_split", "round_reconciled", "shoe_started"):
            raise FeedProtocolError(f"untranslatable {core} message: {exc.errors()[0].get('msg', exc)}") from exc
        log.warning("ignoring untranslatable %s message", core)
        return None


_BOOL = TypeAdapter(bool)
_CARD_MISSED_KEEP = {"table_id", "source", "seq", "ts", "round_id", "seat", "hand", "position"}


def _explicitly_face_up(val: Any) -> bool:
    """True when a mapped ``face_up`` value explicitly says the card is exposed."""
    if val is None:
        return False
    try:
        return bool(_BOOL.validate_python(val))
    except ValidationError:
        # not a boolean at all: let the event validation reject the message
        return False


def _model_fields() -> dict[str, tuple[str, ...]]:
    from bjradar.core import events as ev

    out: dict[str, tuple[str, ...]] = {}
    for cls in (
        ev.ShoeStarted, ev.ShuffleEvidence, ev.RoundStarted, ev.CardObserved, ev.CardMissed, ev.HandSplit,
        ev.RoundEnded, ev.RoundReconciled, ev.PhaseChanged, ev.ConnectionLost, ev.ConnectionRestored, ev.ShoeProgress,
    ):
        t = cls.model_fields["type"].default
        out[t] = tuple(n for n in cls.model_fields if n not in _SKIP_FIELDS)
    return out


_FIELDS = _model_fields()



_RECENT_MESSAGES = 4096


def _digest(msg) -> str:
    return hashlib.sha1(json.dumps(msg, sort_keys=True, default=str).encode()).hexdigest()

class StructuredFeedAdapter(ProviderAdapter):
    """Authorised structured feeds (see module docstring)."""

    key = "structured_feed"
    name = "Authorised structured feed"
    description = "Generic operator-authorised JSON feed (WebSocket or HTTP polling) with a configurable field mapping."

    def __init__(self, configs: Iterable[FeedConfig] = (), *, http_transport: Optional[httpx.AsyncBaseTransport] = None) -> None:
        super().__init__()
        all_cfgs = list(configs)
        self.feeds = [c for c in all_cfgs if c.authorised]
        self._http_transport = http_transport
        self._by_table: dict[str, tuple[FeedConfig, FeedTable]] = {}
        self._last_seq: dict[str, int] = {}
        #: recently processed messages per table (seq -> content digest), to tell an
        #: at-least-once duplicate from a restarted numbering
        self._recent: dict[str, "OrderedDict[int, str]"] = {}
        self._skipped: dict[str, int] = {}
        self._connected_before: set[str] = set()
        self.ignored_messages = 0
        self.sequence_resets = 0
        if not all_cfgs:
            self.enabled = False
            self.blocker = (
                "No authorised feed configured. Set BJR_FEEDS_CONFIG to a JSON file describing a data feed you are "
                "authorised to use (see bjradar/providers/structured_feed.py)."
            )
        elif not self.feeds:
            self.enabled = False
            self.blocker = "Configured feeds are not marked \"authorised\": true; they stay disabled."
        for cfg in self.feeds:
            for t in cfg.tables:
                self._by_table[f"{cfg.key}:{t.feed_table_id}"] = (cfg, t)

    async def discover(self) -> list[TableDescriptor]:
        out = []
        for table_id, (cfg, t) in self._by_table.items():
            out.append(
                TableDescriptor(
                    table_id=table_id,
                    provider=self.key,
                    provider_table_id=t.feed_table_id,
                    physical_key=t.physical_key or f"{cfg.key}:{t.feed_table_id}",
                    table_name=t.table_name,
                    casino=t.casino,
                    url=t.url,
                    min_bet=t.min_bet,
                    max_bet=t.max_bet,
                    currency=t.currency,
                    seats_total=t.seats_total,
                    variant=t.variant,
                    rules=t.rules,
                    is_simulated=cfg.simulated,
                    source=EventSource.STRUCTURED,
                    notes=[f"Authorised feed '{cfg.name}'" + (f": {cfg.authorisation_note}" if cfg.authorisation_note else "")],
                )
            )
        return out

    # ------------------------------------------------------------------ translation
    def _messages(self, cfg: FeedConfig, payload: Any) -> list[dict]:
        if cfg.mapping.events_path:
            payload = _get(payload, cfg.mapping.events_path)
        if payload is None:
            return []
        if isinstance(payload, list):
            return [m for m in payload if isinstance(m, dict)]
        return [payload] if isinstance(payload, dict) else []

    def _translate_all(self, cfg: FeedConfig, ft: FeedTable, table_id: str, payload: Any, state: dict) -> list:
        """Translate a payload; track the feed position (every message's seq, game event or not)."""
        out = []
        msgs = []
        for msg in self._messages(cfg, payload):
            tbl = _get(msg, cfg.mapping.table_path)
            if tbl is not None and str(tbl) != ft.feed_table_id:
                continue
            raw_seq = _get(msg, cfg.mapping.seq_path)
            try:
                seq = int(raw_seq) if raw_seq is not None else None
            except (TypeError, ValueError):
                seq = None
            msgs.append((msg, seq))
        # highest position in this payload: a payload that reaches the last position is an
        # overlapping re-delivery; one that lies entirely below it means the source restarted
        payload_max = max((q for _, q in msgs if q is not None), default=None)
        for msg, seq in msgs:
            last_seen = self._last_seq.get(table_id)
            reset = False
            if seq is not None and last_seen is not None and seq <= last_seen:
                if state["first"]:
                    # first message after a reconnection: a feed without resume never re-delivers,
                    # and a resuming feed must restart at (or after) the position we asked for
                    reset = seq < last_seen or not cfg.resume_supported
                else:
                    # mid-connection: a message identical to one we already processed at that
                    # position is a re-delivery (at-least-once delivery); anything else below
                    # the last position means the numbering restarted. Content, not position
                    # alone, decides: misreading a restart as duplicates would drop real
                    # messages without leaving a gap.
                    reset = self._recent.get(table_id, {}).get(seq) != _digest(msg)
            if state["first"]:
                state["first"] = False
                if table_id in self._connected_before:
                    # gap-free only if the feed resumes and continues right after the last position we saw
                    last = state["last_seq"]
                    gap_free = (
                        cfg.resume_supported and not reset and last is not None and seq is not None and seq <= last + 1
                    )
                    out.append(ConnectionRestored(table_id=table_id, gap_free=gap_free, source=EventSource.STRUCTURED))
                self._connected_before.add(table_id)
            if reset:
                self._rebase(cfg, table_id, seq, last_seen)
            elif seq is not None and last_seen is not None and seq <= last_seen:
                continue  # re-delivered after a resume: already processed
            if seq is not None:
                self._last_seq[table_id] = seq
                recent = self._recent.setdefault(table_id, OrderedDict())
                recent[seq] = _digest(msg)
                while len(recent) > _RECENT_MESSAGES:
                    recent.popitem(last=False)
            ev = translate_message(msg, cfg.mapping, table_id)
            if ev is None:
                self.ignored_messages += 1
                if seq is not None:
                    self._skipped[table_id] = self._skipped.get(table_id, 0) + 1
                continue
            if seq is not None:
                # renumber so that non-game messages we *received* leave no gap, while
                # messages we never received still do (the tracker then invalidates the count)
                ev.seq = seq - self._skipped.get(table_id, 0)
            out.append(ev)
        return out

    def _rebase(self, cfg: FeedConfig, table_id: str, seq: int, last_seen: int) -> None:
        self._recent.pop(table_id, None)
        self._rebase_numbering(cfg, table_id, seq, last_seen)

    def _rebase_numbering(self, cfg: FeedConfig, table_id: str, seq: int, last_seen: int) -> None:
        """The source restarted its sequence numbering (server restart / new session).

        Without this, every later message would look like an already-processed
        re-delivery and be dropped forever. The new numbering is re-based so the
        events passed on stay monotonic for the tracker, with a deliberate gap of one
        position: the tracker records a sequence gap and the count stays invalid until
        the next confirmed shoe (events of the old numbering may have been lost).
        """
        last_emitted = last_seen - self._skipped.get(table_id, 0)
        # emitted seq of this message (if it is a game event) = last_emitted + 2
        self._skipped[table_id] = seq - (last_emitted + 2)
        self.sequence_resets += 1
        log.warning("feed %s table %s: sequence restarted (%s -> %s); re-based, count invalidated", cfg.key, table_id, last_seen, seq)

    # ------------------------------------------------------------------ transports
    async def stream(self, table: TableDescriptor) -> AsyncIterator[StreamItem]:
        entry = self._by_table.get(table.table_id)
        if entry is None:
            raise ProviderConnectionError(f"unknown feed table {table.table_id!r}")
        cfg, ft = entry
        state = {"first": True, "last_seq": self._last_seq.get(table.table_id)}
        if cfg.transport == "websocket":
            async for ev in self._ws(cfg, ft, table.table_id, state):
                yield ev
        else:
            async for ev in self._poll(cfg, ft, table.table_id, state):
                yield ev

    async def _ws(self, cfg: FeedConfig, ft: FeedTable, table_id: str, state: dict) -> AsyncIterator[StreamItem]:
        from websockets.asyncio.client import connect
        from websockets.exceptions import WebSocketException

        last = state["last_seq"]
        try:
            async with connect(cfg.url, additional_headers=cfg.headers or None, open_timeout=cfg.open_timeout_s) as ws:
                self.last_error = None
                if cfg.subscribe_message is not None:
                    await ws.send(json.dumps(_render(cfg.subscribe_message, table=ft.feed_table_id, last_seq=last if last is not None else 0)))
                async for raw in ws:
                    try:
                        payload = json.loads(raw)
                    except ValueError:
                        self.ignored_messages += 1
                        continue
                    for ev in self._translate_all(cfg, ft, table_id, payload, state):
                        yield ev
        except FeedProtocolError as exc:
            self.last_error = f"{cfg.key}: {exc}"[:200]
            raise
        except (OSError, WebSocketException, asyncio.TimeoutError) as exc:
            self.last_error = f"{cfg.key}: {type(exc).__name__}"
            raise ProviderConnectionError(f"feed {cfg.key} connection failed: {type(exc).__name__}") from exc
        raise ProviderConnectionError(f"feed {cfg.key} closed the connection")

    async def _poll(self, cfg: FeedConfig, ft: FeedTable, table_id: str, state: dict) -> AsyncIterator[StreamItem]:
        async with httpx.AsyncClient(headers=cfg.headers, timeout=cfg.open_timeout_s, transport=self._http_transport) as client:
            while True:
                last = self._last_seq.get(table_id)
                params = _render(cfg.poll_params, table=ft.feed_table_id, last_seq=last if last is not None else 0)
                try:
                    resp = await client.get(cfg.url, params=params)
                except httpx.HTTPError as exc:
                    self.last_error = f"{cfg.key}: {type(exc).__name__}"
                    raise ProviderConnectionError(f"feed {cfg.key} poll failed: {type(exc).__name__}") from exc
                if resp.status_code != 200:
                    self.last_error = f"{cfg.key}: HTTP {resp.status_code}"
                    raise ProviderConnectionError(f"feed {cfg.key} poll failed: HTTP {resp.status_code}")
                self.last_error = None
                try:
                    payload = resp.json()
                except ValueError as exc:
                    raise ProviderConnectionError(f"feed {cfg.key}: response is not JSON") from exc
                for ev in self._translate_all(cfg, ft, table_id, payload, state):
                    yield ev
                await asyncio.sleep(cfg.poll_interval_s)

    def public_config(self) -> list[dict]:
        """Feed configuration without headers / secrets (for the API)."""
        return [c.model_dump(exclude={"headers"}) | {"headers": sorted(c.headers)} for c in self.feeds]

