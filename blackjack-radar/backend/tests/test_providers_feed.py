"""Structured (authorised) feed adapter against a local fake feed server started in the test."""

from __future__ import annotations

import asyncio
import json
import time

import httpx
import pytest
from websockets.asyncio.server import serve

from bjradar.core.events import CardObserved, ConnectionLost, ConnectionRestored, RoundEnded, ShoeStarted
from bjradar.core.shoe import ShoeTracker
from bjradar.providers.base import ProviderConnectionError
from bjradar.providers.structured_feed import (
    FeedConfig,
    FeedProtocolError,
    FieldMapping,
    StructuredFeedAdapter,
    load_feed_configs,
    translate_message,
)

MAPPING = FieldMapping(
    type_path="t",
    table_path="tbl",
    seq_path="n",
    ts_path="time_ms",
    ts_unit="ms",
    type_map={"shoe": "shoe_started", "start": "round_started", "card": "card_observed", "end": "round_ended", "noise": "chat"},
    fields={"round_id": "rid", "seat": "s", "rank": "r", "position": "p"},
    seat_map={"P1": 1, "D": "dealer"},
    constants={"shoe_started": {"confidence": 1.0, "evidence": ["announcement", "new_shoe_indicator"]}},
)

RANKS = ["T", "5", "K", "9", "2", "3", "A", "7", "4", "6", "8", "Q", "J"]


def feed_messages(table: str = "T1", n_rounds: int = 6) -> list[dict]:
    """A deterministic feed: shoe start, then rounds of 4 cards (P1, D, P1, D)."""
    msgs: list[dict] = []
    now_ms = time.time() * 1000

    def add(**kw):
        msgs.append({"tbl": table, "n": len(msgs) + 1, "time_ms": now_ms, **kw})

    add(t="shoe")
    k = 0
    for r in range(1, n_rounds + 1):
        rid = f"R{r}"
        add(t="start", rid=rid)
        add(t="noise", text="hello")  # not a game event: ignored
        for pos, seat in ((0, "P1"), (0, "D"), (1, "P1"), (1, "D")):
            add(t="card", rid=rid, s=seat, p=pos, r=RANKS[k % len(RANKS)])
            k += 1
        add(t="end", rid=rid)
    return msgs


class FakeFeedServer:
    """WebSocket feed: ``{"op": "sub", "table": .., "from": last_seq}`` -> messages with seq > from.

    ``first_batch`` messages are sent on the first connection, then the server closes
    the socket (a dropped connection). ``resume=False`` restarts later connections
    at ``restart_at`` regardless of the requested position (a source without resume).
    """

    def __init__(self, msgs: list[dict], *, first_batch: int, resume: bool = True, restart_at: int = 1) -> None:
        self.msgs = msgs
        self.first_batch = first_batch
        self.resume = resume
        self.restart_at = restart_at
        self.connections = 0
        self.subscriptions: list[dict] = []
        self.headers: list[str | None] = []

    async def handler(self, ws) -> None:
        self.connections += 1
        self.headers.append(ws.request.headers.get("Authorization"))
        sub = json.loads(await ws.recv())
        self.subscriptions.append(sub)
        if self.connections == 1:
            batch = self.msgs[: self.first_batch]
        else:
            start = int(sub["from"]) + 1 if self.resume else self.restart_at
            batch = [m for m in self.msgs if m["n"] >= start]
        for m in batch:
            await ws.send(json.dumps(m))
        await asyncio.sleep(0.01)
        # dropping the connection (the adapter reports it as a connection failure)


def cfg_for(url: str, **kw) -> FeedConfig:
    base = dict(
        key="demo",
        name="Demo feed",
        authorised=True,
        authorisation_note="test fixture",
        transport="websocket",
        url=url,
        headers={"Authorization": "Bearer s3cret"},
        subscribe_message={"op": "sub", "table": "{table}", "from": "{last_seq}"},
        resume_supported=True,
        tables=[{"feed_table_id": "T1", "table_name": "Feed Table 1", "physical_key": "Demo Studio / BJ 1", "rules": {"decks": 6}}],
        mapping=MAPPING,
        simulated=True,
    )
    base.update(kw)
    return FeedConfig.model_validate(base)


async def collect(adapter: StructuredFeedAdapter, desc, timeout: float = 5.0) -> tuple[list, Exception | None]:
    out: list = []
    err: Exception | None = None

    async def run():
        nonlocal err
        try:
            async for item in adapter.stream(desc):
                out.append(item)
        except ProviderConnectionError as exc:
            err = exc

    await asyncio.wait_for(run(), timeout)
    return out, err


@pytest.fixture
async def ws_server():
    servers = []

    async def start(fake: FakeFeedServer) -> str:
        srv = await serve(fake.handler, "127.0.0.1", 0)
        servers.append(srv)
        port = srv.sockets[0].getsockname()[1]
        return f"ws://127.0.0.1:{port}/feed"

    yield start
    for s in servers:
        s.close()
        await s.wait_closed()


# ---------------------------------------------------------------------------- translation
def test_translate_message_maps_fields():
    ev = translate_message({"t": "card", "tbl": "T1", "n": 7, "time_ms": 1_700_000_000_000, "rid": "R1", "s": "D", "p": 1, "r": "K"}, MAPPING, "demo:T1")
    assert isinstance(ev, CardObserved)
    assert (ev.table_id, ev.seq, ev.seat, ev.position, ev.rank) == ("demo:T1", 7, "dealer", 1, "K")
    assert ev.ts == pytest.approx(1_700_000_000.0)
    shoe = translate_message({"t": "shoe", "n": 1}, MAPPING, "x")
    assert isinstance(shoe, ShoeStarted) and shoe.confidence == 1.0 and len(shoe.evidence) == 2
    assert translate_message({"t": "noise"}, MAPPING, "x") is None
    assert translate_message({"nothing": 1}, MAPPING, "x") is None


def test_untranslatable_card_is_a_protocol_error():
    with pytest.raises(FeedProtocolError):
        translate_message({"t": "card", "rid": "R1", "s": "P1", "r": "K"}, MAPPING, "x")  # no position


def test_feed_configs_need_explicit_authorisation(tmp_path):
    assert not StructuredFeedAdapter([]).enabled
    unauth = cfg_for("ws://127.0.0.1:1", authorised=False)
    a = StructuredFeedAdapter([unauth])
    assert not a.enabled and "authorised" in a.blocker
    path = tmp_path / "feeds.json"
    path.write_text(json.dumps({"feeds": [cfg_for("ws://127.0.0.1:1").model_dump(mode="json")]}))
    (loaded,) = load_feed_configs(path)
    assert loaded.authorised and loaded.mapping.type_map["card"] == "card_observed"


async def test_public_config_hides_header_values():
    a = StructuredFeedAdapter([cfg_for("ws://127.0.0.1:1")])
    pub = a.public_config()
    assert pub[0]["headers"] == ["Authorization"]
    assert "s3cret" not in json.dumps(pub)
    (d,) = await a.discover()
    assert d.table_id == "demo:T1" and d.is_simulated and d.physical_key == "Demo Studio / BJ 1"


# ---------------------------------------------------------------------------- websocket transport
async def test_websocket_feed_resume_is_gap_free(ws_server):
    msgs = feed_messages()
    fake = FakeFeedServer(msgs, first_batch=10, resume=True)
    url = await ws_server(fake)
    adapter = StructuredFeedAdapter([cfg_for(url)])
    (desc,) = await adapter.discover()

    first, err = await collect(adapter, desc)
    assert isinstance(err, ProviderConnectionError), "a dropped socket surfaces as a connection error"
    # feed seq 3 and 10 are non-game messages: received, ignored and renumbered away (no false gap)
    assert [e.seq for e in first] == [1, 2, 3, 4, 5, 6, 7, 8]
    assert adapter.ignored_messages == 2
    assert fake.headers[0] == "Bearer s3cret"
    assert fake.subscriptions[0] == {"op": "sub", "table": "T1", "from": 0}

    second, _ = await collect(adapter, desc)
    assert fake.subscriptions[1]["from"] == 10, "resubscribes from the last delivered sequence number"
    assert isinstance(second[0], ConnectionRestored) and second[0].gap_free is True
    assert second[1].seq == 9, "contiguous with the events before the drop"

    # the count survives the outage because nothing was missed
    tracker = ShoeTracker(desc.table_id, desc.rules)
    for ev in first:
        tracker.apply(ev)
    tracker.apply(ConnectionLost(table_id=desc.table_id, reason="drop"))
    assert tracker.snapshot().status != "valid"
    for ev in second:
        tracker.apply(ev)
    snap = tracker.snapshot()
    assert snap.status == "valid"
    assert tracker.n_counted == sum(1 for m in msgs if m["t"] == "card")


async def test_websocket_feed_without_resume_is_not_gap_free(ws_server):
    fake = FakeFeedServer(feed_messages(), first_batch=10, resume=False, restart_at=20)
    url = await ws_server(fake)
    adapter = StructuredFeedAdapter([cfg_for(url, resume_supported=False)])
    (desc,) = await adapter.discover()
    await collect(adapter, desc)
    second, _ = await collect(adapter, desc)
    assert isinstance(second[0], ConnectionRestored) and second[0].gap_free is False


async def test_websocket_resume_with_gap_is_not_gap_free(ws_server):
    # the feed claims resume support, but delivers from seq 20 after we saw 10
    fake = FakeFeedServer(feed_messages(), first_batch=10, resume=False, restart_at=20)
    url = await ws_server(fake)
    adapter = StructuredFeedAdapter([cfg_for(url, resume_supported=True)])
    (desc,) = await adapter.discover()
    first, _ = await collect(adapter, desc)
    second, _ = await collect(adapter, desc)
    assert second[0].gap_free is False and second[1].seq > first[-1].seq + 1
    tracker = ShoeTracker(desc.table_id, desc.rules)
    for ev in first:
        tracker.apply(ev)
    tracker.apply(ConnectionLost(table_id=desc.table_id))
    for ev in second:
        tracker.apply(ev)
    assert tracker.snapshot().status in ("invalid", "incomplete"), "a gap invalidates the count until the next shoe"


async def test_websocket_connection_refused():
    adapter = StructuredFeedAdapter([cfg_for("ws://127.0.0.1:9/none", open_timeout_s=2)])
    (desc,) = await adapter.discover()
    _, err = await collect(adapter, desc)
    assert isinstance(err, ProviderConnectionError)
    assert adapter.status() == "error" and "s3cret" not in adapter.last_error


async def test_websocket_bad_card_message_fails_the_stream(ws_server):
    msgs = feed_messages(n_rounds=1)
    msgs[3] = {**msgs[3], "p": None}  # a card without position cannot be placed
    fake = FakeFeedServer(msgs, first_batch=len(msgs))
    url = await ws_server(fake)
    adapter = StructuredFeedAdapter([cfg_for(url)])
    (desc,) = await adapter.discover()
    _, err = await collect(adapter, desc)
    assert isinstance(err, FeedProtocolError)


# ---------------------------------------------------------------------------- HTTP polling transport
async def test_http_poll_feed():
    msgs = feed_messages(n_rounds=3)
    calls: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        params = dict(request.url.params)
        calls.append(params)
        assert request.headers["authorization"] == "Bearer s3cret"
        since = int(params["since"])
        if len(calls) == 3:
            return httpx.Response(503)
        batch = [m for m in msgs if m["n"] > since][:8]
        return httpx.Response(200, json={"data": {"events": batch}})

    cfg = cfg_for(
        "http://feed.local/events",
        transport="http_poll",
        poll_interval_s=0.01,
        mapping=MAPPING.model_copy(update={"events_path": "data.events"}),
    )
    adapter = StructuredFeedAdapter([cfg], http_transport=httpx.MockTransport(handler))
    (desc,) = await adapter.discover()
    got, err = await collect(adapter, desc)
    assert isinstance(err, ProviderConnectionError) and "HTTP 503" in str(err)
    assert calls[0] == {"table": "T1", "since": "0"}
    assert calls[1]["since"] == "8", "polls from the last feed position (including non-game messages)"
    seqs = [e.seq for e in got]
    assert seqs == list(range(1, len(seqs) + 1))
    assert any(isinstance(e, RoundEnded) for e in got)
