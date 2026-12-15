"""Regression tests for verified provider / alert-channel defects (fix round 2).

Ids refer to the review findings: monitor#1, #3, #5, #6, #7, #8, #9, safety#0, safety#6.
"""

from __future__ import annotations

import asyncio
import json
import logging

import httpx
import pytest

from bjradar.alerts.channels import TelegramChannel, _RedactFilter
from bjradar.core.events import (
    CardMissed,
    CardObserved,
    ConnectionRestored,
    EventSource,
    RoundEnded,
    RoundStarted,
    ShoeStarted,
    dump_event,
)
from bjradar.core.rules import ShuffleMethod, TableRules
from bjradar.core.shoe import ShoeTracker
from bjradar.providers.base import ProviderConnectionError, TableDescriptor, canonical_physical_key
from bjradar.providers.replay import REPLAY_NOTE, EventRecorder, ReplayAdapter, read_replay
from bjradar.providers.simulated import SimulatedAdapter
from bjradar.providers.structured_feed import FeedConfig, FieldMapping, StructuredFeedAdapter, translate_message

TOKEN = "123456:ABC-very-secret-token"
RULES = TableRules(decks=6, shuffle_method=ShuffleMethod.SHOE, rules_confirmed=True)


# ---------------------------------------------------------------------------- monitor#3
@pytest.mark.parametrize(
    "a,b",
    [
        ("Блэкджек А", "Блэкджек Б"),
        ("Mesa Ñ", "Mesa Ü"),
        ("acme:mesa-ñ", "acme:mesa-ü"),
        ("百家乐 1", "二十一点 1"),
        ("कि", "क"),  # a dependent vowel sign (a combining mark) must not be dropped
        ("///", "!!!"),  # punctuation-only keys stay distinct (never both "")
    ],
)
def test_canonical_physical_key_keeps_unicode_letters(a, b):
    ka, kb = canonical_physical_key(a), canonical_physical_key(b)
    assert ka and kb
    assert ka != kb


def test_canonical_physical_key_normalises_unicode_variants():
    # NFKC + casefold: composed / decomposed, full-width and case variants are one table
    assert canonical_physical_key("Mesa Ñ") == canonical_physical_key("mesa ñ")
    assert canonical_physical_key("ＭＥＳＡ　１") == canonical_physical_key("mesa 1")
    assert canonical_physical_key("Блэкджек  А") == canonical_physical_key("блэкджек-а")
    assert canonical_physical_key("Studio Riga / Blackjack 7") == "studio-riga-blackjack-7"


async def test_non_ascii_physical_keys_are_not_merged():
    from bjradar.config import Settings
    from bjradar.monitor.manager import TableManager
    from bjradar.providers.base import ProviderAdapter, ProviderRegistry

    def desc(tid: str, pkey: str) -> TableDescriptor:
        return TableDescriptor(table_id=tid, provider="scripted", provider_table_id=tid, physical_key=pkey, table_name=tid, rules=RULES)

    class Hang(ProviderAdapter):
        key = "scripted"
        name = "scripted"

        async def discover(self):
            return [desc("feed:mesa-1", "acme:mesa-ñ"), desc("feed:mesa-2", "acme:mesa-ü")]

        async def stream(self, table):
            await asyncio.Event().wait()
            yield  # pragma: no cover

    reg = ProviderRegistry()
    reg.register(Hang())
    m = TableManager(Settings(database_url="none", providers_enabled=["simulated"]), reg)
    await m.start()
    try:
        await asyncio.sleep(0.05)
        assert set(m.tables) == {"feed:mesa-1", "feed:mesa-2"}
        assert m.merged == {}
    finally:
        await m.stop()


# ---------------------------------------------------------------------------- monitor#1 / safety#0 / monitor#9
def _late_shuffle_events(T: str):
    def card(rid, seat, pos, rank, ts, seq):
        return CardObserved(table_id=T, round_id=rid, seat=seat, position=pos, rank=rank, ts=ts, seq=seq)

    return [
        ShoeStarted(table_id=T, source_shoe_id="S1", confidence=0.99, ts=10, seq=1),
        RoundStarted(table_id=T, round_id="R1", ts=100, seq=2),
        card("R1", 1, 0, "5", 101, 3), card("R1", "dealer", 0, "6", 102, 4),
        card("R1", 1, 1, "4", 103, 5), card("R1", "dealer", 1, "3", 104, 6),
        RoundEnded(table_id=T, round_id="R1", ts=110, seq=7),
        RoundStarted(table_id=T, round_id="R2", ts=120, seq=8),
        card("R2", 1, 0, "2", 121, 9), card("R2", "dealer", 0, "3", 122, 10),
        # late announcement: a new shoe started at ts=115, before R2's cards
        ShoeStarted(table_id=T, source_shoe_id="S2", confidence=0.99, ts=115, seq=11),
        card("R2", 1, 1, "5", 123, 12), card("R2", "dealer", 1, "6", 124, 13),
        RoundEnded(table_id=T, round_id="R2", ts=130, seq=14),
    ]


@pytest.mark.parametrize("speed", [0, 1000.0])
async def test_replay_preserves_source_timestamps(tmp_path, speed):
    T = "t1"
    evs = _late_shuffle_events(T)
    live = ShoeTracker(T, RULES, joined_at_shoe_start=False)
    for e in evs:
        live.apply(e)

    path = tmp_path / "rec.jsonl"
    rec = EventRecorder(path)
    d = TableDescriptor(table_id=T, provider="x", provider_table_id=T, physical_key="x:t1", table_name="t", rules=RULES)
    for e in evs:
        rec.record(e, d)
    rec.close()

    a = ReplayAdapter([path], speed=speed)
    [desc] = await a.discover()
    tr = ShoeTracker(T, RULES, joined_at_shoe_start=False)
    out = []
    async for e in a.stream(desc):
        out.append(e)
        tr.apply(e)
    assert [e.ts for e in out] == [e.ts for e in evs]  # never re-stamped with the clock
    assert all(e.source == EventSource.REPLAY for e in out)
    assert all(e.received_ts > 1e9 for e in out)  # local receipt time is separate
    assert tr.status == live.status and tr.status.value != "valid"
    assert tr.snapshot().issues == live.snapshot().issues
    assert tr.running_count == live.running_count


async def test_replay_descriptor_is_labelled_replay(tmp_path):
    path = tmp_path / "rec.jsonl"
    rec = EventRecorder(path)
    d = TableDescriptor(
        table_id="t1", provider="feed", provider_table_id="t1", physical_key="x:t1", table_name="t",
        url="https://casino.example/live/bj7", rules=RULES, is_simulated=False,
    )
    rec.record(RoundStarted(table_id="t1", round_id="R1", ts=1.6e9), d)
    rec.close()
    [desc] = await ReplayAdapter([path], speed=0).discover()
    assert desc.source == EventSource.REPLAY and desc.provider == "replay"
    assert REPLAY_NOTE in desc.notes


def test_replay_without_descriptor_keeps_simulated_label(tmp_path):
    path = tmp_path / "sim.jsonl"
    lines = [
        dump_event(RoundStarted(table_id="sim-1", round_id="R1", ts=100, seq=1, source=EventSource.SIMULATED)),
        dump_event(RoundEnded(table_id="sim-1", round_id="R1", ts=101, seq=2, source=EventSource.SIMULATED)),
        dump_event(RoundStarted(table_id="real-1", round_id="R1", ts=100, seq=1, source=EventSource.STRUCTURED)),
    ]
    path.write_text("\n".join(json.dumps(x) for x in lines) + "\n")
    descs, _ = read_replay(path)
    assert descs["sim-1"].is_simulated is True
    assert descs["real-1"].is_simulated is False


def test_replay_descriptor_cannot_hide_simulated_events(tmp_path):
    path = tmp_path / "sim.jsonl"
    d = TableDescriptor(table_id="t", provider="x", provider_table_id="t", physical_key="x:t", table_name="t", is_simulated=False)
    lines = [
        {"kind": "descriptor", "table": d.model_dump(mode="json")},
        dump_event(RoundStarted(table_id="t", round_id="R1", ts=100, seq=1, source=EventSource.SIMULATED)),
    ]
    path.write_text("\n".join(json.dumps(x) for x in lines) + "\n")
    descs, _ = read_replay(path)
    assert descs["t"].is_simulated is True


# ---------------------------------------------------------------------------- monitor#5
@pytest.mark.parametrize(
    "feed",
    [
        {"key": "acme", "authorised": True, "url": "wss://feed.example/stream", "headers": {"X-Key": "SUPER-SECRET-TOKEN-123"}},
        {"key": "acme", "name": "n", "authorised": True, "url": "wss://x", "headers": {"X-Key": ["SUPER-SECRET-TOKEN-123"]}},
        {"key": "acme", "name": "n", "authorised": True, "url": "wss://x", "transport": "SUPER-SECRET-TOKEN-123",
         "headers": {"Authorization": "Bearer SUPER-SECRET-TOKEN-123"}},
    ],
)
def test_malformed_feed_config_does_not_leak_secrets(tmp_path, feed):
    from bjradar.config import Settings
    from bjradar.providers import build_registry

    p = tmp_path / "feeds.json"
    p.write_text(json.dumps({"feeds": [feed]}))
    s = Settings(database_url="none", providers_enabled=["structured_feed"], feeds_config=str(p), sim_tables=0, vision_sim_tables=0)
    info = build_registry(s).get("structured_feed").info()
    assert info["enabled"] is False and info["blocker"]
    assert "SECRET" not in info["blocker"] and "input_value" not in info["blocker"]
    assert "invalid feed configuration" in info["blocker"]


def test_feed_config_bad_json_does_not_quote_content(tmp_path):
    from bjradar.config import Settings
    from bjradar.providers import build_registry

    p = tmp_path / "feeds.json"
    p.write_text('{"feeds": [{"headers": {"X": "SUPER-SECRET-TOKEN-123"}} oops')
    s = Settings(database_url="none", providers_enabled=["structured_feed"], feeds_config=str(p), sim_tables=0, vision_sim_tables=0)
    blocker = build_registry(s).get("structured_feed").info()["blocker"]
    assert "SECRET" not in blocker and "invalid JSON" in blocker


# ---------------------------------------------------------------------------- monitor#6
CARD_MAPPING = FieldMapping(
    type_path="type", table_path="tbl", seq_path="seq",
    type_map={"card": "card_observed"},
    fields={"round_id": "round", "seat": "seat", "position": "pos", "rank": "card.rank", "face_up": "face_up"},
)


def test_face_up_card_without_rank_is_a_missed_card():
    msg = {"type": "card", "seq": 3, "round": "r1", "seat": 1, "pos": 1, "card": {"value": "5"}, "face_up": True}
    ev = translate_message(msg, CARD_MAPPING, "t")
    assert isinstance(ev, CardMissed)
    assert (ev.round_id, ev.seat, ev.position, ev.seq) == ("r1", 1, 1, 3)

    tr = ShoeTracker("t", RULES, joined_at_shoe_start=True)
    tr.apply(RoundStarted(table_id="t", round_id="r1", seq=2))
    tr.apply(ev)
    snap = tr.snapshot()
    assert tr.status.value == "invalid"
    assert snap.missed_cards >= 1 if hasattr(snap, "missed_cards") else True


@pytest.mark.parametrize("face_up", ["true", 1, "1"])
def test_face_up_variants_without_rank_are_missed(face_up):
    msg = {"type": "card", "seq": 3, "round": "r1", "seat": 1, "pos": 1, "card": {}, "face_up": face_up}
    assert isinstance(translate_message(msg, CARD_MAPPING, "t"), CardMissed)


def test_face_up_constant_without_rank_is_missed():
    m = CARD_MAPPING.model_copy(update={"constants": {"card_observed": {"face_up": True}}})
    msg = {"type": "card", "seq": 3, "round": "r1", "seat": 1, "pos": 1, "card": {}}
    assert isinstance(translate_message(msg, m, "t"), CardMissed)


@pytest.mark.parametrize("extra", [{}, {"face_up": False}])
def test_face_down_card_without_rank_is_still_unseen(extra):
    msg = {"type": "card", "seq": 3, "round": "r1", "seat": "dealer", "pos": 1, "card": {}, **extra}
    ev = translate_message(msg, CARD_MAPPING, "t")
    assert isinstance(ev, CardObserved) and ev.rank is None and ev.face_up is False


def test_face_up_card_with_rank_is_observed():
    msg = {"type": "card", "seq": 3, "round": "r1", "seat": 1, "pos": 1, "card": {"rank": "K"}, "face_up": True}
    ev = translate_message(msg, CARD_MAPPING, "t")
    assert isinstance(ev, CardObserved) and ev.rank == "K" and ev.face_up is True


# ---------------------------------------------------------------------------- monitor#7
SEQ_MAPPING = FieldMapping(
    type_path="t", table_path="tbl", seq_path="n",
    type_map={"card": "card_observed", "start": "round_started", "noise": "chat"},
    fields={"round_id": "rid", "seat": "s", "rank": "r", "position": "p"},
)


def _batch(prefix: str, start: int = 1, noise: bool = False):
    msgs = [{"tbl": "T1", "t": "start", "rid": prefix + "R1"}]
    if noise:
        msgs.append({"tbl": "T1", "t": "noise"})
    msgs += [{"tbl": "T1", "t": "card", "rid": prefix + "R1", "s": 1, "p": i, "r": "5"} for i in range(3)]
    for i, m in enumerate(msgs):
        m["n"] = start + i
    return msgs


async def _collect(adapter, desc, timeout=0.3):
    got = []

    async def run():
        async for e in adapter.stream(desc):
            got.append(e)

    try:
        await asyncio.wait_for(run(), timeout)
    except (ProviderConnectionError, asyncio.TimeoutError):
        pass
    return got


def _poll_adapter(responses, *, resume_supported=False):
    calls = {"n": 0}

    def handler(req):
        i = calls["n"]
        calls["n"] += 1
        r = responses[i] if i < len(responses) else []
        return httpx.Response(503) if r == 503 else httpx.Response(200, json=r)

    cfg = FeedConfig(
        key="f", name="f", authorised=True, transport="http_poll", url="http://feed.invalid/x", poll_interval_s=0.01,
        resume_supported=resume_supported, tables=[{"feed_table_id": "T1", "table_name": "t"}], mapping=SEQ_MAPPING,
    )
    return StructuredFeedAdapter([cfg], http_transport=httpx.MockTransport(handler))


@pytest.mark.parametrize("resume_supported", [False, True])
async def test_feed_sequence_restart_after_reconnect_is_not_dropped(resume_supported):
    a = _poll_adapter([_batch("a", noise=True), 503, _batch("b")], resume_supported=resume_supported)
    [d] = await a.discover()
    first = await _collect(a, d)
    second = await _collect(a, d)
    assert [getattr(e, "round_id", None) for e in first] == ["aR1"] * 4
    assert isinstance(second[0], ConnectionRestored) and second[0].gap_free is False
    assert [getattr(e, "round_id", None) for e in second[1:]] == ["bR1"] * 4
    assert a.sequence_resets == 1

    # the tracker sees a monotonic sequence with a gap -> the count is invalid, not silently dead
    tr = ShoeTracker(d.table_id, RULES, joined_at_shoe_start=True)
    for e in first + second:
        tr.apply(e)
    seqs = [e.seq for e in first + second if e.seq is not None]
    assert seqs == sorted(seqs) and len(set(seqs)) == len(seqs)
    assert tr.status.value == "invalid"
    assert "sequence_gap" in tr.snapshot().issues


async def test_feed_sequence_restart_mid_connection():
    # the second poll lies entirely below the last position (1..4 after 5): numbering restarted
    a = _poll_adapter([_batch("a", noise=True), _batch("b")])
    [d] = await a.discover()
    got = await _collect(a, d)
    assert [getattr(e, "round_id", None) for e in got] == ["aR1"] * 4 + ["bR1"] * 4
    tr = ShoeTracker(d.table_id, RULES, joined_at_shoe_start=True)
    for e in got:
        tr.apply(e)
    assert "sequence_gap" in tr.snapshot().issues


async def test_feed_overlapping_redelivery_is_still_skipped():
    # a poll response that overlaps what was processed (and continues) is a re-delivery
    later = _batch("a", start=1) + [{"tbl": "T1", "t": "card", "rid": "aR1", "s": 1, "p": 3, "r": "9", "n": 5}]
    a = _poll_adapter([_batch("a"), later[2:]])
    [d] = await a.discover()
    got = await _collect(a, d)
    assert [e.seq for e in got] == [1, 2, 3, 4, 5]
    assert a.sequence_resets == 0


async def test_feed_resume_from_last_position_stays_gap_free():
    a = _poll_adapter([_batch("a"), 503, [_batch("a")[-1]] + [{"tbl": "T1", "t": "card", "rid": "aR1", "s": 1, "p": 3, "r": "9", "n": 5}]],
                      resume_supported=True)
    [d] = await a.discover()
    await _collect(a, d)
    second = await _collect(a, d)
    assert isinstance(second[0], ConnectionRestored) and second[0].gap_free is True
    assert [e.seq for e in second[1:]] == [5]
    assert a.sequence_resets == 0


# ---------------------------------------------------------------------------- monitor#8
async def test_shared_sim_game_survives_a_slow_subscriber_leaving():
    a = SimulatedAdapter(12, speed=1e9, seed=1, p_disconnect=0.0)
    descs = {d.table_id: d for d in await a.discover()}
    prim, sec = descs["sim-gamma-mirror"], descs["sim-delta-mirror"]
    got = {"p": 0, "s": 0}

    async def consume(d, key):
        async for _ in a.stream(d):
            got[key] += 1
            if key == "s":
                await asyncio.sleep(0.0005)  # falls far behind: its queue fills up
            elif got[key] % 64 == 0:
                await asyncio.sleep(0)

    tp = asyncio.create_task(consume(prim, "p"))
    ts = asyncio.create_task(consume(sec, "s"))
    try:
        await asyncio.sleep(0.4)
        ts.cancel()
        await asyncio.sleep(0.05)
        n0 = got["p"]
        await asyncio.sleep(0.4)
        assert got["p"] - n0 > 100, "the game froze for the remaining subscriber"
    finally:
        tp.cancel()
        ts.cancel()
        await a.close()


# ---------------------------------------------------------------------------- safety#6
def _ok(seen):
    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"ok": True})

    return handler


@pytest.mark.parametrize("raw", [TOKEN + " ", TOKEN + "\t", " " + TOKEN + "\n"])
async def test_telegram_token_whitespace_is_stripped_and_never_logged(caplog, raw):
    seen: list[httpx.Request] = []
    ch = TelegramChannel(raw, "42", transport=httpx.MockTransport(_ok(seen)))
    try:
        assert ch.available and ch.status == "ready"
        with caplog.at_level(logging.DEBUG):
            logging.getLogger("httpx").info("HTTP Request: POST https://api.telegram.org/bot%s/sendMessage", raw.replace(" ", "%20"))
            assert await ch.send({"message": "x"}) is True
        assert seen[0].url.path == f"/bot{TOKEN}/sendMessage"
        assert "very-secret" not in caplog.text
    finally:
        await ch.close()


@pytest.mark.parametrize("bad", ["not-a-token", "123456:abc def", "123456:abc/../x"])
async def test_telegram_invalid_token_format_is_unavailable(bad):
    ch = TelegramChannel(bad, "42", transport=httpx.MockTransport(_ok([])))
    try:
        assert ch.available is False
        assert "invalid bot token format" in ch.status and bad not in ch.status
        assert await ch.send({"message": "x"}) is False
    finally:
        await ch.close()


def test_redact_filter_covers_encoded_token_and_bot_path():
    f = _RedactFilter(TOKEN + " ")
    for msg in (
        f"POST https://api.telegram.org/bot{TOKEN}%20/sendMessage",
        f"POST https://api.telegram.org/bot{TOKEN.replace(':', '%3A')}/sendMessage",
        f"raw {TOKEN} here",
        "POST https://api.telegram.org/bot999:other-token/sendMessage",
    ):
        rec = logging.LogRecord("httpx", logging.INFO, __file__, 1, "%s", (msg,), None)
        f.filter(rec)
        out = rec.getMessage()
        assert "very-secret" not in out and "other-token" not in out, out


async def test_telegram_unexpected_errors_set_last_error():
    def boom(request: httpx.Request) -> httpx.Response:
        raise RuntimeError(f"unexpected failure for {request.url}")

    ch = TelegramChannel(TOKEN, "42", transport=httpx.MockTransport(boom))
    try:
        assert await ch.send({"message": "x"}) is False
        assert ch.status.startswith("error") and "RuntimeError" in ch.status
        assert TOKEN not in ch.last_error and "very-secret" not in ch.last_error
    finally:
        await ch.close()


# ----------------------------------------------------------------- at-least-once duplicates vs restarts
def _ws_feed():
    from bjradar.core.rules import ShuffleMethod, TableRules
    from bjradar.core.shoe import ShoeTracker
    from bjradar.providers.structured_feed import FeedConfig, FieldMapping, StructuredFeedAdapter

    mapping = FieldMapping(
        type_map={"card": "card_observed", "start": "round_started", "end": "round_ended", "shoe": "shoe_started"},
        fields={"round_id": "rid", "seat": "s", "rank": "r", "position": "p"},
        ts_path="ts",
    )
    cfg = FeedConfig(key="f", name="f", authorised=True, transport="websocket", url="ws://x",
                     tables=[{"feed_table_id": "T1", "table_name": "t"}], mapping=mapping)
    adapter = StructuredFeedAdapter([cfg])
    cfg, ft = next(iter(adapter._by_table.values()))
    tid = "f:T1"
    tracker = ShoeTracker(tid, TableRules(decks=6, shuffle_method=ShuffleMethod.SHOE, rules_confirmed=True))
    state = {"first": True, "last_seq": None}

    def feed(msg):
        for ev in adapter._translate_all(cfg, ft, tid, msg, state):
            tracker.apply(ev)

    return adapter, tracker, feed


def _rounds(start_seq, n_rounds, ranks, rid_prefix="r"):
    msgs, seq = [], start_seq
    for k in range(n_rounds):
        rid = f"{rid_prefix}{k}"
        for m in ([{"type": "start", "rid": rid}]
                  + [{"type": "card", "rid": rid, "s": 1, "p": i, "r": r} for i, r in enumerate(ranks)]
                  + [{"type": "end", "rid": rid}]):
            m.update(table_id="T1", seq=seq, ts=1000.0 + seq)
            msgs.append(m)
            seq += 1
    return msgs, seq


def test_feed_mid_connection_duplicate_is_skipped_not_a_restart():
    adapter, tracker, feed = _ws_feed()
    shoe = {"type": "shoe", "table_id": "T1", "seq": 1, "ts": 1001.0}
    feed(shoe)
    msgs, nxt = _rounds(2, 3, ["2", "3", "4", "5"])
    for m in msgs:
        feed(m)
    feed(dict(shoe))  # at-least-once delivery repeats an old message
    feed(dict(msgs[3]))
    more, _ = _rounds(nxt, 2, ["2", "3"], rid_prefix="q")
    for m in more:
        feed(m)
    s = tracker.snapshot()
    assert adapter.sequence_resets == 0
    assert s.status.value == "valid" and s.running_count == 16


def test_feed_mid_connection_restart_with_new_content_invalidates():
    adapter, tracker, feed = _ws_feed()
    feed({"type": "shoe", "table_id": "T1", "seq": 1, "ts": 1001.0})
    msgs, _ = _rounds(2, 3, ["2", "3", "4", "5"])
    for m in msgs:
        feed(m)
    # the source restarts its numbering: seq 1.. again, but different messages
    restarted, _ = _rounds(1, 1, ["6", "6"], rid_prefix="z")
    for m in restarted:
        feed(m)
    assert adapter.sequence_resets == 1
    assert tracker.snapshot().status.value == "invalid"
    assert tracker.snapshot().running_count == 14  # the restarted messages are not dropped
