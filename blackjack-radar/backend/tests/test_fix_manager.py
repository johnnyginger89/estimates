"""Regression tests for verified defects in the monitor / betting / analytics layer.

safety#0  replayed recordings are never presented as live (grey, no wager, no opportunity alerts)
safety#1  data delivered late by the source (robust lag > stale_after_s) is stale
safety#3  paper mode sizes bets from the current paper bankroll
safety#5  kelly_optimal is 0 whenever the recommendation is blocked
safety#8  no positive analytics verdict for unconfirmed rules / unknown shuffle method
monitor#0 manager-generated outage markers are recorded (replays see the disconnect)
monitor#2 a restored table rediscovered with different rules gets a tracker for the new rules
monitor#4 a restored entry without a source does not swallow another offering of the table
api#1     open paper bets are voided when their round cannot be observed to its end
"""

from __future__ import annotations

import asyncio
import math

import pytest

from bjradar.alerts.engine import AlertConfig, AlertEngine
from bjradar.analytics import table_analytics
from bjradar.betting.strategy import BettingConfig, suggest_wager
from bjradar.config import Settings
from bjradar.core.events import (
    CardObserved,
    ConnectionLost,
    EventSource,
    RoundEnded,
    RoundStarted,
    ShoeStarted,
)
from bjradar.core.rules import ShuffleMethod, TableRules
from bjradar.core.shoe import ShoeTracker
from bjradar.ev.advantage import AdvantageEstimate
from bjradar.monitor.health import LatencyStats
from bjradar.monitor.manager import TableManager
from bjradar.monitor.rows import REPLAY_BLOCKER
from bjradar.paper.ledger import PaperBet, PaperLedger
from bjradar.providers.base import ProviderAdapter, ProviderRegistry, TableDescriptor
from bjradar.providers.replay import EventRecorder, read_replay
from bjradar.storage import Store
from test_analytics import META, history, shoes
from test_monitor import FAIL, HANG, ScriptedAdapter, descriptor, game_events, registry, settings, wait_for

CONFIRMED = TableRules(decks=6, shuffle_method=ShuffleMethod.SHOE, rules_confirmed=True, penetration=0.8)


# ---------------------------------------------------------------------------- fake-clock harness
class _Dummy(ProviderAdapter):
    key = "fake"
    name = "Fake"

    async def discover(self):
        return []

    async def stream(self, t):  # pragma: no cover - never streamed
        if False:
            yield


class Harness:
    """A TableManager with a fake clock and one table fed directly through ``_handle``."""

    def __init__(self, *, source=EventSource.STRUCTURED, simulated=False, paper=None, betting=None, alerts=None, table_id="T"):
        self.now = 1_000_000.0
        self.seq = 0
        reg = ProviderRegistry()
        reg.register(_Dummy())
        s = Settings(database_url="none", providers_enabled=["simulated"], stale_after_s=30)
        if paper is not None:
            paper.clock = lambda: self.now
        self.m = TableManager(s, reg, alerts=alerts, paper=paper, betting=betting or BettingConfig(), clock=lambda: self.now)
        self.add(table_id, source=source, simulated=simulated)
        self.st = self.m.tables[table_id]

    def add(self, table_id, *, source=EventSource.STRUCTURED, simulated=False):
        d = TableDescriptor(
            table_id=table_id, provider="fake", provider_table_id=table_id, physical_key=f"fake:{table_id}",
            table_name=table_id, url=f"https://casino.invalid/{table_id}", rules=CONFIRMED,
            is_simulated=simulated, source=source, min_bet=10, max_bet=1000,
        )
        self.m.add_table(d, self.m.registry.get("fake"), start=False)
        self.m.tables[table_id].connection = "connected"

    def ev(self, cls, lag: float = 0.0, **kw):
        self.seq += 1
        return cls(table_id=self.st.table_id, ts=self.now - lag, seq=self.seq, **kw)

    def handle(self, cls, lag: float = 0.0, **kw):
        self.m._handle(self.st, self.ev(cls, lag, **kw))

    def play_round(self, rid, ranks=("2", "3", "4", "5", "6", "2"), *, end=True, lag=0.0):
        self.handle(RoundStarted, lag, round_id=rid)
        for i, r in enumerate(ranks):
            self.handle(CardObserved, lag, round_id=rid, seat="dealer" if i % 3 == 2 else 1, position=i, rank=r)
        if end:
            self.handle(RoundEnded, lag, round_id=rid)

    def build_high(self, n=8, lag=0.0):
        """A confirmed shoe followed by low cards only: a high, valid true count."""
        self.handle(ShoeStarted, lag)
        for k in range(n):
            self.play_round(f"r{k}", lag=lag)

    def row(self):
        self.st.dirty = True
        self.m._pnl_cache = (0.0, 0.0, None, -1.0)
        return self.m.row(self.st.table_id)


def _high_row_is_green():
    h = Harness()
    h.build_high()
    r = h.row()
    assert r["condition"] == "green" and r["wager"]["amount"] > 0, r["condition_reason"]
    return h


# ---------------------------------------------------------------------------- safety#0 replay
def test_replay_rows_are_grey_without_wager_or_opportunity_alerts():
    _high_row_is_green()  # control: the same data from a live source is green
    fired: list[dict] = []
    engine = AlertEngine(AlertConfig(), {})
    engine.submit = fired.append
    h = Harness(source=EventSource.REPLAY, alerts=engine)
    h.build_high()
    r = h.row()
    assert r["source"] == "replay" and r["is_replay"] is True
    assert r["condition"] == "grey"
    assert REPLAY_BLOCKER in r["advantage"]["blockers"]
    assert REPLAY_BLOCKER in r["condition_reason"]
    assert r["wager"]["amount"] == 0 and r["wager"]["kelly_optimal"] == 0
    alerts = engine.evaluate_row(r)
    assert not [a for a in alerts if a.get("severity") == "opportunity"], alerts
    assert not [a for a in fired if a.get("severity") == "opportunity"], fired


def test_replay_never_reported_as_live_data_mode():
    live = Harness()
    assert live.m.data_mode() == "live"
    rep = Harness(source=EventSource.REPLAY)
    assert rep.m.data_mode() != "live"
    assert rep.m.data_mode() == "mixed"
    # replay next to a live table: still not "live"
    rep.add("L", source=EventSource.STRUCTURED)
    assert rep.m.data_mode() == "mixed"
    sim = Harness(source=EventSource.SIMULATED, simulated=True)
    assert sim.m.data_mode() == "simulated"


def test_replay_paper_mode_opens_no_bet():
    paper = PaperLedger(10_000.0, enabled=True, seed=1)
    h = Harness(source=EventSource.REPLAY, paper=paper)
    h.build_high()
    h.handle(RoundStarted, round_id="next")
    assert paper.bets == []


# ---------------------------------------------------------------------------- safety#1 source lag
def test_late_source_data_is_stale():
    h = Harness()
    h.build_high(lag=600.0)  # every event happened 10 minutes before it arrived
    r = h.row()
    assert r["staleness_s"] == 0.0  # received just now...
    assert r["stale"] is True  # ...but the data is 10 minutes old
    assert r["condition"] == "grey" and r["wager"]["amount"] == 0
    assert r["source_lag_s"] == pytest.approx(600.0)
    assert any("Source data delayed" in b for b in r["advantage"]["blockers"])
    # the time-refresh path of rows() agrees
    assert h.m.rows()[0]["stale"] is True


def test_single_skewed_timestamp_does_not_flip_staleness():
    h = Harness()
    h.build_high()
    h.handle(RoundStarted, lag=900.0, round_id="skew")  # one event with a bad source clock
    r = h.row()
    assert r["stale"] is False and r["condition"] == "green"


def test_lag_recovers_once_the_feed_catches_up():
    h = Harness()
    h.build_high(lag=600.0)
    assert h.row()["stale"] is True
    for k in range(3):
        h.play_round(f"fresh{k}")
    assert h.row()["stale"] is False


def test_latency_recent_median():
    ls = LatencyStats(100)
    assert ls.recent_median() is None
    for x in [10.0] * 8 + [1e9]:
        ls.add(x)
    assert ls.recent_median(9) == 10.0
    ls.add(20.0)
    assert ls.recent_median(2) == pytest.approx((1e9 + 20.0) / 2)


# ---------------------------------------------------------------------------- safety#3 paper bankroll
def _losses(paper: PaperLedger, total: float, ts: float):
    for i in range(20):
        paper.bets.append(
            PaperBet(id=f"x{i}", ts=ts, table_id="Z", table_name="Z", round_id=f"z{i}", amount=100, units=10,
                     true_count=3, advantage=0.01, expected_value=1, status="settled", outcome_net=total / 20, settled_ts=ts)
        )


def test_exhausted_paper_bankroll_blocks_wager_and_paper_bets():
    paper = PaperLedger(1000.0, enabled=True, seed=1)
    h = Harness(paper=paper, betting=BettingConfig(bankroll=1000.0, base_unit=10, model="kelly"))
    h.build_high()
    _losses(paper, -2000.0, h.now)
    h.now += 1
    r = h.row()
    assert r["wager"]["amount"] == 0
    assert "Bankroll exhausted" in r["wager"]["blocked_reasons"]
    n0 = len(paper.bets)
    h.handle(RoundStarted, round_id="next")
    assert len(paper.bets) == n0


def test_paper_losses_reduce_kelly_sizing():
    betting = BettingConfig(bankroll=10_000.0, base_unit=1, model="kelly", spread=1000, max_wager=10_000)
    paper = PaperLedger(10_000.0, enabled=True, seed=1)
    h = Harness(paper=paper, betting=betting)
    h.build_high()  # paper bets of these rounds are opened and settled (simulated outcomes)
    bank0 = min(10_000.0, paper.summary()["bankroll"])
    r_full = h.row()
    _losses(paper, -5000.0, h.now)
    bank1 = min(10_000.0, paper.summary()["bankroll"])
    assert bank1 <= bank0 - 4_000.0
    h.now += 1
    r_half = h.row()
    full, half = r_full["wager"], r_half["wager"]
    var = betting.variance_per_round
    assert full["kelly_optimal"] == pytest.approx(bank0 * r_full["advantage"]["mean"] / var)
    assert half["kelly_optimal"] == pytest.approx(bank1 * r_half["advantage"]["mean"] / var)
    assert 0 < half["amount"] < full["amount"]


def test_paper_wins_do_not_raise_sizing_above_configured_bankroll():
    betting = BettingConfig(bankroll=10_000.0, base_unit=1, model="kelly", spread=1000, max_wager=10_000)
    paper = PaperLedger(10_000.0, enabled=True, seed=1)
    h = Harness(paper=paper, betting=betting)
    h.build_high()
    _losses(paper, +50_000.0, h.now)
    h.now += 1
    r = h.row()
    assert r["wager"]["kelly_optimal"] == pytest.approx(10_000.0 * r["advantage"]["mean"] / betting.variance_per_round)


def _estimate(classification="green", mean=0.02, blockers=()):
    return AdvantageEstimate(
        mean=mean, lo=mean - 0.004, hi=mean + 0.004, base_edge=-0.005, slope_per_tc=0.005, method="analytic",
        classification=classification, recommendable=classification == "green",
        blockers=list(blockers), reasons=list(blockers), true_count=4.0, confidence=1.0,
    )


def test_suggest_wager_bankroll_override():
    cfg = BettingConfig(bankroll=10_000.0, base_unit=1, model="kelly", spread=1000, max_wager=10_000)
    est = _estimate()
    kw = dict(true_count=4.0, confidence=1.0, table_min=0.0, table_max=None)
    default = suggest_wager(cfg, est, **kw)
    same = suggest_wager(cfg, est, bankroll=None, **kw)
    assert default.kelly_optimal == same.kelly_optimal > 0
    small = suggest_wager(cfg, est, bankroll=2_500.0, **kw)
    assert small.kelly_optimal == pytest.approx(default.kelly_optimal / 4)
    assert small.amount <= 2_500.0 and small.amount < default.amount
    gone = suggest_wager(cfg, est, bankroll=0.0, **kw)
    assert gone.amount == 0 and "Bankroll exhausted" in gone.blocked_reasons
    neg = suggest_wager(cfg, est, bankroll=-100.0, **kw)
    assert neg.amount == 0 and "Bankroll exhausted" in neg.blocked_reasons
    nan = suggest_wager(cfg, est, bankroll=math.nan, **kw)
    assert nan.amount == 0 and nan.blocked


# ---------------------------------------------------------------------------- safety#5 kelly_optimal
def test_kelly_optimal_zero_when_blocked():
    cfg = BettingConfig(bankroll=10_000.0, model="kelly")
    kw = dict(true_count=4.0, confidence=1.0, table_min=10.0, table_max=1000.0)
    ok = suggest_wager(cfg, _estimate(), **kw)
    assert ok.amount > 0 and ok.kelly_optimal > 0
    grey = suggest_wager(cfg, _estimate("grey", blockers=["Data stale"]), **kw)
    assert grey.amount == 0 and grey.kelly_optimal == 0.0
    below_min = suggest_wager(cfg, _estimate(), **{**kw, "table_min": 5_000.0, "table_max": 10_000.0})
    assert below_min.amount == 0 and below_min.kelly_optimal == 0.0


def test_kelly_optimal_zero_on_stale_and_disconnected_rows():
    h = _high_row_is_green()
    assert h.row()["wager"]["kelly_optimal"] > 0
    h.now += 120
    r = h.m.rows()[0]
    assert r["stale"] and r["condition"] == "grey" and r["wager"]["kelly_optimal"] == 0
    h.now -= 120
    h.st.connection = "disconnected"
    r = h.row()
    assert r["condition"] == "grey" and r["wager"]["kelly_optimal"] == 0


# ---------------------------------------------------------------------------- safety#8 analytics verdict
GOOD = dict(card_stats={"counted": 5000, "missed": 5, "flagged": 10})


@pytest.mark.parametrize(
    "rules",
    [
        TableRules(decks=6, penetration=0.75, shuffle_method=ShuffleMethod.UNKNOWN, rules_confirmed=False),
        TableRules(decks=6, penetration=0.75, shuffle_method=ShuffleMethod.SHOE, rules_confirmed=False),
        TableRules(decks=6, penetration=0.75, shuffle_method=ShuffleMethod.UNKNOWN, rules_confirmed=True),
    ],
)
def test_no_positive_verdict_for_unconfirmed_rules(rules):
    hist = history(400) + [{"kind": "new_shoe", "ts": 1000.0 + 15 * i} for i in range(5)]
    r = table_analytics(META, shoes(5), hist, rules=rules, **GOOD)
    assert r["verdict"] == "insufficient_data", r["verdict_reasons"]
    assert any("no verdict" in x for x in r["verdict_reasons"])
    ok = table_analytics(META, shoes(5), hist, rules=rules.model_copy(update={"rules_confirmed": True, "shuffle_method": ShuffleMethod.SHOE}), **GOOD)
    assert ok["verdict"] == "worth_studying", ok["verdict_reasons"]


def test_unconfirmed_rules_still_unfavourable_for_csm():
    r = table_analytics(META, [], [], rules=TableRules(shuffle_method=ShuffleMethod.CSM, rules_confirmed=False))
    assert r["verdict"] == "unfavourable"


# ---------------------------------------------------------------------------- monitor#0 recording
async def test_recording_contains_manager_generated_outage_markers(tmp_path):
    evs = game_events(8)
    for e in evs:
        e.seq = None  # a source without sequence numbers: the outage is the only gap signal
    first, rest = evs[:40], evs[55:]  # events 40..54 (with cards) are lost in the outage
    path = tmp_path / "disc.jsonl"
    rec = EventRecorder(str(path))
    m = TableManager(settings(), registry(ScriptedAdapter([descriptor("V")], {"V": [first + [FAIL], rest + [HANG]]})), recorder=rec)
    await m.start()
    await wait_for(lambda: m.tables["V"].events_total == len(first) + len(rest))
    live = m.tables["V"].tracker.snapshot()
    await m.stop()
    rec.close()
    descs, revs = read_replay(str(path))
    kinds = [e.type for e in revs]
    assert "connection_lost" in kinds and "connection_restored" in kinds
    assert kinds.count("connection_lost") == 1  # recorded once (not twice via _handle and _apply)
    tr = ShoeTracker("V", descs["V"].rules)
    for e in revs:
        tr.apply(e)
    assert live.status.value != "valid"
    assert tr.status.value == live.status.value


# ---------------------------------------------------------------------------- monitor#2 / #4 restore
async def test_restored_table_rediscovered_with_new_rules_uses_them(tmp_path):
    url = f"sqlite+aiosqlite:///{tmp_path / 'r.db'}"
    store = Store(url)
    await store.init()
    two = TableRules(decks=2, shuffle_method=ShuffleMethod.SHOE, rules_confirmed=True)
    m1 = TableManager(settings(), registry(ScriptedAdapter([descriptor("A", rules=two)], {"A": [[HANG]]})), store=store)
    await m1.start()
    await asyncio.sleep(0.1)
    await m1.stop()
    await store.close()

    store2 = Store(url)
    await store2.init()
    d4 = descriptor("A")  # sim-10 rules: 4 decks
    evs = game_events(5)
    m2 = TableManager(settings(), registry(ScriptedAdapter([d4], {"A": [evs + [HANG]]})), store=store2)
    await m2.start()
    try:
        await wait_for(lambda: m2.tables["A"].events_total == len(evs))
        st = m2.tables["A"]
        assert st.descriptor.rules.decks == 4
        assert st.tracker.rules.decks == 4
        assert st.tracker.snapshot().initial_cards == 4 * 52
        assert st.recovered is True
    finally:
        await m2.stop()
        await store2.close()


async def test_restored_entry_does_not_swallow_other_offering_of_same_table(tmp_path):
    url = f"sqlite+aiosqlite:///{tmp_path / 'p.db'}"
    store = Store(url)
    await store.init()
    dA = descriptor("A", physical_key="Studio X / BJ 1")
    m1 = TableManager(settings(), registry(ScriptedAdapter([dA], {"A": [game_events(3) + [HANG]]})), store=store)
    await m1.start()
    await wait_for(lambda: m1.tables["A"].events_total > 10)
    await m1.stop()
    await store.close()

    store2 = Store(url)
    await store2.init()
    dB = descriptor("B", physical_key="studio x bj 1")
    evs = game_events(5)
    m2 = TableManager(settings(), registry(ScriptedAdapter([dB], {"B": [evs + [HANG]]})), store=store2)
    await m2.start()
    try:
        await wait_for(lambda: "B" in m2.tables and m2.tables["B"].events_total == len(evs))
        assert "A" not in m2.tables
        assert m2.merged == {"A": "B"}
        assert m2.resolve("A") is m2.tables["B"]
        st = m2.tables["B"]
        assert st.monitor_state == "active" and st.connection == "connected"
        assert {s["table_id"] for s in st.sources} == {"A", "B"}
        assert [r["table_id"] for r in m2.rows()] == ["B"]
        # the old offering coming back later is not a second table
        assert m2.add_table(dA, m2.registry.get("fake")) is False
    finally:
        await m2.stop()
        await store2.close()


# ---------------------------------------------------------------------------- api#1 paper voiding
def _paper_harness():
    paper = PaperLedger(10_000.0, enabled=True, seed=1)
    h = Harness(paper=paper)
    h.build_high()
    h.handle(RoundStarted, round_id="open")
    bet = paper._open.get("T")
    assert bet is not None and bet.status == "open" and bet.round_id == "open"
    return h, paper, bet


def test_paper_bet_voided_when_count_invalidated_mid_round():
    h, paper, bet = _paper_harness()
    h.m._apply(h.st, ConnectionLost(table_id="T", reason="drop"))
    assert bet.status == "void" and "T" not in paper._open
    assert bet.outcome_net is None
    assert bet.detail["void_reason"]


def test_paper_bet_voided_when_next_round_starts_without_round_end():
    h, paper, bet = _paper_harness()
    h.handle(RoundStarted, round_id="other")
    assert bet.status == "void" and bet.outcome_net is None
    assert "round end not observed" in bet.detail["void_reason"]
    nxt = paper._open.get("T")
    assert nxt is not None and nxt.round_id == "other"  # the new round still gets its bet
    assert paper.session_pnl == 0.0


def test_paper_bet_voided_when_tracker_reset():
    h, paper, bet = _paper_harness()
    h.m._reset_tracker(h.st)
    assert bet.status == "void"


def test_paper_bet_settled_normally_at_round_end():
    h, paper, bet = _paper_harness()
    h.handle(RoundEnded, round_id="open")
    assert bet.status == "settled"


async def test_paper_bet_voided_on_disconnect_in_worker():
    paper = PaperLedger(10_000.0, enabled=True, seed=1)
    adapter = ScriptedAdapter([descriptor("P")], {"P": [[FAIL], [HANG]]})
    m = TableManager(settings(), registry(adapter), paper=paper)
    bet = paper.open_bet(
        table_id="P", table_name="P", round_id="R1", amount=20, units=2, advantage=0.01, true_count=3.0,
        composition={"2": 20, "10": 60, "A": 20}, rules=CONFIRMED, is_simulated=True,
    )
    assert bet is not None
    await m.start()
    try:
        await wait_for(lambda: adapter.calls.get("P", 0) >= 2)
        assert bet.status == "void" and bet.outcome_net is None and bet.detail["void_reason"]
        assert "P" not in paper._open
    finally:
        await m.stop()


# ---------------------------------------------------------------------------- integration follow-ups
def test_bet_of_round_whose_end_confirms_a_new_shoe_is_settled_not_voided():
    from bjradar.core.events import ShuffleEvidence, ShuffleEvidenceKind

    h, paper, bet = _paper_harness()
    for i, r in enumerate(["2", "3", "4", "5"]):
        h.handle(CardObserved, round_id="open", seat="dealer" if i % 3 == 2 else 1, position=i, rank=r)
    # shuffle evidence while the round's cards are on the table: confirmed only at the round end
    h.handle(ShuffleEvidence, kind=ShuffleEvidenceKind.NEW_SHOE_INDICATOR, confidence=1.0)
    assert bet.status == "open"
    h.handle(RoundEnded, round_id="open")
    assert bet.status == "settled" and bet.outcome_net is not None


def test_bankroll_change_is_seen_immediately_despite_row_cache():
    paper = PaperLedger(1000.0, enabled=True, seed=1)
    h = Harness(paper=paper, betting=BettingConfig(bankroll=1000.0, base_unit=10, model="kelly"))
    h.build_high()
    h.now += 1
    assert h.m.row("T")["wager"]["amount"] > 0  # primes the 0.5 s cache with a healthy bankroll
    _losses(paper, -2000.0, h.now)
    h.now += 0.2  # inside the cache window
    n0 = len(paper.bets)
    h.handle(RoundStarted, round_id="next")
    assert len(paper.bets) == n0  # no bet opened on the exhausted bankroll


@pytest.mark.parametrize("blank", ["", "   "])
def test_tables_with_blank_physical_key_are_never_merged(blank):
    h = Harness()
    for tid in ("A", "B"):
        d = TableDescriptor(table_id=tid, provider="fake", provider_table_id=tid, physical_key=blank,
                            table_name=tid, rules=CONFIRMED)
        h.m.add_table(d, h.m.registry.get("fake"), start=False)
    assert {"A", "B"} <= set(h.m.tables) and "A" not in h.m.merged and "B" not in h.m.merged
