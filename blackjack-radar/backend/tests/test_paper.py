"""Paper (hypothetical) ledger: open / settle / void, statistics."""

from __future__ import annotations

import math

import pytest

from bjradar.core.cards import RANKS
from bjradar.core.rules import TableRules
from bjradar.paper.ledger import OUTCOME_BASIS, PaperBet, PaperLedger, composition_cards


class Clock:
    def __init__(self, t: float = 1_700_000_000.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t


RULES = TableRules(decks=6)


def full_shoe(decks: int = 6) -> dict[str, int]:
    return {r: 4 * decks for r in RANKS}


def open_bet(ledger: PaperLedger, table: str = "t1", rid: str = "r1", amount: float = 20.0, comp=None, adv: float = 0.01):
    return ledger.open_bet(
        table_id=table, table_name=f"T {table}", round_id=rid, amount=amount, units=amount / 10, advantage=adv,
        true_count=2.5, composition=full_shoe() if comp is None else comp, rules=RULES, is_simulated=True,
    )


def test_composition_cards():
    cards = composition_cards({"A": 2, "K": 1, "T": 1, "5": 0})
    assert sorted(cards) == [1, 1, 10, 10]


def test_no_bet_when_disabled_or_zero():
    led = PaperLedger(1000, enabled=False)
    assert open_bet(led) is None
    led.set_enabled(True)
    assert open_bet(led, amount=0) is None
    assert open_bet(led, comp={}) is None
    assert led.bets == []


def test_open_and_settle():
    changes: list[str] = []
    clk = Clock()
    led = PaperLedger(1000, enabled=True, seed=1, on_change=lambda b: changes.append(b.status), clock=clk)
    bet = open_bet(led)
    assert bet.status == "open" and bet.expected_value == pytest.approx(0.2) and bet.is_hypothetical
    assert bet.detail["rules"]["decks"] == 6 and bet.outcome_basis == OUTCOME_BASIS
    assert led.settle("t1", "other-round") is None, "only the bet of the ending round is settled"
    clk.t += 30
    s = led.settle("t1", "r1")
    assert s is bet and s.status == "settled" and s.settled_ts == clk.t
    # possible results: lose/win/push of 1..4 hands, doubles, blackjack 3:2, surrender
    assert s.outcome_net / s.amount in {x / 2 for x in range(-16, 17)}
    assert "simulated_net_units" in s.detail and len(s.detail["simulated_hands"]) >= 1
    assert changes == ["open", "settled"]
    assert led.settle("t1", "r1") is None
    summ = led.summary()
    assert summ["bets"] == 1 and summ["is_hypothetical"] is True and summ["outcome_basis"] == OUTCOME_BASIS
    assert summ["bankroll"] == pytest.approx(1000 + s.outcome_net)


def test_unsettled_previous_bet_is_settled_on_next_open():
    led = PaperLedger(1000, enabled=True, seed=2)
    first = open_bet(led, rid="r1")
    second = open_bet(led, rid="r2")
    assert first.status == "settled" and second.status == "open"
    assert led.summary()["open_bets"] == 1


def test_void_and_too_small_composition():
    led = PaperLedger(1000, enabled=True, seed=3)
    open_bet(led)
    v = led.void("t1", "count invalidated")
    assert v.status == "void" and v.detail["void_reason"] == "count invalidated"
    assert led.void("t1", "again") is None
    open_bet(led, comp={"A": 1, "K": 1})
    small = led.settle("t1")
    assert small.status == "void" and "cannot simulate" in small.detail["void_reason"]
    assert led.summary()["void_bets"] == 2 and led.summary()["bets"] == 0


def test_load_voids_bets_left_open_by_a_previous_run():
    led = PaperLedger(1000, enabled=True, seed=4)
    open_bet(led, table="a")
    open_bet(led, table="b")
    led.settle("b")
    rows = [b.to_row() for b in led.bets]
    led2 = PaperLedger(1000)
    changed = []
    led2.on_change = changed.append
    led2.load(rows)
    statuses = {b.table_id: b.status for b in led2.bets}
    assert statuses == {"a": "void", "b": "settled"}
    assert len(changed) == 1 and "restarted" in changed[0].detail["void_reason"]
    assert led2.list(limit=1)[0]["table_id"] in ("a", "b")


def test_summary_statistics_are_exact_for_known_outcomes():
    clk = Clock()
    led = PaperLedger(1000, enabled=True, clock=clk)
    nets = [10.0, -20.0, 5.0, -30.0, 40.0]
    for i, n in enumerate(nets):
        led.bets.append(
            PaperBet(id=str(i), ts=clk.t, table_id="t", table_name="t", round_id=str(i), amount=20.0, units=2.0,
                     true_count=2.0, advantage=0.01, expected_value=0.2, status="settled", outcome_net=n, settled_ts=clk.t)
        )
    s = led.summary()
    assert s["net"] == pytest.approx(5.0)
    assert s["total_wagered"] == pytest.approx(100.0)
    assert s["roi"] == pytest.approx(0.05)
    assert s["ev_total"] == pytest.approx(1.0)
    assert s["realised_minus_ev"] == pytest.approx(4.0)
    assert s["max_drawdown"] == pytest.approx(45.0)  # peak +10 -> trough -35
    mean = 1.0
    sd = math.sqrt(sum((x - mean) ** 2 for x in nets) / 4)
    assert s["sd_per_bet"] == pytest.approx(sd)
    # < 30 settled bets: the CI uses the model SD (sqrt(1.3) x average bet), like the risk of ruin
    sd_model = math.sqrt(1.3) * 20.0
    half = 1.96 * sd_model / math.sqrt(5)
    assert s["ci95_mean_net_per_bet"] == pytest.approx([mean - half, mean + half])
    assert "model SD" in s["ci_basis"]
    assert 0.0 <= s["risk_of_ruin"] <= 1.0
    assert s["session_pnl"] == pytest.approx(5.0) and s["daily_pnl"] == pytest.approx(5.0)
    led.reset(500)
    assert led.summary()["bets"] == 0 and led.summary()["bankroll"] == 500


def test_simulated_outcomes_are_unbiased():
    """Mean simulated result off the top of a 6-deck shoe is close to the basic-strategy EV (about -0.5 %)."""
    led = PaperLedger(10_000, enabled=True, seed=11)
    n = 3000
    for i in range(n):
        open_bet(led, rid=f"r{i}", amount=1.0)
        led.settle("t1", f"r{i}")
    s = led.summary()
    assert s["bets"] == n
    se = s["sd_per_bet"] / math.sqrt(n)
    assert 1.0 < s["sd_per_bet"] < 1.3
    assert abs(s["mean_net_per_bet"] - (-0.005)) < 4 * se


@pytest.mark.slow
def test_simulated_outcomes_are_unbiased_large():
    led = PaperLedger(10_000, enabled=True, seed=12)
    n = 40_000
    for i in range(n):
        open_bet(led, rid=f"r{i}", amount=1.0)
        led.settle("t1", f"r{i}")
    s = led.summary()
    se = s["sd_per_bet"] / math.sqrt(n)
    assert abs(s["mean_net_per_bet"] - (-0.005)) < 4 * se
