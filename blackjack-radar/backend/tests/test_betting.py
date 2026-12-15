"""Tests for hypothetical bet sizing, limits, gates and risk of ruin."""

import math
import random

import pytest

from bjradar.betting.strategy import (
    BLACKJACK_VARIANCE,
    BettingConfig,
    WagerSuggestion,
    risk_of_ruin,
    suggest_wager,
)
from bjradar.ev.advantage import AdvantageEstimate


def estimate(mean=0.01, lo=None, hi=None, classification=None, blockers=None) -> AdvantageEstimate:
    lo = mean - 0.004 if lo is None else lo
    hi = mean + 0.004 if hi is None else hi
    if classification is None:
        classification = "green" if lo > 0 else ("yellow" if mean > 0 else "red")
    return AdvantageEstimate(
        mean=mean,
        lo=lo,
        hi=hi,
        base_edge=-0.005,
        slope_per_tc=0.005,
        method="analytic",
        classification=classification,
        reasons=[],
        recommendable=classification == "green",
        blockers=blockers or [],
    )


def cfg(**kw) -> BettingConfig:
    base = dict(
        bankroll=10_000,
        base_unit=10,
        max_wager=500,
        min_true_count=1.0,
        min_confidence=0.8,
        max_risk_of_ruin=0.5,
        spread=12,
        model="ramp",
    )
    base.update(kw)
    return BettingConfig(**base)


def wager(c, e=None, *, tc=3.0, conf=1.0, tmin=5.0, tmax=1000.0, session=0.0, daily=0.0) -> WagerSuggestion:
    return suggest_wager(
        c,
        e or estimate(),
        true_count=tc,
        confidence=conf,
        table_min=tmin,
        table_max=tmax,
        session_pnl=session,
        daily_pnl=daily,
    )


# --------------------------------------------------------------------------- models
def test_flat_model():
    w = wager(cfg(model="flat"))
    assert w.amount == 10 and w.units == 1 and not w.blocked_reasons and w.model == "flat"
    assert w.is_hypothetical


def test_ramp_model_steps():
    c = cfg()
    assert wager(c, tc=1.0).amount == 10
    assert wager(c, tc=2.7).amount == 20
    assert wager(c, tc=3.0).amount == 40
    assert wager(c, tc=4.2).amount == 60
    assert wager(c, tc=9.0).amount == 120
    assert c.ramp_units(0.5) is None


def test_ramp_below_first_step_blocks():
    c = cfg(min_true_count=-5, ramp={"2": 1, "3": 4})
    w = wager(c, tc=1.5)
    assert w.amount == 0 and any("first ramp step" in r for r in w.blocked_reasons)


def test_kelly_model():
    c = cfg(model="kelly", kelly_fraction=0.5, bankroll=10_000)
    w = wager(c, estimate(mean=0.012), tmin=5)
    full = 10_000 * 0.012 / BLACKJACK_VARIANCE
    assert w.kelly_optimal == pytest.approx(full)
    assert w.amount == math.floor(0.5 * full / 5) * 5
    assert w.amount % 5 == 0


# --------------------------------------------------------------------------- gates
@pytest.mark.parametrize(
    "kwargs, e, needle",
    [
        ({}, estimate(mean=-0.002), "not positive"),
        ({}, estimate(mean=0.0, lo=-0.004), "not positive"),
        ({}, estimate(mean=0.003, lo=-0.001), "95% confidence"),
        ({"tc": 0.5}, None, "below the minimum"),
        ({"tc": None}, None, "No true count"),
        ({"conf": 0.5}, None, "confidence"),
        ({"session": -500.0}, None, "Session loss stop"),
        ({"daily": -2000.0}, None, "Daily loss stop"),
        ({"tmin": 50, "tmax": 25}, None, "Invalid table limits"),
    ],
)
def test_gates_block(kwargs, e, needle):
    c = cfg(max_session_loss=500, max_daily_loss=2000)
    w = wager(c, e, **kwargs)
    assert w.amount == 0 and w.units == 0
    assert any(needle in r for r in w.blocked_reasons), w.blocked_reasons


@pytest.mark.parametrize(
    "blocker",
    [
        "Count status is 'invalid', not valid",
        "Table rules are not confirmed",
        "Table data is stale",
        "Table is disconnected",
    ],
)
def test_grey_estimate_blocks_with_its_reasons(blocker):
    e = estimate(mean=0.02, lo=0.01, classification="grey", blockers=[blocker])
    w = wager(cfg(), e)
    assert w.amount == 0 and blocker in w.blocked_reasons


def test_bankroll_exhausted_blocks():
    w = wager(cfg(bankroll=0))
    assert w.amount == 0 and "Bankroll exhausted" in w.blocked_reasons


# --------------------------------------------------------------------------- limits
def test_max_wager_cap():
    w = wager(cfg(max_wager=35), tc=6)
    assert w.amount == 35 and any("maximum wager" in n for n in w.notes)


def test_table_max_cap():
    w = wager(cfg(), tc=6, tmax=50)
    assert w.amount == 50


def test_spread_cap():
    w = wager(cfg(spread=4, ramp={"1": 1, "5": 10}), tc=6)
    assert w.amount == 40 and any("spread" in n for n in w.notes)


def test_session_allowance_caps_bet():
    c = cfg(max_session_loss=500)
    assert wager(c, tc=6, session=-470).amount == 30
    assert wager(c, tc=6, session=-499).amount == 0  # 1 left < table min 5
    assert wager(c, tc=6, session=200).amount == 120


def test_rounding_to_table_minimum_multiple():
    w = wager(cfg(base_unit=7, ramp={"1": 1, "3": 5}), tc=3, tmin=10)
    assert w.amount == 30  # 35 rounded down to a multiple of 10
    w = wager(cfg(base_unit=7, ramp={"1": 1}), tc=3, tmin=10)
    assert w.amount == 0 and any("below the table minimum" in r for r in w.blocked_reasons)


def test_risk_of_ruin_cap_scales_down():
    c = cfg(bankroll=1000, max_risk_of_ruin=0.05, ramp={"1": 10})
    e = estimate(mean=0.01)
    w = wager(c, e, tc=3, tmin=1)
    cap = 2 * 0.01 * 1000 / (BLACKJACK_VARIANCE * -math.log(0.05))
    assert w.amount == math.floor(cap)
    assert w.risk_of_ruin <= 0.05 + 1e-9
    assert any("risk of ruin" in n for n in w.notes)


def test_risk_of_ruin_cap_below_table_min_blocks():
    c = cfg(bankroll=200, max_risk_of_ruin=0.01)
    w = wager(c, estimate(mean=0.005), tc=3, tmin=25)
    assert w.amount == 0 and w.blocked_reasons


def test_never_increases_after_losses():
    c = cfg(max_session_loss=300, max_daily_loss=1000, model="kelly")
    amounts = [wager(c, tc=4, session=-x, daily=-x).amount for x in range(0, 400, 10)]
    assert all(a >= b for a, b in zip(amounts, amounts[1:]))
    assert amounts[-1] == 0


def test_risk_of_ruin_function():
    assert risk_of_ruin(-0.01, 1.0, 100) == 1.0
    assert risk_of_ruin(0.0, 1.0, 100) == 1.0
    assert risk_of_ruin(0.01, 0.0, 100) == 0.0
    assert risk_of_ruin(0.01, 1.0, 0) == 1.0
    assert risk_of_ruin(0.02, 1.1, 200) == pytest.approx(math.exp(-2 * 0.02 * 200 / 1.21))
    assert risk_of_ruin(0.02, 1.1, 400) < risk_of_ruin(0.02, 1.1, 200)


def test_config_validation():
    with pytest.raises(ValueError):
        BettingConfig(ramp={"x": 1})
    with pytest.raises(ValueError):
        BettingConfig(model="ramp", ramp={})
    with pytest.raises(ValueError):
        BettingConfig(base_unit=0)
    with pytest.raises(ValueError):
        BettingConfig(model="martingale")
    assert BettingConfig.model_validate(BettingConfig().model_dump()).ramp == BettingConfig().ramp


# --------------------------------------------------------------------------- property test
def test_property_limits_and_blocking():
    rng = random.Random(1234)
    for _ in range(3000):
        c = BettingConfig(
            bankroll=rng.choice([0, 50, 500, 5_000, 100_000]),
            base_unit=rng.choice([1, 5, 10, 25, 100]),
            max_wager=rng.choice([5, 50, 300, 10_000]),
            max_session_loss=rng.choice([None, 100, 1000]),
            max_daily_loss=rng.choice([None, 300, 5000]),
            min_true_count=rng.choice([-2, 0, 1, 2]),
            min_confidence=rng.choice([0.0, 0.5, 0.9]),
            max_risk_of_ruin=rng.choice([0.01, 0.05, 0.2, 1.0]),
            spread=rng.choice([1, 4, 12, 50]),
            kelly_fraction=rng.choice([0.1, 0.5, 1.0]),
            model=rng.choice(["flat", "ramp", "kelly"]),
        )
        mean = rng.uniform(-0.03, 0.05)
        sd = rng.uniform(0.0005, 0.02)
        cls = rng.choice([None, None, None, "grey"])
        e = estimate(mean=mean, lo=mean - 1.96 * sd, hi=mean + 1.96 * sd, classification=cls, blockers=["grey"] if cls else None)
        tmin = rng.choice([0, 1, 5, 10, 25, 100])
        tmax = rng.choice([None, 50, 500, 5000])
        w = suggest_wager(
            c,
            e,
            true_count=rng.choice([None, rng.uniform(-5, 12)]),
            confidence=rng.random(),
            table_min=tmin,
            table_max=tmax,
            session_pnl=rng.uniform(-1500, 500),
            daily_pnl=rng.uniform(-6000, 500),
        )
        assert w.amount >= 0
        assert w.amount <= c.max_wager + 1e-9
        if tmax is not None:
            assert w.amount <= tmax + 1e-9
        assert w.amount <= c.spread * c.base_unit + 1e-9
        assert w.amount <= c.bankroll + 1e-9
        if w.blocked_reasons:
            assert w.amount == 0 and w.units == 0
        else:
            assert w.amount > 0
            assert w.amount >= tmin
            assert e.mean > 0 and e.classification == "green"
            if tmin > 0:
                assert abs(w.amount / tmin - round(w.amount / tmin)) < 1e-6
            assert w.risk_of_ruin is not None and w.risk_of_ruin <= c.max_risk_of_ruin + 1e-9
        if w.amount == 0:
            assert w.blocked_reasons
