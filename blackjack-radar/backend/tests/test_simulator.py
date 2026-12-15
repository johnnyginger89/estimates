"""Tests for the finite-shoe Monte-Carlo simulator (numba and pure-Python paths)."""

import math

import numpy as np
import pytest

from bjradar.core.counting import get_system, true_count
from bjradar.core.rules import DoubleRule, HoleCardRule, SurrenderRule, TableRules
from bjradar.sim import engine as E
from bjradar.sim.engine import (
    SimConfig,
    compare_penetrations,
    numba_available,
    run_simulation,
    simulate_round,
)
from bjradar.sim.strategy import infinite_deck_expected_return

ENGINES = ["python"] + (["numba"] if numba_available() else [])
needs_numba = pytest.mark.skipif(not numba_available(), reason="numba not installed")

A, T = 1, 10


def R(**kw) -> TableRules:
    base = dict(decks=8, double_after_split=True)
    base.update(kw)
    return TableRules(**base)


def regress(rows, lo=-4, hi=6):
    rows = [r for r in rows if lo <= r.tc <= hi]
    x = np.array([r.mean_tc for r in rows])
    y = np.array([r.ev_per_unit for r in rows])
    w = 1.0 / np.array([r.se for r in rows]) ** 2
    X = np.vstack([np.ones_like(x), x]).T
    cov = np.linalg.inv(X.T @ (X * w[:, None]))
    beta = cov @ (X.T @ (w * y))
    return beta, cov


# --------------------------------------------------------------------------- rigged rounds
@pytest.fixture(params=ENGINES)
def engine(request):
    return request.param


def test_double_down(engine):
    # player 6,5 vs 6 (hole T): double, gets T = 21; dealer 16 hits 9 -> bust
    out = simulate_round(R(), [6, 6, 5, T, T, 9], engine=engine)
    assert out.net == 2.0 and out.action == 2.0
    assert out.hands == [{"total": 21, "bet": 2.0, "state": "live", "cards": 3}]
    assert out.dealer_total == 22 and out.cards_used == 6


def test_split_with_das(engine):
    # 8,8 vs T (hole 7): hand 1 = 8+3 -> double -> T = 21; hand 2 = 8+T = 18; dealer 17
    out = simulate_round(R(), [8, T, 8, 7, 3, T, T], engine=engine)
    assert out.net == 3.0 and out.action == 3.0
    assert [h["total"] for h in out.hands] == [21, 18]
    assert [h["bet"] for h in out.hands] == [2.0, 1.0]


def test_split_without_das(engine):
    out = simulate_round(R(double_after_split=False), [8, T, 8, 7, 3, T, T], engine=engine)
    assert [h["bet"] for h in out.hands] == [1.0, 1.0]
    assert [h["total"] for h in out.hands] == [21, 18]
    assert out.net == 2.0


def test_resplit_limits(engine):
    cards = [8, 6, 8, T, 8, 2, 9, T, 3, T, T]
    out = simulate_round(R(max_split_hands=4), cards, engine=engine)
    assert len(out.hands) == 3
    assert [h["total"] for h in out.hands] == [19, 18, 21]
    assert [h["bet"] for h in out.hands] == [2.0, 1.0, 2.0]
    assert out.net == 5.0 and out.cards_used == 11
    out = simulate_round(R(max_split_hands=2), cards, engine=engine)
    assert len(out.hands) == 2
    assert [h["total"] for h in out.hands] == [16, 19]  # 8,8 cannot be resplit -> stands vs 6
    assert out.net == 3.0 and out.cards_used == 8


def test_split_aces_one_card_and_no_blackjack(engine):
    # A,A vs 6: hands A+T = 21 (pays 1:1, not 3:2) and A+5 = soft 16 (no further card)
    out = simulate_round(R(), [A, 6, A, T, T, 5, 9], engine=engine)
    assert [h["total"] for h in out.hands] == [21, 16]
    assert [h["cards"] for h in out.hands] == [2, 2]
    assert out.net == 2.0 and not out.player_blackjack


def test_hit_split_aces(engine):
    # with hit_split_aces the soft 16 hand vs 6 may draw (double -> hit fallback)
    out = simulate_round(R(hit_split_aces=True), [A, 6, A, T, T, 5, 2, T, 9], engine=engine)
    assert [h["cards"] for h in out.hands] == [2, 3]
    assert out.hands[1]["total"] == 18


def test_resplit_aces(engine):
    cards = [A, 6, A, T, A, 9, 8, 7, T, 9]
    out = simulate_round(R(max_split_hands=4, resplit_aces=True), cards, engine=engine)
    assert len(out.hands) == 3
    out = simulate_round(R(max_split_hands=4, resplit_aces=False), cards, engine=engine)
    assert len(out.hands) == 2
    assert out.hands[0]["total"] == 12  # A,A stays (one card only)


def test_enhc_lose_all_vs_obo(engine):
    # A,A vs T split; hands 20 and 19; dealer's second card (drawn after players) is an ace
    cards = [A, T, A, 9, 8, A]
    out = simulate_round(R(hole_card=HoleCardRule.ENHC), cards, engine=engine)
    assert out.dealer_blackjack and out.net == -2.0
    out = simulate_round(R(hole_card=HoleCardRule.ENHC_OBO), cards, engine=engine)
    assert out.dealer_blackjack and out.net == -1.0
    out = simulate_round(R(), [A, T, A, A], engine=engine)  # peek: dealer checks first
    assert out.dealer_blackjack and out.net == -1.0 and out.cards_used == 4


def test_enhc_does_not_double_11_vs_ten(engine):
    out = simulate_round(R(hole_card=HoleCardRule.ENHC), [6, T, 5, T, 7], engine=engine)
    assert out.hands[0]["bet"] == 1.0 and out.hands[0]["cards"] == 3
    assert out.net == 1.0


def test_enhc_player_blackjack(engine):
    out = simulate_round(R(hole_card=HoleCardRule.ENHC), [A, T, T, A], engine=engine)
    assert out.player_blackjack and out.dealer_blackjack and out.net == 0.0
    out = simulate_round(R(hole_card=HoleCardRule.ENHC), [A, T, T, 7], engine=engine)
    assert out.net == 1.5 and out.cards_used == 4


def test_surrender_variants(engine):
    out = simulate_round(R(surrender=SurrenderRule.LATE), [T, T, 6, 7], engine=engine)
    assert out.net == -0.5 and out.hands[0]["state"] == "surrendered" and out.cards_used == 4
    # ENHC late surrender is void against a dealer blackjack
    out = simulate_round(R(surrender=SurrenderRule.LATE, hole_card=HoleCardRule.ENHC), [T, T, 6, A], engine=engine)
    assert out.dealer_blackjack and out.net == -1.0
    # early surrender keeps half the bet even against a blackjack; dealer then draws nothing
    out = simulate_round(R(surrender=SurrenderRule.EARLY, hole_card=HoleCardRule.ENHC), [T, T, 6], engine=engine)
    assert out.early_surrender and out.net == -0.5 and out.cards_used == 3
    out = simulate_round(R(surrender=SurrenderRule.EARLY), [T, A, 6, T], engine=engine)
    assert out.early_surrender and out.net == -0.5


def test_peek_blackjacks_and_payout(engine):
    out = simulate_round(R(), [T, A, 9, T], engine=engine)
    assert out.dealer_blackjack and out.net == -1.0
    out = simulate_round(R(), [A, A, T, T], engine=engine)
    assert out.player_blackjack and out.dealer_blackjack and out.net == 0.0
    out = simulate_round(R(), [A, 7, T, 9], engine=engine)
    assert out.player_blackjack and out.net == 1.5
    out = simulate_round(R(blackjack_payout=1.2), [A, 7, T, 9], engine=engine)
    assert out.net == pytest.approx(1.2)


def test_insurance_at_true_count(engine):
    kw = dict(insurance_at_tc=3.0, running_count=30.0, engine=engine)
    out = simulate_round(R(), [T, A, 9, T], **kw)
    assert out.insurance == 0.5 and out.net == 0.0 and out.action == 1.5
    out = simulate_round(R(), [T, A, 9, 7], **kw)  # 19 vs soft 18: win 1, lose insurance
    assert out.net == 0.5
    out = simulate_round(R(), [T, A, 9, T], insurance_at_tc=3.0, running_count=0.0, engine=engine)
    assert out.insurance == 0.0 and out.net == -1.0
    out = simulate_round(R(insurance_offered=False), [T, A, 9, T], **kw)
    assert out.insurance == 0.0


def test_dealer_hits_soft_17(engine):
    cards = [T, A, 8, 6, 3]
    assert simulate_round(R(), cards, engine=engine).net == 1.0  # S17: dealer stands on A,6
    out = simulate_round(R(dealer_hits_soft17=True), cards, engine=engine)
    assert out.dealer_total == 20 and out.net == -1.0


def test_other_players_consume_cards(engine):
    out = simulate_round(R(), [T, T, 6, 9, 8, T, T], other_players=1, engine=engine)
    assert out.cards_used == 7 and out.net == 1.0 and out.dealer_total == 22


def test_index_play_16_vs_ten(engine):
    cards = [T, T, 6, 7, 5]
    assert simulate_round(R(), cards, engine=engine).net == 1.0  # basic: hit -> 21
    out = simulate_round(R(), cards, use_deviations=True, running_count=8.0, engine=engine)
    assert out.cards_used == 4 and out.net == -1.0  # TC >= 0: stand
    out = simulate_round(R(), cards, use_deviations=True, running_count=-20.0, engine=engine)
    assert out.cards_used == 5  # TC < 0: hit


def test_fab4_surrender_index(engine):
    rules = R(surrender=SurrenderRule.LATE)
    out = simulate_round(rules, [T, T, 4, 7, 9], use_deviations=True, running_count=40.0, engine=engine)
    assert out.hands[0]["state"] == "surrendered"  # 14 vs T at TC >= 3
    out = simulate_round(rules, [T, T, 4, 7, 2, 9], use_deviations=False, engine=engine)
    assert out.hands[0]["state"] != "surrendered"


def test_exhausted_sequence_raises(engine):
    with pytest.raises(ValueError):
        simulate_round(R(), [T, 6, 2, T], engine=engine)
    with pytest.raises(ValueError):
        simulate_round(R(), [0, 2, 3])


def test_kernel_true_count_matches_core():
    k = E._load_kernel(False)
    for key in ("hilo", "ko", "zen"):
        cfg = SimConfig(rules=R(decks=6), system=key)
        params = E._params(cfg)
        sysm = get_system(key)
        for rc, pos in ((7.0, 52), (-3.0, 200), (12.0, 280)):
            remaining = 6 * 52 - pos
            expect = true_count(rc, remaining / 52, system=sysm, initial_decks=6)
            assert k.true_count(rc, pos, params) == pytest.approx(expect, abs=1e-12)


def test_ramp_array():
    cfg = SimConfig(bet_ramp={1: 2, 3: 8, 5: 20}, min_units=1, max_units=12)
    ramp = E._ramp_array(cfg)
    at = lambda tc: ramp[tc + 20]  # noqa: E731
    assert at(-5) == 1 and at(0) == 1 and at(1) == 2 and at(2) == 2 and at(3) == 8 and at(4) == 8
    assert at(5) == 12 and at(20) == 12  # clipped to max_units


def test_config_validation():
    with pytest.raises(ValueError):
        SimConfig(system="ko", use_deviations=True)
    with pytest.raises(ValueError):
        SimConfig(min_units=5, max_units=2)
    with pytest.raises(ValueError):
        SimConfig(system="nope")
    with pytest.raises(ValueError):
        SimConfig(penetration=1.5)


# --------------------------------------------------------------------------- full runs
def _comparable(res):
    d = res.model_dump()
    for k in ("elapsed_s", "hands_per_second", "engine"):
        d.pop(k)
    return d


@needs_numba
def test_numba_and_python_paths_identical():
    cfg = dict(
        rules=R(decks=2, surrender=SurrenderRule.LATE, max_split_hands=4, resplit_aces=True),
        rounds=15_000,
        seed=42,
        penetration=0.8,
        bet_ramp={1: 2, 2: 4, 3: 8},
        wong_out_below=-1.0,
        use_deviations=True,
        insurance_at_tc=3.0,
        other_players=2,
        bankroll_units=200,
    )
    py = run_simulation(SimConfig(**cfg, engine="python"))
    nb = run_simulation(SimConfig(**cfg, engine="numba"))
    assert py.engine == "python" and nb.engine == "numba"
    a, b = _comparable(py), _comparable(nb)
    assert a.keys() == b.keys()
    for k in a:
        if isinstance(a[k], float):
            assert a[k] == pytest.approx(b[k], rel=1e-9, abs=1e-9), k
        else:
            assert a[k] == pytest.approx(b[k]) if isinstance(a[k], tuple) else a[k] == b[k], k


def test_python_engine_small_run_sane():
    res = run_simulation(SimConfig(rules=R(decks=6), rounds=20_000, seed=1, engine="python", system="ko"))
    assert res.rounds == 20_000 and res.engine == "python"
    assert res.total_wagered == pytest.approx(20_000)
    assert -0.05 < res.ev_per_round < 0.04
    assert 1.0 < res.sd_per_round < 1.3


@needs_numba
def test_infinite_deck_matches_analytic_return():
    rules = R()
    res = run_simulation(SimConfig(rules=rules, rounds=6_000_000, seed=2024, infinite_deck=True))
    se = res.sd_per_round / math.sqrt(res.rounds)
    target = infinite_deck_expected_return(rules)
    assert abs(res.ev_per_round - target) < 3 * se, (res.ev_per_round, target, se)
    assert res.roi == pytest.approx(res.ev_per_round)  # flat 1-unit bets


@needs_numba
@pytest.mark.parametrize(
    "rules",
    [
        R(dealer_hits_soft17=True, surrender=SurrenderRule.LATE),
        R(hole_card=HoleCardRule.ENHC, surrender=SurrenderRule.LATE),
        R(max_split_hands=4, resplit_aces=True, hit_split_aces=True, double_on=DoubleRule.NINE_TO_ELEVEN),
        R(hole_card=HoleCardRule.ENHC, surrender=SurrenderRule.EARLY, blackjack_payout=1.2),
    ],
    ids=["h17-ls", "enhc-ls", "rsa-hsa-d9", "enhc-es-65"],
)
def test_infinite_deck_matches_analytic_rule_variants(rules):
    res = run_simulation(SimConfig(rules=rules, rounds=3_000_000, seed=77, infinite_deck=True))
    se = res.sd_per_round / math.sqrt(res.rounds)
    target = infinite_deck_expected_return(rules)
    assert abs(res.ev_per_round - target) < 3 * se, (res.ev_per_round, target, se)


@needs_numba
def test_eight_deck_flat_return_near_infinite_deck():
    rules = R()
    res = run_simulation(SimConfig(rules=rules, rounds=4_000_000, seed=99, penetration=0.75))
    se = res.sd_per_round / math.sqrt(res.rounds)
    # the finite 8-deck shoe is slightly better than the infinite deck (~ +0.07%)
    target = infinite_deck_expected_return(rules) + 0.0007
    assert abs(res.ev_per_round - target) < 3 * se + 0.0003


@needs_numba
def test_ev_rises_with_true_count():
    res = run_simulation(SimConfig(rules=R(decks=6), rounds=4_000_000, seed=5, penetration=0.8))
    beta, cov = regress(res.by_true_count)
    slope = beta[1]
    assert 0.003 <= slope <= 0.007, slope
    assert math.sqrt(cov[1, 1]) < 0.0005
    assert sum(r.freq for r in res.by_true_count) == pytest.approx(1.0)
    assert sum(r.rounds for r in res.by_true_count) == res.rounds
    by = {r.tc: r for r in res.by_true_count}
    assert by[4].ev_per_unit > by[0].ev_per_unit > by[-4].ev_per_unit


@needs_numba
def test_deeper_penetration_increases_spread_ev():
    base = SimConfig(rules=R(decks=6), rounds=4_000_000, seed=11, bet_ramp={1: 2, 2: 4, 3: 8, 4: 12}, min_units=1, max_units=12)
    out = compare_penetrations(base, [0.65, 0.85])
    shallow, deep = out[0]["result"], out[1]["result"]
    assert out[0]["penetration"] == 0.65
    se = math.hypot(shallow.sd_per_round / math.sqrt(shallow.rounds), deep.sd_per_round / math.sqrt(deep.rounds))
    assert deep.ev_per_round - shallow.ev_per_round > 2 * se
    assert deep.roi > shallow.roi
    assert deep.avg_bet_units > shallow.avg_bet_units


@needs_numba
def test_reproducible_with_seed_single_worker():
    cfg = SimConfig(rules=R(decks=6), rounds=300_000, seed=123, bet_ramp={2: 4})
    a, b = run_simulation(cfg), run_simulation(cfg)
    assert _comparable(a) == _comparable(b)
    c = run_simulation(cfg.model_copy(update={"seed": 124}))
    assert c.net_units != a.net_units


@needs_numba
def test_reproducible_with_seed_multi_worker():
    progress = []
    cfg = SimConfig(rules=R(decks=6), rounds=400_000, seed=7, workers=2, bet_ramp={2: 4})
    a = run_simulation(cfg, progress.append)
    b = run_simulation(cfg)
    assert _comparable(a) == _comparable(b)
    assert a.rounds == 400_000 and a.workers == 2
    assert progress and progress[-1] == 1.0 and all(0.0 <= p <= 1.0 for p in progress)
    assert progress == sorted(progress)
    # different worker count -> different (but statistically equivalent) stream
    c = run_simulation(cfg.model_copy(update={"workers": 1}))
    assert c.net_units != a.net_units


@needs_numba
def test_result_statistics_consistency():
    cfg = SimConfig(
        rules=R(decks=6),
        rounds=500_000,
        seed=3,
        bet_ramp={1: 2, 2: 4, 3: 8},
        wong_out_below=-1.0,
        bankroll_units=300,
        rounds_per_hour=80,
        curve_points=200,
    )
    res = run_simulation(cfg)
    assert res.rounds_with_bet < res.rounds
    assert res.ev_per_round == pytest.approx(res.net_units / res.rounds)
    assert res.roi == pytest.approx(res.net_units / res.total_wagered)
    lo, hi = res.ci95_ev_per_round
    assert lo < res.ev_per_round < hi
    assert hi - lo == pytest.approx(2 * 1.96 * res.sd_per_round / math.sqrt(res.rounds))
    assert res.hourly_ev_units == pytest.approx(res.ev_per_round * 80)
    assert res.hourly_sd_units == pytest.approx(res.sd_per_round * math.sqrt(80))
    if res.ev_per_round > 0:
        expect = math.exp(-2 * res.ev_per_round * 300 / res.sd_per_round**2)
        assert res.risk_of_ruin_analytic == pytest.approx(min(1.0, expect))
    else:
        assert res.risk_of_ruin_analytic == 1.0
    assert res.risk_of_ruin_empirical is not None and 0.0 <= res.risk_of_ruin_empirical <= 1.0
    assert len(res.bankroll_curve) <= 200
    assert res.bankroll_curve[-1] == pytest.approx(res.net_units)
    assert res.bankroll_curve_rounds[-1] == res.rounds
    # drawdown from the curve is a lower bound of the exact drawdown
    curve = np.array([0.0] + res.bankroll_curve)
    assert res.max_drawdown_units >= np.max(np.maximum.accumulate(curve) - curve) - 1e-9
    assert res.total_action >= res.total_wagered
    assert res.hands >= res.rounds_with_bet
    assert res.shoes > 0 and res.hands_per_second > 0


@needs_numba
def test_max_drawdown_exact_across_workers():
    cfg = SimConfig(rules=R(decks=6), rounds=60_000, seed=8, workers=2, curve_points=100_000)
    res = run_simulation(cfg)
    curve = np.array([0.0] + res.bankroll_curve)
    # curve sampled every round -> exact drawdown
    assert len(res.bankroll_curve) == res.rounds
    assert res.max_drawdown_units == pytest.approx(np.max(np.maximum.accumulate(curve) - curve))


@needs_numba
def test_risk_of_ruin_negative_ev_and_small_bankroll():
    res = run_simulation(SimConfig(rules=R(blackjack_payout=1.2), rounds=300_000, seed=4, bankroll_units=20, ror_horizon_rounds=50_000))
    assert res.ev_per_round < 0
    assert res.risk_of_ruin_analytic == 1.0
    assert res.risk_of_ruin_empirical > 0.95


@needs_numba
def test_other_players_use_more_cards_per_round():
    a = run_simulation(SimConfig(rules=R(decks=6), rounds=100_000, seed=1))
    b = run_simulation(SimConfig(rules=R(decks=6), rounds=100_000, seed=1, other_players=4))
    assert b.shoes > 2.5 * a.shoes


@needs_numba
def test_wong_out_improves_roi():
    base = dict(rules=R(decks=6), rounds=3_000_000, seed=21, penetration=0.8)
    flat = run_simulation(SimConfig(**base))
    wong = run_simulation(SimConfig(**base, wong_out_below=1.0))
    assert wong.rounds_with_bet < 0.4 * wong.rounds
    assert wong.roi > flat.roi + 0.003


@needs_numba
def test_kernel_speed_single_worker():
    res = run_simulation(SimConfig(rules=R(decks=6), rounds=2_000_000, seed=1))
    assert res.hands_per_second > 300_000


def test_fallback_without_numba_installed():
    """The pure-Python path must import and run when numba cannot be imported."""
    import subprocess
    import sys
    from pathlib import Path

    code = (
        "import sys; sys.modules['numba'] = None\n"
        "from bjradar.sim.engine import SimConfig, numba_available, run_simulation\n"
        "assert not numba_available()\n"
        "r = run_simulation(SimConfig(rounds=3000, seed=1))\n"
        "assert r.engine == 'python' and r.rounds == 3000\n"
        "try:\n"
        "    run_simulation(SimConfig(rounds=10, engine='numba'))\n"
        "    raise SystemExit('numba engine should be refused')\n"
        "except RuntimeError:\n"
        "    pass\n"
        "print('ok')\n"
    )
    backend = Path(__file__).resolve().parents[1]
    out = subprocess.run([sys.executable, "-c", code], cwd=backend, capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "ok"
