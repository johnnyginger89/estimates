"""Tests for the advantage model and estimate_advantage()."""

import json
import math

import pytest

from bjradar.core.counting import CountConfig
from bjradar.core.events import CardObserved, ConnectionLost, RoundEnded, RoundStarted, ShoeStarted
from bjradar.core.rules import ShuffleMethod, SurrenderRule, TableRules
from bjradar.core.shoe import ShoeTracker
from bjradar.ev import advantage as adv_mod
from bjradar.ev.advantage import (
    AdvantageEstimate,
    AdvantageModel,
    deck_adjustment,
    estimate_advantage,
    prior_slope,
)
from bjradar.sim.engine import numba_available
from bjradar.sim.strategy import infinite_deck_expected_return

needs_numba = pytest.mark.skipif(not numba_available(), reason="numba not installed")


@pytest.fixture(autouse=True)
def isolated_data_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("BJR_DATA_DIR", str(tmp_path / "data"))
    AdvantageModel.clear_cache()
    yield tmp_path / "data"
    AdvantageModel.clear_cache()


def rules(**kw) -> TableRules:
    base = dict(decks=8, shuffle_method=ShuffleMethod.SHOE, rules_confirmed=True)
    base.update(kw)
    return TableRules(**base)


def snap(tc, std=0.0, status="valid", confidence=1.0, system="hilo", **kw):
    d = {
        "status": status,
        "system": system,
        "true_count_raw": tc,
        "true_count": tc,
        "true_count_std": std,
        "confidence": confidence,
        "issue_text": [],
    }
    d.update(kw)
    return d


def est(s, r=None, **kw):
    kw.setdefault("stale", False)
    kw.setdefault("connected", True)
    kw.setdefault("min_confidence", 0.8)
    return estimate_advantage(s, r or rules(), **kw)


# --------------------------------------------------------------------------- prior
def test_prior_slopes():
    assert prior_slope("hilo") == pytest.approx(0.005)
    assert 0.0045 < prior_slope("ko") < 0.005
    assert 0.0045 < prior_slope("halves") < 0.0052
    # level-2 systems: one true count is worth roughly half a Hi-Lo true count
    for key in ("hiopt2", "omega2", "zen"):
        assert 0.0023 < prior_slope(key) < 0.0032, key


def test_analytic_base_edge():
    for d in (1, 2, 6, 8):
        m = AdvantageModel.analytic(rules(decks=d))
        assert m.base_edge == pytest.approx(infinite_deck_expected_return(rules(decks=d)) + deck_adjustment(d))
        assert m.method == "analytic" and not m.calibrated
    assert deck_adjustment(1) > deck_adjustment(2) > deck_adjustment(8) > 0
    m8 = AdvantageModel.analytic(rules())
    assert -0.0055 < m8.base_edge < -0.0040
    assert 0.8 < m8.break_even_tc() < 1.3


def test_model_get_is_cached():
    a = AdvantageModel.get(rules(), "hilo")
    b = AdvantageModel.get(rules(penetration=0.8), "hilo")
    assert a is b
    assert AdvantageModel.get(rules(), "zen") is not a


def test_ev_clipped_and_curve():
    m = AdvantageModel.analytic(rules())
    assert m.ev(25.0) == pytest.approx(m.ev(10.0))
    assert m.ev(-25.0) == pytest.approx(m.ev(-10.0))
    curve = m.curve()
    assert [p["tc"] for p in curve] == [float(t) for t in range(-5, 11)]
    assert all(p["se"] > 0 for p in curve)
    assert curve[-1]["ev"] > curve[0]["ev"]


# --------------------------------------------------------------------------- classification
def test_small_positive_count_is_not_favourable_on_8_deck_s17():
    e = est(snap(0.5))
    assert e.classification == "red"
    assert e.mean < 0 and not e.recommendable
    assert any("not enough" in r for r in e.reasons)


def test_tc_zero_is_house_edge():
    e = est(snap(0.0))
    assert e.classification == "red"
    assert e.mean == pytest.approx(AdvantageModel.get(rules()).base_edge)


def test_green_at_high_count():
    e = est(snap(3.0))
    assert e.classification == "green" and e.recommendable
    assert e.lo > 0 and e.hi > e.mean > e.lo
    assert e.method == "analytic"
    assert e.mean == pytest.approx(AdvantageModel.get(rules()).ev(3.0))


def test_yellow_when_interval_crosses_zero():
    e = est(snap(1.3))
    assert e.mean > 0 and e.lo < 0
    assert e.classification == "yellow" and not e.recommendable


def test_yellow_when_confidence_below_minimum():
    e = est(snap(3.0, confidence=0.5))
    assert e.lo > 0
    assert e.classification == "yellow"
    assert any("confidence" in r for r in e.reasons)


def test_six_five_needs_much_higher_count():
    m32 = AdvantageModel.get(rules())
    m65 = AdvantageModel.get(rules(blackjack_payout=1.2))
    assert m65.break_even_tc() - m32.break_even_tc() > 2.0
    assert est(snap(2.0)).mean > 0
    assert est(snap(2.0), rules(blackjack_payout=1.2)).classification == "red"
    assert est(snap(3.0), rules(blackjack_payout=1.2)).classification == "red"


def test_better_rules_lower_break_even():
    good = AdvantageModel.get(rules(decks=2, surrender=SurrenderRule.LATE))
    bad = AdvantageModel.get(rules(decks=8, dealer_hits_soft17=True))
    assert good.break_even_tc() < bad.break_even_tc()


@pytest.mark.parametrize(
    "kwargs, r, needle",
    [
        ({"status": "invalid"}, None, "not valid"),
        ({"status": "incomplete"}, None, "not valid"),
        ({}, dict(rules_confirmed=False), "not confirmed"),
        ({}, dict(shuffle_method=ShuffleMethod.CSM), "continuous shuffling"),
        ({}, dict(unsupported_variations=["free bet"]), "free bet"),
    ],
)
def test_grey_conditions(kwargs, r, needle):
    s = snap(4.0, **kwargs)
    e = est(s, rules(**(r or {})))
    assert e.classification == "grey" and not e.recommendable
    assert e.blockers and any(needle in b for b in e.blockers)


def test_grey_when_stale_or_disconnected_or_no_tc():
    assert est(snap(4.0), stale=True).classification == "grey"
    assert est(snap(4.0), connected=False).classification == "grey"
    e = est(snap(None))
    assert e.classification == "grey" and "No true count available" in e.blockers


def test_invalid_count_is_evaluated_off_the_top():
    e = est(snap(8.0, status="invalid"))
    assert e.classification == "grey"
    assert e.mean == pytest.approx(AdvantageModel.get(rules()).base_edge)


def test_true_count_uncertainty_widens_interval():
    tight = est(snap(2.5, std=0.0))
    wide = est(snap(2.5, std=1.5))
    assert (wide.hi - wide.lo) > (tight.hi - tight.lo)
    m = AdvantageModel.get(rules())
    expected_sd = math.sqrt((m.slope * 1.5) ** 2 + m.se(2.5) ** 2)
    assert (wide.hi - wide.lo) / (2 * 1.96) == pytest.approx(expected_sd, rel=1e-6)
    assert wide.mean == pytest.approx(tight.mean, abs=1e-9)  # linear region: mean unchanged
    # near the clip the curve is concave: integrating lowers the mean
    near = est(snap(9.5, std=3.0))
    assert near.mean < m.ev(9.5)


def test_accepts_count_snapshot_from_tracker():
    r = rules(decks=1)
    t = ShoeTracker("t1", r, CountConfig(system="hilo"))
    t.apply(ShoeStarted(table_id="t1"))
    t.apply(RoundStarted(table_id="t1", round_id="r1"))
    for pos, rank in enumerate(["2", "3", "4", "5", "6", "5", "4", "3"]):
        t.apply(CardObserved(table_id="t1", round_id="r1", seat=1, hand=0, position=pos, rank=rank))
    t.apply(RoundEnded(table_id="t1", round_id="r1"))
    s = t.snapshot()
    e = estimate_advantage(s, r, stale=False, connected=True, min_confidence=0.8)
    assert e.true_count == pytest.approx(s.true_count_raw)
    assert e.true_count > 7
    assert e.classification == "green"
    assert isinstance(e, AdvantageEstimate)
    t.apply(ConnectionLost(table_id="t1"))
    e2 = estimate_advantage(t.snapshot(), r, stale=False, connected=False, min_confidence=0.8)
    assert e2.classification == "grey"


def test_ko_snapshot_note():
    e = est(snap(3.0, system="ko"))
    assert e.system == "ko"
    assert any("KO" in r for r in e.reasons)


# --------------------------------------------------------------------------- calibration / cache
@needs_numba
def test_calibration_writes_cache_and_is_reloaded(isolated_data_dir):
    r = rules(decks=6, penetration=0.8)
    m = AdvantageModel.calibrate(r, "hilo", rounds=600_000, seed=3)
    assert m.calibrated and m.method == "monte_carlo"
    assert 0.003 < m.slope < 0.007
    assert -0.008 < m.intercept < -0.001
    assert m.slope_se < 0.001 and m.base_se < 0.002
    path = isolated_data_dir / "advantage_models" / f"{r.strategy_key()}_hilo.json"
    data = json.loads(path.read_text())
    assert data["calibrated"] is True and data["rounds"] == 600_000
    assert data["per_tc"] and data["penetration"] == 0.8
    AdvantageModel.clear_cache()
    again = AdvantageModel.get(r, "hilo")
    assert again.calibrated and again.slope == pytest.approx(m.slope)
    e = est(snap(3.0), r)
    assert e.method == "monte_carlo"
    status = AdvantageModel.calibration_status()
    assert any(s["rules_key"] == r.strategy_key() and s["calibrated"] for s in status)


@needs_numba
def test_unwritable_data_dir_does_not_fail(tmp_path, monkeypatch):
    blocker = tmp_path / "not_a_dir"
    blocker.write_text("x")
    monkeypatch.setenv("BJR_DATA_DIR", str(blocker / "sub"))
    m = AdvantageModel.calibrate(rules(decks=6), "hilo", rounds=100_000, seed=1)
    assert m.calibrated
    assert AdvantageModel.calibration_status()  # still lists the in-memory model


def test_corrupt_cache_is_ignored(isolated_data_dir):
    r = rules()
    path = isolated_data_dir / "advantage_models" / f"{r.strategy_key()}_hilo.json"
    path.parent.mkdir(parents=True)
    path.write_text("{not json")
    m = AdvantageModel.get(r, "hilo")
    assert not m.calibrated


def test_model_dict_roundtrip():
    m = AdvantageModel.analytic(rules(decks=6), "zen")
    d = m.to_dict()
    m2 = AdvantageModel.from_dict(json.loads(json.dumps(d)))
    assert m2.slope == m.slope and m2.base_edge == m.base_edge and m2.system == "zen"
    assert m2.se(2.0) == pytest.approx(m.se(2.0))


def test_data_dir_default(monkeypatch):
    monkeypatch.delenv("BJR_DATA_DIR", raising=False)
    assert adv_mod.data_dir().name == "data"
    assert adv_mod.data_dir().parent.name == "backend"


@needs_numba
@pytest.mark.slow
def test_deck_adjustment_against_simulation():
    from bjradar.sim.engine import SimConfig, run_simulation

    for d in (2, 6):
        r = rules(decks=d)
        res = run_simulation(SimConfig(rules=r, rounds=12_000_000, seed=17, workers=4, penetration=0.75))
        se = res.sd_per_round / math.sqrt(res.rounds)
        assert abs(res.ev_per_round - AdvantageModel.analytic(r).base_edge) < 3 * se + 0.0005, d
