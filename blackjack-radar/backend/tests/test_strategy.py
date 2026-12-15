"""Tests for the infinite-deck EV calculator and basic-strategy generator."""

from fractions import Fraction
from functools import lru_cache

import pytest

from bjradar.core.rules import DoubleRule, HoleCardRule, SurrenderRule, TableRules
from bjradar.sim.strategy import (
    Action,
    BasicStrategy,
    compute_basic_strategy,
    dealer_probabilities,
    hand_type_hard,
    hand_type_soft,
    infinite_deck_expected_return,
)

UP = ["2", "3", "4", "5", "6", "7", "8", "9", "T", "A"]


def row(s: str) -> list[str]:
    return s.split()


# Standard published 4-8 deck basic strategy, dealer stands on soft 17, DAS, no surrender,
# peek (e.g. Wizard of Odds / Griffin multi-deck chart).
STANDARD_S17_DAS = {
    "hard": {
        **{str(t): row("H H H H H H H H H H") for t in range(5, 9)},
        "9": row("H Dh Dh Dh Dh H H H H H"),
        "10": row("Dh Dh Dh Dh Dh Dh Dh Dh H H"),
        "11": row("Dh Dh Dh Dh Dh Dh Dh Dh Dh H"),
        "12": row("H H S S S H H H H H"),
        **{str(t): row("S S S S S H H H H H") for t in range(13, 17)},
        **{str(t): row("S S S S S S S S S S") for t in range(17, 22)},
    },
    "soft": {
        "A,2": row("H H H Dh Dh H H H H H"),
        "A,3": row("H H H Dh Dh H H H H H"),
        "A,4": row("H H Dh Dh Dh H H H H H"),
        "A,5": row("H H Dh Dh Dh H H H H H"),
        "A,6": row("H Dh Dh Dh Dh H H H H H"),
        "A,7": row("S Ds Ds Ds Ds S S H H H"),
        "A,8": row("S S S S S S S S S S"),
        "A,9": row("S S S S S S S S S S"),
    },
    "pairs": {
        "2,2": row("P P P P P P H H H H"),
        "3,3": row("P P P P P P H H H H"),
        "4,4": row("H H H P P H H H H H"),
        "5,5": row("Dh Dh Dh Dh Dh Dh Dh Dh H H"),
        "6,6": row("P P P P P H H H H H"),
        "7,7": row("P P P P P P H H H H"),
        "8,8": row("P P P P P P P P P P"),
        "9,9": row("P P P P P S P P S S"),
        "T,T": row("S S S S S S S S S S"),
        "A,A": row("P P P P P P P P P P"),
    },
}

# Known, documented differences between the infinite-deck optimum and the 4-8 deck chart.
# Both are composition effects at the margin (the infinite-deck EV gap is tiny):
#  * soft 13 (A,2) vs 5: infinite deck  hit +0.1334 vs double +0.1260 per unit (multi-deck: double)
#  * soft 15 (A,4) vs 4: infinite deck  hit +0.0593 vs double +0.0584 per unit (multi-deck: double)
KNOWN_INFINITE_DECK_DIFFERENCES = {
    ("soft", "A,2", "5"): ("Dh", "H"),
    ("soft", "A,4", "4"): ("Dh", "H"),
}


def rules(**kw) -> TableRules:
    base = dict(decks=8, dealer_hits_soft17=False, double_after_split=True, surrender=SurrenderRule.NONE)
    base.update(kw)
    return TableRules(**base)


def chart_diffs(chart: dict, expected: dict) -> dict:
    diffs = {}
    for kind in ("hard", "soft", "pairs"):
        for name, cells in expected[kind].items():
            got = chart[kind][name]
            for up, exp, g in zip(UP, cells, got):
                if exp != g:
                    diffs[(kind, name, up)] = (exp, g)
    return diffs


@pytest.mark.parametrize("decks", [6, 8])
@pytest.mark.parametrize("max_split", [2, 4])
def test_chart_matches_published_multideck_s17_das(decks, max_split):
    chart = compute_basic_strategy(rules(decks=decks, max_split_hands=max_split)).chart()
    assert chart["upcards"] == UP
    assert chart_diffs(chart, STANDARD_S17_DAS) == KNOWN_INFINITE_DECK_DIFFERENCES


def test_known_differences_are_razor_thin():
    bs = compute_basic_strategy(rules())
    v = bs.values(hand_type_soft(13), 5)
    assert 0 < v[Action.H] - v[Action.D] < 0.01
    v = bs.values(hand_type_soft(15), 4)
    assert 0 < v[Action.H] - v[Action.D] < 0.002


def test_late_surrender_s17():
    chart = compute_basic_strategy(rules(surrender=SurrenderRule.LATE)).chart()
    expected = {("hard", "15", "T"), ("hard", "16", "9"), ("hard", "16", "T"), ("hard", "16", "A")}
    got = {(k, n, UP[i]) for k in ("hard", "soft", "pairs") for n, cells in chart[k].items() for i, c in enumerate(cells) if c.startswith("R")}
    assert got == expected
    assert chart["hard"]["16"][8] == "Rh"


def test_h17_changes():
    s17 = compute_basic_strategy(rules()).chart()
    h17 = compute_basic_strategy(rules(dealer_hits_soft17=True)).chart()
    assert s17["hard"]["11"][9] == "H" and h17["hard"]["11"][9] == "Dh"  # 11 vs A
    assert s17["soft"]["A,7"][0] == "S" and h17["soft"]["A,7"][0] == "Ds"  # A7 vs 2
    assert s17["soft"]["A,8"][4] == "S" and h17["soft"]["A,8"][4] == "Ds"  # A8 vs 6


def test_h17_late_surrender_changes():
    s17 = compute_basic_strategy(rules(surrender=SurrenderRule.LATE)).chart()
    h17 = compute_basic_strategy(rules(surrender=SurrenderRule.LATE, dealer_hits_soft17=True)).chart()
    assert s17["hard"]["15"][9] == "H" and h17["hard"]["15"][9] == "Rh"  # 15 vs A
    assert s17["hard"]["17"][9] == "S" and h17["hard"]["17"][9] == "Rs"  # 17 vs A
    assert s17["pairs"]["8,8"][9] == "P" and h17["pairs"]["8,8"][9] == "Rp"  # 88 vs A


def test_enhc_lose_all_is_cautious_vs_ten_and_ace():
    chart = compute_basic_strategy(rules(hole_card=HoleCardRule.ENHC)).chart()
    assert chart["hard"]["11"][8] == "H"  # no double 11 vs T
    assert chart["hard"]["11"][9] == "H"  # no double 11 vs A
    assert chart["pairs"]["8,8"][8] != "P"
    assert chart["pairs"]["8,8"][9] != "P"
    assert chart["pairs"]["A,A"][9] == "H"  # A,A vs A: hit in ENHC
    assert chart["pairs"]["8,8"][7] == "P"  # still split vs 9


def test_enhc_obo_plays_like_peek():
    peek = compute_basic_strategy(rules()).chart()
    obo = compute_basic_strategy(rules(hole_card=HoleCardRule.ENHC_OBO)).chart()
    for k in ("hard", "soft", "pairs"):
        assert peek[k] == obo[k]
    assert infinite_deck_expected_return(rules(hole_card=HoleCardRule.ENHC_OBO)) == pytest.approx(
        infinite_deck_expected_return(rules()), abs=1e-12
    )


def test_no_das_pair_changes():
    chart = compute_basic_strategy(rules(double_after_split=False)).chart()
    assert chart["pairs"]["2,2"][:6] == row("H H P P P P")
    assert chart["pairs"]["4,4"] == row("H H H H H H H H H H")
    assert chart["pairs"]["6,6"][:5] == row("H P P P P")


def test_early_surrender_chart():
    chart = compute_basic_strategy(rules(surrender=SurrenderRule.EARLY)).chart()
    # classic full early surrender vs ace: hard 5-7, 12-17
    for t in (5, 6, 7, 12, 13, 14, 15, 16, 17):
        assert chart["hard"][str(t)][9].startswith("R"), t
    for t in (14, 15, 16):
        assert chart["hard"][str(t)][8] == "Rh"
    assert chart["pairs"]["8,8"][9] == "Rp"


def test_no_split_rules_show_unsplit_pairs():
    chart = compute_basic_strategy(rules(max_split_hands=1)).chart()
    assert chart["pairs"]["8,8"] == row("S S S S S H H H H H")
    assert chart["pairs"]["A,A"] == row("H H H H H H H H H H")
    assert all("P" not in c for cells in chart["pairs"].values() for c in cells)


def test_restricted_doubling():
    chart = compute_basic_strategy(rules(double_on=DoubleRule.TEN_ELEVEN)).chart()
    assert chart["hard"]["9"] == row("H H H H H H H H H H")
    assert "D" not in "".join("".join(c) for c in chart["soft"].values())
    assert chart["hard"]["10"][0] == "Dh"
    chart = compute_basic_strategy(rules(double_on=DoubleRule.NINE_TO_ELEVEN)).chart()
    assert chart["hard"]["9"][1] == "Dh"
    assert chart["soft"]["A,6"][3] == "H"


# --------------------------------------------------------------------------- decide()
def test_decide_fallbacks():
    bs = compute_basic_strategy(rules())
    kw = dict(can_double=True, can_split=True, can_surrender=False)
    assert bs.decide([6, 5], 6, **kw) is Action.D
    assert bs.decide([6, 5], 6, **{**kw, "can_double": False}) is Action.H  # Dh -> H
    assert bs.decide([1, 7], 4, **kw) is Action.D
    assert bs.decide([1, 7], 4, **{**kw, "can_double": False}) is Action.S  # Ds -> S
    assert bs.decide([3, 2, 6], 6, **kw) is Action.H  # 3-card 11: no double
    assert bs.decide([8, 8], 10, **kw) is Action.P
    assert bs.decide([8, 8], 10, **{**kw, "can_split": False}) is Action.H
    assert bs.decide([10, 10], 6, **kw) is Action.S
    assert bs.decide([10, 1], 6, **kw) is Action.S
    assert bs.decide([10, 6, 5], 10, **kw) is Action.S
    assert bs.decide([10, 6, 6], 10, **kw) is Action.S  # bust totals just stand


def test_decide_surrender_fallbacks():
    bs = compute_basic_strategy(rules(surrender=SurrenderRule.LATE, dealer_hits_soft17=True))
    assert bs.decide([10, 6], 10, can_double=True, can_split=True, can_surrender=True) is Action.R
    assert bs.decide([10, 6], 10, can_double=True, can_split=True, can_surrender=False) is Action.H  # Rh
    assert bs.decide([10, 7], 1, can_double=True, can_split=True, can_surrender=True) is Action.R
    assert bs.decide([10, 7], 1, can_double=True, can_split=True, can_surrender=False) is Action.S  # Rs
    assert bs.decide([8, 8], 1, can_double=True, can_split=True, can_surrender=True) is Action.R
    assert bs.decide([8, 8], 1, can_double=True, can_split=True, can_surrender=False) is Action.P  # Rp
    # no surrender after a split, or on more than two cards
    assert bs.decide([10, 6], 10, can_double=True, can_split=True, can_surrender=True, split_hands=2) is Action.H
    assert bs.decide([10, 4, 2], 10, can_double=False, can_split=False, can_surrender=True) is Action.H


def test_decide_respects_split_limits_and_das():
    bs = compute_basic_strategy(rules(max_split_hands=2))
    kw = dict(can_double=True, can_split=True, can_surrender=False)
    assert bs.decide([8, 8], 6, **kw, split_hands=1) is Action.P
    assert bs.decide([8, 8], 6, **kw, split_hands=2) is Action.S  # limit reached -> hard 16
    assert bs.decide([6, 5], 6, **kw, split_hands=2) is Action.D  # DAS
    no_das = compute_basic_strategy(rules(double_after_split=False))
    assert no_das.decide([6, 5], 6, **kw, split_hands=2) is Action.H
    rsa = compute_basic_strategy(rules(max_split_hands=4, resplit_aces=False))
    assert rsa.decide([1, 1], 6, **kw, split_hands=2) is Action.H  # no resplit aces -> soft 12
    rsa = compute_basic_strategy(rules(max_split_hands=4, resplit_aces=True))
    assert rsa.decide([1, 1], 6, **kw, split_hands=2) is Action.P
    restricted = compute_basic_strategy(rules(double_on=DoubleRule.NINE_TO_ELEVEN))
    assert restricted.decide([1, 6], 4, **kw) is Action.H


def test_decide_validates_input():
    bs = compute_basic_strategy(rules())
    with pytest.raises(ValueError):
        bs.decide([], 5, can_double=True, can_split=True, can_surrender=True)
    with pytest.raises(ValueError):
        bs.decide([11, 2], 5, can_double=True, can_split=True, can_surrender=True)
    with pytest.raises(ValueError):
        bs.decide([2, 2], 0, can_double=True, can_split=True, can_surrender=True)


def test_cached_by_strategy_key():
    a = compute_basic_strategy(rules(penetration=0.7, rules_confirmed=True))
    b = compute_basic_strategy(rules(penetration=0.8))
    assert a is b
    assert isinstance(a, BasicStrategy)
    assert compute_basic_strategy(rules(decks=6)) is not a


def test_kernel_ranking_table_consistent_with_decide():
    bs = compute_basic_strategy(rules(surrender=SurrenderRule.LATE))
    tbl = bs.kernel_ranking_table()
    assert tbl.shape[1:] == (11, 5)
    assert tbl[hand_type_hard(16), 10, 0] == 4  # R first
    assert tbl[hand_type_hard(16), 10, 1] == 0  # then H


# --------------------------------------------------------------------------- dealer / EV
def _exact_dealer_bust(up: int, h17: bool) -> float:
    P = {c: Fraction(4, 13) if c == 10 else Fraction(1, 13) for c in range(1, 11)}

    @lru_cache(None)
    def bust(hard, ace):
        soft = ace and hard + 10 <= 21
        t = hard + 10 if soft else hard
        if t > 21:
            return Fraction(1)
        if t >= 17 and not (t == 17 and soft and h17):
            return Fraction(0)
        return sum(p * bust(hard + c, ace or c == 1) for c, p in P.items())

    total = Fraction(0)
    norm = Fraction(0)
    for hole, p in P.items():
        if {up, hole} == {1, 10}:
            continue
        total += p * bust(up + hole, up == 1 or hole == 1)
        norm += p
    return float(total / norm)


@pytest.mark.parametrize("h17", [False, True])
def test_dealer_distribution_exact(h17):
    probs = dealer_probabilities(rules(dealer_hits_soft17=h17))
    for label, up in zip(UP, [2, 3, 4, 5, 6, 7, 8, 9, 10, 1]):
        d = probs[label]
        assert sum(d["dist"].values()) == pytest.approx(1.0, abs=1e-12)
        assert d["dist"]["bust"] == pytest.approx(_exact_dealer_bust(up, h17), abs=1e-12)
    assert probs["A"]["bj"] == pytest.approx(4 / 13)
    assert probs["T"]["bj"] == pytest.approx(1 / 13)
    assert probs["6"]["bj"] == 0.0
    if not h17:
        assert probs["2"]["dist"]["bust"] == pytest.approx(0.35361, abs=1e-5)
    else:
        s17 = dealer_probabilities(rules())
        assert probs["6"]["dist"]["bust"] > s17["6"]["dist"]["bust"]


def test_expected_return_bands():
    base = infinite_deck_expected_return(rules())
    assert -0.0065 < base < -0.0035
    h17 = infinite_deck_expected_return(rules(dealer_hits_soft17=True))
    assert 0.0015 <= base - h17 <= 0.0030
    six_five = infinite_deck_expected_return(rules(blackjack_payout=1.2))
    assert 0.012 <= base - six_five <= 0.015
    # 6:5 costs exactly 0.3 x P(player BJ) x P(dealer has no BJ) in the infinite deck
    p_bj = 2 * (1 / 13) * (4 / 13)
    assert base - six_five == pytest.approx(0.3 * p_bj * (1 - p_bj), rel=1e-9)
    ls = infinite_deck_expected_return(rules(surrender=SurrenderRule.LATE))
    assert 0.0003 <= ls - base <= 0.0012
    enhc = infinite_deck_expected_return(rules(hole_card=HoleCardRule.ENHC))
    assert enhc < base
    es = infinite_deck_expected_return(rules(surrender=SurrenderRule.EARLY))
    assert es > ls
    assert infinite_deck_expected_return(rules(max_split_hands=4)) > base
    assert infinite_deck_expected_return(rules(max_split_hands=4, resplit_aces=True)) > infinite_deck_expected_return(
        rules(max_split_hands=4)
    )
    assert infinite_deck_expected_return(rules(double_after_split=False)) < base
    assert infinite_deck_expected_return(rules(double_on=DoubleRule.TEN_ELEVEN)) < base
    assert infinite_deck_expected_return(rules(hit_split_aces=True)) > base


def test_chart_payload_shape():
    chart = compute_basic_strategy(rules()).chart()
    assert set(chart["hard"]) == {str(t) for t in range(5, 22)}
    assert list(chart["soft"]) == [f"A,{x}" for x in range(2, 10)]
    assert len(chart["pairs"]) == 10
    assert chart["rules"] == "8D S17 3:2 DAS"
    assert chart["expected_return"] == pytest.approx(infinite_deck_expected_return(rules()))
    assert "Dh" in chart["legend"]
