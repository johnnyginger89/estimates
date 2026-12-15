import math

import pytest

from bjradar.core.cards import Card, hand_total, normalize_rank, parse_card, rank_index
from bjradar.core.counting import (
    HI_LO,
    KO,
    SYSTEMS,
    DeckEstimation,
    TrueCountRounding,
    estimate_decks_remaining,
    get_system,
    round_true_count,
    true_count,
)


@pytest.mark.parametrize("rank,tag", [("2", 1), ("3", 1), ("4", 1), ("5", 1), ("6", 1), ("7", 0), ("8", 0), ("9", 0),
                                      ("T", -1), ("10", -1), ("J", -1), ("Q", -1), ("K", -1), ("A", -1)])
def test_hilo_values(rank, tag):
    assert HI_LO.tag(rank) == tag


def test_balanced_systems_sum_to_zero_over_a_deck():
    for key, system in SYSTEMS.items():
        if system.balanced:
            assert system.full_deck_sum() == pytest.approx(0.0), key
    assert KO.full_deck_sum() == 4
    assert KO.initial_running_count(6) == -20


def test_running_count_is_sum_of_tags():
    cards = ["2", "3", "K", "A", "7", "5", "6", "Q", "9", "4"]
    assert sum(HI_LO.tag(c) for c in cards) == 2


def test_true_count_formula_and_rounding():
    assert true_count(6, 3.0) == 2.0
    assert true_count(-5, 2.0) == -2.5
    assert true_count(-5, 2.0, TrueCountRounding.TRUNCATE) == -2.0
    assert true_count(-5, 2.0, TrueCountRounding.FLOOR) == -3.0
    assert true_count(5, 2.0, TrueCountRounding.NEAREST) == 3.0
    assert true_count(-5, 2.0, TrueCountRounding.NEAREST) == -3.0
    assert round_true_count(2.3, TrueCountRounding.HALF) == 2.5
    assert round_true_count(2.2, TrueCountRounding.HALF) == 2.0
    with pytest.raises(ValueError):
        true_count(1, 0)


def test_decks_remaining_estimation():
    assert estimate_decks_remaining(156) == 3.0
    assert estimate_decks_remaining(130, DeckEstimation.HALF_DECK) == 2.5
    assert estimate_decks_remaining(140, DeckEstimation.FULL_DECK) == 3.0
    # never divides by ~0 at the end of a shoe
    assert estimate_decks_remaining(0) == 0.25


def test_ko_true_count_equivalent_is_zero_for_neutral_deck():
    # after one neutral deck dealt from a 6-deck shoe, KO RC = IRC + 4
    rc = KO.initial_running_count(6) + 4
    assert true_count(rc, 5.0, system=KO, initial_decks=6) == pytest.approx(0.0)


def test_card_parsing():
    assert parse_card("10h") == Card("T", "h")
    assert parse_card("As").rank == "A"
    assert parse_card("k").rank == "K"
    assert normalize_rank(1) == "A"
    assert rank_index("Q") == 10
    assert hand_total(["A", "6"]) == (17, True)
    assert hand_total(["A", "6", "K"]) == (17, False)
    with pytest.raises(ValueError):
        parse_card("Z")


def test_get_system():
    assert get_system("HILO") is HI_LO
    with pytest.raises(KeyError):
        get_system("nope")
