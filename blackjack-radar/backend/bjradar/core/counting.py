"""Card-counting systems and true-count arithmetic.

Hi-Lo is the default. Other systems are registered so that per-table trackers
can be configured with them; their tags are taken from the published systems
(Thorp / Uston / Snyder / Wong / Humble). Level-2 systems are normalised per
*deck* (not per half-deck) so that true counts are comparable.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum

from .cards import CARDS_PER_DECK, RANK_TO_INDEX, normalize_rank


@dataclass(frozen=True)
class CountingSystem:
    key: str
    name: str
    #: tag per value index (1 = ace ... 10 = ten-valued)
    tags: dict[int, float]
    balanced: bool = True
    level: int = 1
    #: for unbalanced systems: initial running count per extra deck (KO: -4)
    irc_per_extra_deck: float = 0.0
    description: str = ""
    #: whether converting running count to a "true count" is meaningful
    true_count_supported: bool = True
    #: Typical betting correlation (informational)
    betting_correlation: float | None = None
    #: Ace side-count note
    notes: str = ""

    def tag(self, rank: str) -> float:
        return self.tags[RANK_TO_INDEX[normalize_rank(rank)]]

    def initial_running_count(self, decks: int) -> float:
        if self.balanced:
            return 0.0
        return self.irc_per_extra_deck * (decks - 1)

    def full_deck_sum(self) -> float:
        """Sum of tags over one full 52-card deck (0 for balanced systems)."""
        return sum(t * (16 if i == 10 else 4) for i, t in self.tags.items())


def _tags(a, t2, t3, t4, t5, t6, t7, t8, t9, t10) -> dict[int, float]:
    return {1: a, 2: t2, 3: t3, 4: t4, 5: t5, 6: t6, 7: t7, 8: t8, 9: t9, 10: t10}


HI_LO = CountingSystem(
    key="hilo",
    name="Hi-Lo",
    tags=_tags(-1, 1, 1, 1, 1, 1, 0, 0, 0, -1),
    description="2-6 = +1, 7-9 = 0, T-A = -1. Balanced level-1 system (default).",
    betting_correlation=0.97,
)

KO = CountingSystem(
    key="ko",
    name="Knock-Out (KO)",
    tags=_tags(-1, 1, 1, 1, 1, 1, 1, 0, 0, -1),
    balanced=False,
    irc_per_extra_deck=-4.0,
    description="Unbalanced: 2-7 = +1, 8-9 = 0, T-A = -1. IRC = -4 x (decks - 1).",
    true_count_supported=False,
    betting_correlation=0.98,
    notes="Unbalanced; designed to be used with the running count only. The 'true count' "
    "column shows the running count relative to the pivot normalised per deck for comparison.",
)

HI_OPT_I = CountingSystem(
    key="hiopt1",
    name="Hi-Opt I",
    tags=_tags(0, 0, 1, 1, 1, 1, 0, 0, 0, -1),
    description="3-6 = +1, T = -1, A/2/7-9 = 0. Ace side count recommended.",
    betting_correlation=0.88,
)

HI_OPT_II = CountingSystem(
    key="hiopt2",
    name="Hi-Opt II",
    tags=_tags(0, 1, 1, 2, 2, 1, 1, 0, 0, -2),
    level=2,
    description="2,3,6,7 = +1; 4,5 = +2; T = -2; A,8,9 = 0. Ace side count recommended.",
    betting_correlation=0.91,
)

OMEGA_II = CountingSystem(
    key="omega2",
    name="Omega II",
    tags=_tags(0, 1, 1, 2, 2, 2, 1, 0, -1, -2),
    level=2,
    description="2,3,7 = +1; 4,5,6 = +2; 9 = -1; T = -2; A,8 = 0.",
    betting_correlation=0.92,
)

ZEN = CountingSystem(
    key="zen",
    name="Zen Count",
    tags=_tags(-1, 1, 1, 2, 2, 2, 1, 0, 0, -2),
    level=2,
    description="2,3,7 = +1; 4,5,6 = +2; 8,9 = 0; T = -2; A = -1.",
    betting_correlation=0.96,
)

WONG_HALVES = CountingSystem(
    key="halves",
    name="Wong Halves",
    tags=_tags(-1, 0.5, 1, 1, 1.5, 1, 0.5, 0, -0.5, -1),
    level=3,
    description="2,7 = +0.5; 3,4,6 = +1; 5 = +1.5; 9 = -0.5; T,A = -1.",
    betting_correlation=0.99,
)

SYSTEMS: dict[str, CountingSystem] = {
    s.key: s for s in (HI_LO, KO, HI_OPT_I, HI_OPT_II, OMEGA_II, ZEN, WONG_HALVES)
}


def get_system(key: str) -> CountingSystem:
    try:
        return SYSTEMS[key.lower()]
    except KeyError as exc:
        raise KeyError(f"unknown counting system {key!r}; available: {sorted(SYSTEMS)}") from exc


class TrueCountRounding(str, Enum):
    """How the raw true count is rounded for display / betting decisions."""

    EXACT = "exact"  # no rounding
    TRUNCATE = "truncate"  # toward zero (common practice)
    FLOOR = "floor"  # toward -infinity (conservative for betting)
    NEAREST = "nearest"  # round half away from zero
    HALF = "half"  # nearest 0.5


class DeckEstimation(str, Enum):
    """How the remaining decks are estimated from the remaining card count."""

    EXACT = "exact"  # cards / 52
    HALF_DECK = "half_deck"  # nearest half deck (typical discard-tray estimate)
    FULL_DECK = "full_deck"  # nearest full deck


def round_true_count(value: float, method: TrueCountRounding | str) -> float:
    method = TrueCountRounding(method)
    if method is TrueCountRounding.EXACT:
        return value
    if method is TrueCountRounding.TRUNCATE:
        return float(math.trunc(value))
    if method is TrueCountRounding.FLOOR:
        return float(math.floor(value))
    if method is TrueCountRounding.NEAREST:
        return float(math.copysign(math.floor(abs(value) + 0.5), value))
    if method is TrueCountRounding.HALF:
        return float(math.copysign(math.floor(abs(value) * 2 + 0.5) / 2, value))
    raise ValueError(method)  # pragma: no cover


#: Lower bound on remaining decks used to avoid dividing by ~zero at the very
#: end of a shoe.
MIN_DECKS_REMAINING = 0.25


def estimate_decks_remaining(cards_remaining: float, method: DeckEstimation | str = DeckEstimation.EXACT) -> float:
    """Decks remaining = estimated physically undealt cards / 52 (optionally rounded)."""
    method = DeckEstimation(method)
    decks = max(cards_remaining, 0) / CARDS_PER_DECK
    # Rounded estimates round halves *up* (Python's round() would round half to even) and
    # never go below their own resolution: rounding 26 cards down to 0 decks (then clamped to
    # 0.25) would quadruple the true count.
    if method is DeckEstimation.HALF_DECK:
        return max(math.floor(decks * 2 + 0.5) / 2, 0.5)
    if method is DeckEstimation.FULL_DECK:
        return max(float(math.floor(decks + 0.5)), 1.0)
    return max(decks, MIN_DECKS_REMAINING)


def true_count(
    running_count: float,
    decks_remaining: float,
    rounding: TrueCountRounding | str = TrueCountRounding.EXACT,
    *,
    system: CountingSystem | None = None,
    initial_decks: int | None = None,
) -> float:
    """True count = running count / decks remaining.

    For unbalanced systems (KO) the running count is first converted to a
    balanced-equivalent by removing the expected drift
    (``full_deck_sum x decks_dealt`` plus the IRC), so the value is comparable
    to a balanced true count. This is reported for information only.
    """
    if decks_remaining <= 0:
        raise ValueError("decks_remaining must be positive")
    rc = running_count
    if system is not None and not system.balanced:
        if initial_decks is None:
            raise ValueError("initial_decks is required for unbalanced systems")
        decks_dealt = max(initial_decks - decks_remaining, 0.0)
        rc = running_count - system.initial_running_count(initial_decks) - system.full_deck_sum() * decks_dealt
    return round_true_count(rc / decks_remaining, rounding)


@dataclass
class CountConfig:
    """Per-table counting configuration."""

    system: str = "hilo"
    rounding: TrueCountRounding = TrueCountRounding.EXACT
    deck_estimation: DeckEstimation = DeckEstimation.EXACT
    #: cards below this recognition confidence are treated as *missed*
    min_card_confidence: float = 0.60
    #: cards below this confidence are counted but flagged as uncertain
    flag_card_confidence: float = 0.90
    #: combined shuffle-evidence confidence needed to confirm a new shoe
    shuffle_confirm_threshold: float = 0.95
    #: consecutive shoes of <= 1 round before a table is classed as reshuffle-every-hand
    reshuffle_detection_shoes: int = 3
    extra: dict = field(default_factory=dict)
