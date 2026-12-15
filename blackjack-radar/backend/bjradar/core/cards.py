"""Card primitives.

Ranks are stored as single-character strings: ``2``-``9``, ``T``, ``J``, ``Q``,
``K``, ``A``. For blackjack play and counting, ranks collapse to a *value
index* 1..10 where 1 is the ace and 10 covers every ten-valued card.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

RANKS: tuple[str, ...] = ("2", "3", "4", "5", "6", "7", "8", "9", "T", "J", "Q", "K", "A")
SUITS: tuple[str, ...] = ("s", "h", "d", "c")

_RANK_ALIASES = {
    "10": "T",
    "t": "T",
    "j": "J",
    "q": "Q",
    "k": "K",
    "a": "A",
    "ace": "A",
    "king": "K",
    "queen": "Q",
    "jack": "J",
    "ten": "T",
    "1": "A",  # some feeds encode the ace as 1
    "11": "J",
    "12": "Q",
    "13": "K",
    "14": "A",
}

#: Value index (1..10) used by the simulator and counting systems.
RANK_TO_INDEX: dict[str, int] = {
    "A": 1,
    "2": 2,
    "3": 3,
    "4": 4,
    "5": 5,
    "6": 6,
    "7": 7,
    "8": 8,
    "9": 9,
    "T": 10,
    "J": 10,
    "Q": 10,
    "K": 10,
}

#: Canonical rank used for each value index (for composition displays).
INDEX_TO_RANK: dict[int, str] = {1: "A", 2: "2", 3: "3", 4: "4", 5: "5", 6: "6", 7: "7", 8: "8", 9: "9", 10: "T"}

#: Number of cards of each value index in one 52-card deck.
CARDS_PER_DECK_BY_INDEX: dict[int, int] = {i: (16 if i == 10 else 4) for i in range(1, 11)}

CARDS_PER_DECK = 52


class InvalidCardError(ValueError):
    """Raised when a card or rank string cannot be parsed."""


def normalize_rank(value: str | int) -> str:
    """Return the canonical rank character for ``value``.

    Accepts ``"10"``, ``"T"``, ``"t"``, ``"Ace"``, ``11`` (jack) etc.
    """
    if isinstance(value, int):
        value = str(value)
    raw = value.strip()
    if not raw:
        raise InvalidCardError("empty rank")
    if raw.upper() in RANKS:
        return raw.upper()
    alias = _RANK_ALIASES.get(raw.lower())
    if alias is None:
        raise InvalidCardError(f"unknown rank: {value!r}")
    return alias


def rank_index(rank: str) -> int:
    """Value index 1..10 (ace = 1) for a canonical or aliased rank."""
    return RANK_TO_INDEX[normalize_rank(rank)]


@dataclass(frozen=True, slots=True)
class Card:
    rank: str
    suit: Optional[str] = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "rank", normalize_rank(self.rank))
        if self.suit is not None:
            s = self.suit.lower()[:1]
            if s not in SUITS:
                raise InvalidCardError(f"unknown suit: {self.suit!r}")
            object.__setattr__(self, "suit", s)

    @property
    def index(self) -> int:
        return RANK_TO_INDEX[self.rank]

    @property
    def blackjack_value(self) -> int:
        """Hard value (ace counts 1)."""
        return self.index

    def __str__(self) -> str:  # pragma: no cover - trivial
        return f"{self.rank}{self.suit or ''}"


def parse_card(text: str) -> Card:
    """Parse ``"Ah"``, ``"10d"``, ``"T"``, ``"K"`` or ``"qs"`` into a :class:`Card`."""
    t = text.strip()
    if not t:
        raise InvalidCardError("empty card")
    if len(t) >= 2 and t[-1].lower() in SUITS and not t.lower() in ("a", "k", "q", "j", "t"):
        rank_part, suit = t[:-1], t[-1]
        # "As" -> rank "A", suit "s"; but avoid treating "10" as rank "1" suit "0"
        try:
            return Card(normalize_rank(rank_part), suit)
        except InvalidCardError:
            pass
    return Card(normalize_rank(t))


def hand_total(ranks: list[str]) -> tuple[int, bool]:
    """Return ``(best_total, is_soft)`` for a list of ranks."""
    total = 0
    aces = 0
    for r in ranks:
        idx = rank_index(r)
        total += idx
        if idx == 1:
            aces += 1
    soft = False
    if aces and total + 10 <= 21:
        total += 10
        soft = True
    return total, soft
