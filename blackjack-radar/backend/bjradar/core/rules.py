"""Table rule descriptions.

Rules are never assumed: every field that a provider cannot confirm leaves
``rules_confirmed`` false, and the EV / betting engines refuse to produce a
recommendation for tables with unconfirmed rules.
"""

from __future__ import annotations

import hashlib
import json
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class ShuffleMethod(str, Enum):
    SHOE = "shoe"  # hand-shuffled / batch-shuffled shoe with a cut card
    CSM = "csm"  # continuous shuffling machine
    EVERY_ROUND = "every_round"  # shoe reshuffled after every round
    UNKNOWN = "unknown"


class HoleCardRule(str, Enum):
    PEEK = "peek"  # US: dealer checks for blackjack, player loses only original bet
    ENHC = "enhc"  # European no-hole-card: dealer BJ takes all bets (doubles/splits)
    ENHC_OBO = "enhc_obo"  # no hole card, but only the original bet is lost to a dealer BJ


class SurrenderRule(str, Enum):
    NONE = "none"
    LATE = "late"
    EARLY = "early"


class DoubleRule(str, Enum):
    ANY_TWO = "any2"
    NINE_TO_ELEVEN = "9-11"
    TEN_ELEVEN = "10-11"


class TableRules(BaseModel):
    """Blackjack rule set for a table."""

    decks: int = Field(8, ge=1, le=12)
    dealer_hits_soft17: bool = False
    blackjack_payout: float = Field(1.5, gt=0, description="1.5 for 3:2, 1.2 for 6:5, 1.0 for 1:1")
    double_on: DoubleRule = DoubleRule.ANY_TWO
    double_after_split: bool = True
    #: maximum number of hands a player can split up to (2 = split once, no resplit)
    max_split_hands: int = Field(2, ge=1, le=8)
    resplit_aces: bool = False
    hit_split_aces: bool = False
    surrender: SurrenderRule = SurrenderRule.NONE
    hole_card: HoleCardRule = HoleCardRule.PEEK
    insurance_offered: bool = True
    #: fraction of the shoe dealt before the cut card (0..1), if known
    penetration: Optional[float] = Field(None, ge=0.0, le=1.0)
    shuffle_method: ShuffleMethod = ShuffleMethod.UNKNOWN
    #: whether the rule set was confirmed by an authoritative source / user
    rules_confirmed: bool = False
    #: free-form notes about game-specific variations not modelled above
    variations: list[str] = Field(default_factory=list)
    #: variations that the EV engine cannot model (e.g. side-bet-only, 'free bet', 'infinite')
    unsupported_variations: list[str] = Field(default_factory=list)

    model_config = {"frozen": False, "use_enum_values": False}

    # ------------------------------------------------------------------ helpers
    @property
    def total_cards(self) -> int:
        return self.decks * 52

    @property
    def countable(self) -> bool:
        """Whether count-based analysis is meaningful for this shuffle method."""
        return self.shuffle_method in (ShuffleMethod.SHOE,)

    def strategy_key(self) -> str:
        """Stable key of the fields that affect strategy/EV (excludes penetration & meta)."""
        payload = {
            "decks": self.decks,
            "h17": self.dealer_hits_soft17,
            "bj": round(self.blackjack_payout, 4),
            "dbl": self.double_on.value,
            "das": self.double_after_split,
            "msh": self.max_split_hands,
            "rsa": self.resplit_aces,
            "hsa": self.hit_split_aces,
            "sur": self.surrender.value,
            "hole": self.hole_card.value,
        }
        return hashlib.sha1(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]

    def short_label(self) -> str:
        parts = [f"{self.decks}D", "H17" if self.dealer_hits_soft17 else "S17"]
        parts.append({1.5: "3:2", 1.2: "6:5", 1.0: "1:1"}.get(round(self.blackjack_payout, 2), f"BJ x{self.blackjack_payout}"))
        if self.double_after_split:
            parts.append("DAS")
        if self.double_on is not DoubleRule.ANY_TWO:
            parts.append(f"D{self.double_on.value}")
        if self.surrender is not SurrenderRule.NONE:
            parts.append("LS" if self.surrender is SurrenderRule.LATE else "ES")
        if self.hole_card is HoleCardRule.ENHC:
            parts.append("ENHC")
        elif self.hole_card is HoleCardRule.ENHC_OBO:
            parts.append("ENHC-OBO")
        if self.max_split_hands > 2:
            parts.append(f"SP{self.max_split_hands}")
        if self.resplit_aces:
            parts.append("RSA")
        return " ".join(parts)

    def unsupported_reason(self) -> Optional[str]:
        """Reason why count-based analysis must be disabled, or ``None``."""
        if self.shuffle_method is ShuffleMethod.CSM:
            return "continuous shuffling machine"
        if self.shuffle_method is ShuffleMethod.EVERY_ROUND:
            return "shoe reshuffled after every round"
        if self.unsupported_variations:
            return "unsupported game variation: " + ", ".join(self.unsupported_variations)
        return None
