"""Infinite-deck expected values and basic strategy for an exact :class:`TableRules`.

Mathematics
-----------
*Card distribution.* The infinite-deck approximation draws every card
independently with ``p(A..9) = 1/13`` and ``p(ten-valued) = 4/13``. Under it
the dealer's hole card is independent of the player's cards, so all EVs below
are exact for the infinite shoe (finite-shoe effects are corrected elsewhere,
see :mod:`bjradar.ev.advantage`).

*Dealer.* For each upcard ``u`` we compute the probability of a dealer
blackjack ``P(BJ|u)`` (``4/13`` for an ace, ``1/13`` for a ten, else 0) and the
distribution of the dealer's final total (17, 18, 19, 20, 21, bust)
*conditional on the dealer not having blackjack*: the hole card is drawn from
the distribution with the blackjack-making rank removed (renormalised), and
the dealer then draws to 17, hitting soft 17 when ``dealer_hits_soft17``.

*Player, conditional on no dealer blackjack (``EV_cond``).*

* stand: ``P(win) - P(lose)`` against the conditional dealer distribution;
* hit: ``sum_c p(c) * max(stand, hit)(hand + c)``, recursive over hard/soft states;
* double: ``2 * sum_c p(c) * stand(hand + c)`` (two-card hands allowed by
  ``DoubleRule``; restricted doubling applies to *hard* totals only);
* surrender: ``-0.5``;
* split: see :func:`_split_value`. Each split hand receives one card and is then
  played optimally (doubling only with DAS; split aces receive exactly one card
  unless ``hit_split_aces``, in which case they may hit but never double; an
  ace + ten after a split is 21, not a blackjack).

*Resplits (approximation).* Splitting up to ``max_split_hands`` is evaluated
with the exact infinite-deck branching process under the policy "always
resplit when allowed": a pending split hand draws a pair card with probability
``q = p(c)``; if the hand limit is not reached it is resplit (one more pending
hand), otherwise it is played as the two-card pair (no further split). The
only approximation is that the resplit decision itself is not optimised
separately (resplitting a pair that is worth splitting is optimal in all
practical cases) and that an ENHC/lose-all player does not adapt the resplit
decision to the extra money at risk. Exactly the same policy is used by the
Monte-Carlo engine, so simulator and calculator agree.

*Combining with dealer blackjack.* With ``P = P(BJ|u)`` every action's value is
``EV_action = P * L_action + (1 - P) * EV_cond(action)`` where ``L`` is what the
player loses to a dealer blackjack:

* PEEK: the dealer checks before the player acts, so only the original bet is
  lost: ``L = -1`` for every action (decisions therefore depend on ``EV_cond``
  only). Early surrender happens before the peek: ``L = -0.5``.
* ENHC (lose all): ``L = -1`` stand/hit, ``-2`` double, ``-E[total bets]`` for a
  split (all split and double bets are lost), late surrender is not honoured
  against a blackjack (``L = -1``), early surrender ``L = -0.5``. Inside a split
  each hand maximises ``EV_cond - lambda * wager`` with
  ``lambda = P / (1 - P)``, which is the exact infinite-deck objective.
* ENHC_OBO: only the original bet is lost: ``L = -1`` for every action
  (``-0.5`` early surrender).

A player blackjack pays ``blackjack_payout`` and pushes a dealer blackjack.
Insurance is never taken. :func:`infinite_deck_expected_return` averages the
best allowed action over all upcards and two-card starting hands.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from enum import Enum
from functools import lru_cache
from typing import Optional

from bjradar.core.rules import DoubleRule, HoleCardRule, SurrenderRule, TableRules

__all__ = [
    "Action",
    "BasicStrategy",
    "compute_basic_strategy",
    "infinite_deck_expected_return",
    "dealer_probabilities",
    "CARD_PROB",
    "UPCARDS",
]

#: Infinite-deck probability of each value index (1 = ace, 10 = ten-valued).
CARD_PROB: dict[int, float] = {c: (4.0 / 13.0 if c == 10 else 1.0 / 13.0) for c in range(1, 11)}
#: Upcards in display order.
UPCARDS: tuple[int, ...] = (2, 3, 4, 5, 6, 7, 8, 9, 10, 1)
_UP_LABEL = {1: "A", 10: "T"}


class Action(str, Enum):
    """Player action."""

    H = "H"  # hit
    S = "S"  # stand
    D = "D"  # double
    P = "P"  # split
    R = "R"  # surrender


#: Integer action codes shared with the Monte-Carlo kernel.
ACTION_CODE: dict[Action, int] = {Action.H: 0, Action.S: 1, Action.D: 2, Action.P: 3, Action.R: 4}
CODE_ACTION: dict[int, Action] = {v: k for k, v in ACTION_CODE.items()}

# Hand-type indices shared with the kernel: hard t -> t, soft t -> 22 + t,
# pair of value c when the player currently holds k hands -> 44 + (k-1)*10 + (c-1).
SOFT_BASE = 22
PAIR_BASE = 44
MAX_HANDS = 8
N_TYPES = PAIR_BASE + (MAX_HANDS - 1) * 10


def hand_type_hard(total: int) -> int:
    return total


def hand_type_soft(total: int) -> int:
    return SOFT_BASE + total


def hand_type_pair(card: int, hands: int) -> int:
    return PAIR_BASE + (hands - 1) * 10 + (card - 1)


def _label(c: int) -> str:
    return _UP_LABEL.get(c, str(c))


# --------------------------------------------------------------------------- dealer
def _dealer_final(hard: int, ace: bool, h17: bool, memo: dict) -> tuple[float, ...]:
    """Distribution of the dealer's final total from a (hard, has_ace) state.

    Returns probabilities for (17, 18, 19, 20, 21, bust).
    """
    key = (hard, ace)
    if key in memo:
        return memo[key]
    soft = ace and hard + 10 <= 21
    total = hard + 10 if soft else hard
    out = [0.0] * 6
    if total > 21:
        out[5] = 1.0
    elif total >= 17 and not (total == 17 and soft and h17):
        out[total - 17] = 1.0
    else:
        for c, p in CARD_PROB.items():
            sub = _dealer_final(hard + c, ace or c == 1, h17, memo)
            for i in range(6):
                out[i] += p * sub[i]
    res = tuple(out)
    memo[key] = res
    return res


def _dealer_bj_prob(up: int) -> float:
    if up == 1:
        return CARD_PROB[10]
    if up == 10:
        return CARD_PROB[1]
    return 0.0


@lru_cache(maxsize=4)
def _dealer_table(h17: bool) -> dict[int, tuple[float, tuple[float, ...]]]:
    """``{up: (P(BJ), conditional final distribution)}``."""
    memo: dict = {}
    table: dict[int, tuple[float, tuple[float, ...]]] = {}
    for up in range(1, 11):
        pbj = _dealer_bj_prob(up)
        dist = [0.0] * 6
        for hole, p in CARD_PROB.items():
            if (up == 1 and hole == 10) or (up == 10 and hole == 1):
                continue  # blackjack: excluded from the conditional distribution
            sub = _dealer_final(up + hole, up == 1 or hole == 1, h17, memo)
            for i in range(6):
                dist[i] += p * sub[i]
        norm = 1.0 - pbj
        table[up] = (pbj, tuple(x / norm for x in dist))
    return table


def dealer_probabilities(rules: TableRules) -> dict[str, dict]:
    """Dealer blackjack probability and conditional final-total distribution per upcard.

    Keys are upcard labels (``"2".."9", "T", "A"``); values contain ``bj`` and
    ``dist`` (``{"17": .., "18": .., "19": .., "20": .., "21": .., "bust": ..}``,
    conditional on no dealer blackjack).
    """
    out: dict[str, dict] = {}
    for up, (pbj, dist) in _dealer_table(rules.dealer_hits_soft17).items():
        names = ["17", "18", "19", "20", "21", "bust"]
        out[_label(up)] = {"bj": pbj, "dist": dict(zip(names, dist))}
    return out


# --------------------------------------------------------------------------- player EVs
def _best_total(hard: int, ace: bool) -> tuple[int, bool]:
    if ace and hard + 10 <= 21:
        return hard + 10, True
    return hard, False


def _stand_ev(total: int, dist: tuple[float, ...]) -> float:
    if total > 21:
        return -1.0
    bust = dist[5]
    if total < 17:
        return bust - (1.0 - bust)
    idx = total - 17
    win = bust + sum(dist[:idx])
    lose = sum(dist[idx + 1 : 5])
    return win - lose


class _UpcardEV:
    """Conditional (no dealer BJ) EVs for one upcard."""

    def __init__(self, dist: tuple[float, ...]) -> None:
        self.dist = dist
        self._hs: dict[tuple[int, bool], float] = {}
        self._stand: dict[int, float] = {}

    def stand(self, hard: int, ace: bool) -> float:
        total, _ = _best_total(hard, ace)
        if total not in self._stand:
            self._stand[total] = _stand_ev(total, self.dist)
        return self._stand[total]

    def best_hs(self, hard: int, ace: bool) -> float:
        """max(stand, hit) for a hand state (hard sum, holds an ace)."""
        if hard > 21:
            return -1.0
        key = (hard, ace)
        if key in self._hs:
            return self._hs[key]
        s = self.stand(hard, ace)
        total, _ = _best_total(hard, ace)
        v = s if total >= 21 else max(s, self.hit(hard, ace))
        self._hs[key] = v
        return v

    def hit(self, hard: int, ace: bool) -> float:
        ev = 0.0
        for c, p in CARD_PROB.items():
            nh = hard + c
            ev += p * (-1.0 if nh > 21 else self.best_hs(nh, ace or c == 1))
        return ev

    def double(self, hard: int, ace: bool) -> float:
        ev = 0.0
        for c, p in CARD_PROB.items():
            nh = hard + c
            ev += p * (-1.0 if nh > 21 else self.stand(nh, ace or c == 1))
        return 2.0 * ev


def _double_allowed(rule: DoubleRule, hard: int, ace: bool) -> bool:
    """Whether a two-card hand may be doubled (restricted doubling: hard totals only)."""
    if rule is DoubleRule.ANY_TWO:
        return True
    total, soft = _best_total(hard, ace)
    if soft:
        return False
    if rule is DoubleRule.NINE_TO_ELEVEN:
        return total in (9, 10, 11)
    return total in (10, 11)


def _split_hand_value(
    ev: _UpcardEV, rules: TableRules, card: int, second: int, lam: float
) -> tuple[float, float]:
    """(penalised value, expected wager) of one post-split two-card hand ``card, second``.

    The penalised value is ``EV_cond - lam * wager`` maximised over the allowed
    actions (no surrender, no further split here).
    """
    hard = card + second
    ace = card == 1 or second == 1
    if card == 1 and not rules.hit_split_aces:
        return ev.stand(hard, ace) - lam, 1.0
    options: list[tuple[float, float]] = [(ev.stand(hard, ace) - lam, 1.0)]
    total, _ = _best_total(hard, ace)
    if total < 21:
        options.append((ev.hit(hard, ace) - lam, 1.0))
        if card != 1 and rules.double_after_split and _double_allowed(rules.double_on, hard, ace):
            options.append((ev.double(hard, ace) - 2.0 * lam, 2.0))
    return max(options, key=lambda o: o[0])


def _split_value(ev: _UpcardEV, rules: TableRules, card: int, hands_before: int, lam: float) -> tuple[float, float]:
    """Penalised EV_cond and expected total wager of splitting a pair of ``card``.

    ``hands_before`` is the number of hands the player holds before this split
    (1 for the initial pair). See the module docstring for the branching model.
    """
    limit = rules.max_split_hands
    q = CARD_PROB[card]
    can_resplit = card != 1 or rules.resplit_aces
    v_np = 0.0
    w_np = 0.0
    for x, p in CARD_PROB.items():
        if x == card:
            continue
        v, w = _split_hand_value(ev, rules, card, x, lam)
        v_np += p * v
        w_np += p * w
    v_np /= 1.0 - q
    w_np /= 1.0 - q
    v_p, w_p = _split_hand_value(ev, rules, card, card, lam)

    memo: dict[tuple[int, int], tuple[float, float]] = {}

    def f(total: int, pending: int) -> tuple[float, float]:
        if pending == 0:
            return 0.0, 0.0
        key = (total, pending)
        if key in memo:
            return memo[key]
        nv, nw = f(total, pending - 1)
        val = (1.0 - q) * (v_np + nv)
        wag = (1.0 - q) * (w_np + nw)
        if can_resplit and total < limit:
            rv, rw = f(total + 1, pending + 1)
        else:
            rv, rw = v_p + nv, w_p + nw
        val += q * rv
        wag += q * rw
        memo[key] = (val, wag)
        return val, wag

    return f(hands_before + 1, 2)


# --------------------------------------------------------------------------- strategy tables
@dataclass
class _Cell:
    """Combined action values for one (hand type, upcard) cell."""

    values: dict[Action, float]
    ranking: list[Action] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.ranking = sorted(self.values, key=lambda a: self.values[a], reverse=True)


def _combined(rules: TableRules, pbj: float, action: Action, ev_cond: float, split_wager: float = 0.0) -> float:
    """Value including dealer-blackjack outcomes: ``P * L + (1 - P) * EV_cond``."""
    hole = rules.hole_card
    if action is Action.R:
        if rules.surrender is SurrenderRule.EARLY:
            return -0.5
        # late surrender is never honoured against a blackjack
        return pbj * -1.0 + (1.0 - pbj) * -0.5
    if hole is HoleCardRule.ENHC:
        if action is Action.D:
            loss = -2.0
        elif action is Action.P:
            loss = -split_wager
        else:
            loss = -1.0
    else:  # PEEK and ENHC_OBO: only the original bet is lost
        loss = -1.0
    return pbj * loss + (1.0 - pbj) * ev_cond


class BasicStrategy:
    """Basic strategy derived from the infinite-deck EVs for one rule set.

    Cells are stored as action rankings (best first) of *combined* values, so
    :meth:`decide` can fall back to the next best permitted action (e.g. ``Ds``
    -> stand when doubling is not allowed).
    """

    def __init__(self, rules: TableRules, cells: dict[tuple[int, int], _Cell], expected_return: float) -> None:
        self.rules = rules.model_copy(deep=True)
        self._cells = cells
        self.expected_return = expected_return
        self.key = rules.strategy_key()

    # ------------------------------------------------------------- queries
    def cell(self, hand_type: int, up: int) -> _Cell:
        return self._cells[(hand_type, up)]

    def ranking(self, hand_type: int, up: int) -> list[Action]:
        cell = self._cells.get((hand_type, up))
        return list(cell.ranking) if cell else [Action.S]

    def values(self, hand_type: int, up: int) -> dict[Action, float]:
        return dict(self._cells[(hand_type, up)].values)

    def can_split_now(self, card: int, split_hands: int) -> bool:
        """Whether the rules permit splitting a pair of ``card`` when holding ``split_hands`` hands."""
        if split_hands >= self.rules.max_split_hands:
            return False
        if card == 1 and split_hands > 1 and not self.rules.resplit_aces:
            return False
        return True

    def decide(
        self,
        cards: list[int],
        dealer_up: int,
        *,
        can_double: bool,
        can_split: bool,
        can_surrender: bool,
        split_hands: int = 1,
    ) -> Action:
        """Best permitted action for a hand.

        ``cards`` are value indices 1..10 (ace = 1); ``split_hands`` is the number
        of hands the player currently holds (> 1 means this is a post-split hand).
        The caller's permission flags are combined with the rules (DoubleRule,
        DAS, split limits / RSA, surrender availability): an action is only
        returned when both allow it. Split aces without ``hit_split_aces`` take
        exactly one card and involve no decision, so callers should not ask.
        """
        if not cards:
            raise ValueError("cards must not be empty")
        if not 1 <= dealer_up <= 10 or any(not 1 <= c <= 10 for c in cards):
            raise ValueError("card values must be 1..10 (ace = 1)")
        hard = sum(cards)
        ace = 1 in cards
        total, soft = _best_total(hard, ace)
        if total >= 21:
            return Action.S
        two = len(cards) == 2
        post_split = split_hands > 1
        allowed = {Action.H, Action.S}
        if (
            can_double
            and two
            and _double_allowed(self.rules.double_on, hard, ace)
            and (not post_split or self.rules.double_after_split)
        ):
            allowed.add(Action.D)
        if can_surrender and two and not post_split and self.rules.surrender is not SurrenderRule.NONE:
            allowed.add(Action.R)
        is_pair = two and cards[0] == cards[1]
        if is_pair and can_split and self.can_split_now(cards[0], split_hands):
            allowed.add(Action.P)
            htype = hand_type_pair(cards[0], split_hands)
        elif soft:
            htype = hand_type_soft(total)
        else:
            htype = hand_type_hard(total)
        for a in self.ranking(htype, dealer_up):
            if a in allowed:
                return a
        return Action.S  # pragma: no cover - H/S are always allowed

    # ------------------------------------------------------------- display
    def _code(self, htype: int, up: int, *, pair: bool) -> str:
        rk = self.ranking(htype, up)
        top = rk[0]
        if top is Action.D:
            nxt = next(a for a in rk if a in (Action.H, Action.S))
            return "D" + nxt.value.lower()
        if top is Action.R:
            fallbacks = (Action.H, Action.S, Action.P) if pair else (Action.H, Action.S)
            nxt = next(a for a in rk if a in fallbacks)
            return "R" + nxt.value.lower()
        return top.value

    def chart(self) -> dict:
        """Display grids: ``hard`` (5..21), ``soft`` (A,2..A,9), ``pairs`` (2,2..A,A).

        Codes: ``H`` hit, ``S`` stand, ``P`` split, ``Dh``/``Ds`` double else
        hit/stand, ``Rh``/``Rs``/``Rp`` surrender else hit/stand/split.
        """
        ups = [_label(u) for u in UPCARDS]
        hard = {str(t): [self._code(hand_type_hard(t), u, pair=False) for u in UPCARDS] for t in range(5, 22)}
        soft = {f"A,{x}": [self._code(hand_type_soft(11 + x), u, pair=False) for u in UPCARDS] for x in range(2, 10)}
        pairs: dict[str, list[str]] = {}
        for c in (2, 3, 4, 5, 6, 7, 8, 9, 10, 1):
            lbl = _label(c)
            if self.rules.max_split_hands >= 2:
                pairs[f"{lbl},{lbl}"] = [self._code(hand_type_pair(c, 1), u, pair=True) for u in UPCARDS]
            else:
                ht = hand_type_soft(12) if c == 1 else hand_type_hard(2 * c)
                pairs[f"{lbl},{lbl}"] = [self._code(ht, u, pair=False) for u in UPCARDS]
        return {
            "rules": self.rules.short_label(),
            "strategy_key": self.key,
            "upcards": ups,
            "hard": hard,
            "soft": soft,
            "pairs": pairs,
            "expected_return": self.expected_return,
            "legend": {
                "H": "Hit",
                "S": "Stand",
                "P": "Split",
                "Dh": "Double if allowed, otherwise hit",
                "Ds": "Double if allowed, otherwise stand",
                "Rh": "Surrender if allowed, otherwise hit",
                "Rs": "Surrender if allowed, otherwise stand",
                "Rp": "Surrender if allowed, otherwise split",
            },
            "basis": "infinite-deck expected values for the exact rule set",
        }

    def kernel_ranking_table(self):
        """``int8[N_TYPES, 11, 5]`` action ranking for the Monte-Carlo kernel (-1 = padding)."""
        import numpy as np

        tbl = -np.ones((N_TYPES, 11, 5), dtype=np.int8)
        for (htype, up), cell in self._cells.items():
            for j, a in enumerate(cell.ranking[:5]):
                tbl[htype, up, j] = ACTION_CODE[a]
        return tbl


# --------------------------------------------------------------------------- builder
def _build(rules: TableRules) -> BasicStrategy:
    dealer = _dealer_table(rules.dealer_hits_soft17)
    cells: dict[tuple[int, int], _Cell] = {}
    total_ev = 0.0
    surrender_ok = rules.surrender is not SurrenderRule.NONE
    for up in range(1, 11):
        pbj, dist = dealer[up]
        ev = _UpcardEV(dist)
        lam = pbj / (1.0 - pbj) if rules.hole_card is HoleCardRule.ENHC else 0.0

        def base_values(hard: int, ace: bool) -> dict[Action, float]:
            vals = {
                Action.S: _combined(rules, pbj, Action.S, ev.stand(hard, ace)),
                Action.H: _combined(rules, pbj, Action.H, ev.hit(hard, ace)),
            }
            if _double_allowed(rules.double_on, hard, ace):
                vals[Action.D] = _combined(rules, pbj, Action.D, ev.double(hard, ace))
            if surrender_ok:
                vals[Action.R] = _combined(rules, pbj, Action.R, -0.5)
            return vals

        for t in range(2, 22):
            cells[(hand_type_hard(t), up)] = _Cell(base_values(t, False))
        for t in range(12, 22):
            cells[(hand_type_soft(t), up)] = _Cell(base_values(t - 10, True))
        for c in range(1, 11):
            for k in range(1, min(rules.max_split_hands, MAX_HANDS)):
                vals = base_values(2 * c, c == 1)
                if k > 1:
                    vals.pop(Action.R, None)  # no surrender after a split
                pv, pw = _split_value(ev, rules, c, k, lam)
                # pv is the penalised conditional value: EV_cond - lam * E[wager]
                if rules.hole_card is HoleCardRule.ENHC:
                    vals[Action.P] = (1.0 - pbj) * pv
                else:
                    vals[Action.P] = _combined(rules, pbj, Action.P, pv)
                cells[(hand_type_pair(c, k), up)] = _Cell(vals)

        # expected return over two-card starting hands
        up_ev = 0.0
        for c1, p1 in CARD_PROB.items():
            for c2, p2 in CARD_PROB.items():
                if {c1, c2} == {1, 10}:
                    v = (1.0 - pbj) * rules.blackjack_payout  # pushes a dealer blackjack
                else:
                    if c1 == c2 and rules.max_split_hands >= 2:
                        htype = hand_type_pair(c1, 1)
                    else:
                        tot, soft = _best_total(c1 + c2, c1 == 1 or c2 == 1)
                        htype = hand_type_soft(tot) if soft else hand_type_hard(tot)
                    cell = cells[(htype, up)]
                    v = cell.values[cell.ranking[0]]
                up_ev += p1 * p2 * v
        total_ev += CARD_PROB[up] * up_ev
    return BasicStrategy(rules, cells, total_ev)


_CACHE: dict[str, BasicStrategy] = {}
_LOCK = threading.Lock()


def compute_basic_strategy(rules: TableRules) -> BasicStrategy:
    """Basic strategy for ``rules`` (cached by ``rules.strategy_key()``)."""
    key = rules.strategy_key()
    with _LOCK:
        strat = _CACHE.get(key)
    if strat is None:
        strat = _build(rules)
        with _LOCK:
            _CACHE[key] = strat
    return strat


def infinite_deck_expected_return(rules: TableRules) -> float:
    """Player expectation per initial unit with infinite-deck optimal basic strategy.

    Negative values are a house edge (``-0.005`` = 0.5 %). Includes the
    blackjack payout (a player blackjack pushes a dealer blackjack); insurance
    is never taken.
    """
    return compute_basic_strategy(rules).expected_return


def action_name(code: Optional[int]) -> str:
    """Human-readable name of a kernel action code."""
    if code is None or code not in CODE_ACTION:
        return "?"
    return CODE_ACTION[code].name
