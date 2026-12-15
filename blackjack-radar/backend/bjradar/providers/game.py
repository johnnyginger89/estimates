"""A real blackjack dealing engine used by the simulated providers.

:class:`BlackjackGame` deals actual rounds from a shuffled multi-deck shoe:
burn card(s), cut card, a hole card that is revealed at the dealer's turn (peek
games) or a dealer second card drawn after the players (ENHC), virtual players
that play the exact basic strategy for the table's rules
(:func:`bjradar.sim.strategy.compute_basic_strategy`) including splits,
resplits, doubles and surrender, and dealer play to S17/H17.

It produces normalised core events (``source=SIMULATED``) as a generator of
``(delay_s, event)`` pairs; the delay is the modelled real-time pause before the
event at speed 1. Nothing in here is a real casino: every table using it is
labelled ``is_simulated``.

Shuffle behaviours (``GameProfile.reshuffle``):

* ``cut_card`` - the shoe is dealt to the cut card (``penetration``); the round
  in progress is completed, then ``ShuffleEvidence(CUT_CARD)``,
  ``PhaseChanged(SHUFFLING)`` and ``ShoeStarted`` are emitted.
* ``every_round`` - the shoe is reshuffled after every round, announced like a
  normal shuffle; the table's rules say ``shuffle_method=unknown`` so the
  :class:`~bjradar.core.shoe.ShoeTracker` has to *detect* it.
* ``csm`` - continuous shuffling machine: dealt cards go back into the machine
  after every round, no shuffle announcements (rules say ``csm``).
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Iterator, Literal, Optional

from bjradar.core.cards import RANK_TO_INDEX, RANKS
from bjradar.core.events import (
    CardMissed,
    CardObserved,
    CardRole,
    EventSource,
    GamePhase,
    HandSplit,
    PhaseChanged,
    RoundEnded,
    RoundStarted,
    ShoeStarted,
    ShuffleEvidence,
    ShuffleEvidenceKind,
)
from bjradar.core.rules import HoleCardRule, SurrenderRule, TableRules
from bjradar.sim.strategy import Action, compute_basic_strategy

__all__ = ["GameProfile", "Pacing", "BlackjackGame", "hand_value"]

SRC = EventSource.SIMULATED


@dataclass(frozen=True)
class Pacing:
    """Modelled real-time pauses (seconds at speed 1)."""

    betting: float = 10.0
    card: float = 0.7
    decision: float = 1.8
    dealer_card: float = 0.9
    settle: float = 3.0
    shuffle: float = 25.0


@dataclass
class GameProfile:
    rules: TableRules
    seats_total: int = 7
    #: mean number of occupied seats
    mean_players: float = 4.0
    penetration: float = 0.75
    burn_cards: int = 1
    reshuffle: Literal["cut_card", "every_round", "csm"] = "cut_card"
    #: 'exact' feeds report every card with confidence 1; 'noisy' ones occasionally miss / flag cards
    noise: Literal["exact", "noisy"] = "exact"
    p_miss: float = 0.004
    p_flag: float = 0.02
    pacing: Pacing = field(default_factory=Pacing)

    def __post_init__(self) -> None:
        if not 1 <= self.seats_total <= 7:
            raise ValueError("seats_total must be 1..7")
        if not 0.3 <= self.penetration <= 0.95:
            raise ValueError("penetration must be within 0.3..0.95")
        total = self.rules.decks * 52
        reserve = total - int(round(self.penetration * total))
        # worst case cards in one round ~ 6 per seat + 8 for the dealer: never exhaust the shoe
        max_seats = max(1, (reserve - 10) // 6)
        if self.reshuffle == "cut_card" and max_seats < self.seats_total:
            self.seats_total = int(max_seats)


def hand_value(values: list[int]) -> tuple[int, bool]:
    """``(best_total, soft)`` for value indices (ace = 1)."""
    hard = sum(values)
    if 1 in values and hard + 10 <= 21:
        return hard + 10, True
    return hard, False


@dataclass
class _Hand:
    hand_id: int
    ranks: list[str]
    split_from_aces: bool = False
    doubled: bool = False
    surrendered: bool = False
    done: bool = False

    @property
    def values(self) -> list[int]:
        return [RANK_TO_INDEX[r] for r in self.ranks]

    @property
    def total(self) -> int:
        return hand_value(self.values)[0]

    @property
    def busted(self) -> bool:
        return self.total > 21


_RANKS_ONE_DECK = [r for r in RANKS for _ in range(4)]


class BlackjackGame:
    """One simulated physical table (see module docstring)."""

    def __init__(
        self,
        game_id: str,
        profile: GameProfile,
        *,
        seed: Optional[int] = None,
        start_mid_shoe: bool = True,
    ) -> None:
        self.game_id = game_id
        self.profile = profile
        self.rules = profile.rules
        self.rng = random.Random(seed)
        self.strategy = compute_basic_strategy(self.rules)
        self.start_mid_shoe = start_mid_shoe
        self.shoe: list[str] = []
        self.pos = 0
        self.cut_pos = 0
        self.shoe_number = 0
        self.round_number = 0
        self.occupied: set[int] = set()
        self._init_seats()
        #: round ids dealt while nobody was watching (pre-roll / outages)
        self.silent_rounds = 0
        self.rounds_played = 0
        self.cut_card_out = False
        self._in_preroll = False

    # ------------------------------------------------------------------ shoe
    def _init_seats(self) -> None:
        n = max(1, min(self.profile.seats_total, int(round(self.profile.mean_players))))
        self.occupied = set(self.rng.sample(range(1, self.profile.seats_total + 1), n))

    def _shuffle(self) -> None:
        self.shoe = _RANKS_ONE_DECK * self.rules.decks
        self.rng.shuffle(self.shoe)
        self.pos = 0
        total = len(self.shoe)
        self.cut_pos = int(round(self.profile.penetration * total)) if self.profile.reshuffle == "cut_card" else total
        self.shoe_number += 1
        self.cut_card_out = False

    def _draw(self) -> str:
        if self.pos >= len(self.shoe):  # pragma: no cover - guarded by GameProfile
            raise RuntimeError(f"{self.game_id}: shoe exhausted")
        c = self.shoe[self.pos]
        self.pos += 1
        return c

    @property
    def cards_dealt(self) -> int:
        return self.pos

    # ------------------------------------------------------------------ helpers
    def _ev(self, cls, **kw):
        return cls(table_id=self.game_id, source=SRC, **kw)

    def _card_event(self, rid: str, seat, hand: int, pos: int, rank: str, role: CardRole):
        """A face-up card as reported by this table's feed (possibly missed / low confidence)."""
        p = self.profile
        if p.noise == "noisy" and seat != "burn":
            u = self.rng.random()
            if u < p.p_miss:
                return self._ev(CardMissed, round_id=rid, seat=seat, hand=hand, position=pos, reason="simulated recognition miss")
            if u < p.p_miss + p.p_flag:
                conf = round(self.rng.uniform(0.72, 0.89), 3)
                return self._ev(CardObserved, round_id=rid, seat=seat, hand=hand, position=pos, rank=rank, role=role, confidence=conf)
        return self._ev(CardObserved, round_id=rid, seat=seat, hand=hand, position=pos, rank=rank, role=role)

    def _update_seats(self) -> None:
        p = self.profile
        seats = list(range(1, p.seats_total + 1))
        for s in seats:
            if s in self.occupied and len(self.occupied) > 1 and self.rng.random() < 0.06 * len(self.occupied) / max(p.mean_players, 1):
                self.occupied.discard(s)
            elif s not in self.occupied and self.rng.random() < 0.06 * max(p.mean_players - len(self.occupied), 0.3) / max(p.mean_players, 1):
                self.occupied.add(s)

    # ------------------------------------------------------------------ shoe start
    def _shoe_start_events(self, announce: bool) -> Iterator[tuple[float, object]]:
        pc = self.profile.pacing
        if announce:
            yield pc.settle, self._ev(PhaseChanged, phase=GamePhase.SHUFFLING)
        self._shuffle()
        burned = 0
        for _ in range(self.profile.burn_cards):
            self._draw()
            burned += 1
        if announce:
            evidence = [ShuffleEvidenceKind.ANNOUNCEMENT, ShuffleEvidenceKind.NEW_SHOE_INDICATOR]
            yield pc.shuffle, self._ev(
                ShoeStarted,
                source_shoe_id=f"{self.game_id}-S{self.shoe_number}",
                confidence=0.99,
                evidence=evidence,
                cards_burned=burned,
            )

    # ------------------------------------------------------------------ main loop
    def events(self) -> Iterator[tuple[float, object]]:
        """Infinite generator of ``(delay_s, event)``.

        ``event`` is ``None`` for pure pauses (e.g. a player standing). Rounds dealt
        silently (pre-roll before we joined, :meth:`skip_round`) are not yielded.
        """
        if self.profile.reshuffle == "csm":
            self._shuffle()
        elif self.start_mid_shoe:
            # the table has been running before we joined: deal part of a shoe silently
            self._in_preroll = True
            list(self._shoe_start_events(announce=False))
            est_rounds = max(1, int(self.cut_pos / (2.7 * (len(self.occupied) + 1))))
            for _ in range(self.rng.randint(1, max(1, int(est_rounds * 0.7)))):
                self.skip_round()
                if self.cut_card_out:
                    break
            self._in_preroll = False
            if self.cut_card_out:
                yield from self._shoe_start_events(announce=True)
        else:
            yield from self._shoe_start_events(announce=True)
        while True:
            yield from self.play_round()
            if self.profile.reshuffle == "csm":
                self._shuffle()  # cards return to the machine
            elif self.profile.reshuffle == "every_round" or self.cut_card_out:
                yield from self._shoe_start_events(announce=True)

    def skip_round(self) -> int:
        """Deal one round without emitting anything (table running while unobserved).

        A pending shuffle (cut card already out) is performed first. Returns the
        number of events that would have been produced (used to advance the feed's
        sequence numbers so that the gap is detectable downstream). The caller's
        ``events()`` generator notices a cut card that came out during the skipped
        round and announces the shuffle normally.
        """
        n = 0
        if self.profile.reshuffle == "cut_card" and self.cut_card_out and not self._in_preroll:
            n += sum(1 for _, e in self._shoe_start_events(announce=True) if e is not None)
        n += sum(1 for _, e in self.play_round() if e is not None)
        self.silent_rounds += 1
        if self.profile.reshuffle == "csm":
            self._shuffle()
        elif self.profile.reshuffle == "every_round":
            n += sum(1 for _, e in self._shoe_start_events(announce=True) if e is not None)
        return n

    def play_round(self) -> Iterator[tuple[float, object]]:
        """Deal one complete round, yielding ``(delay, event)`` pairs."""
        pc = self.profile.pacing
        rules = self.rules
        self.round_number += 1
        self.rounds_played += 1
        rid = f"{self.game_id}-R{self.round_number}"
        self._update_seats()
        seats = sorted(self.occupied)

        def draw_card() -> tuple[str, list]:
            """Draw a card; also return the cut-card evidence event if the cut card came out."""
            c = self._draw()
            extra: list = []
            if not self.cut_card_out and self.pos >= self.cut_pos and self.profile.reshuffle == "cut_card":
                self.cut_card_out = True
                extra.append(self._ev(ShuffleEvidence, kind=ShuffleEvidenceKind.CUT_CARD, confidence=0.6, detail="cut card out"))
            return c, extra

        yield pc.settle, self._ev(PhaseChanged, phase=GamePhase.BETTING)
        yield pc.betting, self._ev(RoundStarted, round_id=rid, players=len(seats))
        yield 0.2, self._ev(PhaseChanged, phase=GamePhase.DEALING)

        hands: dict[int, list[_Hand]] = {s: [_Hand(0, [])] for s in seats}
        dealer: list[str] = []
        peek = rules.hole_card is HoleCardRule.PEEK

        # initial deal: one card each, dealer up, second card each, hole card (peek games)
        for rnd in range(2):
            for s in seats:
                c, extra = draw_card()
                hands[s][0].ranks.append(c)
                yield pc.card, self._card_event(rid, s, 0, rnd, c, CardRole.INITIAL)
                for e in extra:
                    yield 0.0, e
            if rnd == 0:
                c, extra = draw_card()
                dealer.append(c)
                yield pc.card, self._card_event(rid, "dealer", 0, 0, c, CardRole.INITIAL)
                for e in extra:
                    yield 0.0, e
        hole: Optional[str] = None
        if peek:
            hole, extra = draw_card()
            yield pc.card, self._ev(CardObserved, round_id=rid, seat="dealer", hand=0, position=1, rank=None, face_up=False, role=CardRole.HOLE)
            for e in extra:
                yield 0.0, e

        up_v = RANK_TO_INDEX[dealer[0]]
        if peek and hole is not None and up_v in (1, 10) and hand_value([up_v, RANK_TO_INDEX[hole]])[0] == 21:
            # dealer blackjack: hole card turned over immediately, round over
            yield pc.decision, self._card_event(rid, "dealer", 0, 1, hole, CardRole.HOLE)
            yield pc.settle, self._ev(PhaseChanged, phase=GamePhase.SETTLING)
            yield 0.5, self._ev(RoundEnded, round_id=rid)
            return

        yield 0.3, self._ev(PhaseChanged, phase=GamePhase.PLAYER_TURNS)
        live_hands = 0
        for s in seats:
            seat_hands = hands[s]
            next_id = 1
            i = 0
            while i < len(seat_hands):
                h = seat_hands[i]
                while not h.done:
                    if len(h.ranks) == 1:  # split hand receives its second card
                        c, extra = draw_card()
                        h.ranks.append(c)
                        yield pc.card, self._card_event(rid, s, h.hand_id, 1, c, CardRole.SPLIT_DRAW)
                        for e in extra:
                            yield 0.0, e
                        if h.split_from_aces and not rules.hit_split_aces:
                            pair_again = RANK_TO_INDEX[c] == 1 and self.strategy.can_split_now(1, len(seat_hands))
                            if not pair_again:
                                h.done = True
                                break
                        continue
                    total, _ = hand_value(h.values)
                    if total >= 21:
                        h.done = True
                        break
                    if h.split_from_aces and not rules.hit_split_aces:
                        # only a resplit of aces is possible
                        act = self.strategy.decide(h.values, up_v, can_double=False, can_split=True, can_surrender=False, split_hands=len(seat_hands))
                        if act is not Action.P:
                            h.done = True
                            break
                    else:
                        first = len(seat_hands) == 1 and len(h.ranks) == 2
                        act = self.strategy.decide(
                            h.values,
                            up_v,
                            can_double=len(h.ranks) == 2,
                            can_split=len(h.ranks) == 2,
                            can_surrender=first and rules.surrender is not SurrenderRule.NONE,
                            split_hands=len(seat_hands),
                        )
                    if act is Action.S:
                        h.done = True
                        yield pc.decision, None
                    elif act is Action.R:
                        h.surrendered = True
                        h.done = True
                        yield pc.decision, None
                    elif act is Action.D:
                        c, extra = draw_card()
                        h.ranks.append(c)
                        h.doubled = True
                        h.done = True
                        yield pc.decision + pc.card, self._card_event(rid, s, h.hand_id, 2, c, CardRole.DOUBLE)
                        for e in extra:
                            yield 0.0, e
                    elif act is Action.P:
                        moved = h.ranks.pop()
                        new = _Hand(next_id, [moved], split_from_aces=RANK_TO_INDEX[moved] == 1)
                        h.split_from_aces = RANK_TO_INDEX[moved] == 1
                        next_id += 1
                        seat_hands.insert(i + 1, new)
                        yield pc.decision, self._ev(HandSplit, round_id=rid, seat=s, from_hand=h.hand_id, new_hand=new.hand_id)
                    else:  # hit
                        c, extra = draw_card()
                        h.ranks.append(c)
                        yield pc.decision + pc.card, self._card_event(rid, s, h.hand_id, len(h.ranks) - 1, c, CardRole.HIT)
                        for e in extra:
                            yield 0.0, e
                if not h.busted and not h.surrendered:
                    live_hands += 1
                i += 1

        # dealer's turn
        yield 0.5, self._ev(PhaseChanged, phase=GamePhase.DEALER_TURN)
        if peek:
            assert hole is not None
            dealer.append(hole)
            yield pc.dealer_card, self._card_event(rid, "dealer", 0, 1, hole, CardRole.HOLE)
        elif live_hands > 0:
            c, extra = draw_card()
            dealer.append(c)
            yield pc.dealer_card, self._card_event(rid, "dealer", 0, 1, c, CardRole.DEALER_DRAW)
            for e in extra:
                yield 0.0, e
        if live_hands > 0 and len(dealer) >= 2:
            while True:
                total, soft = hand_value([RANK_TO_INDEX[c] for c in dealer])
                if len(dealer) == 2 and total == 21:
                    break  # dealer blackjack (ENHC)
                if total > 17 or (total == 17 and not (soft and rules.dealer_hits_soft17)):
                    break
                c, extra = draw_card()
                dealer.append(c)
                yield pc.dealer_card, self._card_event(rid, "dealer", 0, len(dealer) - 1, c, CardRole.DEALER_DRAW)
                for e in extra:
                    yield 0.0, e
        yield pc.settle, self._ev(PhaseChanged, phase=GamePhase.SETTLING)
        yield 0.5, self._ev(RoundEnded, round_id=rid)
