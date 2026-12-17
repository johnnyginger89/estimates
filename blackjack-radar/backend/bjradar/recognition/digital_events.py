"""Turn stable readings of a game's DIGITAL UI into core table events, and check every round.

:class:`DigitalTableTracker` consumes :class:`~bjradar.recognition.digital_reader.FrameRead` objects
(one per captured frame) and emits the normal :mod:`bjradar.core.events` (``RoundStarted``,
``CardObserved``, ``CardMissed``, ``HandSplit``, ``RoundEnded``) for the
:class:`~bjradar.core.shoe.ShoeTracker`. It never guesses: whatever is not established becomes a
``CardMissed`` (the core then marks the count INVALID until the next confirmed shoe).

Where card information comes from
---------------------------------
* **Card icons** (single-seat games, ``variant == "one"``): every new icon is one ``CardObserved``
  with the RANK read from the icon. The total badges are only used to check the icons.
* **Total badges only** (``variant == "x"``): a stable change of a hand's total establishes the
  VALUE of the new card(s) (a value-only ``CardObserved``: ``rank=None``, ``value`` 1..10; a ten is
  "one of T/J/Q/K", never a rank). The tracker enumerates every multiset of 1..4 cards that turns the
  hand's known cards into the new badge text under the badge convention (:func:`badge_text_for`) and
  legal play (no card after 21 / a bust, the dealer stops on 17 per the rules). The change is
  counted only when exactly ONE explanation remains:

  - ``single``: only one single card explains it AND no 2-4 card combination does (e.g. a hard +1 is
    an ace; ``"BJ"`` after one ten-valued card; ``"BUST"`` after 12 needs a ten-valued card... and
    no two cards could do the same), or
  - ``cadence``: the change was seen within ``single_card_window_s`` seconds (the last frame showing
    the old total to the first frame of the new stable total) - the ASSUMPTION (unconfirmed for the
    real game, documented in the profile) is that the game never delivers two cards to one hand
    inside that window; then only single-card explanations are considered, or
  - ``multiset``: the first appearance / change is only explainable by one multiset of cards (e.g. a
    hand first seen as ``"2/12"`` = two aces, ``"BJ"`` = an ace and a ten-valued card). The values
    are established; their order (positions) is not and is recorded in sorted order.

  Everything else invalidates: an ambiguous jump (two or more explanations, e.g. 12 -> 20 seen after
  a long gap: an 8, or 3+5, ...), an impossible change (a total that went down, a badge that came
  back with a different total after it vanished / was covered for longer than the window), a split
  that was not seen cleanly (a pair hand ``a+a`` turning into two badges ``a`` / ``a``), a change in
  the number of badges other than a clean split, and every later card of a hand whose history is
  unknown.

Filmed-card cross-check (optional)
----------------------------------
When the profile enables it (``digital_reader.cross_check_filmed``), the existing filmed-card
pipeline (:class:`~bjradar.recognition.pipeline.VisionPipeline`) runs on the same frames and its
CONFIDENT reads (``filmed_min_confidence``, default 0.97) are given to :meth:`DigitalTableTracker.add_filmed`.
They are used twice: (a) an ambiguous total change is resolved only when the filmed values not yet
accounted for in that hand form exactly one of the explanations of the change (``how = "filmed"``),
(b) at the round end every hand's filmed values must be contained in the values the digital UI
established; otherwise it is a MISMATCH (``filmed-card cross-check``). Off by default for the
Pragmatic-style profiles: measured on the look-alike, the filmed classifier (made for the synthetic demo
table) reads almost nothing there with confidence.

Self-check every round (``RoundReport``)
-----------------------------------------
At the round end the tracker checks that (1) for icon games, every hand's final total badge equals
the total of its icons (with soft-ace logic), (2) no hand received a card after reaching 21 or
busting, (3) the dealer did not draw on a total the rules make it stand on (S17: any 17+), and did
not stand below 17 while a player hand was still live. A failed check is a MISMATCH: a ``CardMissed``
("self-check mismatch") invalidates the shoe's count and the round is reported as ``mismatch``. A
round with missed / unreadable cards but no contradiction is ``unverified``; a round where every
card was established and every check passed is ``reconciled``. The self-calibration gate
(:mod:`bjradar.recognition.self_calibration`) only counts reconciled rounds and relocks on a
mismatch. Glyph / icon crops of reconciled rounds are returned as learning samples.
"""

from __future__ import annotations

import itertools
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence, Union

from ..core.cards import RANK_TO_INDEX
from ..core.events import CardMissed, CardObserved, CardRole, EventSource, HandSplit, RoundEnded, RoundStarted
from ..core.rules import TableRules
from .digital_layout import DigitalLayout
from .digital_reader import FrameRead, Stabilizer, parse_badge

__all__ = ["badge_text_for", "explain_change", "TrackerSettings", "RoundReport", "DigitalTableTracker", "best_total"]


# ======================================================================================= badge rules
def best_total(values: Sequence[int]) -> tuple[int, int, bool]:
    """``(best total, hard total, soft)`` of card values (ace = 1)."""
    hard = int(sum(values))
    soft = 1 in values and hard + 10 <= 21
    return (hard + 10 if soft else hard), hard, soft


def badge_text_for(values: Sequence[int], *, natural_allowed: bool = True, bust_style: str = "number") -> Optional[str]:
    """Badge text for a hand with card values ``values`` (the profile's badge convention):
    face-up cards only; soft totals ``"hard/soft"`` except soft 21 (``"21"``); ``"BJ"`` for a two-card
    natural; busts as the number or ``"BUST"``. ``None`` for no cards."""
    if not values:
        return None
    total, hard, soft = best_total(values)
    if natural_allowed and len(values) == 2 and total == 21:
        return "BJ"
    if hard > 21:
        return str(hard) if bust_style == "number" else "BUST"
    if soft and total != 21:
        return f"{hard}/{total}"
    return str(total)


def _legal_order(values: list[int], added: tuple[int, ...], dealer: bool, dealer_stop: int, h17: bool) -> bool:
    """Some order of ``added`` keeps every intermediate hand drawable (player: < 21 and not bust;
    dealer: below its stand total)."""
    for perm in set(itertools.permutations(added)):
        cur = list(values)
        ok = True
        for k, v in enumerate(perm):
            if cur:
                total, hard, soft = best_total(cur)
                if dealer:
                    stands = total > dealer_stop or (total == dealer_stop and not (h17 and soft and total == 17))
                    if len(cur) >= 2 and stands:
                        ok = False
                        break
                elif total >= 21:
                    ok = False
                    break
            cur.append(v)
        if ok:
            return True
    return False


def explain_change(values: Sequence[int], new_text: str, *, max_cards: int, natural_allowed: bool = True,
                   bust_style: str = "number", dealer: bool = False, rules: Optional[TableRules] = None) -> list[tuple[int, ...]]:
    """Every multiset (sorted tuple) of 1..``max_cards`` card values that turns ``values`` into ``new_text``."""
    out = []
    h17 = bool(rules.dealer_hits_soft17) if rules is not None else False
    for n in range(1, max_cards + 1):
        for added in itertools.combinations_with_replacement(range(1, 11), n):
            if badge_text_for(list(values) + list(added), natural_allowed=natural_allowed, bust_style=bust_style) != new_text:
                continue
            if _legal_order(list(values), added, dealer, 17, h17):
                out.append(added)
    return out


# ======================================================================================= state
@dataclass
class CardRec:
    value: int
    rank: Optional[str]
    how: str  # icon | single | cadence | multiset


@dataclass
class HandTrack:
    hand_id: int
    cards: list[CardRec] = field(default_factory=list)
    broken: bool = False  # a card of this hand was missed: its history is unknown
    natural_allowed: bool = True
    text: Optional[str] = None
    missed: int = 0

    @property
    def values(self) -> list[int]:
        return [c.value for c in self.cards]


@dataclass
class TrackerSettings:
    #: a region reading is accepted once identical in this many consecutive frames. A cross-fade between
    #: two totals can read as a third, plausible total for a frame or two (measured on the look-alike:
    #: 16 -> 25 read as "26"), so 3 frames keep such blends out (ASSUMPTION: fades last < 3 frames)
    stable_frames: int = 3
    #: ASSUMPTION (unconfirmed for the real game): two cards never reach the same hand within this
    #: many seconds. A total change seen faster than this is one card. ``0`` disables the rule.
    single_card_window_s: float = 1.25
    #: largest number of cards considered when explaining a change that was not seen quickly
    max_cards: int = 4
    #: a badge that was unreadable for MORE frames than this after its last reading, until the round
    #: ended, may have hidden a card (ASSUMPTION: a new total stays on screen longer than this; fades
    #: and the table clearing take at most this many frames)
    max_transient_unreadable: int = 2
    #: ONE: whether the "your hand" row shows EVERY card drawn from the shoe. UNCONFIRMED for the real
    #: game and False by default: in ONE Blackjack every player shares the hand, and cards drawn for
    #: players who keep hitting after you stood are most likely NOT shown to you. With False a round's
    #: cards are complete only when nobody could have drawn more than you saw (your hand was a natural,
    #: busted, or reached six cards); otherwise the count is invalidated.
    one_all_cards_visible: bool = False
    #: ONE: an icon row that vanished at most this long before the round closed was the table clearing
    clear_window_s: float = 1.25
    bust_style: str = "number"
    #: filmed-card cross-check (see module docstring): reads below this confidence are ignored
    filmed_min_confidence: float = 0.97


@dataclass
class RoundReport:
    round_id: str
    result: str  # reconciled | mismatch | unverified | empty
    ts: float
    cards: int = 0
    cards_by_how: dict = field(default_factory=dict)
    missed: int = 0
    mismatches: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    samples: list = field(default_factory=list, repr=False)  # (kind, label, glyph, aspect) for learning
    notes_missed: list = field(default_factory=list, repr=False)  # (owner, hand index, reason) -> CardMissed

    def to_dict(self) -> dict:
        return {"round_id": self.round_id, "result": self.result, "ts": self.ts, "cards": self.cards,
                "cards_by_how": dict(self.cards_by_how), "missed": self.missed, "mismatches": list(self.mismatches),
                "notes": list(self.notes)}


def _owner_seat(owner) -> Union[int, str]:
    if owner == "dealer":
        return "dealer"
    if owner == "player":
        return 1
    return int(owner)


def _ordered_prefix(h: "HandTrack") -> int:
    """Number of leading cards whose ORDER is known. Cards established together as a multiset (``how`` =
    ``multiset`` / ``filmed``) are recorded in sorted order; their real order is unknown, so order-dependent checks
    (no card after 21, the dealer stops on 17) stop before them - a legal order was already required when they
    were derived (:func:`explain_change`)."""
    for i, c in enumerate(h.cards):
        if c.how in ("multiset", "filmed"):
            return i + 1  # the check may look at the prefix ending just before this card (vals[:i])
    return len(h.cards)


# ======================================================================================= tracker
class DigitalTableTracker:
    """See module docstring."""

    def __init__(self, table_id: str, layout: DigitalLayout, rules: Optional[TableRules] = None,
                 settings: Optional[TrackerSettings] = None) -> None:
        self.table_id = table_id
        self.layout = layout
        self.rules = rules or TableRules()
        self.s = settings or TrackerSettings(bust_style=layout.badge_text.get("bust", "number"))
        if settings is not None and "bust" in layout.badge_text:
            self.s.bust_style = layout.badge_text["bust"]
        self.icons_mode = layout.variant == "one"
        self.stab = Stabilizer(self.s.stable_frames)
        self.accepted: dict = {}  # region -> [key, last_seen_ts]
        self.round_open = False
        self.round_id: Optional[str] = None
        self.n_rounds = 0
        self.hands: dict = {}  # card owner -> list[HandTrack]
        self.badge_final: dict = {}  # ONE: owner -> last accepted badge texts
        self.icon_gap: set = set()  # ONE: owners whose icon row was unreadable / hidden after the last extension
        self.badge_ts: dict = {}  # ONE: owner -> when the last badge reading was accepted
        self.icon_ts: dict = {}  # ONE: owner -> when the icons last changed
        self.badge_dirty: set = set()  # ONE: owners whose badge was unreadable after its last accepted reading
        self.icon_vanish_ts: dict = {}  # ONE: owner -> when its whole icon row disappeared
        self.badge_unread: dict = {}  # owner -> frames since its accepted badge was last confirmed
        self.blank_in_round = False  # the picture was lost during the open round
        self.mismatches: list[str] = []
        self.notes: list[str] = []
        self.samples: list = []
        self.counters: Counter = Counter()
        self.reports: list[RoundReport] = []
        self.last_report: Optional[RoundReport] = None
        self._pending_badges: dict = {}  # region -> pills of the last accepted reading (for learning)
        self.since_seen: dict = {}  # region -> [frames since the accepted reading was last read, blank frame among them]
        self.boundary_missed = False  # ONE: the open round's end was not seen (a new deal appeared instead)
        self.filmed: dict = {}  # (owner, hand) -> {position: value} confident filmed-card reads of the open round

    # ------------------------------------------------------------------ helpers
    def _ev(self, cls, ts: float, **kw):
        return cls(table_id=self.table_id, ts=ts, source=EventSource.VISION, **kw)

    def _missed(self, ts: float, owner, hand: HandTrack, reason: str) -> CardMissed:
        hand.broken = True
        hand.missed += 1
        self.counters["missed:" + reason.split(":")[0]] += 1
        pos = len(hand.cards) + hand.missed - 1
        return self._ev(CardMissed, ts, round_id=self.round_id, seat=_owner_seat(owner), hand=hand.hand_id, position=pos,
                        reason=f"digital UI: {reason}")

    def _observe(self, ts: float, owner, hand: HandTrack, value: int, rank: Optional[str], how: str, conf: float) -> CardObserved:
        pos = len(hand.cards) + hand.missed
        hand.cards.append(CardRec(value, rank, how))
        self.counters["card:" + how] += 1
        seat = _owner_seat(owner)
        if seat == "dealer":
            role = CardRole.INITIAL if pos == 0 else CardRole.DEALER_DRAW
        else:
            role = CardRole.INITIAL if pos < 2 and hand.natural_allowed else CardRole.HIT
        return self._ev(CardObserved, ts, round_id=self.round_id, seat=seat, hand=hand.hand_id, position=pos,
                        rank=rank, value=None if rank else value, confidence=max(0.0, min(1.0, conf)), role=role)

    # ------------------------------------------------------------------ filmed-card cross-check
    def _owner_of_seat(self, seat):
        if seat == "dealer":
            return "dealer"
        if seat == "burn":
            return None
        return "player" if self.icons_mode else int(seat)

    def add_filmed(self, events) -> int:
        """Confident filmed-card reads (``CardObserved`` with a rank) of the same frames; returns how many were kept.

        Only kept while a round is open. A slot read with two different values is dropped (no evidence)."""
        kept = 0
        if not self.round_open:
            return 0
        for e in events:
            if not isinstance(e, CardObserved) or e.rank is None or not e.face_up:
                continue
            if e.confidence < self.s.filmed_min_confidence:
                continue
            owner = self._owner_of_seat(e.seat)
            if owner is None:
                continue
            slots = self.filmed.setdefault((owner, e.hand), {})
            v = RANK_TO_INDEX[e.rank]
            if e.position in slots and slots[e.position] not in (v, None):
                slots[e.position] = None  # contradictory filmed reads: no evidence
                self.counters["filmed:contradictory"] += 1
                continue
            slots[e.position] = v
            kept += 1
        return kept

    def _filmed_values(self, owner, hand_id: int) -> list[int]:
        return [v for v in (self.filmed.get((owner, hand_id)) or {}).values() if v is not None]

    def _filmed_resolution(self, owner, h: HandTrack, text: str, kw: dict) -> Optional[tuple[int, ...]]:
        """The filmed values of the hand not yet accounted for, if they legally explain ``text`` (else ``None``)."""
        rest = Counter(self._filmed_values(owner, h.hand_id))
        rest.subtract(Counter(h.values))
        if any(n < 0 for n in rest.values()):
            return None  # the filmed reads disagree with what is known: no resolution (checked at the end)
        cand = tuple(sorted(rest.elements()))
        if not cand or len(cand) > 6:
            return None
        if badge_text_for(h.values + list(cand), natural_allowed=kw["natural_allowed"], bust_style=kw["bust_style"]) != text:
            return None
        return cand if _legal_order(h.values, cand, kw["dealer"], 17, bool(self.rules.dealer_hits_soft17)) else None

    # ------------------------------------------------------------------ frames
    def process(self, read: FrameRead, ts: Optional[float] = None) -> list:
        ts = time.time() if ts is None else float(ts)
        keys = read.keys()
        if read.blank:
            # a lost (blank) frame shows no region at all: every known region is unreadable in it (this also
            # breaks the stability runs and marks pending changes as "not seen arriving")
            keys = {r: None for r in set(keys) | set(self.accepted) | set(self.stab.stable) | set(self.stab.run)}
        for region, key in keys.items():
            acc = self.accepted.get(region)
            ss = self.since_seen.setdefault(region, [0, False])
            if acc is not None and key is not None and key == acc[0]:
                ss[0], ss[1] = 0, False
            else:
                ss[0] += 1  # a frame that does not show the accepted reading
                ss[1] = ss[1] or read.blank
            if acc is not None and key is not None and key == acc[0]:
                acc[1] = ts
                if region[0] == "badge":
                    self.badge_unread[region[1]] = 0  # the accepted total was read again
                if region[0] == "icons" and key != ():
                    self.icon_gap.discard(region[1])  # the whole row was read again and nothing was hidden
            if (self.round_open and region[0] == "icons" and self.hands.get(region[1])
                    and (key is None or (key != () and (acc is None or key != acc[0])))):
                # the row could not be read, or shows something not yet stable: a card may land unseen
                # meanwhile (cleared again when the row is read in full / the change is accepted)
                self.icon_gap.add(region[1])
            if key is None and self.round_open and region[0] == "badge" and region[1] in self.badge_final:
                self.badge_dirty.add(region[1])  # the last accepted badge may be out of date
            if (self.round_open and region[0] == "badge" and self.hands.get(region[1])
                    and (key is None or (key != () and (acc is None or key != acc[0])))):
                # a frame that does not confirm the accepted total (unreadable, or another text not yet stable)
                self.badge_unread[region[1]] = self.badge_unread.get(region[1], 0) + 1
        if read.blank and self.round_open:
            # the picture was lost (black / blank frames): a card may have landed unseen, so every total
            # must be read again before the round can be vouched for
            self.blank_in_round = True
            for o, hs in self.hands.items():
                if hs:
                    self.badge_unread[o] = max(self.badge_unread.get(o, 0), self.s.max_transient_unreadable + 1)
        changed = self.stab.update(keys, ts)
        events: list = []
        if not changed:
            return events
        if not self.round_open and any(k != () for k, _ in changed.values()):
            self._open_round(ts, events)
        elif self.round_open and self.icons_mode and self._boundary_missed(changed):
            # the rows now show a NEW deal although the table was never seen clearing (covered by a pop-up,
            # lost frames): close the old round unverified (its end was not seen) and start a new one
            self.counters["anomaly:round_end_not_seen"] += 1
            self.boundary_missed = True
            self._close_round(ts, events)
            self._open_round(ts, events)
        # a change only counts as "seen arriving" when the old reading was confirmed shortly before the new
        # one: no lost (blank) frame and at most ``max_transient_unreadable`` other frames in between
        clean = {r: (not self.since_seen.get(r, [0, False])[1]
                     and self.since_seen.get(r, [0, False])[0] - self.stab.k <= self.s.max_transient_unreadable)
                 for r in changed}
        # icons before badges (ONE: badges check the icons)
        for region in sorted(changed, key=lambda r: 0 if r[0] == "icons" else 1):
            key, first_ts = changed[region]
            if not clean[region]:
                self.counters["gap:not_seen_arriving"] += 1
            self._region_changed(region, key, first_ts, ts, read, events, clean[region])
            self.since_seen[region] = [0, False]
        if self.round_open and all(self.stab.stable.get(r) == () for r in keys) and len(self.stab.stable) == len(keys):
            self._close_round(ts, events)
        return events

    @staticmethod
    def _prefix_of(new: tuple, old: tuple) -> bool:
        return len(new) <= len(old) and all(tuple(n) == tuple(o[:len(n)]) for n, o in zip(new, old))

    def _boundary_missed(self, changed: dict) -> bool:
        """ONE: the stable icon rows changed in a way only a new deal explains (a row shrank to something that is
        not its beginning, or two rows changed to something that does not extend them in the same frame)."""
        shrank, rewritten = False, 0
        for region, (key, _first) in changed.items():
            if region[0] != "icons" or not key:
                continue
            acc = self.accepted.get(region)
            old = acc[0] if acc is not None else ()
            if not old or self._prefix_of(key, old):
                continue
            if all(tuple(o) == tuple(n[:len(o)]) for o, n in zip(old, key)) and len(key) >= len(old):
                continue  # an extension
            rewritten += 1
            if sum(len(g) for g in key) < sum(len(g) for g in old):
                shrank = True
        return shrank or rewritten >= 2

    def _open_round(self, ts: float, events: list) -> None:
        self.n_rounds += 1
        self.boundary_missed = False
        self.round_id = f"dg{int(ts * 1000)}-{self.n_rounds}"
        self.round_open = True
        self.hands = {}
        self.badge_final = {}
        self.icon_gap = set()
        self.badge_ts, self.icon_ts, self.badge_dirty, self.icon_vanish_ts = {}, {}, set(), {}
        self.badge_unread = {}
        self.blank_in_round = False
        self.mismatches, self.notes, self.samples = [], [], []
        self._round_counters = Counter()
        self.filmed = {}
        events.append(self._ev(RoundStarted, ts, round_id=self.round_id))

    def _region_changed(self, region, key, first_ts: float, ts: float, read: FrameRead, events: list,
                        clean: bool = True) -> None:
        kind, owner = region
        acc = self.accepted.get(region)
        old_key, last_seen = (acc[0], acc[1]) if acc is not None else ((), None)
        if not self.round_open:
            self.accepted[region] = [key, ts]
            return
        if key == ():
            if kind == "icons" and self.hands.get(owner):
                # the whole row went away: normally the table clearing at round end. It counts as a gap
                # (cards may land unseen) unless the round closes right after (see reconcile)
                self.icon_vanish_ts[owner] = ts
            if kind == "badge" and not self.icons_mode and self.hands.get(owner):
                pass  # a badge that vanished mid-round: no information (kept as hidden)
            elif not self.hands.get(owner):
                self.accepted[region] = [key, ts]
            return
        gap = None if (last_seen is None or not clean) else max(0.0, first_ts - last_seen)
        if kind == "icons":
            self._icons_changed(owner, old_key, key, ts, read, events, region)
        elif self.icons_mode:
            self.badge_final[owner] = key
            self.badge_ts[owner] = ts
            self.badge_dirty.discard(owner)
            br = read.badges.get(owner)
            if br is not None and br.state == "read":
                self._pending_badges[owner] = br.pills
            self.accepted[region] = [key, ts]
        else:
            br = read.badges.get(owner)
            self._badges_changed(owner, old_key, key, gap, ts, br, events)
            self.accepted[region] = [key, ts]
            self.badge_unread[owner] = 0

    # ------------------------------------------------------------------ badges only (x)
    def _badges_changed(self, owner, old: tuple, new: tuple, gap: Optional[float], ts: float, br, events: list) -> None:
        hands = self.hands.setdefault(owner, [])
        conf = min((p.confidence for p in br.pills), default=1.0) if br is not None and br.pills else 1.0
        if br is not None and br.state == "read":
            for p in br.pills:
                for g, a, lab in p.glyphs:
                    self.samples.append(("badge", lab, g, a))
        cadence = gap is not None and self.s.single_card_window_s > 0 and gap <= self.s.single_card_window_s
        dealer = owner == "dealer"
        if not hands:
            if len(new) != 1:
                h = HandTrack(0)
                hands.append(h)
                events.append(self._missed(ts, owner, h, f"anomaly: {len(new)} badges appeared at once"))
                return
            hands.append(HandTrack(0))
            self._advance(owner, hands[0], new[0], cadence, ts, conf, events, dealer)
            return
        if len(new) == len(hands):
            for h, t in zip(hands, new):
                if t != h.text:
                    self._advance(owner, h, t, cadence, ts, conf, events, dealer)
            return
        if len(hands) == 1 and len(new) == 2 and not dealer:
            h0 = hands[0]
            vals = h0.values
            single = badge_text_for(vals[:1], natural_allowed=False, bust_style=self.s.bust_style) if vals else None
            if (not h0.broken and len(vals) == 2 and vals[0] == vals[1] and new[0] == single and new[1] == single
                    and cadence):
                moved = h0.cards.pop()
                h0.natural_allowed = False
                h0.text = new[0]
                h1 = HandTrack(1, [moved], natural_allowed=False, text=new[1])
                hands.append(h1)
                self.counters["split:clean"] += 1
                events.append(self._ev(HandSplit, ts, round_id=self.round_id, seat=int(owner), from_hand=0, new_hand=1))
                return
            self.counters["split:unclear"] += 1
            for h in hands:
                h.broken = True
            h1 = HandTrack(1, natural_allowed=False, text=new[1])
            hands.append(h1)
            events.append(self._missed(ts, owner, h1, "split not seen cleanly"))
            hands[0].text = new[0]
            return
        self.counters["anomaly:badge_count"] += 1
        while len(hands) < len(new):
            hands.append(HandTrack(len(hands), natural_allowed=False))
        for h in hands:
            events.append(self._missed(ts, owner, h, f"anomaly: number of badges changed {len(old)} -> {len(new)}"))

    def _advance(self, owner, h: HandTrack, text: str, cadence: bool, ts: float, conf: float, events: list,
                 dealer: bool) -> None:
        prev_text, h.text = h.text, text
        if h.broken:
            events.append(self._missed(ts, owner, h, "hand history unknown"))
            return
        kw = dict(natural_allowed=h.natural_allowed, bust_style=self.s.bust_style, dealer=dealer, rules=self.rules)
        any_n = explain_change(h.values, text, max_cards=self.s.max_cards, **kw)
        # the enumeration (1..max_cards cards) is complete only when no longer explanation can exist:
        # every added card adds at least 1 to the hard total, so a hard-total rise of at most max_cards
        # bounds the number of cards; "BJ" is always exactly two cards
        bv = parse_badge(text)
        complete = text == "BJ" or (bv is not None and bv.hard is not None
                                    and bv.hard - sum(h.values) <= self.s.max_cards)
        # confident filmed values may resolve an ambiguity: they must form, on their own, a legal explanation of
        # the new text (a partial filmed view - a strict subset of the new cards - has a smaller hard total and
        # can never produce the same text)
        # (used only after the unique / cadence rules: a disagreement with them shows up in the round-end check)
        ones = [m for m in any_n if len(m) == 1]
        if len(any_n) == 1 and complete:
            how = "single" if len(any_n[0]) == 1 else "multiset"
            chosen = any_n[0]
        elif cadence and len(ones) == 1:
            how, chosen = "cadence", ones[0]
        else:
            filmed = self._filmed_resolution(owner, h, text, kw)
            if filmed is not None:
                how, chosen = "filmed", filmed
            elif cadence:
                events.append(self._missed(ts, owner, h, f"ambiguous: {prev_text!r} -> {text!r}"
                                           if ones else f"impossible: {prev_text!r} -> {text!r}"))
                return
            else:
                events.append(self._missed(ts, owner, h, (f"ambiguous: {prev_text!r} -> {text!r} not seen within "
                                                          f"{self.s.single_card_window_s:g}s ({len(any_n)} explanations)")
                                           if any_n else f"impossible: {prev_text!r} -> {text!r}"))
                return
        for v in chosen:
            events.append(self._observe(ts, owner, h, v, None, how, conf))

    # ------------------------------------------------------------------ icons (one)
    def _icons_changed(self, owner, old: tuple, new: tuple, ts: float, read: FrameRead, events: list, region) -> None:
        hands = self.hands.setdefault(owner, [])
        row = read.icons.get(owner)
        icons = row.groups if row is not None and row.state == "read" else None
        cur = tuple(tuple(c.rank for c in h.cards) for h in hands)
        # a clean split: one hand [a, b] (same value) -> [a, ...], [b, ...]
        if len(hands) == 1 and len(new) == 2 and len(cur[0]) == 2 and not hands[0].broken:
            a, b = cur[0]
            if RANK_TO_INDEX[a] == RANK_TO_INDEX[b] and new[0][:1] == (a,) and new[1][:1] == (b,):
                moved = hands[0].cards.pop()
                hands[0].natural_allowed = False
                hands.append(HandTrack(1, [moved], natural_allowed=False))
                self.counters["split:clean"] += 1
                events.append(self._ev(HandSplit, ts, round_id=self.round_id, seat=_owner_seat(owner), from_hand=0, new_hand=1))
                cur = tuple(tuple(c.rank for c in h.cards) for h in hands)
        if len(new) < len(cur) or any(len(n) < len(c) and n == c[:len(n)] for n, c in zip(new, cur)):
            self.icon_gap.add(owner)  # fewer icons than already seen (covered / scrolled): no information
            return
        if len(new) > len(cur) + (0 if cur else 1) and cur:
            self.counters["anomaly:icon_groups"] += 1
            if self.blank_in_round:  # after lost frames this may be the next round: no information
                for h in hands:
                    events.append(self._missed(ts, owner, h, "view lost: icon groups changed"))
            else:
                self.mismatches.append(f"{owner}: icon groups changed {cur} -> {new}")
            for h in hands:
                h.broken = True
            self.accepted[region] = [new, ts]
            return
        for gi, grp in enumerate(new):
            if gi >= len(hands):
                hands.append(HandTrack(gi, natural_allowed=not hands))
            h = hands[gi]
            have = tuple(c.rank for c in h.cards)
            if grp[:len(have)] != have and self.blank_in_round:
                # after lost (blank) frames the row may already show the next round: no information
                self.counters["anomaly:icons_after_blank"] += 1
                events.append(self._missed(ts, owner, h, "view lost: icons changed after blank frames"))
                continue
            if grp[:len(have)] != have:
                # an icon already read changed: two readings of one card disagree
                self.counters["mismatch:icon_changed"] += 1
                self.mismatches.append(f"{owner} hand {gi}: icons {have} became {grp}")
                h.broken = True
                k = next(i for i, (x, y) in enumerate(zip(have, grp)) if x != y)
                events.append(self._ev(CardObserved, ts, round_id=self.round_id, seat=_owner_seat(owner), hand=h.hand_id,
                                       position=k, rank=grp[k], confidence=0.5))
                continue
            if h.broken:
                for _ in grp[len(have):]:
                    events.append(self._missed(ts, owner, h, "hand history unknown"))
                continue
            for k, rank in enumerate(grp[len(have):], start=len(have)):
                ic = icons[gi][k] if icons is not None and gi < len(icons) and k < len(icons[gi]) else None
                if ic is not None and ic.glyph is not None:
                    lab = "10" if rank == "T" else rank
                    self.samples.append(("icon", lab, ic.glyph[0], ic.glyph[1]))
                events.append(self._observe(ts, owner, h, RANK_TO_INDEX[rank], rank, "icon",
                                            ic.confidence if ic is not None else 1.0))
        self.icon_gap.discard(owner)
        self.icon_vanish_ts.pop(owner, None)
        self.icon_ts[owner] = ts
        self.accepted[region] = [new, ts]

    # ------------------------------------------------------------------ round end
    def _close_round(self, ts: float, events: list) -> None:
        rep = self.reconcile(ts)
        for owner, idx, reason in rep.notes_missed:
            hands = self.hands.get(owner) or [HandTrack(0)]
            events.append(self._missed(ts, owner, hands[min(idx, len(hands) - 1)], reason))
        events.append(self._ev(RoundEnded, ts, round_id=self.round_id))
        self.round_open = False
        self.reports.append(rep)
        del self.reports[:-200]
        self.last_report = rep
        self.counters["round:" + rep.result] += 1
        for region in list(self.accepted):
            self.accepted[region] = [(), ts]
        self.since_seen = {}
        self._pending_badges = {}

    def reconcile(self, ts: float) -> "RoundReport":
        """Self-check of the round (see module docstring)."""
        mism = list(self.mismatches)
        notes = list(self.notes)
        missed_out: list = []
        cards = sum(len(h.cards) for hs in self.hands.values() for h in hs)
        missed = sum(h.missed for hs in self.hands.values() for h in hs)
        unverified = missed > 0 or any(h.broken for hs in self.hands.values() for h in hs)
        bust_style = self.s.bust_style
        if self.boundary_missed:
            # the table was never seen clearing: cards may have landed unseen before the next deal appeared
            unverified = True
            notes.append("round end not seen (the next deal appeared without the table clearing)")
            missed_out.append((next(iter(self.hands), "dealer"), 0, "round end not seen"))
        # (1) icon games: badges must equal the icons' totals
        if self.icons_mode:
            for owner, vts in self.icon_vanish_ts.items():
                if ts - vts > self.s.clear_window_s:
                    self.icon_gap.add(owner)  # the row vanished well before the table cleared
            for owner, hs in self.hands.items():
                badges = self.badge_final.get(owner)
                if not hs or any(h.broken for h in hs):
                    continue
                expect = tuple(badge_text_for(h.values, natural_allowed=h.natural_allowed, bust_style=bust_style)
                               for h in hs)
                if badges is None:
                    unverified = True
                    notes.append(f"{owner}: total badge never read")
                    if owner in self.icon_gap:
                        missed_out.append((owner, len(hs) - 1, "icons not fully seen and no total badge read"))
                    continue
                current = owner not in self.badge_dirty and self.badge_ts.get(owner, 0.0) >= self.icon_ts.get(owner, 0.0)
                if owner in self.icon_gap and not (current and tuple(badges) == expect):
                    # icons were hidden / unreadable at the end and the badge does not vouch for them
                    unverified = True
                    self.counters["check:icons_hidden"] += 1
                    notes.append(f"{owner}: icons not fully seen (badge {badges}, icons {expect})")
                    missed_out.append((owner, len(hs) - 1, f"icons not fully seen (badge {badges} vs icons {expect})"))
                elif tuple(badges) != expect:
                    if owner in self.icon_gap:
                        unverified = True
                        notes.append(f"{owner}: icons not fully seen (badge {badges}, icons {expect})")
                        missed_out.append((owner, len(hs) - 1, f"icons not fully seen (badge {badges} vs icons {expect})"))
                    elif not current:
                        # the badge was not read again after the last icon (or became unreadable): it
                        # neither confirms nor contradicts the icons, which were all seen
                        unverified = True
                        self.counters["check:badge_stale"] += 1
                        notes.append(f"{owner}: last total badge out of date (badge {badges}, icons {expect})")
                    else:
                        mism.append(f"{owner}: badge {badges} but icons add up to {expect}")
        else:
            # (1b) badge-only games: a badge that stayed unreadable until the round ended may hide a card
            for owner, hs in self.hands.items():
                if self.badge_unread.get(owner, 0) > self.s.max_transient_unreadable and not any(h.broken for h in hs):
                    unverified = True
                    self.counters["check:badge_unread_at_end"] += 1
                    notes.append(f"{owner}: total badge unreadable at the end of the round")
                    missed_out.append((owner, len(hs) - 1, "total badge unreadable at the end of the round"))
        # (1d) ONE: cards drawn for other players after you stood are not shown (see TrackerSettings)
        if self.icons_mode and not self.s.one_all_cards_visible and self.hands:
            ph = self.hands.get("player") or []
            done = False
            if len(ph) == 1 and not ph[0].broken and ph[0].cards:
                vals = ph[0].values
                total, hard, _ = best_total(vals)
                done = (ph[0].natural_allowed and len(vals) == 2 and total == 21) or hard > 21 or len(vals) >= 6
            if not done:
                self.counters["check:one_hidden_draws"] += 1
                missed_out.append(("player", max(0, len(ph) - 1),
                                   "ONE: cards drawn for other players after your hand stopped are not shown"))
        # (1c) every player hand holds at least two cards (a split hand gets its second card)
        for owner, hs in self.hands.items():
            if owner == "dealer":
                continue  # no-hole-card games: the dealer may stop at one card when no player hand is live
            for h in hs:
                if not h.broken and 0 < len(h.cards) < 2:
                    unverified = True
                    self.counters["check:one_card_hand"] += 1
                    notes.append(f"{owner} hand {h.hand_id}: only {len(h.cards)} card seen")
                    missed_out.append((owner, h.hand_id, f"hand {h.hand_id} ended with one card seen"))
        # (2) players: no card after 21 / bust
        live = False
        for owner, hs in self.hands.items():
            if owner == "dealer":
                continue
            for h in hs:
                if h.broken:
                    live = True  # unknown: assume the dealer had to play
                    continue
                vals = h.values
                for k in range(1, _ordered_prefix(h)):
                    if best_total(vals[:k])[0] >= 21:
                        mism.append(f"{owner} hand {h.hand_id}: card after reaching {best_total(vals[:k])[0]}")
                        break
                total, hard, _ = best_total(vals)
                natural = h.natural_allowed and len(vals) == 2 and total == 21
                charlie = len(vals) >= 6
                if vals and hard <= 21 and not natural and not charlie:
                    live = True
        # (2b) filmed-card cross-check: confident filmed values must be among the digital UI's values
        for (owner, hid), _slots in self.filmed.items():
            fv = self._filmed_values(owner, hid)
            hs = self.hands.get(owner) or []
            h = next((x for x in hs if x.hand_id == hid), None)
            if not fv or h is None or h.broken:
                continue
            extra = Counter(fv)
            extra.subtract(Counter(h.values))
            if any(n > 0 for n in extra.values()):
                self.counters["crosscheck:mismatch"] += 1
                mism.append(f"filmed-card cross-check: {owner} hand {hid} filmed values {sorted(fv)} "
                            f"not among the digital values {sorted(h.values)}")
            else:
                self.counters["crosscheck:agree"] += 1
        # (3) dealer play
        d = (self.hands.get("dealer") or [None])[0]
        if d is not None and not d.broken and len(d.values) >= 2:
            vals = d.values
            h17 = bool(self.rules.dealer_hits_soft17)
            for k in range(2, _ordered_prefix(d)):
                total, _, soft = best_total(vals[:k])
                if total > 17 or (total == 17 and not (h17 and soft)):
                    mism.append(f"dealer drew a card on {total}")
                    break
            total, hard, soft = best_total(vals)
            stands = hard > 21 or total > 17 or (total == 17 and not (h17 and soft))
            # only when every hand's final reading is current: a total that was unreadable at the end (or
            # hidden icons) is "unverified", not a contradiction
            current = (all(self.badge_unread.get(o, 0) <= self.s.max_transient_unreadable for o in self.hands)
                       if not self.icons_mode else not self.icon_gap)
            if not stands and live and current:
                mism.append(f"dealer stood on {total} while a player hand was live")
        if mism:
            result = "mismatch"
            d0 = self.hands.get("dealer") or []
            owner = "dealer" if d0 else next(iter(self.hands), "dealer")
            missed_out.append((owner, 0, "self-check mismatch: " + "; ".join(mism)[:300]))
        elif unverified:
            result = "unverified"
        elif cards == 0:
            result = "empty"
        else:
            result = "reconciled"
        how = Counter(c.how for hs in self.hands.values() for h in hs for c in h.cards)
        rep = RoundReport(self.round_id or "", result, ts, cards, dict(how), missed, mism, notes,
                          samples=list(self.samples) if result == "reconciled" else [])
        if result == "reconciled":
            for owner, pills in self._pending_badges.items():
                for p in pills:
                    for g, a, lab in p.glyphs:
                        rep.samples.append(("badge", lab, g, a))
        rep.notes_missed = missed_out
        return rep

    def reset(self) -> None:
        """Forget everything (e.g. after a capture gap the tracker could not follow)."""
        self.stab.reset()
        self.accepted.clear()
        self.since_seen.clear()
        self.round_open = False
        self.hands = {}
