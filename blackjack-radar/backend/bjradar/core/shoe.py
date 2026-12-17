"""Per-table shoe tracking: running count, true count, reliability.

The :class:`ShoeTracker` is a deterministic state machine. It consumes
normalised :mod:`bjradar.core.events` and never guesses the identity of a card
that was not observed.

Reliability model
-----------------
The tracker keeps a set of *issues*. The count ``status`` is derived from them:

* ``unsupported`` - continuous shuffling / reshuffle every round. Counting is
  meaningless; excluded from betting analysis permanently (for that table).
* ``invalid`` - a card was missed, the connection dropped, a sequence gap was
  seen, a card identity conflicted, more cards were seen than the shoe holds,
  or a shuffle was suspected but not confirmed. Recovers only on a confirmed
  new shoe, or (for missed cards / gap-free reconnects) when the gap is
  reconstructed from authoritative data.
* ``incomplete`` - monitoring started part way through a shoe. Recovers on the
  next confirmed shoe.
* ``valid`` - every card exposed since a confirmed shuffle has been observed.
"""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Optional

from .cards import CARDS_PER_DECK_BY_INDEX, INDEX_TO_RANK, RANK_TO_INDEX, normalize_rank
from .counting import (
    CountConfig,
    CountingSystem,
    DeckEstimation,
    TrueCountRounding,
    estimate_decks_remaining,
    get_system,
    round_true_count,
    true_count,
)
from .events import (
    CardMissed,
    CardObserved,
    CardRole,
    ConnectionLost,
    ConnectionRestored,
    GamePhase,
    HandSplit,
    PhaseChanged,
    RoundEnded,
    RoundReconciled,
    RoundStarted,
    ShoeProgress,
    ShoeStarted,
    ShuffleEvidence,
    ShuffleEvidenceKind,
)
from .rules import ShuffleMethod, TableRules


class CountStatus(str, Enum):
    VALID = "valid"
    INCOMPLETE = "incomplete"
    INVALID = "invalid"
    UNSUPPORTED = "unsupported"


class Issue(str, Enum):
    MID_SHOE_START = "mid_shoe_start"
    MISSED_CARDS = "missed_cards"
    DISCONNECT = "disconnect"
    SEQUENCE_GAP = "sequence_gap"
    CONFLICT = "conflict"
    OVERFLOW = "overflow"
    COMPOSITION_IMPOSSIBLE = "composition_impossible"
    UNCONFIRMED_SHUFFLE = "unconfirmed_shuffle"
    UNSUPPORTED_SHUFFLE = "unsupported_shuffle"


INVALIDATING_ISSUES = {
    Issue.MISSED_CARDS,
    Issue.DISCONNECT,
    Issue.SEQUENCE_GAP,
    Issue.CONFLICT,
    Issue.OVERFLOW,
    Issue.COMPOSITION_IMPOSSIBLE,
    Issue.UNCONFIRMED_SHUFFLE,
}

ISSUE_TEXT = {
    Issue.MID_SHOE_START: "Monitoring started mid-shoe; waiting for a confirmed shuffle",
    Issue.MISSED_CARDS: "One or more exposed cards were not recognised",
    Issue.DISCONNECT: "Connection lost; cards may have been missed",
    Issue.SEQUENCE_GAP: "Gap in source event sequence; events may have been missed",
    Issue.CONFLICT: "Conflicting identities observed for the same card",
    Issue.OVERFLOW: "More cards observed than the shoe contains (missed shuffle?)",
    Issue.COMPOSITION_IMPOSSIBLE: "Observed composition impossible for this shoe (misread or missed shuffle)",
    Issue.UNCONFIRMED_SHUFFLE: "A shuffle was suspected but not reliably confirmed",
    Issue.UNSUPPORTED_SHUFFLE: "Continuous shuffling / reshuffle every round: counting not applicable",
}


class SlotState(str, Enum):
    COUNTED = "counted"  # rank (or value-only observation) included in the count
    UNSEEN = "unseen"  # face-down card removed from the shoe (not a recognition miss)
    MISSED = "missed"  # exposed but not recognised -> invalidates the count


@dataclass
class CardSlot:
    uid: str
    shoe_id: str
    round_id: str
    seat: str
    hand: int
    position: int
    state: SlotState
    rank: Optional[str] = None
    confidence: float = 1.0
    role: str = CardRole.INITIAL.value
    ts: float = 0.0
    flagged: bool = False
    tag: float = 0.0
    #: value index 1..10 of a counted card (10 = any ten-valued rank). A VALUE-ONLY card (see
    #: :class:`~bjradar.core.events.CardObserved`) has ``rank=None`` and only this value.
    value: Optional[int] = None

    def to_dict(self) -> dict:
        d = asdict(self)
        d["state"] = self.state.value
        return d


@dataclass
class Notice:
    """Something alert-worthy produced while applying an event."""

    kind: str  # new_shoe | count_invalidated | count_restored | unsupported_detected | recognition_issue | cut_card
    table_id: str
    detail: str = ""
    ts: float = field(default_factory=time.time)
    data: dict = field(default_factory=dict)


@dataclass
class ShoeRecord:
    shoe_id: str
    number: int
    started_ts: Optional[float]
    confirmed_start: bool
    start_evidence: list[str] = field(default_factory=list)
    ended_ts: Optional[float] = None
    rounds: int = 0
    cards_removed: int = 0
    cards_counted: int = 0
    penetration_pct: float = 0.0
    max_true_count: Optional[float] = None
    min_true_count: Optional[float] = None
    final_status: Optional[str] = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class RecognitionIssue:
    ts: float
    kind: str  # missed | uncertain | conflict | duplicate | corrected | composition
    detail: str
    uid: Optional[str] = None
    round_id: Optional[str] = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class CountSnapshot:
    table_id: str
    shoe_id: str
    shoe_number: int
    system: str
    status: CountStatus
    issues: list[str]
    issue_text: list[str]
    running_count: float
    true_count: Optional[float]
    true_count_raw: Optional[float]
    true_count_std: Optional[float]
    cards_counted: int
    cards_unseen: int
    cards_missed: int
    cards_removed: int
    cards_remaining: int
    decks_remaining: float
    decks_estimate_reliable: bool
    penetration_pct: float
    composition_remaining: Optional[dict[str, int]]
    composition_complete: bool
    confidence: float
    flagged_cards: int
    duplicates_suppressed: int
    rounds_in_shoe: int
    current_round: Optional[str]
    phase: str
    connected: bool
    cut_card_seen: bool
    last_event_ts: Optional[float]
    last_received_ts: Optional[float]
    initial_cards: int

    def to_dict(self) -> dict:
        d = asdict(self)
        d["status"] = self.status.value
        return d


BURN_ROUND_ID = "shoe-start"


def _seat_key(seat: Any) -> str:
    return str(seat)


class ShoeTracker:
    """Counting state for one physical table."""

    def __init__(
        self,
        table_id: str,
        rules: TableRules,
        config: CountConfig | None = None,
        *,
        joined_at_shoe_start: bool = False,
        history_limit: int = 5000,
        phase_shuffle_confidence: float = 0.6,
    ) -> None:
        self.table_id = table_id
        self.rules = rules
        self.config = config or CountConfig()
        self.system: CountingSystem = get_system(self.config.system)
        self.history_limit = history_limit
        self.phase_shuffle_confidence = phase_shuffle_confidence

        self.shoe_number = 0
        self.shoe_id = ""
        self.shoes: list[ShoeRecord] = []
        self.history: list[dict] = []
        self.errors: list[RecognitionIssue] = []
        self.issues: set[Issue] = set()
        self.connected = True
        self.phase = GamePhase.UNKNOWN
        self.last_seq: Optional[int] = None
        self.last_event_ts: Optional[float] = None
        self.last_received_ts: Optional[float] = None
        self.detected_every_round = False
        self.consecutive_short_shoes = 0
        self.total_duplicates = 0
        #: round ids of the two previous shoes (late events for them must not leak into the current shoe)
        self._old_round_ids: deque[set[str]] = deque(maxlen=2)
        self._start_shoe(confirmed=joined_at_shoe_start, ts=None, evidence=["initial"] if joined_at_shoe_start else [])
        if not joined_at_shoe_start:
            self.issues.add(Issue.MID_SHOE_START)
        if rules.unsupported_reason() and rules.shuffle_method in (ShuffleMethod.CSM, ShuffleMethod.EVERY_ROUND):
            self.issues.add(Issue.UNSUPPORTED_SHUFFLE)

    # ------------------------------------------------------------------ state
    def _start_shoe(
        self,
        *,
        confirmed: bool,
        ts: Optional[float],
        evidence: list[str],
        burned: int = 0,
        source_shoe_id: Optional[str] = None,
    ) -> None:
        prev_ids = getattr(self, "round_ids", None)
        if prev_ids:
            self._old_round_ids.append(set(prev_ids) - {BURN_ROUND_ID})
        self.shoe_number += 1
        self.shoe_id = f"{self.table_id}#S{self.shoe_number}"
        self.slots: dict[tuple, CardSlot] = {}
        self.aliases: dict[tuple, tuple] = {}
        self.running_count: float = self.system.initial_running_count(self.rules.decks)
        self.removed_by_index: dict[int, int] = {i: 0 for i in range(1, 11)}
        self.n_counted = 0
        self.n_unseen = 0
        self.n_missed = 0
        self.n_flagged = 0
        self.recog_error_var = 0.0
        self.reported_cards_dealt = 0
        self.rounds_in_shoe = 0
        self.round_ids: set[str] = set()
        self.current_round: Optional[str] = None
        self.round_open = False
        self.round_started_ts: Optional[float] = None
        self.first_round_ts: Optional[float] = None
        self.source_shoe_id: Optional[str] = source_shoe_id
        self.pending_source_id: Optional[str] = None
        self.pending_burned = 0
        #: provider card counter at a round end that exceeded the cards we accounted for
        self.unaccounted_reported: Optional[int] = None
        self.cut_card_seen = False
        self.cut_card_conf = 0.0
        self.cut_card_round: Optional[str] = None
        self.pending_evidence: list[tuple[str, float]] = []
        self.duplicates_suppressed = 0
        self.card_log: list[CardSlot] = []
        self.shoe_record = ShoeRecord(
            shoe_id=self.shoe_id,
            number=self.shoe_number,
            started_ts=ts,
            confirmed_start=confirmed,
            start_evidence=list(evidence),
        )
        self.shoes.append(self.shoe_record)
        if burned:
            for i in range(burned):
                self._add_slot(("shoe-start", "burn", 0, i), None, SlotState.UNSEEN, 1.0, CardRole.BURN.value, ts or 0.0)

    @property
    def status(self) -> CountStatus:
        if Issue.UNSUPPORTED_SHUFFLE in self.issues:
            return CountStatus.UNSUPPORTED
        if self.issues & INVALIDATING_ISSUES:
            return CountStatus.INVALID
        if Issue.MID_SHOE_START in self.issues:
            return CountStatus.INCOMPLETE
        return CountStatus.VALID

    @property
    def total_cards(self) -> int:
        return self.rules.decks * 52

    def _own_cards(self) -> int:
        return self.n_counted + self.n_unseen + self.n_missed

    def cards_removed(self) -> int:
        return max(self._own_cards(), self.reported_cards_dealt)

    def _check_unaccounted(self, round_id: Optional[str]) -> None:
        """At a round end, cards the provider says were dealt must all be accounted for.

        Only meaningful after a confirmed shuffle (mid-shoe, the provider's counter also
        includes cards dealt before we joined)."""
        if not self.shoe_record.confirmed_start:
            return
        own = self._own_cards()
        if self.reported_cards_dealt > own:
            self.unaccounted_reported = self.reported_cards_dealt
            self._error(
                "missed",
                f"provider reports {self.reported_cards_dealt} cards dealt; only {own} accounted for",
                round_id=round_id,
            )
            self._sync_missed_issue()

    # ------------------------------------------------------------------ apply
    def apply(self, event) -> list[Notice]:
        """Apply one event; return alert-worthy notices."""
        before = self.status
        notices: list[Notice] = []

        if event.table_id != self.table_id:
            raise ValueError(f"event for table {event.table_id!r} applied to tracker {self.table_id!r}")

        # Sequence handling (only when the source provides sequence numbers)
        if event.seq is not None:
            if self.last_seq is not None and event.seq <= self.last_seq:
                self.total_duplicates += 1
                return notices  # duplicate re-delivery
            if self.last_seq is not None and event.seq > self.last_seq + 1:
                self.issues.add(Issue.SEQUENCE_GAP)
                self._error("sequence_gap", f"expected seq {self.last_seq + 1}, got {event.seq}")
            self.last_seq = event.seq

        self.last_event_ts = event.ts
        self.last_received_ts = event.received_ts

        handler = getattr(self, f"_on_{event.type}", None)
        if handler is None:  # pragma: no cover - all event types are handled
            raise TypeError(f"unhandled event type {event.type}")
        handler(event, notices)

        self._check_integrity(notices)
        after = self.status
        if before != after:
            if after is CountStatus.INVALID:
                notices.append(Notice("count_invalidated", self.table_id, self._issue_summary(), data={"issues": sorted(i.value for i in self.issues)}))
            elif after is CountStatus.UNSUPPORTED:
                notices.append(Notice("unsupported_detected", self.table_id, ISSUE_TEXT[Issue.UNSUPPORTED_SHUFFLE]))
            elif after is CountStatus.VALID and before in (CountStatus.INVALID,):
                notices.append(Notice("count_restored", self.table_id, "count reconstructed"))
        return notices

    def apply_many(self, events) -> list[Notice]:
        out: list[Notice] = []
        for e in events:
            out.extend(self.apply(e))
        return out

    # ------------------------------------------------------------------ handlers
    def _on_shoe_started(self, e: ShoeStarted, notices: list[Notice]) -> None:
        sid = e.source_shoe_id
        if sid is not None and sid == self.source_shoe_id:
            self.total_duplicates += 1
            return  # re-delivered announcement of the shoe we are already in
        if self._fresh_confirmed_shoe():
            # Describes the shuffle that started this (still empty) shoe.
            if sid is not None and self.source_shoe_id is None:
                self.source_shoe_id = sid
            return
        if self.shoe_record.confirmed_start and self.first_round_ts is not None and e.ts < self.first_round_ts:
            # Late announcement of the shuffle that started the current shoe.
            if sid is not None and self.source_shoe_id is None:
                self.source_shoe_id = sid
            self.total_duplicates += 1
            return
        if self.round_started_ts is not None and e.ts < self.round_started_ts:
            # A new shoe began before the round already being counted: the cards since then
            # cannot be attributed to the right shoe. Never guess - wait for the next shoe.
            self.issues.add(Issue.UNCONFIRMED_SHUFFLE)
            self._error("shuffle", "new-shoe announcement arrived after cards of the new shoe were counted")
            return
        # One announcement is one piece of evidence, however many kinds it lists.
        self.pending_evidence.append((ShuffleEvidenceKind.NEW_SHOE_INDICATOR.value, e.confidence))
        if sid is not None:
            self.pending_source_id = sid
        self.pending_burned = max(self.pending_burned, int(e.cards_burned or 0))
        self._maybe_confirm_shuffle(e.ts, notices)

    def _fresh_confirmed_shoe(self) -> bool:
        """A confirmed shoe in which no round has started yet.

        Shuffle evidence arriving now (e.g. a "NEW SHOE" banner shown after the "SHUFFLING"
        banner already confirmed the shuffle) describes the shuffle that started this shoe;
        treating it as pending evidence for yet another shuffle would flag the first round of
        the fresh shoe as an unconfirmed shuffle.
        """
        return self.shoe_record.confirmed_start and self.rounds_in_shoe == 0

    def _on_shuffle_evidence(self, e: ShuffleEvidence, notices: list[Notice]) -> None:
        if self._fresh_confirmed_shoe():
            return
        if e.kind is ShuffleEvidenceKind.CUT_CARD:
            # The cut card means "the shoe ends after this round", not "a shuffle happened".
            # It arms the check at the next round start (see _begin_round) and only supports
            # other shuffle evidence (see _combined_evidence); it never confirms a shoe alone.
            if not self.cut_card_seen:
                self.cut_card_seen = True
                self.cut_card_round = self.current_round if self.round_open else None
                notices.append(Notice("cut_card", self.table_id, "cut card reached; shoe ends after this round"))
            self.cut_card_conf = max(self.cut_card_conf, e.confidence)
            self._maybe_confirm_shuffle(e.ts, notices)
            return
        self.pending_evidence.append((e.kind.value, e.confidence))
        self._maybe_confirm_shuffle(e.ts, notices)

    def _on_phase_changed(self, e: PhaseChanged, notices: list[Notice]) -> None:
        self.phase = e.phase
        if e.phase is GamePhase.BETTING:
            self.round_open = False  # bets are taken only between rounds
        if e.phase is GamePhase.SHUFFLING and not self._fresh_confirmed_shoe():
            self.pending_evidence.append((ShuffleEvidenceKind.PHASE_CHANGE.value, self.phase_shuffle_confidence))
        self._maybe_confirm_shuffle(e.ts, notices)

    def _is_late(self, round_id: str, ts: Optional[float]) -> bool:
        """Event about a round of a previous shoe (arrived after the new shoe was confirmed)."""
        if round_id == BURN_ROUND_ID:
            return False
        started = self.shoe_record.started_ts
        if started is not None and ts is not None and ts < started and round_id not in self.round_ids:
            return True
        return round_id not in self.round_ids and any(round_id in ids for ids in self._old_round_ids)

    def _drop_late(self, round_id: str, what: str) -> None:
        self._error("late_event", f"{what} for round {round_id} of a previous shoe ignored", round_id=round_id)

    def _begin_round(self, round_id: str, ts: float, notices: list[Notice]) -> None:
        # Whatever round was open is over: deferred shuffle evidence may now confirm a new shoe.
        self.round_open = False
        self._maybe_confirm_shuffle(ts, notices)
        combined = self._combined_evidence()
        cut_card_passed = self.cut_card_seen and self.cut_card_round != round_id
        if (self.pending_evidence and combined >= 0.5) or cut_card_passed:
            self.issues.add(Issue.UNCONFIRMED_SHUFFLE)
            self._error(
                "shuffle",
                "new round started after shuffle evidence/cut card without a confirmed new shoe "
                f"(evidence {combined:.2f})",
                round_id=round_id,
            )
            # Evidence is consumed; wait for the next confirmed shoe
        self.pending_evidence = []
        self.pending_source_id = None
        self.pending_burned = 0
        if cut_card_passed:
            self.cut_card_seen = False
            self.cut_card_conf = 0.0
            self.cut_card_round = None
        self.round_ids.add(round_id)
        self.current_round = round_id
        self.round_open = True
        self.round_started_ts = ts
        if self.first_round_ts is None:
            self.first_round_ts = ts
        self.rounds_in_shoe += 1
        self.shoe_record.rounds = self.rounds_in_shoe
        self.phase = GamePhase.DEALING

    def _on_round_started(self, e: RoundStarted, notices: list[Notice]) -> None:
        if e.round_id in self.round_ids:
            return  # duplicate round start (or the round's cards arrived first)
        started = self.shoe_record.started_ts
        if started is not None and e.ts < started:
            self._drop_late(e.round_id, "round start")
            return
        self._begin_round(e.round_id, e.ts, notices)

    def _on_round_ended(self, e: RoundEnded, notices: list[Notice]) -> None:
        if self._is_late(e.round_id, e.ts):
            self._drop_late(e.round_id, "round end")
            return
        self.phase = GamePhase.SETTLING
        if e.round_id == self.current_round:
            self.round_open = False
        self._check_unaccounted(e.round_id)
        self._record_history(e.ts, e.round_id, "round_end")
        self._maybe_confirm_shuffle(e.ts, notices)

    def _on_card_observed(self, e: CardObserved, notices: list[Notice]) -> None:
        if self._is_late(e.round_id, e.ts):
            self._drop_late(e.round_id, "card")
            return
        if e.round_id not in self.round_ids and e.round_id != BURN_ROUND_ID:
            # card for a round we never saw start: register the round (same checks as RoundStarted)
            self._begin_round(e.round_id, e.ts, notices)
        key = self._resolve_key(e.round_id, e.seat, e.hand, e.position)
        slot = self.slots.get(key)
        idx = e.value_index  # None = face down; value-only observations carry no rank
        label = e.rank or (f"value {idx}" if idx is not None else "?")

        if slot is None:
            if idx is None:
                self._add_slot(key, None, SlotState.UNSEEN, e.confidence, e.role.value, e.ts)
            elif e.confidence < self.config.min_card_confidence:
                s = self._add_slot(key, None, SlotState.MISSED, e.confidence, e.role.value, e.ts)
                self._error("missed", f"confidence {e.confidence:.2f} below minimum for card {label}", s.uid, e.round_id)
                notices.append(Notice("recognition_issue", self.table_id, f"low-confidence card treated as missed ({s.uid})"))
            else:
                self._add_slot(key, e.rank, SlotState.COUNTED, e.confidence, e.role.value, e.ts, value=idx)
            return

        # Existing slot ------------------------------------------------------
        if slot.state is SlotState.COUNTED:
            if idx is None:
                return  # card obscured / turned over: nothing to do
            if idx == slot.value:
                self.duplicates_suppressed += 1
                self.total_duplicates += 1
                if e.rank is not None and e.rank != slot.rank and (slot.rank is None or e.confidence > slot.confidence):
                    slot.rank = e.rank  # e.g. 'T' refined to 'K', or a value-only 10 now read as 'K'; no count change
                return
            # Different value for the same physical card
            self.issues.add(Issue.CONFLICT)
            self._error("conflict", f"slot {slot.uid}: {slot.rank or slot.value} vs {label}", slot.uid, e.round_id)
            notices.append(Notice("recognition_issue", self.table_id, f"conflicting identity for {slot.uid}"))
            return

        if idx is None:
            return
        # UNSEEN (face down) or MISSED slot now observed
        if e.confidence < self.config.min_card_confidence:
            if slot.state is SlotState.UNSEEN:
                self._set_state(slot, SlotState.MISSED)
                self._error("missed", f"revealed card below minimum confidence ({e.confidence:.2f})", slot.uid, e.round_id)
            return
        self._count_into_slot(slot, e.rank, e.confidence, e.ts, value=idx)

    def _on_card_missed(self, e: CardMissed, notices: list[Notice]) -> None:
        if self._is_late(e.round_id, e.ts):
            self._drop_late(e.round_id, "missed-card report")
            return
        if e.round_id not in self.round_ids and e.round_id != BURN_ROUND_ID:
            self._begin_round(e.round_id, e.ts, notices)
        key = self._resolve_key(e.round_id, e.seat, e.hand, e.position)
        slot = self.slots.get(key)
        if slot is None:
            s = self._add_slot(key, None, SlotState.MISSED, 0.0, CardRole.INITIAL.value, e.ts)
            self._error("missed", e.reason, s.uid, e.round_id)
            notices.append(Notice("recognition_issue", self.table_id, f"card missed ({s.uid}): {e.reason}"))
        elif slot.state is SlotState.UNSEEN:
            self._set_state(slot, SlotState.MISSED)
            self._error("missed", e.reason, slot.uid, e.round_id)
            notices.append(Notice("recognition_issue", self.table_id, f"card missed ({slot.uid}): {e.reason}"))
        # already counted or already missed: nothing to do

    def _on_hand_split(self, e: HandSplit, notices: list[Notice]) -> None:
        if self._is_late(e.round_id, e.ts):
            self._drop_late(e.round_id, "split")
            return
        old = (e.round_id, _seat_key(e.seat), e.from_hand, 1)
        new = (e.round_id, _seat_key(e.seat), e.new_hand, 0)
        slot = self.slots.pop(old, None)
        if slot is None:
            return
        existing = self.slots.get(new)
        if existing is None:
            slot.hand, slot.position = e.new_hand, 0
            self.slots[new] = slot
            return
        # The moved card was already reported under its new hand: both slots are the same
        # physical card. Keep exactly one.
        if existing.state is SlotState.COUNTED and slot.state is SlotState.COUNTED:
            if existing.value != slot.value:
                self.issues.add(Issue.CONFLICT)
                self._error("conflict", f"split card {slot.uid}: {slot.rank or slot.value} vs {existing.rank or existing.value}",
                            existing.uid, e.round_id)
            else:
                self.duplicates_suppressed += 1
                self.total_duplicates += 1
            self._drop_slot(slot)
        elif existing.state is not SlotState.COUNTED and slot.state is SlotState.COUNTED:
            self._drop_slot(existing)
            slot.hand, slot.position = e.new_hand, 0
            slot.uid = self._uid(new)
            self.slots[new] = slot
        else:
            self._drop_slot(slot)

    def _on_round_reconciled(self, e: RoundReconciled, notices: list[Notice]) -> None:
        if e.round_id not in self.round_ids:
            if any(e.round_id in ids for ids in self._old_round_ids):
                self._drop_late(e.round_id, "round history")
                return
            started = self.shoe_record.started_ts
            if started is not None and e.ts < started:
                self._drop_late(e.round_id, "round history")
                return
            # A round of the current shoe we never saw at all: its authoritative history
            # fills it in (it is in the past, so no round-start checks apply).
            self.round_ids.add(e.round_id)
            self.rounds_in_shoe += 1
            self.shoe_record.rounds = self.rounds_in_shoe
        for c in e.cards:
            key = self._resolve_key(e.round_id, c["seat"], int(c.get("hand", 0)), int(c["position"]))
            rank = c.get("rank")
            if rank is None:
                continue
            rank = normalize_rank(rank)
            slot = self.slots.get(key)
            if slot is None:
                self._add_slot(key, rank, SlotState.COUNTED, 1.0, c.get("role", CardRole.INITIAL.value), e.ts)
                continue
            if slot.state is SlotState.COUNTED:
                if slot.value != RANK_TO_INDEX[rank]:
                    # authoritative correction of a misread card
                    self._uncount(slot)
                    self._count_into_slot(slot, rank, 1.0, e.ts)
                    self._error("corrected", f"{slot.uid} corrected to {rank} by round history", slot.uid, e.round_id)
                continue
            self._count_into_slot(slot, rank, 1.0, e.ts)
        if self.unaccounted_reported is not None and self._own_cards() >= self.unaccounted_reported:
            self.unaccounted_reported = None
            self._sync_missed_issue()
        self._record_history(e.ts, e.round_id, "reconciled")

    def _on_connection_lost(self, e: ConnectionLost, notices: list[Notice]) -> None:
        self.connected = False
        self.issues.add(Issue.DISCONNECT)
        self._error("disconnect", e.reason or "connection lost")

    def _on_connection_restored(self, e: ConnectionRestored, notices: list[Notice]) -> None:
        self.connected = True
        if e.gap_free:
            self.issues.discard(Issue.DISCONNECT)

    def _on_shoe_progress(self, e: ShoeProgress, notices: list[Notice]) -> None:
        if e.cards_dealt < self.reported_cards_dealt:
            # counter went backwards: strong hint of a new shoe, but not proof
            self.pending_evidence.append((ShuffleEvidenceKind.CARD_COUNTER_RESET.value, 0.7))
            self._maybe_confirm_shuffle(e.ts, notices)
        self.reported_cards_dealt = max(self.reported_cards_dealt, e.cards_dealt)

    # ------------------------------------------------------------------ helpers
    def _combined_evidence(self) -> float:
        p_not = 1.0
        seen: dict[str, float] = {}
        for kind, conf in self.pending_evidence:
            # repeated evidence of the same kind is not independent: keep the max
            seen[kind] = max(seen.get(kind, 0.0), conf)
        if not seen:
            return 0.0
        if self.cut_card_seen:
            seen.setdefault(ShuffleEvidenceKind.CUT_CARD.value, self.cut_card_conf)
        for conf in seen.values():
            p_not *= 1.0 - conf
        return 1.0 - p_not

    def _maybe_confirm_shuffle(self, ts: float, notices: list[Notice], burned: int = 0) -> None:
        if not self.pending_evidence:
            return
        combined = self._combined_evidence()
        if combined < self.config.shuffle_confirm_threshold:
            return
        if self.round_open:
            if any(k[0] == self.current_round for k in self.slots):
                # A shoe cannot change in the middle of a round: wait until the round is over
                # (RoundEnded, a betting phase, or the next round's start).
                return
            # The open round has no cards: forget it. If its cards do arrive later they start
            # the round afresh in the new shoe (it is not treated as a previous-shoe round).
            self.round_ids.discard(self.current_round)
            self.rounds_in_shoe = max(self.rounds_in_shoe - 1, 0)
            self.round_open = False
        evidence = sorted({k for k, _ in self.pending_evidence} | ({ShuffleEvidenceKind.CUT_CARD.value} if self.cut_card_seen else set()))
        burned = max(burned, self.pending_burned)
        source_id = self.pending_source_id
        prev = self.shoe_record
        prev_rounds = self.rounds_in_shoe
        self._close_shoe(ts)
        # reshuffle-every-round detection (only meaningful once we have seen a confirmed shoe)
        if prev.confirmed_start:
            if prev_rounds <= 1:
                self.consecutive_short_shoes += 1
            else:
                self.consecutive_short_shoes = 0
        if self.consecutive_short_shoes >= self.config.reshuffle_detection_shoes:
            self.detected_every_round = True
        keep_unsupported = Issue.UNSUPPORTED_SHUFFLE in self.issues or self.detected_every_round
        self.issues = {Issue.UNSUPPORTED_SHUFFLE} if keep_unsupported else set()
        self._start_shoe(confirmed=True, ts=ts, evidence=evidence, burned=burned, source_shoe_id=source_id)
        self._record_history(ts, None, "new_shoe")
        notices.append(
            Notice(
                "new_shoe",
                self.table_id,
                f"new shoe confirmed ({', '.join(evidence)}; confidence {combined:.2f})",
                data={"shoe_id": self.shoe_id, "evidence": evidence, "confidence": combined},
            )
        )

    def _close_shoe(self, ts: Optional[float]) -> None:
        r = self.shoe_record
        r.ended_ts = ts
        r.rounds = self.rounds_in_shoe
        r.cards_removed = self.cards_removed()
        r.cards_counted = self.n_counted
        r.penetration_pct = 100.0 * r.cards_removed / self.total_cards
        r.final_status = self.status.value

    def _resolve_key(self, round_id: str, seat: Any, hand: int, position: int) -> tuple:
        key = (round_id, _seat_key(seat), int(hand), int(position))
        return self.aliases.get(key, key)

    def _uid(self, key: tuple) -> str:
        round_id, seat, hand, pos = key
        return f"{self.table_id}:{self.shoe_id}:{round_id}:{seat}:{hand}:{pos}"

    def _add_slot(self, key: tuple, rank: Optional[str], state: SlotState, conf: float, role: str, ts: float,
                  value: Optional[int] = None) -> CardSlot:
        round_id, seat, hand, pos = key
        slot = CardSlot(
            uid=self._uid(key),
            shoe_id=self.shoe_id,
            round_id=round_id,
            seat=seat,
            hand=hand,
            position=pos,
            state=SlotState.UNSEEN,
            rank=None,
            confidence=conf,
            role=role,
            ts=ts,
        )
        self.slots[key] = slot
        self.card_log.append(slot)
        self.n_unseen += 1  # provisional; adjusted by _set_state / _count_into_slot
        if state is SlotState.COUNTED:
            assert rank is not None or value is not None
            self._count_into_slot(slot, rank, conf, ts, value=value)
        elif state is SlotState.MISSED:
            self._set_state(slot, SlotState.MISSED)
        return slot

    def _dec_state(self, state: SlotState) -> None:
        if state is SlotState.COUNTED:
            self.n_counted -= 1
        elif state is SlotState.UNSEEN:
            self.n_unseen -= 1
        else:
            self.n_missed -= 1

    def _inc_state(self, state: SlotState) -> None:
        if state is SlotState.COUNTED:
            self.n_counted += 1
        elif state is SlotState.UNSEEN:
            self.n_unseen += 1
        else:
            self.n_missed += 1

    def _set_state(self, slot: CardSlot, state: SlotState) -> None:
        self._dec_state(slot.state)
        slot.state = state
        self._inc_state(state)
        self._sync_missed_issue()

    def _count_into_slot(self, slot: CardSlot, rank: Optional[str], conf: float, ts: float,
                         value: Optional[int] = None) -> None:
        """Count a card into ``slot``: by ``rank``, or VALUE-ONLY (``rank=None``, ``value`` 1..10).

        A value-only card adds its value's tag and removes one card of that value index from the
        composition (index 10 = "one of the ten-valued ranks"); no rank is ever assigned to it."""
        idx = RANK_TO_INDEX[rank] if rank is not None else value
        if idx is None or not 1 <= int(idx) <= 10:
            raise ValueError("a counted card needs a rank or a value 1..10")
        idx = int(idx)
        self._dec_state(slot.state)
        slot.state = SlotState.COUNTED
        self.n_counted += 1
        slot.rank = rank
        slot.value = idx
        slot.confidence = conf
        slot.ts = ts or slot.ts
        slot.tag = self.system.tags[idx]
        self.running_count += slot.tag
        self.removed_by_index[idx] += 1
        slot.flagged = conf < self.config.flag_card_confidence
        if slot.flagged:
            self.n_flagged += 1
            self._error("uncertain", f"card {rank or f'value {idx}'} recognised with confidence {conf:.2f}", slot.uid,
                        slot.round_id)
        self.recog_error_var += (1.0 - conf) * 2.0 * self._tag_variance()
        self._sync_missed_issue()

    def _uncount(self, slot: CardSlot) -> None:
        idx = slot.value if slot.value is not None else RANK_TO_INDEX[slot.rank]
        self.running_count -= slot.tag
        self.removed_by_index[idx] -= 1
        if slot.flagged:
            self.n_flagged -= 1
        self.recog_error_var -= (1.0 - slot.confidence) * 2.0 * self._tag_variance()
        self.recog_error_var = max(self.recog_error_var, 0.0)
        self.n_counted -= 1
        slot.state = SlotState.UNSEEN
        self.n_unseen += 1

    def _drop_slot(self, slot: CardSlot) -> None:
        """Remove a slot that turned out to duplicate another one."""
        if slot.state is SlotState.COUNTED:
            self._uncount(slot)  # -> UNSEEN
        self._dec_state(slot.state)
        for k, v in list(self.slots.items()):
            if v is slot:
                del self.slots[k]
        self.card_log = [c for c in self.card_log if c is not slot]
        self._sync_missed_issue()

    def _sync_missed_issue(self) -> None:
        if self.n_missed > 0 or self.unaccounted_reported is not None:
            self.issues.add(Issue.MISSED_CARDS)
        else:
            self.issues.discard(Issue.MISSED_CARDS)

    def _tag_variance(self) -> float:
        tags = self.system.tags
        n = 52.0
        mean = sum(tags[i] * CARDS_PER_DECK_BY_INDEX[i] for i in tags) / n
        return sum(CARDS_PER_DECK_BY_INDEX[i] * (tags[i] - mean) ** 2 for i in tags) / n

    def _check_integrity(self, notices: list[Notice]) -> None:
        if self.cards_removed() > self.total_cards and Issue.OVERFLOW not in self.issues:
            self.issues.add(Issue.OVERFLOW)
            self._error("composition", f"{self.cards_removed()} cards removed from a {self.total_cards}-card shoe")
        for idx, n in self.removed_by_index.items():
            limit = CARDS_PER_DECK_BY_INDEX[idx] * self.rules.decks
            if n > limit and Issue.COMPOSITION_IMPOSSIBLE not in self.issues:
                self.issues.add(Issue.COMPOSITION_IMPOSSIBLE)
                self._error("composition", f"{n} cards of value {INDEX_TO_RANK[idx]} observed; shoe holds {limit}")

    def _error(self, kind: str, detail: str, uid: Optional[str] = None, round_id: Optional[str] = None) -> None:
        self.errors.append(RecognitionIssue(time.time(), kind, detail, uid, round_id))
        if len(self.errors) > self.history_limit:
            del self.errors[: len(self.errors) - self.history_limit]

    def _issue_summary(self) -> str:
        return "; ".join(ISSUE_TEXT[i] for i in sorted(self.issues, key=lambda x: x.value))

    def _record_history(self, ts: Optional[float], round_id: Optional[str], kind: str) -> None:
        snap = self.snapshot()
        point = {
            "ts": ts if ts is not None else time.time(),
            "shoe_id": self.shoe_id,
            "round_id": round_id,
            "kind": kind,
            "running_count": snap.running_count,
            "true_count": snap.true_count,
            "true_count_raw": snap.true_count_raw,
            "decks_remaining": snap.decks_remaining,
            "penetration_pct": snap.penetration_pct,
            "status": snap.status.value,
            "confidence": snap.confidence,
        }
        self.history.append(point)
        if len(self.history) > self.history_limit:
            del self.history[: len(self.history) - self.history_limit]
        if snap.true_count_raw is not None and snap.status is CountStatus.VALID:
            r = self.shoe_record
            r.max_true_count = snap.true_count_raw if r.max_true_count is None else max(r.max_true_count, snap.true_count_raw)
            r.min_true_count = snap.true_count_raw if r.min_true_count is None else min(r.min_true_count, snap.true_count_raw)

    # ------------------------------------------------------------------ snapshot
    def snapshot(self) -> CountSnapshot:
        removed = self.cards_removed()
        remaining = max(self.total_cards - removed, 0)
        decks_exact = estimate_decks_remaining(remaining, DeckEstimation.EXACT)
        decks_est = estimate_decks_remaining(remaining, self.config.deck_estimation)
        status = self.status
        # Unknown cards whose tags are not in the running count: unseen face-down cards,
        # missed cards, and (mid-shoe) cards dealt before we joined if the provider reported them.
        own = self.n_counted + self.n_unseen + self.n_missed
        pre_join_unknown = max(self.reported_cards_dealt - own, 0)
        n_unknown = self.n_unseen + self.n_missed + pre_join_unknown
        var = self.recog_error_var + n_unknown * self._tag_variance()

        tc_raw = true_count(self.running_count, decks_est, TrueCountRounding.EXACT, system=self.system, initial_decks=self.rules.decks)
        tc = round_true_count(tc_raw, self.config.rounding)
        tc_std = math.sqrt(max(var, 0.0)) / decks_exact
        if status is CountStatus.VALID:
            # probability the true count estimate is within +/-0.5 of the actual value
            confidence = 1.0 if tc_std <= 1e-9 else math.erf(0.5 / (tc_std * math.sqrt(2)))
        else:
            confidence = 0.0

        comp: Optional[dict[str, int]] = None
        if status in (CountStatus.VALID,):
            comp = {
                INDEX_TO_RANK[i]: CARDS_PER_DECK_BY_INDEX[i] * self.rules.decks - self.removed_by_index[i]
                for i in range(1, 11)
            }
        decks_reliable = status is not CountStatus.INCOMPLETE or self.reported_cards_dealt > 0
        return CountSnapshot(
            table_id=self.table_id,
            shoe_id=self.shoe_id,
            shoe_number=self.shoe_number,
            system=self.system.key,
            status=status,
            issues=sorted(i.value for i in self.issues),
            issue_text=[ISSUE_TEXT[i] for i in sorted(self.issues, key=lambda x: x.value)],
            running_count=self.running_count,
            true_count=tc,
            true_count_raw=tc_raw,
            true_count_std=tc_std,
            cards_counted=self.n_counted,
            cards_unseen=self.n_unseen,
            cards_missed=self.n_missed,
            cards_removed=removed,
            cards_remaining=remaining,
            decks_remaining=decks_est,
            decks_estimate_reliable=decks_reliable,
            penetration_pct=100.0 * removed / self.total_cards,
            composition_remaining=comp,
            composition_complete=comp is not None and n_unknown == 0,
            confidence=confidence,
            flagged_cards=self.n_flagged,
            duplicates_suppressed=self.duplicates_suppressed,
            rounds_in_shoe=self.rounds_in_shoe,
            current_round=self.current_round,
            phase=self.phase.value,
            connected=self.connected,
            cut_card_seen=self.cut_card_seen,
            last_event_ts=self.last_event_ts,
            last_received_ts=self.last_received_ts,
            initial_cards=self.total_cards,
        )

    # ------------------------------------------------------------------ views
    def card_history(self, limit: int | None = None) -> list[dict]:
        items = self.card_log if limit is None else self.card_log[-limit:]
        return [s.to_dict() for s in items]

    def shoe_history(self) -> list[dict]:
        return [s.to_dict() for s in self.shoes]

    def error_log(self, limit: int = 500) -> list[dict]:
        return [e.to_dict() for e in self.errors[-limit:]]
