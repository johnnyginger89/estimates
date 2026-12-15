"""Frame-to-frame card tracking: turns per-frame detections into table events.

The tracker is what makes vision safe for counting:

* **No double counting.** Every physical card is a *track* (matched frame to
  frame by its corner position / IoU inside its seat). A track emits
  :class:`~bjradar.core.events.CardObserved` once, after its reading has been
  stable for ``stable_frames`` consecutive frames; a later reading of the same
  slot is never re-emitted. The slot key is ``(round, seat, hand, position)``;
  positions are assigned left to right in emission order inside a hand.
* **Never guess.** A face-up card whose rank cannot be read with
  ``confidence >= min_card_confidence`` for ``missed_frames`` frames is
  reported as :class:`~bjradar.core.events.CardMissed` (which invalidates the
  count in the core tracker). If it later becomes readable the card is
  reported (the core then restores the slot). A face-down card is reported with
  ``rank=None`` and later, when turned over, with its rank (same slot).
* **Conflicts are surfaced, not hidden.** If an emitted card is later read as a
  different value with high confidence, that reading is reported too, so the
  core marks the count as conflicting (``report_conflicts``).
* **Splits.** When an emitted pair moves into two hand groups of a seat, a
  :class:`~bjradar.core.events.HandSplit` is emitted and the moved card keeps
  its identity (the core moves ``(hand, 1)`` to ``(new_hand, 0)``). While a
  possible split is in progress, a new detection that could be the moved card
  is held back instead of being counted as a new card.
* **Rounds.** ``RoundStarted`` precedes the first card of a round (cards on an
  empty table); ``RoundEnded`` is emitted after the dealer / seat areas have
  been empty for ``clear_frames`` frames. Cards that were visible but never
  resolved by then are reported as missed.
* **Burn cards** shown in the burn area are reported with
  ``round_id = burn_round_id`` (``"shoe-start"``) and ``seat="burn"``. A reported
  burn card is remembered (by position) until :meth:`FrameTracker.forget_burn_cards`,
  so a burn card that reappears after a long dropout is never reported again.
* **Capture gaps invalidate.** When the tracker cannot know what happened on the
  table it says so with ``ConnectionLost`` + ``ConnectionRestored(gap_free=False)``
  (the core then marks the count invalid) instead of guessing: frames that do not
  show the table (``process(..., view_ok=False)``: black / buffering frame, camera
  cut, overlay) never end a round and, after ``blind_gap_frames`` of them, are a
  gap; so is a long pause between frame timestamps; so are reported cards that
  vanish for a few frames and reappear, or reappear together on the spots of the
  last ended round, however long the table looked empty (it was hidden - e.g. a
  felt-coloured close-up - not cleared; the cards keep their identity).
* **Nothing is dropped silently.** A card seen face up but never read is reported
  missed - at round end or when its track goes stale.

All events carry ``source=EventSource.VISION``.
"""

from __future__ import annotations

import math
import time
import uuid
import statistics
from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Collection, Optional, Sequence, Union

from ..core.cards import RANK_TO_INDEX, hand_total  # noqa: F401
from ..core.events import (
    CardMissed,
    CardObserved,
    CardRole,
    ConnectionLost,
    ConnectionRestored,
    EventSource,
    HandSplit,
    RoundEnded,
    RoundStarted,
)
from ..core.rules import SurrenderRule, TableRules
from .detector import Detection
from .layout import Assignment, SeatId, TableLayout, default_layout


@dataclass
class TrackerConfig:
    #: consecutive readings (frames in which the card was detected) that must agree before it is reported;
    #: frames in which the card was not detected at all are neutral
    stable_frames: int = 3
    #: face-up frames without a confident stable reading before the card is reported as missed
    missed_frames: int = 8
    #: frames with an empty dealer + seat area before the round is considered over
    clear_frames: int = 4
    #: unreported tracks seen in fewer than ``keep_min_hits`` frames are dropped after this many
    #: consecutive frames without a detection (transient false detections)
    drop_after: int = 3
    keep_min_hits: int = 2
    #: unreported tracks seen more often survive this many frames without a detection (intermittent
    #: detections keep their votes); then - or at round end, whichever comes first - they are reported
    #: missed (face up) or face down, never silently lost
    stale_after: int = 40
    #: match radius for the top-left corner (fraction of the card width)
    corner_match_frac: float = 0.25
    iou_threshold: float = 0.5
    #: confidence a stable reading needs to be reported (core ``CountConfig.min_card_confidence``)
    min_card_confidence: float = 0.60
    #: per-frame reads below this confidence count as "unreadable" for that frame
    vote_min_confidence: float = 0.30
    #: confidence a contradicting reading of an already reported card needs to be reported as a conflict
    conflict_confidence: float = 0.90
    report_conflicts: bool = True
    #: report a card first missed and later read (core restores the slot)
    allow_recovery: bool = True
    #: unresolved tracks seen at least this many frames are reported missed when the table clears
    miss_unresolved_min_hits: int = 2
    burn_round_id: str = "shoe-start"
    #: no longer used: reported burn-area cards are kept until :meth:`FrameTracker.forget_burn_cards`
    #: (forgetting them on a dropout re-reported the same burn card when it was detected again)
    burn_forget_frames: int = 8
    #: frames a possible split card is held back before it is treated as a new card
    split_hold_frames: int = 12
    #: prefix for round ids (default: random per tracker instance, so restarts never reuse ids)
    round_prefix: Optional[str] = None
    #: aggregation window (face-up readings) for the reported confidence
    vote_window: int = 8
    #: an unreported track this close (fraction of the card width, index corners) to a reported card is
    #: the same card seen through a slightly misplaced detection and is merged into it
    duplicate_corner_frac: float = 0.35
    #: ... unless both were detected in one frame with their index corners further apart than this
    #: (the detector's own duplicate radius): two simultaneous distinct detections are two cards
    distinct_corner_frac: float = 0.25
    #: the anchor moves by more than this (fraction of the card width) only when two consecutive
    #: consistent detections agree on the new place (a single misplaced detection never moves it)
    anchor_move_frac: float = 0.15
    # ---- capture gaps (the tracker cannot know what happened: invalidate, never guess) ----
    #: consecutive frames that do not show the table (``view_ok=False``) before a capture gap is
    #: declared while cards are tracked / while the table is idle
    blind_gap_frames: int = 4
    blind_idle_gap_frames: int = 16
    #: a pause between two frame timestamps longer than ``max(frame_gap_min_s, clear_frames x the
    #: typical frame interval)`` is a capture gap; while the table is idle the bound is
    #: ``max(frame_gap_idle_min_s, blind_idle_gap_frames x interval)``
    frame_gap_min_s: float = 2.0
    frame_gap_idle_min_s: float = 8.0
    #: reported cards that reappear after at least this many consecutive empty frames (before the
    #: round end) were hidden - or a new round was dealt onto the same spots: invalidate
    reappear_blank_frames: int = 2
    #: the reported cards of the last ended round are remembered ("ghosts") until the next round
    #: starts - however long the table looks empty (a felt-coloured close-up looks exactly like an
    #: empty table). A new card on a ghost's spot (match radius) that does not confidently read
    #: another value is held back ("pending": not reported, does not start a round). Pending cards
    #: are the ended round's cards seen again (they keep their identity, the round is resumed and
    #: the count is invalidated) when ``ghost_confirm_cards`` of them read the ghosts' values and
    #: one of them breaks the dealing order (a second card of a hand before the dealer's card / its
    #: own first card, two cards of a hand appearing together, ``burst_min_cards`` appearing together).
    #: A hand's second card that arrives in dealing order (after the dealer's card, frames after its
    #: hand's first card) means a new round dealt onto the same spots with the same values: they are
    #: released, as they are when a genuine new card (not on a ghost spot, or another value) starts a
    #: new round. A table that clears again with only pending cards was hidden: invalidated, nothing
    #: reported.
    ghost_confirm_cards: int = 2
    #: frames within which new cards count as "appearing together" (camera-move fallback)
    ghost_burst_frames: int = 2
    #: reported cards of the current round that are not detected while new cards with the same values
    #: appear together (within ``ghost_burst_frames``) displaced by one common offset, in at least
    #: ``shift_min_cards`` cards and two different seats / the dealer area, while no reported card of
    #: the round is still detected at its place, mean the camera moved (fallback for an unregistered
    #: move): the cards keep their identity (never reported again) and the count is invalidated
    shift_min_cards: int = 2
    # ---- identity of displaced cards (a card pushed / a hand slid / a misregistered view) ----
    #: a new card within ``link_max_frac`` card widths of a reported card of the same seat / dealer
    #: area that is not detected any more, with a compatible value, is *linked* to it (not reported):
    #: if the original comes back while the new card is there, they are two cards (the new one is
    #: reported, late); if the new card reads another value it is a new card; if it reads the same
    #: value stably while the original stays away, it *is* the original, moved: it takes over its
    #: identity - silently when ``>= 2`` cards of the seat moved together by one offset (a hand slid /
    #: a pushed stack), otherwise the count is invalidated (a covered card next to a new card of the
    #: same value looks the same). A link still unresolved when the round ends is dropped if it is
    #: within ``duplicate_corner_frac`` of the original (a stray duplicate), otherwise reported missed.
    link_max_frac: float = 1.5
    # ---- view events ----
    #: ``burst_min_cards`` or more new cards first detected in one frame that follows a frame showing
    #: the table (cards are dealt one at a time) are a view event, not dealing: cards matching (one
    #: common offset up to ``link_max_frac`` card widths, same values, two or more seats / the dealer
    #: area) reported cards that are not detected / the ghosts keep their identity and the count is
    #: invalidated; unmatched ones are counted, but if any hand received
    #: more than ``burst_max_per_hand`` of them at once during a round the count is invalidated too
    #: (on an empty table - a new round - nothing can have been missed). 0 disables.
    burst_min_cards: int = 3
    burst_max_per_hand: int = 2
    # ---- round-end consistency checks (need ``rules``; skipped while rules are unknown) ----
    #: table rules for the blackjack-structure checks at the round end: a player hand with one card
    #: while the dealer has two or more, or a dealer that stopped below 17 while a live player hand
    #: remained, lost a card (reported missed); a card after a hand's hard total passed 21, or a
    #: dealer card after the dealer stood, cannot exist (the count is invalidated)
    rules: Optional[TableRules] = None
    #: fan-gap check: inside one hand (3+ cards, one hand group) a gap between neighbouring index
    #: corners of ``fan_gap_ratio`` times the hand's typical fan step (up to ``fan_gap_max_ratio``)
    #: means a card in between was never seen: reported missed. 0 disables.
    fan_gap_ratio: float = 1.7
    fan_gap_max_ratio: float = 2.6
    #: a reported card whose (confirmed) position jumps along the fan direction (to the right) by
    #: ``anchor_move_frac`` to ``corner_match_frac`` card widths (a move the tracker sees as the same
    #: card), alone (no other card of its hand moving with it; not one of a pair, which may be split),
    #: may be a card of the same value put on it in a fan tighter than the match radius: invalidate
    fan_jump_check: bool = True


@dataclass
class _Obs:
    kind: str  # "down" | "rank" | "unknown"
    value: Optional[int] = None
    rank: Optional[str] = None
    conf: float = 0.0


@dataclass
class _Track:
    tid: int
    region: str
    seat: SeatId
    det: Detection
    first_frame: int
    last_frame: int
    group: int = 0
    hits: int = 0
    misses: int = 0
    obs: deque = field(default_factory=lambda: deque(maxlen=64))
    hand: Optional[int] = None
    position: Optional[int] = None
    round_id: Optional[str] = None
    emitted_down: bool = False
    emitted_value: Optional[int] = None
    emitted_rank: Optional[str] = None
    missed_emitted: bool = False
    conflict_reported: bool = False
    down_streak: int = 0
    val_streak: int = 0
    val_streak_value: Optional[int] = None
    faceup_unresolved: int = 0
    held_since: Optional[int] = None
    anchor: Optional[Detection] = None  # last detection whose reading agreed with the track (robust position)
    anchor_candidate: Optional[Detection] = None  # a far consistent detection waiting for confirmation
    jump: Optional[tuple] = None  # (dx, dy, frame) of the last confirmed large anchor move
    #: reported tracks this (unreported) track was detected together with in one frame, close by: two
    #: simultaneous distinct detections are two cards, never a duplicate of one
    coexisted: set = field(default_factory=set)
    #: ghost (reported card of the ended round) on whose spot this unreported track appeared: held back
    pending: Optional["_Track"] = None
    #: reported card of the round (not detected any more) this unreported track may be, moved: held back
    link: Optional["_Track"] = None
    link_frame: int = 0
    link_rigid: bool = False

    @property
    def reported(self) -> bool:
        return self.position is not None

    def majority_value(self) -> Optional[int]:
        vals = [o.value for o in self.obs if o.kind == "rank"]
        if not vals:
            return None
        return Counter(vals).most_common(1)[0][0]


@dataclass
class _SeatState:
    hand_order: list[int] = field(default_factory=lambda: [0])
    next_hand: int = 1
    next_pos: dict[int, int] = field(default_factory=dict)
    split_streak: dict[int, int] = field(default_factory=dict)


@dataclass
class TrackerStats:
    frames: int = 0
    rounds_started: int = 0
    rounds_ended: int = 0
    cards_reported: int = 0
    face_down_reported: int = 0
    cards_missed: int = 0
    conflicts_reported: int = 0
    splits: int = 0
    tracks_created: int = 0
    capture_gaps: int = 0
    no_view_frames: int = 0


def _iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax0, ay0, aw, ah = a
    bx0, by0, bw, bh = b
    ix = max(0, min(ax0 + aw, bx0 + bw) - max(ax0, bx0))
    iy = max(0, min(ay0 + ah, by0 + bh) - max(ay0, by0))
    inter = ix * iy
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


class FrameTracker:
    """Per-table multi-frame card tracker (see module docstring)."""

    def __init__(self, table_id: str, layout: Optional[TableLayout] = None, config: Optional[TrackerConfig] = None,
                 *, frame_shape: Optional[tuple[int, ...]] = None) -> None:
        self.table_id = table_id
        self.layout = layout or default_layout()
        self.config = config or TrackerConfig()
        self.frame_shape = frame_shape
        self.prefix = self.config.round_prefix if self.config.round_prefix is not None else f"vr{uuid.uuid4().hex[:6]}-"
        self.stats = TrackerStats()
        self._frame = 0
        self._next_tid = 1
        self._tracks: list[_Track] = []
        self._seats: dict[SeatId, _SeatState] = {}
        self._round_id: Optional[str] = None
        self._round_n = 0
        self._clear = 0
        self._burn_pos = 0
        # capture-gap state
        self._last_ts: Optional[float] = None
        self._dts: deque = deque(maxlen=32)  # recent frame intervals (typical frame period)
        self._blind = 0  # consecutive frames that did not show the table
        self._gap_open = False  # ConnectionLost emitted, ConnectionRestored pending
        # reported tracks of the round that just ended (to recognise a hidden - not cleared - table)
        self._ghosts: list[_Track] = []
        self._ghost_round: Optional[str] = None
        self._ghost_seats: dict[SeatId, _SeatState] = {}
        self._ghost_frame = 0
        self._ghost_hit = False
        self._resumed = False  # the current round was resumed by returning ghosts (its RoundEnded was sent)
        self._released: list[_Track] = []  # pending tracks released by a new round (decided when it starts)
        self._partial = 0  # consecutive frames with part of the table out of view

    # ------------------------------------------------------------------ public API
    @property
    def round_id(self) -> Optional[str]:
        return self._round_id

    @property
    def tracks(self) -> list[_Track]:
        return list(self._tracks)

    def forget_burn_cards(self) -> None:
        """Forget burn-area cards (call on a new shoe so a new burn card is never suppressed).

        Burn positions restart at 0: if this was called on a false new-shoe signal and an old burn
        card is reported again, it lands on its old slot (the core de-duplicates it) instead of a
        new one (which would count it twice).
        """
        self._tracks = [t for t in self._tracks if t.region != "burn"]
        self._burn_pos = 0

    def process(self, detections: Sequence[Detection], ts: Optional[float] = None,
                frame_shape: Optional[tuple[int, ...]] = None, *, view_ok: bool = True,
                hidden: Collection = ()) -> list:
        """Consume one frame's detections; return the events it produces (in order).

        ``view_ok=False`` marks a frame that does not show the table (black / buffering frame,
        camera cut, overlay, unregistrable view; see :mod:`bjradar.recognition.view`): its detections
        are ignored, it never counts towards a round end, and a run of such frames is a capture gap.
        ``hidden`` lists the regions ``(kind, seat)`` (``("dealer", "dealer")``, ``("seat", 3)``) that
        the frame does not show completely (a camera moved so they are cut by the frame edge): their
        detections are ignored and their cards are frozen, the frame cannot end a round, and a run of
        ``blind_gap_frames`` such frames while cards are on the table is a capture gap (cards could be
        dealt there unseen).
        """
        ts = time.time() if ts is None else float(ts)
        shape = frame_shape or self.frame_shape
        if shape is None:
            raise ValueError("frame_shape is required (pass it here or to the constructor)")
        self.frame_shape = shape
        self.stats.frames += 1
        cfg = self.config
        events: list = self._check_frame_gap(ts)
        continuous = not events and self._blind == 0
        if not view_ok:
            # the table is not visible: nothing can be concluded from this frame (tracks are frozen)
            self.stats.no_view_frames += 1
            self._blind += 1
            limit = cfg.blind_gap_frames if self._has_table_tracks() else cfg.blind_idle_gap_frames
            if self._blind >= limit:
                events.extend(self._lost(ts, f"vision: table not visible for {self._blind} frames"))
            return events
        self._blind = 0
        hidden = frozenset((k, s) for k, s in hidden if k != "burn")
        if hidden:
            self._partial += 1
            if self._partial >= cfg.blind_gap_frames and self._has_table_tracks():
                events.extend(self._lost(ts, f"vision: part of the table not in view for {self._partial} frames"))
        else:
            self._partial = 0
        if self._gap_open and not hidden:
            events.append(self._restored(ts))
        self._frame += 1
        self._released = []
        prev_clear = self._clear
        invalid_reasons: list[str] = []

        assigns = [a for a in self.layout.assign(detections, shape) if (a.region, a.seat) not in hidden]
        by_key: dict[tuple, list[Assignment]] = {}
        for a in assigns:
            by_key.setdefault((a.region, a.seat), []).append(a)

        matched: dict[int, Assignment] = {}  # tid -> assignment
        free: dict[tuple, list[Assignment]] = {}
        for key, alist in by_key.items():
            tracks = [t for t in self._tracks if (t.region, t.seat) == key]
            m, unmatched = self._match(tracks, alist)
            matched.update(m)
            free[key] = unmatched

        # A fanned hand reaching the neighbouring seat's first card makes the layout group both seats'
        # cards into one hand (given to one seat). A card already tracked in another seat keeps its
        # identity there (identity is the position on the table): it is never reported again elsewhere.
        for key in list(free):
            if key[0] != "seat" or not free[key]:
                continue
            others = [t for t in self._tracks if t.region == "seat" and t.seat != key[1] and t.tid not in matched]
            if not others:
                continue
            m, unmatched = self._match(others, free[key])
            by_tid0 = {t.tid: t for t in others}
            for tid, a in m.items():
                t = by_tid0[tid]
                matched[tid] = Assignment(a.detection, t.region, t.seat, t.group, a.order, a.n_groups)
            free[key] = unmatched

        # tracks without a detection this frame (cards in a hidden region are frozen)
        stale: list[_Track] = []
        for t in list(self._tracks):
            if t.tid in matched or (t.region, t.seat) in hidden:
                continue
            t.misses += 1
            if t.reported:
                continue  # reported cards (burn cards included) live until the round end / forget_burn_cards
            if t.hits < cfg.keep_min_hits:
                if t.misses > cfg.drop_after:
                    self._tracks.remove(t)  # transient false detection
            elif t.misses > cfg.stale_after:
                self._tracks.remove(t)
                if t.pending is not None:
                    invalid_reasons.append("vision: a card seen on the spot of the ended round's card left")
                elif t.link is None:
                    stale.append(t)  # a card that was seen: reported below, never dropped silently
                elif not self._stray(t):
                    stale.append(t)
        if stale:
            events.extend(self._resolve_unreported(stale, ts, "card left the view before it was recognised"))

        # splits (may consume free detections)
        for key in list(by_key):
            if key[0] == "seat":
                events.extend(self._check_split(key[1], matched, free, by_key[key], ts))

        # new tracks for the remaining free detections
        new_tracks: list[_Track] = []
        for key, alist in free.items():
            for a in alist:
                t = _Track(self._next_tid, a.region, a.seat, a.detection, self._frame, self._frame, a.group)
                self._next_tid += 1
                self.stats.tracks_created += 1
                self._tracks.append(t)
                matched[t.tid] = a
                new_tracks.append(t)

        # many cards appearing at once: a view event (cards are dealt one at a time)
        burst_reason = self._check_burst(new_tracks, matched, hidden, continuous)
        if burst_reason:
            invalid_reasons.append(burst_reason)
        # cards reappearing on the spots of the round that ended: the table was hidden, not cleared
        reason = self._check_ghosts(matched)
        if reason:
            invalid_reasons.append(reason)
        # the round's reported cards all jumped to new places at once: the camera moved / zoomed
        shift_reason = self._check_shift(matched, hidden)
        if shift_reason:
            invalid_reasons.append(shift_reason)

        # duplicate tracks of one physical card (e.g. created from an off-by-a-few-pixels detection)
        self._merge_duplicates(matched)
        # new cards next to a reported card that is not detected any more: that card, moved?
        link_reason = self._check_links(matched, hidden)
        if link_reason:
            invalid_reasons.append(link_reason)

        # reported cards that vanished for several frames and came back: hidden (camera / overlay /
        # stall) or a new round dealt onto the same spots - the tracker cannot tell, so it invalidates
        if prev_clear >= cfg.reappear_blank_frames and not reason and any(
                t.reported and t.region != "burn" and t.tid in matched for t in self._tracks):
            invalid_reasons.append(f"vision: cards vanished for {prev_clear} frames and reappeared")
        if invalid_reasons:
            events.extend(self._invalidate(ts, invalid_reasons[0]))

        # observations
        by_tid = {t.tid: t for t in self._tracks}
        for tid, a in matched.items():
            t = by_tid.get(tid)
            if t is None:
                continue
            self._observe(t, a)

        # holds for possible split cards
        self._update_holds(matched)
        jump_reason = self._check_jumps()
        if jump_reason:
            events.extend(self._invalidate(ts, jump_reason))

        # emissions, ordered left to right / dealer first
        def order(t: _Track) -> tuple:
            return t.region != "burn", t.seat != "dealer", str(t.seat), t.det.bbox[0]

        pending: list[tuple[_Track, object]] = []
        for t in sorted((by_tid[tid] for tid in matched if tid in by_tid), key=order):
            pending.extend(self._decide(t, ts, matched[t.tid]))
        table_events = [ev for t, ev in pending if t.region != "burn"]
        if table_events and self._round_id is None:
            events.append(self._start_round(ts))
            # held-back cards on the ended round's spots belong to this new round after all
            for t in sorted((t for t in self._released if t.tid in matched and t in self._tracks), key=order):
                pending.extend(self._decide(t, ts, matched[t.tid]))
            self._released = []
        for t, ev in pending:
            events.append(self._finalise(t, ev, ts))

        # round end (a frame that does not show the whole table cannot end it)
        table_dets = any(a.region in ("dealer", "seat") for a in assigns)
        if table_dets or hidden:
            self._clear = 0
        else:
            self._clear += 1
            if self._clear >= cfg.clear_frames:
                events.extend(self._end_round(ts))
        return events

    # ------------------------------------------------------------------ capture gaps
    def _has_table_tracks(self) -> bool:
        return self._round_id is not None or any(t.region != "burn" for t in self._tracks)

    def _check_frame_gap(self, ts: float) -> list:
        """A pause between frame timestamps long enough for cards to come and go unseen is a gap."""
        cfg = self.config
        last, self._last_ts = self._last_ts, ts
        if last is None:
            return []
        dt = ts - last
        if dt <= 0:
            return []  # timestamps restarted / not monotonic: no information
        period = statistics.median(self._dts) if len(self._dts) >= 3 else 0.0
        if self._has_table_tracks():
            bound = max(cfg.frame_gap_min_s, cfg.clear_frames * period)
        else:
            bound = max(cfg.frame_gap_idle_min_s, cfg.blind_idle_gap_frames * period)
        if dt > bound:
            return self._lost(ts, f"vision: no frame for {dt:.1f} s (capture gap)")
        self._dts.append(dt)
        return []

    def _lost(self, ts: float, reason: str) -> list:
        if self._gap_open:
            return []
        self._gap_open = True
        self.stats.capture_gaps += 1
        return [ConnectionLost(table_id=self.table_id, ts=ts, source=EventSource.VISION, reason=reason)]

    def _restored(self, ts: float) -> ConnectionRestored:
        self._gap_open = False
        return ConnectionRestored(table_id=self.table_id, ts=ts, source=EventSource.VISION, gap_free=False)

    def _invalidate(self, ts: float, reason: str) -> list:
        """Tell the core that cards may have been missed: a gap that is already over."""
        out = self._lost(ts, reason)
        if out:
            out.append(self._restored(ts))
        return out

    def _reading(self, t: _Track, a: Optional[Assignment]) -> Optional[tuple[str, Optional[int]]]:
        """What an unreported track shows so far (this frame's detection included): ``("down", None)``,
        ``("rank", value)`` (majority of the readable frames) or None (nothing readable)."""
        cfg = self.config
        obs = list(t.obs)
        if a is not None:
            d = a.detection
            if not d.face_up:
                obs.append(_Obs("down"))
            elif d.rank is not None and d.confidence >= cfg.vote_min_confidence:
                obs.append(_Obs("rank", RANK_TO_INDEX[d.rank], d.rank, d.confidence))
            else:
                obs.append(_Obs("unknown"))
        if obs and all(o.kind == "down" for o in obs):
            return "down", None
        vals = [o.value for o in obs if o.kind == "rank"]
        if not vals:
            return None
        return "rank", Counter(vals).most_common(1)[0][0]

    def _ghost_value_match(self, t: _Track, g: _Track, a: Optional[Assignment]) -> Optional[bool]:
        """Does unreported track ``t`` show ghost ``g``'s value? True / False (confidently another) / None."""
        r = self._reading(t, a)
        conf = self._confident_value(t, a)
        if g.emitted_value is not None:
            if conf is not None and conf != g.emitted_value:
                return False
            if r is not None and r[0] == "rank" and r[1] == g.emitted_value:
                return True
            return None
        if g.emitted_down:  # a face-down ghost (hole card never revealed)
            if conf is not None:
                return False
            return True if r is not None and r[0] == "down" else None
        return None

    def _check_ghosts(self, matched: dict[int, Assignment]) -> Optional[str]:
        """Hold back new cards on the spots of the round that ended; resume it when they are its cards.

        The ended round's reported cards ("ghosts") are remembered until the next round starts,
        however long the table looked empty. A new card on a ghost's spot that does not confidently
        read another value is *pending*: not reported and not starting a round. The pending cards are
        the ended round's cards seen again - the table was hidden, not cleared - when
        ``ghost_confirm_cards`` of them read their ghosts' values and the dealing order is broken (a
        hand's second card while no dealer card / no first card of that hand is on the table, or
        appearing together with its first card; ``burst_min_cards`` appearing together): the round is
        resumed (no second ``RoundStarted`` /
        ``RoundEnded``), every ghost becomes a tracked card of it again, the pending cards take over
        their ghosts' identity (never reported twice) and the caller invalidates the count. A pending
        card that confidently reads another value is a new card (released at once); a hand's second
        card arriving in dealing order releases all of them (a new round dealt onto the same spots
        with the same values), and so does a new round started by any other card (:meth:`_start_round`).
        """
        cfg = self.config
        if not self._ghosts:
            return None
        if self._round_id is not None:
            self._ghosts = []  # a new round is under way: the old round's cards are gone
            return None
        taken = {t.pending.tid for t in self._tracks if t.pending is not None}
        for t in sorted((t for t in self._tracks if not t.reported and t.region != "burn" and t.tid in matched
                         and t.pending is None and t.first_frame == self._frame and t.link is None),
                        key=lambda t: t.det.bbox[0]):
            gs = [g for g in self._ghosts if (g.region, g.seat) == (t.region, t.seat) and g.tid not in taken]
            if not gs:
                continue
            m, _ = self._match(gs, [matched[t.tid]])
            if not m:
                continue
            g = next(g for g in gs if g.tid in m)
            if self._ghost_value_match(t, g, matched[t.tid]) is False:
                continue
            t.pending = g
            taken.add(g.tid)
        pend = [t for t in self._tracks if t.pending is not None]
        strong = []
        for t in pend:
            same = self._ghost_value_match(t, t.pending, matched.get(t.tid))
            if same is False:
                t.pending = None  # another card on that spot: a new card
            elif same:
                strong.append(t)
        if not strong:
            return None
        # dealing order: one card at a time; a hand's second card after the dealer's first card and
        # (with other cards in between) after the hand's first card
        violation = Counter(t.first_frame for t in pend).most_common(1)[0][1] >= max(2, cfg.burst_min_cards)
        consistent = False
        dealers = [o for o in self._tracks if o.region == "dealer" and (o.tid in matched or o.last_frame >= self._frame - 1)]
        for t in strong:
            g = t.pending
            if g.region != "seat" or (g.position or 0) < 1:
                continue
            mates = [o for o in self._tracks if o is not t and (o.region, o.seat) == (t.region, t.seat)
                     and (o.tid in matched or o.last_frame >= self._frame - 1)]
            if not dealers or not mates or max(o.first_frame for o in mates) >= t.first_frame - 1:
                violation = True
            elif min(o.first_frame for o in dealers) < t.first_frame:
                consistent = True
        if not violation and consistent:
            # a second card dealt in order: a new round dealt onto the old spots with the same values
            for t in pend:
                t.pending = None
            return None
        if not (violation and len(strong) >= cfg.ghost_confirm_cards):
            return None
        # the ended round's cards are back: resume it
        self._ghost_hit = True
        self._round_id, self._seats = self._ghost_round, self._ghost_seats
        self._resumed = True
        pend = [t for t in self._tracks if t.pending is not None]
        for t in pend:
            g = t.pending
            self._tracks.remove(t)
            if t.tid in matched:
                matched[g.tid] = matched.pop(t.tid)
            g.det, g.misses = t.det, 0
            if matched.get(g.tid) is not None:
                g.det = matched[g.tid].detection
        live = {t.tid for t in self._tracks}
        self._tracks.extend(g for g in self._ghosts if g.tid not in live)
        self._ghosts = []
        return f"vision: {len(pend)} cards reappeared on the spots of the round that ended"

    def _fit_offset(self, news: list[_Track], olds: list[_Track], matched: dict[int, Assignment],
                    min_pairs: int, weak: bool = True) -> tuple[list[tuple[_Track, _Track]], tuple[float, float]]:
        """Best common offset pairing new tracks with old (reported) ones of the same region and value.

        Every pair with a confidently equal value proposes an offset; the offset that pairs the most
        new tracks (index corner within the match radius of old + offset, value not confidently
        different) wins. Returns the pairs (empty if fewer than ``min_pairs`` same-value pairs agree).
        """
        cfg = self.config
        readings = {n.tid: self._reading(n, matched.get(n.tid)) for n in news}

        def same(n: _Track, o: _Track) -> Optional[bool]:
            r = readings[n.tid]
            if r is None:
                return None
            if r[0] == "down":
                return True if o.emitted_down and o.emitted_value is None else None
            return o.emitted_value is not None and r[1] == o.emitted_value

        def ref(o: _Track) -> Detection:
            return o.anchor if o.anchor is not None else o.det

        def pairs_for(dx: float, dy: float, allow_weak: bool) -> list[tuple[_Track, _Track]]:
            out, used = [], set()
            for n in sorted(news, key=lambda t: t.det.bbox[0]):
                d = matched[n.tid].detection if n.tid in matched else n.det
                best = None
                for o in olds:
                    if o.tid in used or o.region != n.region or ref(o).orientation != d.orientation:
                        continue
                    sv = same(n, o)
                    if sv is False or (sv is None and not allow_weak):
                        continue
                    r = ref(o)
                    err = math.hypot(d.corner[0] - r.corner[0] - dx, d.corner[1] - r.corner[1] - dy)
                    if err <= cfg.corner_match_frac * max(1.0, min(d.card_size)) and (best is None or err < best[0]):
                        best = (err, o)
                if best is not None:
                    used.add(best[1].tid)
                    out.append((n, best[1]))
            return out

        best_pairs: list[tuple[_Track, _Track]] = []
        best_shift = (0.0, 0.0)
        for n in news:
            d = matched[n.tid].detection if n.tid in matched else n.det
            for o in olds:
                if o.region != n.region or not same(n, o):
                    continue
                r = ref(o)
                dx, dy = d.corner[0] - r.corner[0], d.corner[1] - r.corner[1]
                p = pairs_for(dx, dy, allow_weak=False)
                if len(p) > len(best_pairs):
                    best_pairs, best_shift = p, (dx, dy)
        if len(best_pairs) < min_pairs:
            return [], best_shift
        return (pairs_for(*best_shift, allow_weak=True) if weak else best_pairs), best_shift

    def _adopt(self, n: _Track, o: _Track, matched: dict[int, Assignment]) -> None:
        """Reported track ``o`` takes over unreported track ``n`` (the same physical card)."""
        a = matched.pop(n.tid, None)
        if n in self._tracks:
            self._tracks.remove(n)
        if o not in self._tracks:
            self._tracks.append(o)
        d = a.detection if a is not None else n.det
        if a is not None:
            matched[o.tid] = Assignment(a.detection, o.region, o.seat, o.group, a.order, a.n_groups)
        o.det, o.anchor, o.anchor_candidate, o.misses = d, d, None, 0
        o.coexisted |= n.coexisted
        for t in self._tracks:  # links to the adopted track are void
            if t.link is n:
                t.link = None

    def _check_burst(self, new_tracks: list[_Track], matched: dict[int, Assignment], hidden: frozenset,
                     continuous: bool) -> Optional[str]:
        """``burst_min_cards`` or more cards first detected in one frame: a view event (see TrackerConfig)."""
        cfg = self.config
        news = [t for t in new_tracks if t.region != "burn" and t in self._tracks]
        if cfg.burst_min_cards <= 0 or len(news) < cfg.burst_min_cards or not continuous or self._frame <= 1:
            return None
        olds = [o for o in self._tracks if o.reported and o.region != "burn" and o.tid not in matched
                and (o.region, o.seat) not in hidden and o.round_id == self._round_id and self._round_id is not None]
        ghosts = list(self._ghosts) if self._round_id is None else []
        pairs, shift = self._fit_offset(news, olds + ghosts, matched, cfg.ghost_confirm_cards)
        cw = max(1.0, min(news[0].det.card_size))
        if pairs and (math.hypot(*shift) > cfg.link_max_frac * cw or len({(o.region, o.seat) for _, o in pairs}) < 2):
            pairs = []  # a far offset is registered by the pipeline; one hand alone is a link
        if pairs:
            gpairs = [(n, o) for n, o in pairs if o in ghosts]
            if gpairs and self._round_id is None:
                self._ghost_hit = True
                self._round_id, self._seats = self._ghost_round, self._ghost_seats
                self._resumed = True
                live = {t.tid for t in self._tracks}
                self._tracks.extend(g for g in self._ghosts if g.tid not in live)
                self._ghosts = []
            for n, o in pairs:
                self._adopt(n, o, matched)
            return (f"vision: {len(news)} cards appeared at once, {len(pairs)} of them known cards moved by "
                    f"({shift[0]:.0f}, {shift[1]:.0f}) px (view event)")
        per_hand = Counter((t.region, t.seat, t.group) for t in news)
        if self._round_id is not None and max(per_hand.values()) > cfg.burst_max_per_hand:
            return f"vision: {len(news)} unknown cards appeared at once (view event)"
        return None

    def _check_shift(self, matched: dict[int, Assignment], hidden: frozenset = frozenset()) -> Optional[str]:
        """Re-attach new tracks that are the current round's reported cards seen at shifted places.

        Fallback for a camera move (pan / zoom) the pipeline did not register: every card of the
        round looks like a new card. Cards are dealt one at a time and stay where they are put, so
        several new cards appearing together, each with the same value as a reported card of the round
        that is not detected any more, all displaced by one common offset (in two or more seats / the
        dealer area: a whole hand slid within one seat is a link, see :meth:`_check_links`), while no
        reported card of the round is still detected at its place (a camera move moves every card),
        are the same cards: they keep their identity and the count is invalidated (cards could have
        come and gone meanwhile).
        """
        cfg = self.config
        if self._round_id is None:
            return None
        if any(o.reported and o.region != "burn" and o.tid in matched and o.round_id == self._round_id
               for o in self._tracks):
            return None
        absent = [o for o in self._tracks if o.reported and o.region != "burn" and o.tid not in matched
                  and o.round_id == self._round_id and (o.region, o.seat) not in hidden]
        if len(absent) < cfg.shift_min_cards:
            return None
        cands = [t for t in self._tracks if not t.reported and t.region != "burn" and t.tid in matched
                 and t.first_frame > self._frame - cfg.ghost_burst_frames and t.pending is None]
        if len(cands) < cfg.shift_min_cards:
            return None
        pairs, shift = self._fit_offset(cands, absent, matched, cfg.shift_min_cards)
        if not pairs or math.hypot(*shift) <= cfg.corner_match_frac * max(1.0, min(pairs[0][0].det.card_size)):
            return None
        if len({(o.region, o.seat) for _, o in pairs}) < 2:
            return None
        for n, o in pairs:
            self._adopt(n, o, matched)
        return f"vision: {len(pairs)} cards jumped by ({shift[0]:.0f}, {shift[1]:.0f}) px at once (camera moved)"

    def _check_jumps(self) -> Optional[str]:
        """A reported card that jumped along the fan direction on its own (see ``fan_jump_check``)."""
        cfg = self.config
        if not cfg.fan_jump_check or self._round_id is None:
            return None
        jumped = [t for t in self._tracks if t.reported and t.region != "burn" and t.jump is not None
                  and t.jump[2] >= self._frame - 1 and t.round_id == self._round_id]
        for t in jumped:
            if t.jump[2] != self._frame:
                continue
            dx, dy = t.jump[0], t.jump[1]
            cw = max(1.0, min(t.det.card_size))
            if not cfg.anchor_move_frac * cw <= dx <= cfg.corner_match_frac * cw or abs(dy) >= dx:
                continue  # a larger move is a new track (a link), never a silent take-over
            hand = [o for o in self._tracks if o.reported and (o.region, o.seat, o.hand) == (t.region, t.seat, t.hand)]
            if len(hand) == 2 and hand[0].emitted_value == hand[1].emitted_value:
                continue  # a pair: may be split
            if any(o is not t and (o.region, o.seat) == (t.region, t.seat)
                   and math.hypot(o.jump[0] - dx, o.jump[1] - dy) <= cfg.corner_match_frac * cw for o in jumped):
                continue  # the hand moved as a whole
            return f"vision: a card jumped by {dx:.0f} px along the fan (a card of the same value may cover it)"
        return None

    def _stray(self, t: _Track) -> bool:
        """A linked track whose index corner lies within ``duplicate_corner_frac`` of its original's."""
        o = t.link
        if o is None:
            return False
        ref = o.anchor if o.anchor is not None else o.det
        d = t.anchor if t.anchor is not None else t.det
        cw = max(1.0, min(ref.card_size))
        return math.hypot(d.corner[0] - ref.corner[0], d.corner[1] - ref.corner[1]) <= self.config.duplicate_corner_frac * cw

    def _check_links(self, matched: dict[int, Assignment], hidden: frozenset) -> Optional[str]:
        """Identity of cards that moved within their seat / the dealer area (see ``link_max_frac``)."""
        cfg = self.config
        if self._round_id is None:
            return None
        absent = [o for o in self._tracks if o.reported and o.region != "burn" and o.tid not in matched
                  and o.round_id == self._round_id and (o.region, o.seat) not in hidden]
        linked = {t.link.tid for t in self._tracks if t.link is not None}

        def ref(o: _Track) -> Detection:
            return o.anchor if o.anchor is not None else o.det

        created: list[_Track] = []
        for n in sorted((t for t in self._tracks if not t.reported and t.region != "burn" and t.tid in matched
                         and t.first_frame == self._frame and t.link is None and t.pending is None),
                        key=lambda t: t.det.bbox[0]):
            d = matched[n.tid].detection
            r = self._reading(n, matched[n.tid])
            best = None
            for o in absent:
                if o.tid in linked or (o.region, o.seat) != (n.region, n.seat) or ref(o).orientation != d.orientation:
                    continue
                if r is not None:
                    if r[0] == "rank" and o.emitted_value != r[1]:
                        continue
                    if r[0] == "down" and not (o.emitted_down and o.emitted_value is None):
                        continue
                cw = max(1.0, min(d.card_size))
                dist = math.hypot(d.corner[0] - ref(o).corner[0], d.corner[1] - ref(o).corner[1])
                if dist <= cfg.link_max_frac * cw and (best is None or dist < best[0]):
                    best = (dist, o)
            if best is not None:
                n.link, n.link_frame = best[1], self._frame
                linked.add(best[1].tid)
                created.append(n)
        # several cards of one seat moving together by one offset: a hand slid / a stack pushed
        groups: dict[tuple, list[_Track]] = {}
        for n in self._tracks:
            if n.link is not None and n.link_frame >= self._frame - 1:
                groups.setdefault((n.region, n.seat), []).append(n)
        for grp in groups.values():
            if len(grp) < 2:
                continue
            offs = [(n.det.corner[0] - ref(n.link).corner[0], n.det.corner[1] - ref(n.link).corner[1]) for n in grp]
            cw = max(1.0, min(grp[0].det.card_size))
            for i, n in enumerate(grp):
                if sum(1 for o in offs if math.hypot(o[0] - offs[i][0], o[1] - offs[i][1])
                       <= cfg.corner_match_frac * cw) >= 2:
                    n.link_rigid = True
        reason = None
        for n in [t for t in self._tracks if t.link is not None]:
            o = n.link
            if o not in self._tracks:
                n.link = None
                continue
            if o.tid in matched and n.tid in matched:
                n.link = None  # both seen at once: two cards (the new one is reported, late)
                n.coexisted.add(o.tid)
                continue
            conf = self._confident_value(n, matched.get(n.tid))
            if conf is not None and conf != o.emitted_value:
                n.link = None  # another value: a new card
                continue
            if o.tid in matched or o.last_frame >= n.link_frame or n.held_since is not None:
                continue
            ready = (o.emitted_value is not None and n.val_streak_value == o.emitted_value
                     and n.val_streak >= cfg.stable_frames - 1 and conf == o.emitted_value) or \
                    (o.emitted_value is None and o.emitted_down and n.down_streak >= cfg.stable_frames - 1)
            if not ready or n.tid not in matched:
                continue
            self._adopt(n, o, matched)
            n.link = None
            if not n.link_rigid:
                reason = reason or "vision: a card moved (it was not seen while it moved: it could be another card)"
        return reason

    def _match(self, tracks: list[_Track], alist: list[Assignment]) -> tuple[dict[int, Assignment], list[Assignment]]:
        """Greedy matching by corner distance / IoU against each track's latest and anchor detections.

        A detection confidently reading another value than a reported track is not matched to it when
        a detection of the track's own value lies close by (within ``link_max_frac``): the card moved
        and the detection on its old spot is another card; nor when it lies more than
        ``anchor_move_frac`` card widths to the right of it (along the fan): the next card of a fan
        tighter than the match radius.
        """
        cfg = self.config

        def other_value(t: _Track, d: Detection) -> bool:
            return (t.emitted_value is not None and d.face_up and d.rank is not None
                    and d.confidence >= cfg.min_card_confidence and RANK_TO_INDEX[d.rank] != t.emitted_value)

        def conf_value(d: Detection) -> Optional[int]:
            if d.face_up and d.rank is not None and d.confidence >= cfg.min_card_confidence:
                return RANK_TO_INDEX[d.rank]
            return None

        def near(d: Detection, ref: Detection, frac: float) -> bool:
            return d.orientation == ref.orientation and math.hypot(
                d.corner[0] - ref.corner[0], d.corner[1] - ref.corner[1]) <= frac * max(1.0, min(d.card_size))

        def moved_elsewhere(t: _Track) -> bool:
            """Another detection close by confidently reads the reported card's value (and is no other
            reported card of that value): the card moved there - a detection of another value on its old
            spot is another card (e.g. the neighbour of a hand slid along), not a misreading of it."""
            if t.emitted_value is None:
                return False
            ref = t.anchor if t.anchor is not None else t.det
            for a in alist:
                d = a.detection
                if conf_value(d) != t.emitted_value or not near(d, ref, cfg.link_max_frac) or near(d, ref, cfg.corner_match_frac):
                    continue
                if not any(o is not t and o.emitted_value == t.emitted_value and near(d, o.anchor or o.det, cfg.corner_match_frac)
                           for o in tracks):
                    return True
            return False

        pairs = []
        for t in tracks:
            refs = [t.det] if t.anchor is None or t.anchor is t.det else [t.det, t.anchor]
            moved = moved_elsewhere(t)
            for i, a in enumerate(alist):
                d = a.detection
                if moved and other_value(t, d):
                    continue
                best = None
                for ref in refs:
                    if d.orientation != ref.orientation:
                        continue
                    cw = max(1.0, min(d.card_size))
                    dx_, dy_ = d.corner[0] - ref.corner[0], d.corner[1] - ref.corner[1]
                    if other_value(t, d) and dx_ >= cfg.anchor_move_frac * cw and abs(dy_) < dx_:
                        continue  # another value displaced along the fan: the next card of a tight fan
                    dist = (dx_ ** 2 + dy_ ** 2) ** 0.5
                    # a confident reading of another value only matches by its index corner: in a tight
                    # fan the next card overlaps a reported card enough for the IoU test (and would take
                    # over its track whenever the reported card itself is not detected)
                    iou = 0.0 if other_value(t, d) else _iou(d.bbox, ref.bbox)
                    if dist <= cfg.corner_match_frac * cw or iou >= cfg.iou_threshold:
                        cost = dist / cw - iou
                        best = cost if best is None else min(best, cost)
                if best is not None:
                    pairs.append((best, t.tid, i))
        pairs.sort()
        used_t, used_a = set(), set()
        out: dict[int, Assignment] = {}
        for _, tid, i in pairs:
            if tid in used_t or i in used_a:
                continue
            used_t.add(tid)
            used_a.add(i)
            out[tid] = alist[i]
        return out, [a for i, a in enumerate(alist) if i not in used_a]

    def _merge_duplicates(self, matched: dict[int, Assignment]) -> None:
        """Drop unreported tracks that are a stray duplicate of a reported card of the same seat.

        Identity is the position on the table: an unreported track whose index corner is closer than
        ``duplicate_corner_frac`` of a card width (at most half the layout's measured fan offset,
        :attr:`TableLayout.fan_offset_rel`, when known) to a reported card's describes that card seen
        through a misplaced detection - but only if the two are never detected in the same frame.
        Two simultaneous distinct detections (the detector already merges detections of one card)
        are two cards, e.g. two tens in a tight fan: such a track is kept and reported like any other
        card (or reported missed if it is never read stably - never dropped silently). A track that
        confidently reads a *different* value is never a duplicate either.
        """
        cfg = self.config
        # tracks detected in the same frame are distinct cards (remembered from before either is reported:
        # the covered card of a tight fan is often read later than the card on top of it)
        seen: dict[tuple, list[_Track]] = {}
        for t in self._tracks:
            if t.tid in matched:
                seen.setdefault((t.region, t.seat), []).append(t)
        for group in seen.values():
            for i, t in enumerate(group):
                dt = matched[t.tid].detection
                for o in group[i + 1:]:
                    do = matched[o.tid].detection
                    cw = max(1.0, min(dt.card_size))
                    if dt.orientation != do.orientation or math.hypot(
                            dt.corner[0] - do.corner[0], dt.corner[1] - do.corner[1]) > cfg.distinct_corner_frac * cw:
                        t.coexisted.add(o.tid)
                        o.coexisted.add(t.tid)
        reported = [t for t in self._tracks if t.reported]
        if not reported:
            return
        frac = cfg.duplicate_corner_frac
        fan = getattr(self.layout, "fan_offset_rel", None)
        if fan:
            frac = min(frac, 0.5 * float(fan))
        for t in list(self._tracks):
            if t.reported:
                continue
            own = self._confident_value(t, matched.get(t.tid))
            refs_t = [r for r in (t.det, t.anchor) if r is not None]
            for o in reported:
                if (o.region, o.seat) != (t.region, t.seat) or o.tid in t.coexisted:
                    continue
                if own is not None and o.emitted_value is not None and own != o.emitted_value:
                    continue  # a confidently different card right next to it (tight fan): not a duplicate
                cw = max(1.0, min(o.det.card_size))
                close = False
                for a in refs_t:
                    for b in (o.det, o.anchor):
                        if b is None or a.orientation != b.orientation:
                            continue
                        if math.hypot(a.corner[0] - b.corner[0], a.corner[1] - b.corner[1]) <= frac * cw:
                            close = True
                if not close:
                    continue
                asg = matched.pop(t.tid, None)
                if asg is not None and o.tid not in matched:
                    matched[o.tid] = asg  # the detection belongs to the reported card
                self._tracks.remove(t)
                break

    def _confident_value(self, t: _Track, a: Optional[Assignment]) -> Optional[int]:
        """Majority of the track's confident readings (this frame's detection included), if any."""
        cfg = self.config
        vals = [o.value for o in t.obs if o.kind == "rank" and o.conf >= cfg.min_card_confidence]
        if a is not None:
            d = a.detection
            if d.face_up and d.rank is not None and d.confidence >= cfg.min_card_confidence:
                vals.append(RANK_TO_INDEX[d.rank])
        if not vals:
            return None
        return Counter(vals).most_common(1)[0][0]

    # ------------------------------------------------------------------ observations
    def _observe(self, t: _Track, a: Assignment) -> None:
        cfg = self.config
        d = a.detection
        t.det = d
        t.group = a.group
        t.last_frame = self._frame
        t.hits += 1
        t.misses = 0
        if not d.face_up:
            o = _Obs("down", conf=d.confidence)
            t.down_streak += 1
            t.val_streak = 0
        elif d.rank is not None and d.confidence >= cfg.vote_min_confidence:
            v = RANK_TO_INDEX[d.rank]
            o = _Obs("rank", v, d.rank, d.confidence)
            t.down_streak = 0
            if t.val_streak_value == v:
                t.val_streak += 1
            else:
                t.val_streak_value, t.val_streak = v, 1
        else:
            o = _Obs("unknown", conf=d.confidence)  # no information: neutral for both streaks
        t.obs.append(o)
        if o.kind == "down" and t.emitted_down and t.emitted_value is None:
            t.faceup_unresolved = 0  # seen face down again: it has not been revealed
        elif o.kind != "down" and t.emitted_value is None and self._revealed(t):
            # a reported face-down card with an occasional unreadable frame (back texture lost in noise)
            # is still face down; only a persistent face-up appearance counts towards "missed"
            t.faceup_unresolved += 1
        # the anchor only follows readings consistent with what the track already is
        ref_value = t.emitted_value if t.emitted_value is not None else t.majority_value()
        consistent = (o.kind == "rank" and o.conf >= cfg.min_card_confidence
                      and (ref_value is None or o.value == ref_value)) or (o.kind == "down" and t.emitted_value is None)
        if t.anchor is None:
            t.anchor = d
        elif consistent:
            self._move_anchor(t, d)

    def _move_anchor(self, t: _Track, d: Detection) -> None:
        """Follow the card's position: small moves at once, large ones after a second agreeing frame."""
        lim = self.config.anchor_move_frac * max(1.0, min(d.card_size))

        def near(ref: Optional[Detection]) -> bool:
            return ref is not None and ref.orientation == d.orientation and \
                math.hypot(d.corner[0] - ref.corner[0], d.corner[1] - ref.corner[1]) <= lim

        if near(t.anchor):
            t.anchor = d
            t.anchor_candidate = None
        elif near(t.anchor_candidate):
            t.jump = (d.corner[0] - t.anchor.corner[0], d.corner[1] - t.anchor.corner[1], self._frame)
            t.anchor = d
            t.anchor_candidate = None
        else:
            t.anchor_candidate = d

    def _turned_up(self, t: _Track) -> bool:
        """Most of the recent observations of the track are face up (revealed card)."""
        recent = list(t.obs)[-self.config.vote_window:]
        return sum(1 for o in recent if o.kind != "down") > len(recent) / 2

    def _revealed(self, t: _Track) -> bool:
        """The card is face up now: mostly face up recently, or face up in the last 2+ frames since it
        was last seen face down (a hole card turned over shortly before the table cleared)."""
        if self._turned_up(t):
            return True
        obs = list(t.obs)
        last_down = max((i for i, o in enumerate(obs) if o.kind == "down"), default=None)
        if last_down is None:
            return False
        return len(obs) - 1 - last_down >= 2

    def _aggregate(self, t: _Track, value: int) -> tuple[float, str]:
        """Aggregated confidence and best rank for ``value`` over the recent face-up readings."""
        recent = [o for o in t.obs if o.kind != "down"][-self.config.vote_window:]
        votes = [o for o in recent if o.kind == "rank" and o.value == value]
        if not votes:
            return 0.0, ""
        mean_conf = sum(o.conf for o in votes) / len(votes)
        agree = len(votes) / len(recent)
        rank = Counter(o.rank for o in votes).most_common(1)[0][0]
        return mean_conf * agree, rank

    # ------------------------------------------------------------------ decisions
    def _decide(self, t: _Track, ts: float, a: Assignment) -> list[tuple[_Track, object]]:
        cfg = self.config
        out: list[tuple[_Track, object]] = []
        if t.held_since is not None or t.pending is not None or t.link is not None:
            return out
        # face down
        if t.down_streak >= cfg.stable_frames and not t.emitted_down and t.emitted_value is None and not t.missed_emitted:
            t.emitted_down = True
            out.append((t, ("down", None, 0.0)))
            return out
        if t.val_streak >= cfg.stable_frames and t.val_streak_value is not None:
            v = t.val_streak_value
            conf, rank = self._aggregate(t, v)
            if t.emitted_value is None:
                if conf >= cfg.min_card_confidence and (not t.missed_emitted or cfg.allow_recovery):
                    t.emitted_value, t.emitted_rank = v, rank
                    out.append((t, ("rank", rank, conf)))
                    return out
            elif v != t.emitted_value and cfg.report_conflicts and not t.conflict_reported \
                    and conf >= cfg.conflict_confidence:
                t.conflict_reported = True
                self.stats.conflicts_reported += 1
                out.append((t, ("rank", rank, conf)))
                return out
        if t.emitted_value is None and not t.missed_emitted and t.faceup_unresolved >= cfg.missed_frames:
            t.missed_emitted = True
            out.append((t, ("missed", "face-up card not recognised", 0.0)))
        return out

    def _role(self, t: _Track) -> CardRole:
        if t.region == "burn":
            return CardRole.BURN
        if t.det.orientation == "landscape":
            return CardRole.DOUBLE
        pos = t.position or 0
        if t.seat == "dealer":
            if pos == 1 and t.emitted_down:
                return CardRole.HOLE
            return CardRole.INITIAL if pos <= 1 else CardRole.DEALER_DRAW
        seat_state = self._seats.get(t.seat)
        if seat_state is not None and len(seat_state.hand_order) > 1 and pos == 1:
            return CardRole.SPLIT_DRAW
        return CardRole.INITIAL if pos <= 1 else CardRole.HIT

    def _finalise(self, t: _Track, ev: tuple, ts: float):
        kind, payload, conf = ev
        if t.position is None:
            self._assign_slot(t)
        rid = t.round_id
        assert rid is not None and t.position is not None
        seat = t.seat
        hand = t.hand or 0
        common = dict(table_id=self.table_id, ts=ts, source=EventSource.VISION, round_id=rid, seat=seat,
                      hand=hand, position=t.position)
        if kind == "missed":
            self.stats.cards_missed += 1
            return CardMissed(reason=str(payload), **common)
        if kind == "down":
            self.stats.face_down_reported += 1
            dconf = sum(o.conf for o in t.obs if o.kind == "down") / max(1, sum(1 for o in t.obs if o.kind == "down"))
            return CardObserved(rank=None, face_up=False, confidence=min(1.0, max(0.0, dconf)), role=self._role(t), **common)
        self.stats.cards_reported += 1
        return CardObserved(rank=payload, face_up=True, confidence=round(min(1.0, max(0.0, conf)), 4),
                            role=self._role(t), **common)

    def _assign_slot(self, t: _Track) -> None:
        if t.region == "burn":
            t.round_id = self.config.burn_round_id
            t.hand = 0
            t.position = self._burn_pos
            self._burn_pos += 1
            return
        assert self._round_id is not None
        t.round_id = self._round_id
        st = self._seats.setdefault(t.seat, _SeatState())
        if t.hand is None:
            t.hand = 0 if t.region == "dealer" else self._logical_hand(t, st)
        t.position = st.next_pos.get(t.hand, 0)
        st.next_pos[t.hand] = t.position + 1

    def _logical_hand(self, t: _Track, st: _SeatState) -> int:
        """Logical hand id for a new card from its visual hand group."""
        same = [o.hand for o in self._tracks if o is not t and o.seat == t.seat and o.region == t.region
                and o.hand is not None and o.last_frame == self._frame and o.group == t.group]
        if same:
            return Counter(same).most_common(1)[0][0]
        groups = {o.group for o in self._tracks if o.seat == t.seat and o.region == t.region and o.last_frame == self._frame}
        if len(groups) == len(st.hand_order) and 0 <= t.group < len(st.hand_order):
            return st.hand_order[t.group]
        # nearest group with a known hand (left first): an unexpected gap inside one hand
        others = [(abs(o.group - t.group) + (0.5 if o.group > t.group else 0.0), o.hand) for o in self._tracks
                  if o.seat == t.seat and o.region == t.region and o.hand is not None and o.last_frame == self._frame]
        if others:
            return min(others)[1]
        return st.hand_order[0] if st.hand_order else 0

    # ------------------------------------------------------------------ splits
    def _check_split(self, seat: SeatId, matched: dict[int, Assignment], free: dict[tuple, list[Assignment]],
                     seat_assigns: list[Assignment], ts: float) -> list:
        cfg = self.config
        st = self._seats.get(seat)
        if st is None or self._round_id is None:
            return []
        key = ("seat", seat)
        seat_tracks = [t for t in self._tracks if t.region == "seat" and t.seat == seat]
        by_tid = {t.tid: t for t in seat_tracks}
        events = []
        for hand in list(st.hand_order):
            em = sorted((t for t in seat_tracks if t.hand == hand and t.reported), key=lambda t: t.position or 0)
            if len(em) != 2 or em[0].emitted_value is None or em[0].emitted_value != em[1].emitted_value:
                st.split_streak.pop(hand, None)
                continue
            if any(t.hand == hand for t in seat_tracks if t.reported and t not in em):
                continue
            A, B = em
            v = A.emitted_value
            dA = matched.get(A.tid)
            dB = matched.get(B.tid)
            if dA is not None and dB is not None and dA.group == dB.group:
                st.split_streak.pop(hand, None)
                continue
            # candidate detections for the moved card(s): free detections or unreported tracks of value v
            cands: list[tuple[Assignment, Optional[_Track]]] = []
            for a in free.get(key, []):
                if a.detection.face_up and a.detection.rank is not None and RANK_TO_INDEX[a.detection.rank] == v:
                    cands.append((a, None))
            for t in seat_tracks:
                if not t.reported and t.tid in matched and (t.majority_value() == v or (
                        matched[t.tid].detection.rank is not None and RANK_TO_INDEX[matched[t.tid].detection.rank] == v)):
                    cands.append((matched[t.tid], t))
            pair = self._split_pair(A, B, dA, dB, cands)
            if pair is None:
                st.split_streak[hand] = max(0, st.split_streak.get(hand, 0) - 1)
                continue
            (aA, srcA), (aB, srcB) = pair
            others_in_groups = [t for t in seat_tracks if t.reported and t not in (A, B) and t.tid in matched
                                and matched[t.tid].group in (aA.group, aB.group)]
            if others_in_groups:
                continue
            for src in (srcA, srcB):
                if src is not None and src[1] is not None and src[1].held_since is None:
                    src[1].held_since = self._frame
            st.split_streak[hand] = st.split_streak.get(hand, 0) + 1
            if st.split_streak[hand] < cfg.stable_frames:
                continue
            # confirmed split
            new_id = st.next_hand
            st.next_hand += 1
            for trk, (asg, src) in ((A, (aA, srcA)), (B, (aB, srcB))):
                if src is None:
                    continue
                cand_a, cand_t = src
                if cand_t is not None:
                    self._tracks.remove(cand_t)
                    matched.pop(cand_t.tid, None)
                else:
                    free[key] = [x for x in free.get(key, []) if x is not cand_a]
                matched[trk.tid] = cand_a
                trk.det = cand_a.detection
                trk.group = cand_a.group
            B.hand, B.position = new_id, 0
            A.position = 0
            st.next_pos[hand] = 1
            st.next_pos[new_id] = 1
            idx = st.hand_order.index(hand)
            st.hand_order.insert(idx + 1 if aB.group > aA.group else idx, new_id)
            st.split_streak.pop(hand, None)
            self.stats.splits += 1
            events.append(HandSplit(table_id=self.table_id, ts=ts, source=EventSource.VISION, round_id=self._round_id,
                                    seat=int(seat), from_hand=hand, new_hand=new_id))
        return events

    @staticmethod
    def _split_pair(A: _Track, B: _Track, dA: Optional[Assignment], dB: Optional[Assignment],
                    cands: list[tuple[Assignment, Optional[_Track]]]):
        """Find detections for A and B lying in two different hand groups (at least one of them moved)."""
        def opts(d: Optional[Assignment]):
            if d is not None:
                return [(d, None)]
            return [(c, (c, t)) for c, t in cands]

        best = None
        for aA, srcA in opts(dA):
            for aB, srcB in opts(dB):
                if aA is aB or aA.group == aB.group:
                    continue
                if srcA is None and srcB is None:
                    continue
                # A keeps the group nearest to its last position
                score = abs(aA.detection.center[0] - A.det.center[0]) + abs(aB.detection.center[0] - B.det.center[0])
                if best is None or score < best[0]:
                    best = (score, (aA, srcA), (aB, srcB))
        return None if best is None else (best[1], best[2])

    def _update_holds(self, matched: dict[int, Assignment]) -> None:
        """Hold back unreported cards that may be a split card in transit; release after ``split_hold_frames``."""
        cfg = self.config
        missing_values: dict[SeatId, set[int]] = {}
        for t in self._tracks:
            if t.region == "seat" and t.reported and t.tid not in matched and t.emitted_value is not None:
                st = self._seats.get(t.seat)
                if st is None:
                    continue
                same_hand = [o for o in self._tracks if o.seat == t.seat and o.hand == t.hand and o.reported]
                if len(same_hand) == 2 and len({o.emitted_value for o in same_hand}) == 1:
                    missing_values.setdefault(t.seat, set()).add(t.emitted_value)
        for t in self._tracks:
            if t.reported or t.region != "seat":
                t.held_since = None if t.reported else t.held_since
                continue
            vals = missing_values.get(t.seat, set())
            mv = t.majority_value()
            if mv is not None and mv in vals:
                if t.held_since is None:
                    t.held_since = self._frame
                if self._frame - t.held_since >= cfg.split_hold_frames:
                    t.held_since = None  # give up: treat as a new card
                    vals.discard(mv)
            elif t.held_since is not None and self._frame - t.held_since >= cfg.split_hold_frames:
                t.held_since = None
            elif t.held_since is not None and not vals:
                t.held_since = None

    # ------------------------------------------------------------------ rounds
    def _start_round(self, ts: float) -> RoundStarted:
        self._round_n += 1
        self._round_id = f"{self.prefix}{self._round_n}"
        self._seats = {}
        self._ghosts, self._ghost_hit, self._resumed = [], False, False  # the previous round's cards are gone
        for t in self._tracks:  # cards held back on the ended round's spots are this round's new cards
            if t.pending is not None:
                t.pending = None
                self._released.append(t)
        self.stats.rounds_started += 1
        return RoundStarted(table_id=self.table_id, ts=ts, source=EventSource.VISION, round_id=self._round_id)

    def _resolve_unreported(self, tracks: list[_Track], ts: float, reason: str) -> list:
        """Report cards that are leaving the tracker unresolved: face up -> missed, face down -> down."""
        cfg = self.config
        tracks = [t for t in tracks if t.pending is None]
        unresolved = [t for t in tracks if t.emitted_value is None and not t.missed_emitted
                      and t.hits >= cfg.miss_unresolved_min_hits and any(o.kind != "down" for o in t.obs)
                      and (not t.emitted_down or self._revealed(t))]
        unresolved_down = [t for t in tracks if not t.reported and t.hits >= cfg.miss_unresolved_min_hits
                           and all(o.kind == "down" for o in t.obs)]
        events: list = []
        if any(t.region != "burn" for t in unresolved + unresolved_down) and self._round_id is None:
            events.append(self._start_round(ts))
        for t in sorted(unresolved, key=lambda t: t.det.bbox[0]):
            t.missed_emitted = True
            events.append(self._finalise(t, ("missed", reason, 0.0), ts))
        for t in unresolved_down:
            t.emitted_down = True
            events.append(self._finalise(t, ("down", None, 0.0), ts))
        return events

    def _end_round(self, ts: float) -> list:
        events: list = []
        table_tracks = [t for t in self._tracks if t.region != "burn"]
        pend = [t for t in table_tracks if t.pending is not None]
        if pend and self._round_id is None:
            # the ended round's cards were seen again and went away: the table was hidden, not cleared
            events.extend(self._invalidate(ts, f"vision: {len(pend)} cards reappeared on the spots of the "
                                               "round that ended"))
        # unresolved links: a stray duplicate of the original is dropped, anything else was a card
        links = [t for t in table_tracks if t.link is not None and not t.reported]
        for t in links:
            if self._stray(t):
                table_tracks.remove(t)
            else:
                t.link = None
                if self._round_id is not None and t.hits >= self.config.miss_unresolved_min_hits:
                    t.missed_emitted = True
                    events.append(self._finalise(t, ("missed", "card next to a moved card not resolved", 0.0), ts))
        events.extend(self._resolve_unreported(table_tracks, ts, "card left the table before it was recognised"))
        ended = self._round_id
        if ended is not None:
            events.extend(self._check_structure(ts, [t for t in table_tracks if t.round_id == ended and t.reported]))
            if not self._resumed:  # a resumed round's RoundEnded was sent when it first (seemed to) end
                events.append(RoundEnded(table_id=self.table_id, ts=ts, source=EventSource.VISION, round_id=ended))
                self.stats.rounds_ended += 1
            # remember the ended round's cards until the next round starts: if they come back, the
            # table was hidden (camera cut, close-up), not cleared - however long that took
            self._ghosts = [t for t in table_tracks if t.reported and t.round_id == ended]
            for g in self._ghosts:
                g.pending = g.link = None
            self._ghost_round, self._ghost_seats = ended, self._seats
            self._ghost_frame, self._ghost_hit = self._frame, False
        # (an idle table "ending" again keeps the ghosts: an empty-looking table may still be hidden)
        self._resumed = False
        self._round_id = None
        self._seats = {}
        self._tracks = [t for t in self._tracks if t.region == "burn"]
        self._clear = 0
        return events

    # ------------------------------------------------------------------ round-end consistency
    def _check_structure(self, ts: float, cards: list[_Track]) -> list:
        """Blackjack-structure and fan-gap checks of the ended round (see ``TrackerConfig.rules`` /
        ``fan_gap_ratio``): a lost card is reported missed, an impossible card invalidates the count."""
        cfg = self.config
        events: list = []
        hands: dict[tuple, list[_Track]] = {}
        for t in cards:
            hands.setdefault((t.region, t.seat, t.hand or 0), []).append(t)

        def next_pos(key: tuple) -> int:
            st = self._seats.get(key[1])
            used = [t.position or 0 for t in hands.get(key, [])]
            return max(max(used, default=-1) + 1, st.next_pos.get(key[2], 0) if st is not None else 0)

        def missed(key: tuple, why: str) -> None:
            pos = next_pos(key)
            st = self._seats.setdefault(key[1], _SeatState())
            st.next_pos[key[2]] = pos + 1
            self.stats.cards_missed += 1
            events.append(CardMissed(table_id=self.table_id, ts=ts, source=EventSource.VISION, round_id=self._round_id,
                                     seat=key[1], hand=key[2], position=pos, reason=why))

        # fan gaps: a hand whose neighbouring index corners are about two fan steps apart lost a card
        for key, hs in hands.items():
            port = [t for t in hs if t.det.orientation != "landscape"]
            if len(port) < 3 or len({t.group for t in port}) != 1:
                continue
            xs = sorted((t.anchor or t.det).corner[0] for t in port)
            gaps = [b - a for a, b in zip(xs, xs[1:])]
            cw = max(1.0, min(port[0].det.card_size))
            if cfg.fan_gap_ratio > 0:
                step = statistics.median(gaps) if len(gaps) >= 3 else min(gaps)
                fan = getattr(self.layout, "fan_offset_rel", None)
                if fan:
                    step = float(fan) * cw
                if step < 0.1 * cw:
                    continue
                if any(cfg.fan_gap_ratio * step <= g <= cfg.fan_gap_max_ratio * step for g in gaps):
                    missed(key, "a gap in the fanned hand: a card in between was never seen")
        rules = cfg.rules
        if rules is None:
            return events
        vals = {k: [t.emitted_value for t in hs] for k, hs in hands.items()}
        dealer_cards = [t for hs in hands.values() for t in hs if t.region == "dealer"]
        dealer_known = all(t.emitted_value is not None for t in dealer_cards)
        dealer = [t.emitted_value for t in sorted(dealer_cards, key=lambda t: t.position or 0)]
        players = {k: v for k, v in vals.items() if k[0] == "seat" and all(x is not None for x in v)}

        def total(vs: list[int]) -> tuple[int, bool]:
            hard = sum(vs)
            soft = 1 in vs and hard + 10 <= 21
            return (hard + 10 if soft else hard), soft

        # impossible cards: a card after the hand passed 21, a dealer card after the dealer stood
        bad = []
        for k, v in players.items():
            if len(v) >= 3 and sum(v) - max(v) > 21:
                bad.append(f"seat {k[1]} hand {k[2]}")
        if dealer_known and len(dealer) >= 3:
            def stands(vs: list[int]) -> bool:
                t, soft = total(vs)
                return t >= 18 or (t == 17 and (not soft or not rules.dealer_hits_soft17))
            if all(stands(dealer[:i] + dealer[i + 1:]) for i in range(len(dealer))):
                bad.append("dealer")
        if bad:
            events.extend(self._invalidate(ts, "vision: impossible cards (" + ", ".join(bad) + ")"))
        # lost cards: a one-card player hand, a dealer that stopped below 17 with a live hand left
        if dealer_known and len(dealer) >= 2:
            for k, v in players.items():
                if len(v) == 1:
                    missed(k, "a player hand with a single card: its second card was never seen")
            live = [v for v in players.values() if len(v) >= 2 and total(v)[0] <= 21 and not (len(v) == 2 and total(v)[0] == 21)]
            if live and total(dealer)[0] < 17 and rules.surrender == SurrenderRule.NONE:
                missed(("dealer", "dealer", 0), "the dealer stopped below 17: a dealer card was never seen")
        return events
