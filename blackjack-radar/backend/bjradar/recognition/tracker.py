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
from typing import Optional, Sequence, Union

from ..core.cards import RANK_TO_INDEX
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
    #: empty table). Cards that appear within ``ghost_burst_frames`` frames of each other on the ended
    #: round's spots with the same values mean the table was hidden, not cleared (dealing places cards
    #: one at a time): they keep their identity (never reported again), the round is resumed and the
    #: count is invalidated. Within ``ghost_window_frames`` frames (showing the table) of the round end
    #: ``ghost_min_cards`` such cards suffice; later at least ``ghost_late_min_cards`` and
    #: ``ghost_late_frac`` of the ended round's cards must come back together (a new round dealt onto
    #: the same spots then needs several cards of the same values at once to be taken for a ghost)
    ghost_window_frames: int = 8
    ghost_min_cards: int = 2
    ghost_burst_frames: int = 2
    ghost_late_min_cards: int = 3
    ghost_late_frac: float = 0.6
    #: reported cards of the current round that are not detected while new cards with the same values
    #: appear together (within ``ghost_burst_frames``) displaced by one common offset, in at least
    #: ``shift_min_cards`` cards and two different seats / the dealer area, mean the camera moved: the
    #: cards keep their identity (never reported again) and the count is invalidated
    shift_min_cards: int = 2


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
    #: reported tracks this (unreported) track was detected together with in one frame, close by: two
    #: simultaneous distinct detections are two cards, never a duplicate of one
    coexisted: set = field(default_factory=set)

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
                frame_shape: Optional[tuple[int, ...]] = None, *, view_ok: bool = True) -> list:
        """Consume one frame's detections; return the events it produces (in order).

        ``view_ok=False`` marks a frame that does not show the table (black / buffering frame,
        camera cut, overlay; see :class:`~bjradar.recognition.view.TableViewCheck`): its detections
        are ignored, it never counts towards a round end, and a run of such frames is a capture gap.
        """
        ts = time.time() if ts is None else float(ts)
        shape = frame_shape or self.frame_shape
        if shape is None:
            raise ValueError("frame_shape is required (pass it here or to the constructor)")
        self.frame_shape = shape
        self.stats.frames += 1
        cfg = self.config
        events: list = self._check_frame_gap(ts)
        if not view_ok:
            # the table is not visible: nothing can be concluded from this frame (tracks are frozen)
            self.stats.no_view_frames += 1
            self._blind += 1
            limit = cfg.blind_gap_frames if self._has_table_tracks() else cfg.blind_idle_gap_frames
            if self._blind >= limit:
                events.extend(self._lost(ts, f"vision: table not visible for {self._blind} frames"))
            return events
        self._blind = 0
        if self._gap_open:
            events.append(self._restored(ts))
        self._frame += 1
        prev_clear = self._clear
        invalid_reasons: list[str] = []

        assigns = self.layout.assign(detections, shape)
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

        # tracks without a detection this frame
        stale: list[_Track] = []
        for t in list(self._tracks):
            if t.tid in matched:
                continue
            t.misses += 1
            if t.reported:
                continue  # reported cards (burn cards included) live until the round end / forget_burn_cards
            if t.hits < cfg.keep_min_hits:
                if t.misses > cfg.drop_after:
                    self._tracks.remove(t)  # transient false detection
            elif t.misses > cfg.stale_after:
                self._tracks.remove(t)
                stale.append(t)  # a card that was seen: reported below, never dropped silently
        if stale:
            events.extend(self._resolve_unreported(stale, ts, "card left the view before it was recognised"))

        # splits (may consume free detections)
        for key in list(by_key):
            if key[0] == "seat":
                events.extend(self._check_split(key[1], matched, free, by_key[key], ts))

        # new tracks for the remaining free detections
        for key, alist in free.items():
            for a in alist:
                t = _Track(self._next_tid, a.region, a.seat, a.detection, self._frame, self._frame, a.group)
                self._next_tid += 1
                self.stats.tracks_created += 1
                self._tracks.append(t)
                matched[t.tid] = a

        # cards reappearing on the spots of the round that ended: the table was hidden, not cleared
        reason = self._check_ghosts(matched)
        if reason:
            invalid_reasons.append(reason)
        # the round's reported cards all jumped to new places at once: the camera moved / zoomed
        shift_reason = self._check_shift(matched)
        if shift_reason:
            invalid_reasons.append(shift_reason)

        # duplicate tracks of one physical card (e.g. created from an off-by-a-few-pixels detection)
        self._merge_duplicates(matched)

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

        # emissions, ordered left to right / dealer first
        pending: list[tuple[_Track, object]] = []
        for t in sorted((by_tid[tid] for tid in matched if tid in by_tid),
                        key=lambda t: (t.region != "burn", t.seat != "dealer", str(t.seat), t.det.bbox[0])):
            pending.extend(self._decide(t, ts, matched[t.tid]))
        table_events = [ev for t, ev in pending if t.region != "burn"]
        if table_events and self._round_id is None:
            events.append(self._start_round(ts))
        for t, ev in pending:
            events.append(self._finalise(t, ev, ts))

        # round end
        table_dets = any(a.region in ("dealer", "seat") for a in assigns)
        if table_dets:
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

    def _check_ghosts(self, matched: dict[int, Assignment]) -> Optional[str]:
        """Re-attach unreported tracks that are the last ended round's cards seen again.

        The ended round's reported cards are remembered until the next round starts, however long
        the table looked empty (see ``TrackerConfig.ghost_window_frames``). Enough cards appearing
        together (within ``ghost_burst_frames`` frames; dealing places cards one at a time) on the
        ended round's spots with the same values mean the table was hidden, not cleared: the cards
        keep their identity (no second report), the round is resumed and the caller invalidates the
        count (it could also have been a new round dealt onto the same spots with the same values -
        the tracker cannot tell).
        """
        cfg = self.config
        if not self._ghosts:
            return None
        if self._round_id is not None and not self._ghost_hit:
            self._ghosts = []  # a new round is under way: the old round's cards are gone
            return None
        cands = [t for t in self._tracks if not t.reported and t.region != "burn" and t.tid in matched
                 and (self._ghost_hit or t.first_frame > self._frame - cfg.ghost_burst_frames)]
        pairs: list[tuple[_Track, _Track, bool]] = []
        taken: set[int] = set()
        for n in sorted(cands, key=lambda t: (t.first_frame, t.det.bbox[0])):
            gs = [g for g in self._ghosts if (g.region, g.seat) == (n.region, n.seat) and g.tid not in taken]
            if not gs:
                continue
            m, _ = self._match(gs, [matched[n.tid]])
            if not m:
                continue
            g = next(g for g in gs if g.tid in m)
            taken.add(g.tid)
            r = self._reading(n, matched[n.tid])
            same = r is not None and ((r[0] == "rank" and g.emitted_value is not None and r[1] == g.emitted_value)
                                      or (r[0] == "down" and g.emitted_down and g.emitted_value is None))
            pairs.append((n, g, same))
        strong = [p for p in pairs if p[2]]
        reason = None
        if not self._ghost_hit:
            if self._frame - self._ghost_frame <= cfg.ghost_window_frames:
                need = cfg.ghost_min_cards
            else:
                need = max(cfg.ghost_late_min_cards, math.ceil(cfg.ghost_late_frac * len(self._ghosts)))
                need = max(cfg.ghost_min_cards, min(need, len(self._ghosts)))
            if len(strong) < need:
                return None
            self._ghost_hit = True
            reason = f"vision: {len(strong)} cards reappeared on the spots of the round that ended"
            if self._round_id is None:
                self._round_id, self._seats = self._ghost_round, self._ghost_seats
                self._resumed = True
            adopt = pairs
        else:
            adopt = strong
        for n, g, _ in adopt:
            self._ghosts.remove(g)
            self._tracks.remove(n)
            matched[g.tid] = matched.pop(n.tid)
            g.det, g.misses = n.det, 0
            self._tracks.append(g)
        return reason

    def _check_shift(self, matched: dict[int, Assignment]) -> Optional[str]:
        """Re-attach new tracks that are the current round's reported cards seen at shifted places.

        A camera move (pan / zoom) of more than the match radius makes every card of the round look
        like a new card. Cards are dealt one at a time and stay where they are put, so several new
        cards appearing together, each with the same value as a reported card of the round that is
        not detected any more, all displaced by one common offset (in two or more seats / the dealer
        area: a whole hand slid within one seat is not a camera move) are the same cards: they keep
        their identity and the count is invalidated (cards could have come and gone meanwhile).
        """
        cfg = self.config
        if self._round_id is None:
            return None
        absent = [o for o in self._tracks if o.reported and o.region != "burn" and o.tid not in matched
                  and o.round_id == self._round_id]
        if len(absent) < cfg.shift_min_cards:
            return None
        cands = [t for t in self._tracks if not t.reported and t.region != "burn" and t.tid in matched
                 and t.first_frame > self._frame - cfg.ghost_burst_frames]
        if len(cands) < cfg.shift_min_cards:
            return None
        readings = {n.tid: self._reading(n, matched[n.tid]) for n in cands}

        def same(n: _Track, o: _Track) -> Optional[bool]:
            """True: same value, None: unknown (not confidently different), False: different."""
            r = readings[n.tid]
            if r is None:
                return None
            if r[0] == "down":
                return True if o.emitted_down and o.emitted_value is None else None
            return o.emitted_value is not None and r[1] == o.emitted_value

        def ref(o: _Track) -> Detection:
            return o.anchor if o.anchor is not None else o.det

        def pairs_for(dx: float, dy: float, weak: bool) -> list[tuple[_Track, _Track]]:
            out, used = [], set()
            for n in sorted(cands, key=lambda t: t.det.bbox[0]):
                d = matched[n.tid].detection
                best = None
                for o in absent:
                    if o.tid in used or o.region != n.region or ref(o).orientation != d.orientation:
                        continue
                    sv = same(n, o)
                    if sv is False or (sv is None and not weak):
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
        for n in cands:
            d = matched[n.tid].detection
            for o in absent:
                if o.region != n.region or not same(n, o):
                    continue
                r = ref(o)
                dx, dy = d.corner[0] - r.corner[0], d.corner[1] - r.corner[1]
                if math.hypot(dx, dy) <= cfg.corner_match_frac * max(1.0, min(d.card_size)):
                    continue  # not displaced (it would have matched): not a camera move
                p = pairs_for(dx, dy, weak=False)
                if len(p) > len(best_pairs):
                    best_pairs, best_shift = p, (dx, dy)
        if len(best_pairs) < cfg.shift_min_cards or len({(o.region, o.seat) for _, o in best_pairs}) < 2:
            return None
        adopt = pairs_for(*best_shift, weak=True)  # cards not read yet that sit on the shifted spots too
        for n, o in adopt:
            a = matched.pop(n.tid)
            self._tracks.remove(n)
            matched[o.tid] = Assignment(a.detection, o.region, o.seat, o.group, a.order, a.n_groups)
            o.det, o.anchor, o.anchor_candidate, o.misses = a.detection, a.detection, None, 0
        return (f"vision: {len(adopt)} cards jumped by ({best_shift[0]:.0f}, {best_shift[1]:.0f}) px at once "
                f"(camera moved)")

    def _match(self, tracks: list[_Track], alist: list[Assignment]) -> tuple[dict[int, Assignment], list[Assignment]]:
        """Greedy matching by corner distance / IoU against each track's latest and anchor detections."""
        cfg = self.config

        def other_value(t: _Track, d: Detection) -> bool:
            return (t.emitted_value is not None and d.face_up and d.rank is not None
                    and d.confidence >= cfg.min_card_confidence and RANK_TO_INDEX[d.rank] != t.emitted_value)

        pairs = []
        for t in tracks:
            refs =[t.det] if t.anchor is None or t.anchor is t.det else [t.det, t.anchor]
            for i, a in enumerate(alist):
                d = a.detection
                best = None
                for ref in refs:
                    if d.orientation != ref.orientation:
                        continue
                    cw = max(1.0, min(d.card_size))
                    dist = ((d.corner[0] - ref.corner[0]) ** 2 + (d.corner[1] - ref.corner[1]) ** 2) ** 0.5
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

        if near(t.anchor) or near(t.anchor_candidate):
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
        if t.held_since is not None:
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
        self.stats.rounds_started += 1
        return RoundStarted(table_id=self.table_id, ts=ts, source=EventSource.VISION, round_id=self._round_id)

    def _resolve_unreported(self, tracks: list[_Track], ts: float, reason: str) -> list:
        """Report cards that are leaving the tracker unresolved: face up -> missed, face down -> down."""
        cfg = self.config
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
        table_tracks = [t for t in self._tracks if t.region != "burn"]
        events = self._resolve_unreported(table_tracks, ts, "card left the table before it was recognised")
        ended = self._round_id
        if ended is not None:
            if not self._resumed:  # a resumed round's RoundEnded was sent when it first (seemed to) end
                events.append(RoundEnded(table_id=self.table_id, ts=ts, source=EventSource.VISION, round_id=ended))
                self.stats.rounds_ended += 1
            # remember the ended round's cards until the next round starts: if they come back, the
            # table was hidden (camera cut, close-up), not cleared - however long that took
            left = [g for g in self._ghosts if g.round_id == ended] if self._resumed else []
            self._ghosts = [t for t in table_tracks if t.reported and t.round_id == ended] + left
            self._ghost_round, self._ghost_seats = ended, self._seats
            self._ghost_frame, self._ghost_hit = self._frame, False
        # (an idle table "ending" again keeps the ghosts: an empty-looking table may still be hidden)
        self._resumed = False
        self._round_id = None
        self._seats = {}
        self._tracks = [t for t in self._tracks if t.region == "burn"]
        self._clear = 0
        return events
