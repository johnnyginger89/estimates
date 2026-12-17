"""SIMULATED Pragmatic-STYLE live blackjack frames (test bed for the digital badge / icon reader).

Nothing here is a real Pragmatic Play stream, and nothing here has been compared with one. This is a
deterministic, seeded *look-alike in layout terms only* (felt, a seat arc, rounded total badges,
rows of card icons) of the two game UIs the desktop watcher targets:

* ``"x"``  (Blackjack X style): up to 7 seats on an arc, filmed cards drawn at a perspective angle,
  and a crisp DIGITAL total badge under every seat hand and above the dealer hand. Split hands show
  two badges for one seat.
* ``"one"`` (ONE Blackjack style): one shared seat; filmed cards plus two rows of small DIGITAL card
  icons (dealer row, player row "YOUR HAND") with total badges.

No logo, brand artwork or trade dress is reproduced: generic colours, Hershey fonts, plain shapes.

Rounds are LEGAL: they are dealt by :class:`bjradar.providers.game.BlackjackGame` (real shuffled
8-deck shoe, burn card after each shuffle, cut card 1.0-1.5 decks from the end by default, S17, 3:2,
virtual players playing the exact basic strategy for the rules, splits / doubles). The renderer
turns the engine's events into a frame sequence with exact ground truth.

Badge text conventions (documented per variant, see :func:`badge_label`):

* total of the FACE-UP cards of the hand (a hidden dealer hole card is not included),
* soft totals as ``"7/17"`` (hard / soft) unless the soft total is 21 (then ``"21"``),
* ``"BJ"`` for a two-card 21 that is a natural (not after a split),
* busts: variant ``x`` shows the NUMBER (e.g. ``"24"``, red badge); variant ``one`` shows ``"BUST"``
  (the busting card's value is then NOT derivable from the badge).

Adversity options (:class:`PPScript`, :class:`PPRender`): video compression noise / blur / camera
jitter (video layer only - the UI is drawn crisp over it, as a browser does), window sizes,
brightness, short dropouts (black frames that can hide a whole card landing), card mid-flight
frames, badge fade-in / cross-fade frames, chat pop-ups partly covering a badge, shuffle /
"NEW SHOE" screens, split hands, a dealer hole card hidden until reveal (``hole_card=True``), and
for ``one`` a "your hand" row that stops after two cards (``one_hand_mode="viewer_autostand"``).

Public API::

    session = generate_pp_session("x", seed=1, n_rounds=5)          # PPSession (frames + truth)
    img = render_pp_frame(session.frames[i], PPRender(width=1600))   # BGR uint8 (H, W, 3)
    img, truth = render_pp_frame(frame, opts, with_truth=True)       # + per-frame truth with pixel boxes
    frame_truth(frame)                                               # logical per-frame truth (no pixels)
    session.rounds[k].to_dict()                                      # per-round truth
    iter_pp_frames("one", seed=3)                                    # endless frame stream (fake screen)
    render_pp_recording(out_dir, "x", seed=1, n_rounds=6)            # frame dir + truth files
    pp_layout("x")                                                   # TableLayout incl. extra.digital

Every frame carries a ``SIMULATED`` tag in its top-left corner.
"""

from __future__ import annotations

import functools
import json
import math
import random
from collections import deque
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Iterator, Optional, Sequence, Union

import cv2
import numpy as np

from ..core.cards import RANK_TO_INDEX, RANKS, SUITS
from ..core.events import CardObserved, CardRole, HandSplit, PhaseChanged, RoundEnded, RoundStarted, ShoeStarted, ShuffleEvidence
from ..core.events import GamePhase
from ..core.rules import HoleCardRule, ShuffleMethod, TableRules
from .digital_layout import DigitalLayout
from .layout import Rect, TableLayout
from .synth import _degrade, _draw_suit, fit_glyph, glyph_mask, preset, rank_text, render_card, rounded_rect_mask

__all__ = [
    "VARIANTS", "PPScript", "PPRender", "PPCard", "PPHand", "PPState", "PPFrame", "PPSession", "RoundTruth",
    "BadgeLabel", "badge_label", "hilo_value", "pp_layout", "pp_rules", "generate_pp_session", "iter_pp_frames",
    "PPFrameStream", "frame_truth", "render_pp_frame", "render_pp_recording",
]

VARIANTS = ("x", "one")
#: table region aspect ratio the normalised layout assumes (16:9 video area)
ASPECT = 16 / 9

# ======================================================================================= geometry
# All positions are fractions of the table region (x of width, y of height).

X_CARD_H = 0.085
ONE_CARD_H = 0.075
CARD_ASPECT = 1.40
X_SEATS = 7


def _x_seat(seat: int) -> tuple[float, float, float]:
    """``(cx, cy, angle_deg)`` of the card anchor of seat 1..7 (left to right on screen) in variant x."""
    cx = 0.14 + 0.12 * (seat - 1)
    t = (cx - 0.5) / 0.36
    cy = 0.55 + 0.10 * (1.0 - t * t)
    return cx, cy, -20.0 * t  # cards lean towards the dealer


def _x_badge_cy(seat: int) -> float:
    return _x_seat(seat)[1] + 0.19


_GEOM = {
    "x": {
        "card_h": X_CARD_H,
        "dealer_anchor": (0.50, 0.30),
        "shoe": (0.74, 0.20),
        "dealer_badge": (0.445, 0.175, 0.11, 0.06),
        "banner": (0.25, 0.38, 0.50, 0.12),
    },
    "one": {
        "card_h": ONE_CARD_H,
        "dealer_anchor": (0.30, 0.33),
        "seat_anchor": (0.50, 0.60),
        "shoe": (0.66, 0.24),
        "dealer_icons": (0.47, 0.27, 0.24, 0.075),
        "dealer_badge": (0.47, 0.35, 0.09, 0.05),
        "player_icons": (0.42, 0.80, 0.26, 0.075),
        "player_badges": (0.26, 0.80, 0.15, 0.075),
        "banner": (0.25, 0.40, 0.50, 0.12),
    },
}


def _check_variant(variant: str) -> str:
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}")
    return variant


def pp_layout(variant: str) -> TableLayout:
    """The normalised layout (filmed-card ROIs + ``extra.digital`` UI regions) of the synthetic look-alike.

    The shipped profiles ``pragmatic-blackjack-x`` / ``pragmatic-one-blackjack`` contain exactly this
    (a test keeps them in sync). It is NOT measured on a real stream (``digital.measured: false``).
    """
    v = _check_variant(variant)
    g = _GEOM[v]
    note = ("Generic look-alike of the game's layout used by the SIMULATED renderer "
            "(bjradar.recognition.pragmatic_synth). NOT measured on a real Pragmatic Play stream.")
    if v == "x":
        seats = {}
        seat_badges = {}
        for s in range(1, X_SEATS + 1):
            cx, cy, _ = _x_seat(s)
            seats[s] = Rect(round(cx - 0.06, 4), round(cy - 0.10, 4), 0.12, 0.20)
            seat_badges[str(s)] = [round(cx - 0.06, 4), round(_x_badge_cy(s) - 0.03, 4), 0.12, 0.06]
        digital = {"version": 1, "variant": "x", "dealer_badge": list(g["dealer_badge"]), "seat_badges": seat_badges,
                   "dealer_icons": None, "player_icons": None, "player_badges": None,
                   "badge_text": {"soft": "a/b", "blackjack": "BJ", "bust": "number"},
                   "measured": False, "notes": note}
        return TableLayout(dealer=Rect(0.45, 0.24, 0.22, 0.12), seats=seats, burn=None, banner=Rect(*g["banner"]),
                           cut_card=None, card_height_rel=X_CARD_H, card_aspect=CARD_ASPECT, hand_gap_rel=0.2,
                           fan_offset_rel=0.32, name="pragmatic-blackjack-x", notes=note, extra={"digital": digital})
    digital = {"version": 1, "variant": "one", "dealer_badge": list(g["dealer_badge"]), "seat_badges": {},
               "dealer_icons": list(g["dealer_icons"]), "player_icons": list(g["player_icons"]),
               "player_badges": list(g["player_badges"]),
               "badge_text": {"soft": "a/b", "blackjack": "BJ", "bust": "BUST"}, "measured": False, "notes": note}
    return TableLayout(dealer=Rect(0.24, 0.26, 0.20, 0.14), seats={1: Rect(0.38, 0.52, 0.24, 0.18)}, burn=None,
                       banner=Rect(*g["banner"]), cut_card=None, card_height_rel=ONE_CARD_H, card_aspect=CARD_ASPECT,
                       hand_gap_rel=0.2, fan_offset_rel=0.32, name="pragmatic-one-blackjack", notes=note,
                       extra={"digital": digital})


def pp_rules(variant: str, *, hole_card: bool = False) -> TableRules:
    """Rules the synthetic game is dealt with (= the profile's rules.json, rules_confirmed false)."""
    v = _check_variant(variant)
    return TableRules(
        decks=8, dealer_hits_soft17=False, blackjack_payout=1.5,
        hole_card=HoleCardRule.PEEK if hole_card else HoleCardRule.ENHC,
        shuffle_method=ShuffleMethod.SHOE if v == "x" else ShuffleMethod.UNKNOWN,
        rules_confirmed=False,
    )


# ======================================================================================= badge text
@dataclass(frozen=True)
class BadgeLabel:
    text: str
    total: int  # best total (soft counted as 11 when it does not bust)
    hard: int  # aces counted as 1
    soft: bool
    kind: str  # hard | soft | blackjack | bust


def badge_label(values: Sequence[int], *, natural_allowed: bool = True, bust_style: str = "number") -> BadgeLabel:
    """Badge text of a hand with card values ``values`` (1..10, ace = 1); see module docstring."""
    hard = int(sum(values))
    soft = 1 in values and hard + 10 <= 21
    total = hard + 10 if soft else hard
    if natural_allowed and len(values) == 2 and total == 21:
        return BadgeLabel("BJ", 21, hard, soft, "blackjack")
    if hard > 21:
        return BadgeLabel(str(hard) if bust_style == "number" else "BUST", hard, hard, False, "bust")
    if soft and total != 21:
        return BadgeLabel(f"{hard}/{total}", total, hard, True, "soft")
    return BadgeLabel(str(total), total, hard, soft, "hard")


def hilo_value(value: int) -> int:
    """Hi-Lo tag of a card value (1..10): 2-6 = +1, 7-9 = 0, 10 / ace = -1."""
    return 1 if 2 <= value <= 6 else (0 if 7 <= value <= 9 else -1)


# ======================================================================================= state
@dataclass(frozen=True)
class PPCard:
    rank: Optional[str]  # None while face down
    suit: str
    shoe_pos: int  # position in the shoe (identity of the physical card)

    @property
    def value(self) -> Optional[int]:
        return None if self.rank is None else RANK_TO_INDEX[self.rank]

    def to_dict(self) -> dict:
        return {"rank": self.rank, "suit": self.suit if self.rank else None, "value": self.value,
                "face_up": self.rank is not None}


@dataclass
class PPHand:
    hand_id: int
    cards: list[PPCard] = field(default_factory=list)
    doubled: bool = False
    from_split: bool = False


@dataclass
class PPState:
    """What is on the table in one step (shared, never mutated once a frame refers to it)."""

    shoe: int = 0
    round_index: Optional[int] = None
    round_id: Optional[str] = None
    phase: str = "idle"
    dealer: list[PPCard] = field(default_factory=list)
    seats: dict[int, list[PPHand]] = field(default_factory=dict)
    occupied: tuple[int, ...] = ()
    banner: Optional[str] = None
    cut_card_out: bool = False
    #: ONE: first two cards of hand 0 (what an auto-standing viewer's "your hand" row shows)
    viewer_cards: list[PPCard] = field(default_factory=list)

    def copy(self) -> "PPState":
        return PPState(self.shoe, self.round_index, self.round_id, self.phase, list(self.dealer),
                       {s: [PPHand(h.hand_id, list(h.cards), h.doubled, h.from_split) for h in hs] for s, hs in self.seats.items()},
                       self.occupied, self.banner, self.cut_card_out, list(self.viewer_cards))


@dataclass(frozen=True)
class Flight:
    seat: Union[int, str]
    hand: int
    progress: float  # 0..1 along the shoe -> hand path


@dataclass(frozen=True)
class PPFrame:
    index: int
    variant: str
    state: PPState
    flight: Optional[Flight] = None
    #: badge key -> (alpha 0..1 of the new text, previous text or None) for fading badges
    fade: tuple = ()
    popup: Optional[tuple[float, float, float, float]] = None  # normalised rect of a chat pop-up
    dropout: bool = False
    bust_style: str = "number"
    one_hand_mode: str = "all_dealt"
    seed: int = 0


@dataclass
class RoundTruth:
    round_index: int
    round_id: str
    shoe: int
    seats: list[int]
    first_frame: int
    last_frame: int = -1
    cards: list[dict] = field(default_factory=list)  # deal order
    hands: list[dict] = field(default_factory=list)
    dealer: dict = field(default_factory=dict)
    cut_card_out: bool = False
    running_count_before: Optional[int] = None
    running_count_after: Optional[int] = None

    def to_dict(self) -> dict:
        return {"round": self.round_index, "round_id": self.round_id, "shoe": self.shoe, "seats": self.seats,
                "first_frame": self.first_frame, "last_frame": self.last_frame, "cards": self.cards,
                "hands": self.hands, "dealer": self.dealer, "cut_card_out": self.cut_card_out,
                "running_count_before": self.running_count_before, "running_count_after": self.running_count_after}

    def recording_truth(self) -> dict:
        """The ``truth.jsonl`` line format of :mod:`bjradar.recognition.recording`."""
        return {"round": self.round_index, "shoe": self.shoe,
                "cards": [{"seat": c["seat"], "hand": c["hand"], "position": c["position"], "rank": c["rank"]}
                          for c in self.cards]}


@dataclass
class ShoeTruth:
    shoe: int
    first_frame: int
    observed_from_start: bool
    burn: list[dict] = field(default_factory=list)  # never seen on screen
    cut_after_cards: Optional[int] = None  # cards dealt before the cut card (incl. burn)
    cut_card_frame: Optional[int] = None

    def to_dict(self) -> dict:
        return dict(self.__dict__)


@dataclass(frozen=True)
class PPScript:
    """Game script / timing / adversity (one unit = one captured frame)."""

    frames_per_card: int = 3
    flight_frames: int = 1
    badge_fade_frames: int = 1
    decision_frames: int = 1
    betting_frames: int = 3
    settle_frames: int = 3
    clear_frames: int = 2
    shuffle_frames: int = 5
    new_shoe_frames: int = 3
    hole_card: bool = False  # False = no hole card (dealer's 2nd card after the players); True = hidden hole card
    mean_players: float = 4.0  # x only
    cut_decks_left: tuple[float, float] = (1.0, 1.5)
    start_mid_shoe: bool = False
    forced_cards: tuple[str, ...] = ()  # ranks dealt first (after the burn card) in the first shoe
    p_popup: float = 0.0
    popup_frames: int = 3
    p_dropout: float = 0.0
    dropout_frames: int = 2
    one_hand_mode: str = "all_dealt"  # | "viewer_autostand"
    bust_style: Optional[str] = None  # default: "number" for x, "BUST" for one
    six_card_charlie: Optional[bool] = None  # default: True for one

    def validate(self) -> "PPScript":
        if self.frames_per_card < 1 or min(self.flight_frames, self.badge_fade_frames, self.decision_frames) < 0:
            raise ValueError("frame counts must be >= 0 (frames_per_card >= 1)")
        if self.badge_fade_frames >= self.frames_per_card:
            raise ValueError("badge_fade_frames must be smaller than frames_per_card")
        lo, hi = self.cut_decks_left
        if not 0.5 <= lo <= hi <= 7.9:
            raise ValueError("cut_decks_left must satisfy 0.5 <= lo <= hi <= 7.9")
        if self.one_hand_mode not in ("all_dealt", "viewer_autostand"):
            raise ValueError("one_hand_mode must be all_dealt or viewer_autostand")
        if self.bust_style not in (None, "number", "BUST"):
            raise ValueError("bust_style must be number or BUST")
        if not (0 <= self.p_popup <= 1 and 0 <= self.p_dropout <= 1):
            raise ValueError("probabilities must be within 0..1")
        return self


@dataclass(frozen=True)
class PPRender:
    width: int = 1600
    height: Optional[int] = None  # default width * 9 / 16
    noise: str = "medium"  # synth noise preset applied to the VIDEO layer: clean | medium | heavy
    stream_width: int = 1280  # resolution of the "video" before it is scaled to the window
    brightness: float = 1.0  # video layer gain
    ui_degrade: bool = False  # also blur / compress the crisp UI layer (e.g. a re-encoded capture)
    seed: int = 0

    @property
    def size(self) -> tuple[int, int]:
        w = int(self.width)
        return w, int(self.height or round(w * 9 / 16))


@dataclass
class PPSession:
    variant: str
    seed: int
    rules: TableRules
    script: PPScript
    frames: list[PPFrame]
    rounds: list[RoundTruth]
    shoes: list[ShoeTruth]

    @property
    def n_frames(self) -> int:
        return len(self.frames)


# ======================================================================================= game driver
class _CharlieStrategy:
    """Basic strategy that stands on ``n`` cards (n-card charlie: the hand wins automatically)."""

    def __init__(self, base, n: int) -> None:
        self.base, self.n = base, n

    def decide(self, cards, dealer_up, **kw):
        from ..sim.strategy import Action

        if len(cards) >= self.n:
            return Action.S
        return self.base.decide(cards, dealer_up, **kw)

    def __getattr__(self, name):
        return getattr(self.base, name)


def _make_game(variant: str, seed: int, script: PPScript, rules: TableRules):
    from ..providers.game import BlackjackGame, GameProfile

    lo, hi = script.cut_decks_left
    total = rules.decks * 52

    class _PPGame(BlackjackGame):
        """BlackjackGame with suits, a cut card 1-1.5 decks from the end (per shoe) and forced first cards."""

        def __init__(self, *a, **kw) -> None:
            self.pen_rng = random.Random(seed * 7919 + 17)
            self.forced = list(script.forced_cards)
            self.suits: list[str] = []
            super().__init__(*a, **kw)

        def _shuffle(self) -> None:
            cards = [(r, s) for r in RANKS for s in SUITS] * self.rules.decks
            self.rng.shuffle(cards)
            if self.forced:
                at = self.profile.burn_cards
                for i, rank in enumerate(self.forced):
                    j = next(k for k in range(at + i, len(cards)) if cards[k][0] == rank)
                    cards.insert(at + i, cards.pop(j))
                self.forced = []
            self.shoe = [r for r, _ in cards]
            self.suits = [s for _, s in cards]
            self.pos = 0
            left = self.pen_rng.uniform(lo, hi) * 52
            self.cut_pos = int(round(total - left))
            self.shoe_number += 1
            self.cut_card_out = False

    one = variant == "one"
    prof = GameProfile(rules=rules, seats_total=1 if one else X_SEATS, mean_players=1.0 if one else script.mean_players,
                       penetration=0.8125, burn_cards=1, reshuffle="cut_card")
    game = _PPGame(f"pp-{variant}-{seed}", prof, seed=seed, start_mid_shoe=script.start_mid_shoe)
    charlie = script.six_card_charlie if script.six_card_charlie is not None else one
    if charlie:
        game.strategy = _CharlieStrategy(game.strategy, 6)
    return game


class _Director:
    """Turns engine events into frames + truth (see :func:`iter_pp_frames`)."""

    def __init__(self, variant: str, seed: int, script: PPScript) -> None:
        self.variant = _check_variant(variant)
        self.seed = int(seed)
        self.script = script.validate()
        self.bust_style = script.bust_style or ("number" if variant == "x" else "BUST")
        self.rules = pp_rules(variant, hole_card=script.hole_card)
        self.game = _make_game(variant, self.seed, script, self.rules)
        self.events = self.game.events()
        self.fx = random.Random(self.seed * 104729 + 5)
        self.state = PPState()
        self.frames: deque[PPFrame] = deque()
        self.n = 0  # frames emitted
        self.rounds: list[RoundTruth] = []
        self.shoes: list[ShoeTruth] = []
        self.completed_rounds = 0
        self.round: Optional[RoundTruth] = None
        self.hole: Optional[PPCard] = None
        self.rc = 0  # Hi-Lo running count of the exposed cards of the current shoe
        self.rc_known = True
        self.popup_left = 0
        self.popup_rect: Optional[tuple] = None
        self.dropout_left = 0
        self.ended = False
        self._joined = False

    # ------------------------------------------------------------------ emission
    def _emit(self, n: int, *, flight: Optional[Flight] = None, fade: tuple = ()) -> None:
        st = self.state.copy()
        for k in range(n):
            if self.dropout_left == 0 and self.script.p_dropout and self.fx.random() < self.script.p_dropout:
                self.dropout_left = self.script.dropout_frames
            if self.popup_left == 0 and self.script.p_popup and self.fx.random() < self.script.p_popup:
                self.popup_left = self.script.popup_frames
                self.popup_rect = self._popup_rect(st)
            dropout = self.dropout_left > 0
            self.dropout_left = max(0, self.dropout_left - 1)
            popup = self.popup_rect if self.popup_left > 0 else None
            self.popup_left = max(0, self.popup_left - 1)
            f_fade = fade[k] if k < len(fade) else ()
            self.frames.append(PPFrame(self.n, self.variant, st, flight, f_fade, popup, dropout, self.bust_style,
                                       self.script.one_hand_mode, self.seed))
            self.n += 1

    def _popup_rect(self, st: PPState) -> tuple[float, float, float, float]:
        """A chat pop-up placed so it covers part of a (random) badge region."""
        dl = DigitalLayout.from_layout(pp_layout(self.variant))
        regs = [r for _, _, r in dl.regions()]
        r = regs[self.fx.randrange(len(regs))]
        w, h = 0.16, 0.10
        x = r.x + r.w * self.fx.uniform(0.3, 0.7) - (w if self.fx.random() < 0.5 else 0.0)
        y = r.y + r.h * self.fx.uniform(0.2, 0.6) - h * self.fx.uniform(0.3, 0.9)
        return (round(min(max(x, 0.0), 1 - w), 4), round(min(max(y, 0.0), 1 - h), 4), w, h)

    def _land(self, seat, hand: int, keys: Sequence[tuple]) -> None:
        """Flight frames, then the card on the table (badge(s) of ``keys`` fading in)."""
        sc = self.script
        before = self.state_before
        for j in range(sc.flight_frames):
            st_saved = self.state
            self.state = before
            self._emit(1, flight=Flight(seat, hand, (j + 1) / (sc.flight_frames + 1)))
            self.state = st_saved
        fades = []
        for k in range(sc.badge_fade_frames):
            a = round((k + 1) / (sc.badge_fade_frames + 1), 3)
            fades.append(tuple((key, a, _badge_text(before, key, self.bust_style)) for key in keys))
        self._emit(sc.frames_per_card, fade=tuple(fades))

    # ------------------------------------------------------------------ truth helpers
    def _card(self) -> PPCard:
        pos = self.game.pos - 1
        return PPCard(self.game.shoe[pos], self.game.suits[pos], pos)

    def _truth_card(self, seat, hand: int, position: int, card: PPCard, role: str, frame: int) -> None:
        assert self.round is not None
        v = RANK_TO_INDEX[card.rank] if card.rank else None
        self.round.cards.append({"order": len(self.round.cards), "seat": seat, "hand": hand, "position": position,
                                 "rank": card.rank, "suit": card.suit if card.rank else None, "value": v,
                                 "hilo": hilo_value(v) if v else None, "role": role, "shoe_pos": card.shoe_pos,
                                 "visible_from_frame": frame if card.rank else None})
        if v is not None:
            self.rc += hilo_value(v)

    def _hand(self, seat: int, hand_id: int) -> PPHand:
        for h in self.state.seats[seat]:
            if h.hand_id == hand_id:
                return h
        raise KeyError((seat, hand_id))

    # ------------------------------------------------------------------ main loop
    def step(self) -> None:
        """Consume engine events until at least one frame was produced."""
        start = self.n
        while self.n == start:
            _, ev = next(self.events)
            self._handle(ev)

    def _handle(self, ev) -> None:
        sc = self.script
        if not self._joined:
            self._joined = True
            joining_shuffle = isinstance(ev, PhaseChanged) and ev.phase is GamePhase.SHUFFLING
            if self.game.pos > 0 and not joining_shuffle:  # joined a shoe that was already being dealt
                self.shoes.append(ShoeTruth(self.game.shoe_number, self.n, False, cut_after_cards=self.game.cut_pos))
                self.state.shoe = self.game.shoe_number
                self.rc_known = False
        self.state_before = self.state.copy()
        if ev is None:
            self._emit(sc.decision_frames)
            return
        if isinstance(ev, PhaseChanged):
            if ev.phase is GamePhase.BETTING:
                self.state = PPState(shoe=self.state.shoe, phase="betting", cut_card_out=self.state.cut_card_out)
                self._emit(sc.betting_frames)
            elif ev.phase is GamePhase.SHUFFLING:
                self.state = PPState(shoe=self.state.shoe, phase="shuffling", banner="SHUFFLING")
                self._emit(sc.shuffle_frames)
            elif ev.phase is GamePhase.SETTLING:
                self.state.phase = "settling"
                self._emit(sc.settle_frames)
            else:
                self.state.phase = ev.phase.value
            return
        if isinstance(ev, ShoeStarted):
            shoe = self.game.shoe_number
            burn = [{"rank": self.game.shoe[i], "suit": self.game.suits[i], "value": RANK_TO_INDEX[self.game.shoe[i]],
                     "seen": False, "shoe_pos": i} for i in range(ev.cards_burned)]
            self.shoes.append(ShoeTruth(shoe, self.n, True, burn, cut_after_cards=self.game.cut_pos))
            self.rc, self.rc_known = 0, True
            self.state = PPState(shoe=shoe, phase="new_shoe", banner="NEW SHOE")
            self._emit(sc.new_shoe_frames)
            self.state.banner = None
            return
        if isinstance(ev, ShuffleEvidence):
            self.state.cut_card_out = True
            if self.round is not None:
                self.round.cut_card_out = True
            if self.shoes:
                self.shoes[-1].cut_card_frame = self.n
            return
        if isinstance(ev, RoundStarted):
            occ = tuple(sorted(self.game.occupied))
            self.state = PPState(shoe=self.state.shoe, round_index=self.completed_rounds, round_id=ev.round_id,
                                 phase="dealing", seats={s: [PPHand(0)] for s in occ}, occupied=occ,
                                 cut_card_out=self.state.cut_card_out)
            self.round = RoundTruth(self.completed_rounds, ev.round_id, self.state.shoe, list(occ), self.n,
                                    running_count_before=self.rc if self.rc_known else None)
            self.rounds.append(self.round)
            self.hole = None
            return
        if isinstance(ev, HandSplit):
            hands = self.state.seats[ev.seat]
            i = next(k for k, h in enumerate(hands) if h.hand_id == ev.from_hand)
            moved = hands[i].cards.pop()
            hands[i].from_split = True
            hands.insert(i + 1, PPHand(ev.new_hand, [moved], from_split=True))
            assert self.round is not None
            for c in self.round.cards:  # core HandSplit semantics: (from, 1) -> (new, 0)
                if c["seat"] == ev.seat and c["hand"] == ev.from_hand and c["position"] == 1:
                    c["hand"], c["position"] = ev.new_hand, 0
            self.state.phase = "player_turns"
            keys = (("seat", ev.seat, ev.from_hand), ("seat", ev.seat, ev.new_hand))
            fades = tuple(tuple((k, round((j + 1) / (sc.badge_fade_frames + 1), 3), None) for k in keys)
                          for j in range(sc.badge_fade_frames))
            self._emit(sc.frames_per_card, fade=fades)
            return
        if isinstance(ev, CardObserved):
            self._card_event(ev)
            return
        if isinstance(ev, RoundEnded):
            self._end_round()
            return

    def _card_event(self, ev: CardObserved) -> None:
        role = ev.role.value if hasattr(ev.role, "value") else str(ev.role)
        st = self.state
        frame_at = self.n + self.script.flight_frames
        if ev.seat == "dealer":
            if ev.face_up is False:  # hidden hole card
                c = self._card()
                self.hole = c
                st.dealer.append(PPCard(None, c.suit, c.shoe_pos))
                self._truth_card("dealer", 0, 1, PPCard(None, c.suit, c.shoe_pos), "hole", frame_at)
                self._land("dealer", 0, ())
                return
            if ev.role is CardRole.HOLE and self.hole is not None:  # reveal: flip in place, no flight
                c = self.hole
                st.dealer[1] = c
                assert self.round is not None
                for tc in self.round.cards:
                    if tc["seat"] == "dealer" and tc["position"] == 1:
                        tc.update(rank=c.rank, suit=c.suit, value=c.value, hilo=hilo_value(c.value),
                                  visible_from_frame=self.n)
                self.rc += hilo_value(c.value)
                st.phase = "dealer_turn"
                fades = tuple(((("dealer", "dealer", 0), round((j + 1) / (self.script.badge_fade_frames + 1), 3),
                                _badge_text(self.state_before, ("dealer", "dealer", 0), self.bust_style)),)
                              for j in range(self.script.badge_fade_frames))
                self._emit(self.script.frames_per_card, fade=fades)
                return
            c = self._card()
            st.dealer.append(c)
            self._truth_card("dealer", 0, ev.position, c, role, frame_at)
            self._land("dealer", 0, (("dealer", "dealer", 0),))
            return
        seat = int(ev.seat)
        c = self._card()
        h = self._hand(seat, ev.hand)
        h.cards.append(c)
        if ev.role is CardRole.DOUBLE:
            h.doubled = True
        if seat == min(st.seats) and ev.hand == 0 and len(st.viewer_cards) < 2 and not h.from_split:
            st.viewer_cards.append(c)
        if ev.role in (CardRole.HIT, CardRole.DOUBLE, CardRole.SPLIT_DRAW):
            st.phase = "player_turns"
        self._truth_card(seat, ev.hand, ev.position, c, role, frame_at)
        self._land(seat, ev.hand, (("seat", seat, ev.hand),))

    def _end_round(self) -> None:
        r = self.round
        assert r is not None
        st = self.state
        for s in sorted(st.seats):
            for h in st.seats[s]:
                vals = [c.value for c in h.cards if c.value is not None]
                lab = badge_label(vals, natural_allowed=not h.from_split, bust_style=self.bust_style)
                r.hands.append({"seat": s, "hand": h.hand_id, "values": vals, "label": lab.text, "total": lab.total,
                                "soft": lab.soft, "kind": lab.kind, "doubled": h.doubled, "from_split": h.from_split})
        dv = [c.value for c in st.dealer if c.value is not None]
        dl = badge_label(dv, bust_style=self.bust_style)
        r.dealer = {"values": dv, "label": dl.text, "total": dl.total, "soft": dl.soft, "kind": dl.kind}
        r.running_count_after = self.rc if self.rc_known else None
        r.last_frame = self.n - 1
        self.completed_rounds += 1
        self.round = None
        self.state = PPState(shoe=st.shoe, phase="clear", cut_card_out=st.cut_card_out)
        self._emit(self.script.clear_frames)


def _badge_text(st: PPState, key: tuple, bust_style: str) -> Optional[str]:
    """Text a badge showed in state ``st`` (``None`` = no badge)."""
    if key[0] == "dealer":
        vals = [c.value for c in st.dealer if c.value is not None]
        return badge_label(vals, bust_style=bust_style).text if vals else None
    hands = st.seats.get(key[1], [])
    for h in hands:
        if h.hand_id == key[2]:
            vals = [c.value for c in h.cards if c.value is not None]
            return badge_label(vals, natural_allowed=not h.from_split, bust_style=bust_style).text if vals else None
    return None


def iter_pp_frames(variant: str, seed: int = 0, script: Optional[PPScript] = None) -> Iterator[PPFrame]:
    """Endless frame stream of a SIMULATED table (new shoe after new shoe)."""
    d = _Director(variant, seed, script or PPScript())
    while True:
        while not d.frames:
            d.step()
        yield d.frames.popleft()


def generate_pp_session(variant: str = "x", *, seed: int = 0, n_rounds: int = 4, script: Optional[PPScript] = None,
                        max_frames: int = 200_000) -> PPSession:
    """``n_rounds`` complete rounds (plus any shuffle screens between them) with exact ground truth."""
    d = _Director(variant, seed, script or PPScript())
    frames: list[PPFrame] = []
    while d.completed_rounds < n_rounds:
        d.step()
        frames.extend(d.frames)
        d.frames.clear()
        if len(frames) > max_frames:
            raise RuntimeError("max_frames exceeded")
    rounds = [r for r in d.rounds if r.last_frame >= 0]
    return PPSession(d.variant, d.seed, d.rules, d.script, frames, rounds, d.shoes)


class PPFrameStream:
    """Random access to an endless frame stream with a bounded buffer (fake screen windows).

    Indices normally only grow; asking for an index older than the buffer restarts the
    (deterministic) stream from the beginning.
    """

    def __init__(self, variant: str, seed: int = 0, script: Optional[PPScript] = None, keep: int = 64) -> None:
        self.variant, self.seed, self.script, self.keep = variant, seed, script, keep
        self._restart()

    def _restart(self) -> None:
        self._it = iter_pp_frames(self.variant, self.seed, self.script)
        self._buf: deque[PPFrame] = deque()

    def get(self, idx: int) -> PPFrame:
        idx = max(0, int(idx))
        if self._buf and idx < self._buf[0].index:
            self._restart()
        while not self._buf or self._buf[-1].index < idx:
            self._buf.append(next(self._it))
            while len(self._buf) > self.keep:
                self._buf.popleft()
        return self._buf[idx - self._buf[0].index]


# ======================================================================================= logical truth
def _hand_badges(fr: PPFrame) -> list[dict]:
    """Every badge that the frame's state shows: owner, hand, label, alpha, previous text."""
    st = fr.state
    fade = {k: (a, prev) for k, a, prev in fr.fade}
    out = []
    dvals = [c.value for c in st.dealer if c.value is not None]
    if dvals:
        lab = badge_label(dvals, bust_style=fr.bust_style)
        a, prev = fade.get(("dealer", "dealer", 0), (1.0, None))
        out.append({"owner": "dealer", "hand": 0, "label": lab, "alpha": a, "prev_text": prev})
    if fr.variant == "one" and fr.one_hand_mode == "viewer_autostand":
        if st.viewer_cards:
            lab = badge_label([c.value for c in st.viewer_cards], bust_style=fr.bust_style)
            # the viewer's badge changes only while the viewer's own two cards arrive
            seat = min(st.seats) if st.seats else 1
            h0 = st.seats[seat][0] if st.seats.get(seat) else None
            own = h0 is not None and not h0.from_split and len(h0.cards) <= 2
            a, prev = fade.get(("seat", seat, 0), (1.0, None)) if own else (1.0, None)
            out.append({"owner": "player", "hand": 0, "label": lab, "alpha": a, "prev_text": prev})
        return out
    for s in sorted(st.seats):
        for h in st.seats[s]:
            vals = [c.value for c in h.cards if c.value is not None]
            if not vals:
                continue
            lab = badge_label(vals, natural_allowed=not h.from_split, bust_style=fr.bust_style)
            a, prev = fade.get(("seat", s, h.hand_id), (1.0, None))
            out.append({"owner": "player" if fr.variant == "one" else s, "seat": s, "hand": h.hand_id, "label": lab,
                        "alpha": a, "prev_text": prev})
    return out


def frame_truth(fr: PPFrame) -> dict:
    """Logical ground truth of one frame (no pixel boxes; :func:`render_pp_frame` adds those)."""
    st = fr.state
    badges = []
    for b in _hand_badges(fr):
        lab: BadgeLabel = b["label"]
        badges.append({"owner": b["owner"], "seat": b.get("seat"), "hand": b["hand"], "text": lab.text,
                       "total": lab.total, "hard": lab.hard, "soft": lab.soft, "kind": lab.kind,
                       "alpha": b["alpha"], "prev_text": b["prev_text"], "stable": b["alpha"] >= 1.0,
                       "visible": not fr.dropout})
    out: dict[str, Any] = {
        "frame": fr.index, "variant": fr.variant, "simulated": True, "shoe": st.shoe, "round": st.round_index,
        "round_id": st.round_id, "phase": st.phase, "dropout": fr.dropout, "banner": st.banner,
        "popup": list(fr.popup) if fr.popup else None, "cut_card_out": st.cut_card_out,
        "in_flight": {"seat": fr.flight.seat, "hand": fr.flight.hand, "progress": fr.flight.progress} if fr.flight else None,
        "dealer": [c.to_dict() for c in st.dealer],
        "seats": {str(s): [{"hand": h.hand_id, "doubled": h.doubled, "from_split": h.from_split,
                            "cards": [c.to_dict() for c in h.cards]} for h in hs] for s, hs in sorted(st.seats.items())},
        "badges": badges,
    }
    if fr.variant == "one":
        player = _one_player_groups(fr)
        dealt = sum(len(h.cards) for hs in st.seats.values() for h in hs)
        out["icons"] = {"dealer": [c.to_dict() for c in st.dealer],
                        "player": [[c.to_dict() for c in g] for g in player],
                        "player_complete": sum(len(g) for g in player) == dealt}
    return out


def _one_player_groups(fr: PPFrame) -> list[list[PPCard]]:
    st = fr.state
    if fr.one_hand_mode == "viewer_autostand":
        return [list(st.viewer_cards)] if st.viewer_cards else []
    return [list(h.cards) for s in sorted(st.seats) for h in st.seats[s] if h.cards]


# ======================================================================================= rendering
_BG = {"x": (38, 24, 18), "one": (52, 16, 44)}
_FELT = {"x": (120, 52, 28), "one": (88, 22, 70)}
_RIM = {"x": (45, 32, 26), "one": (40, 14, 34)}


def _put_text_centered(img, text, cx, cy, height_px, color, font=cv2.FONT_HERSHEY_SIMPLEX, thick_rel=0.12) -> None:
    (tw, th), _ = cv2.getTextSize(text, font, 1.0, 1)
    scale = max(0.2, height_px / max(th, 1))
    t = max(1, int(round(height_px * thick_rel)))
    (tw, th), _ = cv2.getTextSize(text, font, scale, t)
    cv2.putText(img, text, (int(cx - tw / 2), int(cy + th / 2)), font, scale, color, t, cv2.LINE_AA)


@functools.lru_cache(maxsize=8)
def _video_background(variant: str, w: int, h: int) -> np.ndarray:
    img = np.empty((h, w, 3), np.uint8)
    img[:] = _BG[variant]
    yy = np.linspace(0.75, 1.15, h, dtype=np.float32)[:, None, None]
    img = np.clip(img.astype(np.float32) * yy, 0, 255).astype(np.uint8)
    if variant == "x":
        c, ax = (int(0.5 * w), int(0.10 * h)), (int(0.49 * w), int(0.86 * h))
    else:
        c, ax = (int(0.5 * w), int(0.18 * h)), (int(0.47 * w), int(0.74 * h))
    mask = np.zeros((h, w), np.uint8)
    cv2.ellipse(mask, c, ax, 0, 0, 180, 255, -1, cv2.LINE_AA)
    img[mask > 127] = _FELT[variant]
    cv2.ellipse(img, c, ax, 0, 0, 180, _RIM[variant], max(3, int(0.022 * h)), cv2.LINE_AA)
    light = (215, 215, 225)
    if variant == "x":
        _put_text_centered(img, "BLACKJACK PAYS 3 TO 2", 0.5 * w, 0.42 * h, 0.03 * h, light, cv2.FONT_HERSHEY_TRIPLEX)
        _put_text_centered(img, "DEALER MUST DRAW TO 16 AND STAND ON ALL 17S", 0.5 * w, 0.47 * h, 0.018 * h, light)
        for s in range(1, X_SEATS + 1):
            cx, cy, _ = _x_seat(s)
            cv2.ellipse(img, (int(cx * w), int((cy + 0.105) * h)), (int(0.03 * w), int(0.024 * h)), 0, 0, 360,
                        (200, 200, 210), max(1, int(0.003 * h)), cv2.LINE_AA)
    else:
        _put_text_centered(img, "BLACKJACK PAYS 3 TO 2", 0.27 * w, 0.50 * h, 0.022 * h, light, cv2.FONT_HERSHEY_TRIPLEX)
        _put_text_centered(img, "6 PLAYER CARDS WIN", 0.27 * w, 0.54 * h, 0.018 * h, light)
        _put_text_centered(img, "DEALER MUST DRAW TO 16", 0.74 * w, 0.50 * h, 0.018 * h, light)
        _put_text_centered(img, "AND STAND ON ALL 17S", 0.74 * w, 0.54 * h, 0.018 * h, light)
        cv2.ellipse(img, (int(0.5 * w), int(0.72 * h)), (int(0.05 * w), int(0.035 * h)), 0, 0, 360,
                    (200, 190, 210), max(1, int(0.003 * h)), cv2.LINE_AA)
    # the shoe
    sx, sy = _GEOM[variant]["shoe"]
    pts = np.array([[sx * w - 0.03 * w, sy * h - 0.04 * h], [sx * w + 0.04 * w, sy * h - 0.05 * h],
                    [sx * w + 0.045 * w, sy * h + 0.03 * h], [sx * w - 0.03 * w, sy * h + 0.04 * h]], np.int32)
    cv2.fillPoly(img, [pts], (70, 70, 75), cv2.LINE_AA)
    cv2.polylines(img, [pts], True, (140, 140, 150), max(1, int(0.003 * h)), cv2.LINE_AA)
    img.setflags(write=False)
    return img


def _warp_card(dst: np.ndarray, img: np.ndarray, alpha: np.ndarray, center: tuple[float, float], angle_deg: float,
               squash: float = 0.88, taper: float = 0.93) -> None:
    """Composite a flat card patch at ``center`` with a perspective look (rotation + vertical squash + taper)."""
    h, w = alpha.shape
    th = math.radians(angle_deg)
    ex, ey = np.array([math.cos(th), math.sin(th)]), np.array([-math.sin(th), math.cos(th)])
    hw, hh = w / 2.0, h * squash / 2.0
    local = [(-hw * taper, -hh), (hw * taper, -hh), (hw, hh), (-hw, hh)]
    c = np.array(center, np.float64)
    quad = np.array([c + ex * x + ey * y for x, y in local], np.float32)
    x0, y0 = np.floor(quad.min(axis=0)).astype(int) - 2
    x1, y1 = np.ceil(quad.max(axis=0)).astype(int) + 3
    H, W = dst.shape[:2]
    if x1 <= 0 or y1 <= 0 or x0 >= W or y0 >= H:
        return
    src = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)
    M = cv2.getPerspectiveTransform(src, quad - np.array([x0, y0], np.float32))
    size = (int(x1 - x0), int(y1 - y0))
    warped = cv2.warpPerspective(img, M, size, flags=cv2.INTER_LINEAR)
    a = cv2.warpPerspective(alpha, M, size, flags=cv2.INTER_LINEAR)
    xa, ya, xb, yb = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    sl = (slice(ya - y0, yb - y0), slice(xa - x0, xb - x0))
    region = dst[ya:yb, xa:xb].astype(np.float32)
    sh = cv2.GaussianBlur(a, (0, 0), 1.5)[sl][..., None]
    region *= 1.0 - 0.35 * sh
    aa = a[sl][..., None]
    dst[ya:yb, xa:xb] = np.clip(region * (1 - aa) + warped[sl].astype(np.float32) * aa, 0, 255).astype(np.uint8)


def _card_positions(variant: str, st: PPState, w: int, h: int) -> list[tuple[tuple, PPCard, tuple[float, float], float]]:
    """``(key, card, centre px, angle)`` of every filmed card; key = ("dealer", 0, i) | (seat, hand_id, i)."""
    g = _GEOM[variant]
    ch = g["card_h"] * h
    cw = ch / CARD_ASPECT
    out = []
    dx, dy = g["dealer_anchor"]
    for i, c in enumerate(st.dealer):
        out.append((("dealer", 0, i), c, (dx * w - 0.3 * cw + i * 0.62 * cw, dy * h), 0.0))
    for s in sorted(st.seats):
        hands = st.seats[s]
        if variant == "x":
            cx, cy, ang = _x_seat(s)
        else:
            (cx, cy), ang = g["seat_anchor"], 0.0
        th = math.radians(ang)
        ex, ey = np.array([math.cos(th), math.sin(th)]), np.array([-math.sin(th), math.cos(th)])
        n = len(hands)
        for k, hd in enumerate(hands):
            off = (k - (n - 1) / 2.0) * 1.62 * cw
            anchor = np.array([cx * w, cy * h]) + ex * (off - 0.3 * cw)
            for i, c in enumerate(hd.cards):
                if hd.doubled and i == len(hd.cards) - 1 and i >= 2:
                    p = anchor + ex * (0.32 * cw) + ey * (0.45 * ch)
                    out.append(((s, hd.hand_id, i), c, (float(p[0]), float(p[1])), ang + 90.0))
                else:
                    p = anchor + ex * (i * 0.32 * cw) + ey * (-i * 0.10 * ch)
                    out.append(((s, hd.hand_id, i), c, (float(p[0]), float(p[1])), ang))
    return out


def _render_video(fr: PPFrame, opts: PPRender) -> np.ndarray:
    W, H = opts.size
    sw = int(min(opts.stream_width, W))
    sh = int(round(sw * H / W))
    v = fr.variant
    img = _video_background(v, sw, sh).copy()
    ch = _GEOM[v]["card_h"] * sh
    cw = max(8, int(round(ch / CARD_ASPECT)))
    st = fr.state
    # chips on occupied seats during a round
    for s in st.occupied:
        if v == "x":
            cx, cy, _ = _x_seat(s)
            cy += 0.105
        else:
            cx, cy = 0.5, 0.72
        rng = random.Random(f"chips|{fr.seed}|{st.round_id}|{s}")
        col = [(40, 40, 200), (30, 120, 30), (20, 20, 20), (170, 60, 30)][rng.randrange(4)]
        for k in range(rng.randint(1, 3)):
            cv2.circle(img, (int(cx * sw), int(cy * sh) - 3 * k), int(0.016 * sw), col, -1, cv2.LINE_AA)
            cv2.circle(img, (int(cx * sw), int(cy * sh) - 3 * k), int(0.016 * sw), (230, 230, 230), 1, cv2.LINE_AA)
    for key, c, center, ang in _card_positions(v, st, sw, sh):
        cimg, calpha = render_card(None if c.rank is None else c.rank + c.suit, cw, "classic", CARD_ASPECT)
        _warp_card(img, cimg, calpha, center, ang)
    if st.cut_card_out:
        sx, sy = _GEOM[v]["shoe"]
        cut = np.zeros((int(cw * CARD_ASPECT), cw, 3), np.uint8)
        cut[:] = (40, 210, 235)
        _warp_card(img, cut, np.ones(cut.shape[:2], np.float32), (sx * sw - 0.06 * sw, sy * sh + 0.03 * sh), -12.0)
    if fr.flight is not None:
        # face-down card on its way from the shoe to the hand
        sx, sy = _GEOM[v]["shoe"]
        if fr.flight.seat == "dealer":
            tx, ty = _GEOM[v]["dealer_anchor"]
        elif v == "x":
            tx, ty, _ = _x_seat(int(fr.flight.seat))
        else:
            tx, ty = _GEOM[v]["seat_anchor"]
        p = fr.flight.progress
        cx, cy = (sx + (tx - sx) * p) * sw, (sy + (ty - sy) * p - 0.06 * math.sin(math.pi * p)) * sh
        back, balpha = render_card(None, cw, "classic", CARD_ASPECT)
        _warp_card(img, back, balpha, (cx, cy), 35.0 * (1 - p))
    if opts.brightness != 1.0:
        img = np.clip(img.astype(np.float32) * float(opts.brightness), 0, 255).astype(np.uint8)
    ro = preset(opts.noise, seed=opts.seed, width=sw, height=sh)
    img, _ = _degrade(img, [], ro, fr.index)
    if (sw, sh) != (W, H):
        img = cv2.resize(img, (W, H), interpolation=cv2.INTER_LINEAR)
    return img


# ---------------------------------------------------------------------------------- UI layer
_PILL_COLORS = {"hard": ((42, 38, 36), (245, 245, 245)), "soft": ((42, 38, 36), (245, 245, 245)),
                "blackjack": ((40, 175, 235), (20, 20, 20)), "bust": ((45, 45, 205), (250, 250, 250))}
_UI_FONT = cv2.FONT_HERSHEY_DUPLEX


def _text_size(text: str, height_px: float) -> tuple[float, int, int]:
    (_, th), _ = cv2.getTextSize(text, _UI_FONT, 1.0, 1)
    scale = height_px / max(th, 1)
    t = max(1, int(round(height_px * 0.13)))
    (tw, th), _ = cv2.getTextSize(text, _UI_FONT, scale, t)
    return scale, t, tw


def _pill_width(text: str, pill_h: int) -> int:
    _, _, tw = _text_size(text, 0.52 * pill_h)
    return int(max(1.5 * pill_h, tw + 0.8 * pill_h))


@functools.lru_cache(maxsize=512)
def _pill(text: str, kind: str, pw: int, ph: int) -> tuple[np.ndarray, np.ndarray]:
    ss = 3
    W, H = pw * ss, ph * ss
    bg, fg = _PILL_COLORS[kind]
    mask = rounded_rect_mask(W, H, H / 2)
    img = np.zeros((H, W, 3), np.uint8)
    img[:] = bg
    cv2.rectangle(img, (0, 0), (W - 1, H - 1), (200, 200, 200), 1)
    edge = cv2.erode(mask, np.ones((2 * ss + 1, 2 * ss + 1), np.uint8))
    img[(mask > 127) & (edge < 128)] = (170, 170, 170)
    scale, t, tw = _text_size(text, 0.52 * H)
    (tw, th), _ = cv2.getTextSize(text, _UI_FONT, scale, t)
    cv2.putText(img, text, (int((W - tw) / 2), int((H + th) / 2)), _UI_FONT, scale, fg, t, cv2.LINE_AA)
    small = cv2.resize(img, (pw, ph), interpolation=cv2.INTER_AREA)
    alpha = cv2.resize(mask, (pw, ph), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    small.setflags(write=False)
    alpha.setflags(write=False)
    return small, alpha


@functools.lru_cache(maxsize=512)
def _icon(rank: Optional[str], suit: str, iw: int, ih: int) -> tuple[np.ndarray, np.ndarray]:
    ss = 3
    W, H = iw * ss, ih * ss
    mask = rounded_rect_mask(W, H, 0.14 * W)
    img = np.zeros((H, W, 3), np.uint8)
    if rank is None:
        img[:] = (120, 40, 30)
        cv2.rectangle(img, (int(0.15 * W), int(0.12 * H)), (int(0.85 * W), int(0.88 * H)), (200, 120, 90), max(1, ss))
    else:
        img[:] = (252, 252, 252)
        ink = (30, 30, 200) if suit in ("h", "d") else (25, 25, 25)
        g = fit_glyph(glyph_mask(rank_text(rank), cv2.FONT_HERSHEY_SIMPLEX, 0.16), int(0.86 * W), int(0.40 * H))
        gy, gx = int(0.08 * H), int((W - g.shape[1]) / 2)
        a = g.astype(np.float32)[..., None] / 255.0
        roi = img[gy:gy + g.shape[0], gx:gx + g.shape[1]].astype(np.float32)
        img[gy:gy + g.shape[0], gx:gx + g.shape[1]] = (roi * (1 - a) + np.array(ink, np.float32) * a).astype(np.uint8)
        _draw_suit(img, suit, W / 2, 0.72 * H, 0.36 * H, ink)
    small = cv2.resize(img, (iw, ih), interpolation=cv2.INTER_AREA)
    alpha = cv2.resize(mask, (iw, ih), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    small.setflags(write=False)
    alpha.setflags(write=False)
    return small, alpha


def _blend(dst: np.ndarray, img: np.ndarray, alpha: np.ndarray, x0: int, y0: int, opacity: float = 1.0) -> Optional[list[int]]:
    h, w = alpha.shape
    H, W = dst.shape[:2]
    xa, ya, xb, yb = max(0, x0), max(0, y0), min(W, x0 + w), min(H, y0 + h)
    if xa >= xb or ya >= yb:
        return None
    a = alpha[ya - y0:yb - y0, xa - x0:xb - x0, None] * float(opacity)
    reg = dst[ya:yb, xa:xb].astype(np.float32)
    dst[ya:yb, xa:xb] = np.clip(reg * (1 - a) + img[ya - y0:yb - y0, xa - x0:xb - x0].astype(np.float32) * a, 0, 255).astype(np.uint8)
    return [int(x0), int(y0), int(w), int(h)]


def _badge_slots(fr: PPFrame, dl: DigitalLayout, W: int, H: int) -> list[tuple[dict, float, float, int, float]]:
    """``(badge, centre x px, centre y px, pill height px, max width px)`` of every badge of the frame."""
    badges = _hand_badges(fr)
    out = []
    by_owner: dict[Any, list[dict]] = {}
    for b in badges:
        by_owner.setdefault(b["owner"], []).append(b)
    for owner, bs in by_owner.items():
        if owner == "dealer":
            r = dl.dealer_badge
        elif owner == "player":
            r = dl.player_badges
        else:
            r = dl.seat_badges[int(owner)]
        assert r is not None
        ph = int(round(0.6 * r.h * H))
        n = len(bs)
        for k, b in enumerate(bs):
            if fr.variant == "one" and owner == "dealer":
                cx = (r.x + 0.5 * r.w) * W
            else:
                cx = (r.x + r.w * (k + 0.5) / n) * W
            out.append((b, cx, (r.y + r.h / 2) * H, ph, r.w * W / n - 2))
    return out


def _draw_ui(img: np.ndarray, fr: PPFrame, dl: DigitalLayout) -> dict:
    H, W = img.shape[:2]
    boxes: dict[str, Any] = {"badges": [], "icons": {"dealer": [], "player": []}}
    st = fr.state
    # ONE: icon rows
    if fr.variant == "one":
        rows = [("dealer", dl.dealer_icons, [list(st.dealer)] if st.dealer else []),
                ("player", dl.player_icons, _one_player_groups(fr))]
        for name, r, groups in rows:
            assert r is not None
            n_icons = sum(len(g) for g in groups)
            if not n_icons:
                continue
            ih = int(round(0.86 * r.h * H))
            iw = int(round(0.72 * ih))
            need = (n_icons * 1.12 + 0.6 * max(0, len(groups) - 1)) * iw
            if need > r.w * W:
                f = r.w * W / need
                ih, iw = int(ih * f), int(iw * f)
            x = r.x * W
            y0 = int(round((r.y + r.h / 2) * H - ih / 2))
            for gi, g in enumerate(groups):
                for c in g:
                    ic, ia = _icon(c.rank, c.suit, iw, ih)
                    bb = _blend(img, ic, ia, int(round(x)), y0)
                    boxes["icons"][name].append({"group": gi, "rank": c.rank, "suit": c.suit if c.rank else None,
                                                 "value": c.value, "bbox": bb})
                    x += 1.12 * iw
                x += 0.6 * iw
        _put_text_centered(img, "YOUR HAND", (dl.player_icons.x + dl.player_icons.w + 0.045) * W,
                           (dl.player_icons.y + dl.player_icons.h / 2) * H, 0.018 * H, (230, 230, 230))
    # badges
    for b, cx, cy, ph, maxw in _badge_slots(fr, dl, W, H):
        lab: BadgeLabel = b["label"]
        pw = int(min(_pill_width(lab.text, ph), maxw))
        x0, y0 = int(round(cx - pw / 2)), int(round(cy - ph / 2))
        a = float(b["alpha"])
        if b["prev_text"] and a < 1.0:
            prev = b["prev_text"]
            pk = "bust" if prev in ("BUST",) else ("blackjack" if prev == "BJ" else "hard")
            ppw = int(min(_pill_width(prev, ph), maxw))
            pimg, palpha = _pill(prev, pk, ppw, ph)
            _blend(img, pimg, palpha, int(round(cx - ppw / 2)), y0, 1.0 - a)
        pimg, palpha = _pill(lab.text, lab.kind, pw, ph)
        bb = _blend(img, pimg, palpha, x0, y0, a)
        boxes["badges"].append({"owner": b["owner"], "hand": b["hand"], "text": lab.text, "bbox": bb})
    # banner
    if st.banner:
        r = Rect(*_GEOM[fr.variant]["banner"])
        x0, y0, x1, y1 = r.to_px(W, H)
        reg = img[y0:y1, x0:x1].astype(np.float32)
        img[y0:y1, x0:x1] = (reg * 0.3 + np.array((30, 25, 20), np.float32) * 0.7).astype(np.uint8)
        _put_text_centered(img, st.banner, (x0 + x1) / 2, (y0 + y1) / 2, 0.4 * (y1 - y0), (240, 240, 240), _UI_FONT)
    # distractor UI text and the SIMULATED tag
    _put_text_centered(img, "BALANCE 1,000.00", 0.09 * W, 0.965 * H, 0.016 * H, (225, 225, 225))
    tw, th = int(0.10 * W), int(0.032 * H)
    cv2.rectangle(img, (4, 4), (4 + tw, 4 + th), (40, 40, 190), -1)
    _put_text_centered(img, "SIMULATED", 4 + tw / 2, 4 + th / 2, 0.55 * th, (255, 255, 255))
    # chat pop-up
    if fr.popup:
        x, y, w, h = fr.popup
        x0, y0, x1, y1 = int(x * W), int(y * H), int((x + w) * W), int((y + h) * H)
        reg = img[y0:y1, x0:x1].astype(np.float32)
        img[y0:y1, x0:x1] = (reg * 0.12 + np.array((48, 40, 36), np.float32) * 0.88).astype(np.uint8)
        for k in range(3):
            yy = y0 + int((k + 0.7) * (y1 - y0) / 3.4)
            cv2.line(img, (x0 + 8, yy), (x0 + int((0.5 + 0.15 * k) * (x1 - x0)), yy), (170, 170, 170), max(1, int(0.004 * H)))
        boxes["popup_px"] = [x0, y0, x1 - x0, y1 - y0]
    return boxes


def _intersects(a: Optional[list[int]], b: Optional[list[int]]) -> bool:
    if not a or not b:
        return False
    return a[0] < b[0] + b[2] and b[0] < a[0] + a[2] and a[1] < b[1] + b[3] and b[1] < a[1] + a[3]


def render_pp_frame(fr: PPFrame, options: Optional[PPRender] = None, *, layout: Optional[TableLayout] = None,
                    with_truth: bool = False):
    """Render one frame (BGR uint8). With ``with_truth`` return ``(image, truth)`` where truth is
    :func:`frame_truth` plus pixel boxes (``bbox`` = ``[x, y, w, h]``) of every badge / icon and an
    ``occluded`` flag for badges / icons under a chat pop-up."""
    opts = options or PPRender()
    W, H = opts.size
    dl = DigitalLayout.from_layout(layout or pp_layout(fr.variant))
    assert dl is not None
    truth = frame_truth(fr) if with_truth else None
    if fr.dropout:
        img = np.full((H, W, 3), 8, np.uint8)
        return (img, truth) if with_truth else img
    img = _render_video(fr, opts)
    boxes = _draw_ui(img, fr, dl)
    if opts.ui_degrade:
        img = cv2.GaussianBlur(img, (0, 0), 0.7)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 70])
        if ok:
            img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if not with_truth:
        return img
    assert truth is not None
    pop = boxes.get("popup_px")
    for t, b in zip(truth["badges"], boxes["badges"]):
        assert t["text"] == b["text"]
        t["bbox"] = b["bbox"]
        t["occluded"] = _intersects(b["bbox"], pop)
    if "icons" in truth:
        for name in ("dealer", "player"):
            for ic in boxes["icons"][name]:
                ic["occluded"] = _intersects(ic["bbox"], pop)
            truth["icons"][name + "_boxes"] = boxes["icons"][name]
    truth["size"] = [W, H]
    return img, truth


# ======================================================================================= recordings
def render_pp_recording(out: Union[str, Path], variant: str = "x", *, seed: int = 0, n_rounds: int = 4,
                        script: Optional[PPScript] = None, render: Optional[PPRender] = None, fps: float = 2.0,
                        image_format: str = "png", overwrite: bool = False) -> dict:
    """A SIMULATED session as a frame directory (``bjradar.recognition.recording`` format) plus truth files:

    * ``truth.jsonl`` - per round ``{round, shoe, cards: [{seat, hand, position, rank}]}`` (evaluate-recording)
    * ``pp_rounds.jsonl`` - :meth:`RoundTruth.to_dict` per round; ``pp_shoes.json`` - shoes (burn cards, cut card)
    * ``pp_frames.jsonl`` - :func:`render_pp_frame` truth per frame (badges, icons, boxes)
    """
    from .recording import FrameDirWriter

    ro = render or PPRender(seed=seed)
    sess = generate_pp_session(variant, seed=seed, n_rounds=n_rounds, script=script)
    w = FrameDirWriter(out, image_format=image_format, overwrite=overwrite)
    out = Path(out)
    with open(out / "pp_frames.jsonl", "w", encoding="utf-8") as ft:
        for fr in sess.frames:
            img, truth = render_pp_frame(fr, ro, with_truth=True)
            w.add(img, fr.index / fps)
            ft.write(json.dumps(truth) + "\n")
    (out / "truth.jsonl").write_text("".join(json.dumps(r.recording_truth()) + "\n" for r in sess.rounds), encoding="utf-8")
    (out / "pp_rounds.jsonl").write_text("".join(json.dumps(r.to_dict()) + "\n" for r in sess.rounds), encoding="utf-8")
    (out / "pp_shoes.json").write_text(json.dumps([s.to_dict() for s in sess.shoes], indent=1), encoding="utf-8")
    return w.close({"source": f"synthetic-pragmatic-style-{variant}", "simulated": True, "fps": fps, "seed": seed,
                    "variant": variant, "noise": ro.noise, "rounds": len(sess.rounds),
                    "profile_hint": "pragmatic-blackjack-x" if variant == "x" else "pragmatic-one-blackjack",
                    "created_by": "bjradar.recognition.pragmatic_synth (SIMULATED test data, not a real stream)"})
