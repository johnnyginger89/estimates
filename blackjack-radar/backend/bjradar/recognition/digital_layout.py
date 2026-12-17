"""Regions of the crisp DIGITAL game UI drawn over a live-dealer video (hand-total badges, card icons).

Some live blackjack games (e.g. Pragmatic Play's) draw UI elements on top of the filmed table: a
rounded "total" badge per seat hand and for the dealer, and in single-seat games rows of small
digital card icons. This module describes *where* those elements are, as NORMALISED rectangles
(fractions of the table region the user marked: ``x, y, w, h`` in 0..1), so one description works
for every window size.

The description lives in a profile's ``layout.json`` under ``extra.digital``::

    "extra": {"digital": {
        "version": 1,
        "variant": "x" | "one",
        "dealer_badge":  [x, y, w, h],          # where the dealer total badge appears
        "seat_badges":   {"1": [x, y, w, h], ...},   # per seat; split hands show 2 badges inside it
        "dealer_icons":  [x, y, w, h] | null,   # row of dealer card icons (single-seat games)
        "player_icons":  [x, y, w, h] | null,   # row of player card icons ("your hand")
        "player_badges": [x, y, w, h] | null,   # player total badge(s) of the icon row
        "badge_text": {"soft": "a/b", "blackjack": "BJ", "bust": "number" | "BUST"},
        "measured": false,                      # true only once measured on the real game
        "notes": "..."
    }}

Reading a frame: ``DigitalLayout.from_layout(profile.layout)`` (``None`` when the profile has no
digital UI description), then ``regions_px(frame_w, frame_h)`` for pixel boxes. Nothing here reads
pixels; it is geometry only.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Union

from .layout import Rect, TableLayout

__all__ = ["DigitalLayout", "DigitalLayoutError", "BADGE_TEXT_DEFAULT"]

BADGE_TEXT_DEFAULT = {"soft": "a/b", "blackjack": "BJ", "bust": "number"}
_VARIANTS = ("x", "one")
_BUST_STYLES = ("number", "BUST")


class DigitalLayoutError(ValueError):
    """``extra.digital`` of a layout is invalid."""


def _rect(value, name: str) -> Rect:
    try:
        r = Rect.from_any(value)
    except Exception as exc:  # noqa: BLE001 - re-raised with context
        raise DigitalLayoutError(f"digital.{name}: invalid rectangle") from exc
    if r.x < 0 or r.y < 0 or r.x + r.w > 1.0 + 1e-9 or r.y + r.h > 1.0 + 1e-9:
        raise DigitalLayoutError(f"digital.{name}: rectangle must lie inside the table region (0..1)")
    return r


@dataclass(frozen=True)
class DigitalLayout:
    variant: str
    dealer_badge: Rect
    seat_badges: dict[int, Rect] = field(default_factory=dict)
    dealer_icons: Optional[Rect] = None
    player_icons: Optional[Rect] = None
    player_badges: Optional[Rect] = None
    badge_text: dict = field(default_factory=lambda: dict(BADGE_TEXT_DEFAULT))
    measured: bool = False
    notes: str = ""

    # ------------------------------------------------------------------ parsing
    @classmethod
    def from_dict(cls, d: dict) -> "DigitalLayout":
        if not isinstance(d, dict):
            raise DigitalLayoutError("digital must be an object")
        if int(d.get("version", 1)) != 1:
            raise DigitalLayoutError("digital.version must be 1")
        variant = d.get("variant")
        if variant not in _VARIANTS:
            raise DigitalLayoutError(f"digital.variant must be one of {_VARIANTS}")
        if "dealer_badge" not in d:
            raise DigitalLayoutError("digital.dealer_badge missing")
        seats_raw = d.get("seat_badges") or {}
        if not isinstance(seats_raw, dict):
            raise DigitalLayoutError("digital.seat_badges must be an object")
        seats = {}
        for k, v in seats_raw.items():
            try:
                s = int(k)
            except (TypeError, ValueError) as exc:
                raise DigitalLayoutError("digital.seat_badges keys must be seat numbers") from exc
            if not 1 <= s <= 7:
                raise DigitalLayoutError("digital.seat_badges seat numbers must be 1..7")
            seats[s] = _rect(v, f"seat_badges.{k}")
        opt = {}
        for name in ("dealer_icons", "player_icons", "player_badges"):
            v = d.get(name)
            opt[name] = _rect(v, name) if v is not None else None
        if variant == "one" and (opt["dealer_icons"] is None or opt["player_icons"] is None or opt["player_badges"] is None):
            raise DigitalLayoutError("digital variant 'one' needs dealer_icons, player_icons and player_badges")
        if variant == "x" and not seats:
            raise DigitalLayoutError("digital variant 'x' needs seat_badges")
        bt = dict(BADGE_TEXT_DEFAULT)
        bt.update(d.get("badge_text") or {})
        if bt.get("bust") not in _BUST_STYLES:
            raise DigitalLayoutError(f"digital.badge_text.bust must be one of {_BUST_STYLES}")
        return cls(variant=variant, dealer_badge=_rect(d["dealer_badge"], "dealer_badge"), seat_badges=seats,
                   badge_text=bt, measured=bool(d.get("measured", False)), notes=str(d.get("notes") or ""), **opt)

    @classmethod
    def from_layout(cls, layout: TableLayout) -> Optional["DigitalLayout"]:
        """The digital UI description of ``layout`` (``None`` if it has none)."""
        d = (layout.extra or {}).get("digital")
        return None if d is None else cls.from_dict(d)

    def to_dict(self) -> dict:
        return {
            "version": 1,
            "variant": self.variant,
            "dealer_badge": self.dealer_badge.to_list(),
            "seat_badges": {str(k): v.to_list() for k, v in sorted(self.seat_badges.items())},
            "dealer_icons": self.dealer_icons.to_list() if self.dealer_icons else None,
            "player_icons": self.player_icons.to_list() if self.player_icons else None,
            "player_badges": self.player_badges.to_list() if self.player_badges else None,
            "badge_text": dict(self.badge_text),
            "measured": self.measured,
            "notes": self.notes,
        }

    # ------------------------------------------------------------------ geometry
    def regions(self) -> list[tuple[str, Union[int, str], Rect]]:
        """``(kind, owner, rect)``: kind = ``badge`` | ``icons`` | ``player_badges``; owner = seat or ``dealer`` / ``player``."""
        out: list[tuple[str, Union[int, str], Rect]] = [("badge", "dealer", self.dealer_badge)]
        out.extend(("badge", s, r) for s, r in sorted(self.seat_badges.items()))
        if self.dealer_icons is not None:
            out.append(("icons", "dealer", self.dealer_icons))
        if self.player_icons is not None:
            out.append(("icons", "player", self.player_icons))
        if self.player_badges is not None:
            out.append(("player_badges", "player", self.player_badges))
        return out

    def regions_px(self, frame_w: int, frame_h: int) -> list[tuple[str, Union[int, str], tuple[int, int, int, int]]]:
        """Like :meth:`regions` with pixel bounds ``(x0, y0, x1, y1)`` for a frame of the marked region."""
        return [(k, o, r.to_px(frame_w, frame_h)) for k, o, r in self.regions()]
