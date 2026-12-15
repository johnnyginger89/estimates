"""Table layout: regions of interest and assignment of card detections to seats.

A :class:`TableLayout` describes, in *relative* frame coordinates (0..1), where
the dealer's cards, each player seat, the burn / discard area, the banner area
and the cut-card area are on screen. The layout is resolution independent: the
same JSON works for a 1280x720 and a 1920x1080 capture of the same table view.

Assignment rules (see :meth:`TableLayout.assign`):

* a detection belongs to the region whose ROI contains the detection centre
  (dealer, seat ``n`` or burn); detections outside every ROI are dropped,
* inside a seat, detections are sorted by their left edge and split into
  *hand groups* wherever the horizontal gap between a card and the cards to
  its left exceeds ``hand_gap_rel`` x card width (fanned cards of one hand
  overlap, split hands are laid out with a gap),
* the order inside a group is the left-to-right order.

The default layout (:func:`default_layout`) matches the synthetic renderer in
:mod:`bjradar.recognition.synth`. For a real table view the user should create a
layout once (by measuring ROIs on a screenshot) and save it as JSON.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Iterable, Literal, Optional, Union

if TYPE_CHECKING:  # pragma: no cover
    from .detector import Detection

RegionKind = Literal["dealer", "seat", "burn"]
SeatId = Union[int, Literal["dealer", "burn"]]


@dataclass(frozen=True)
class Rect:
    """Axis-aligned rectangle in relative coordinates (fractions of frame width / height)."""

    x: float
    y: float
    w: float
    h: float

    def __post_init__(self) -> None:
        if self.w <= 0 or self.h <= 0:
            raise ValueError(f"rect must have positive size: {self}")

    def to_px(self, frame_w: int, frame_h: int) -> tuple[int, int, int, int]:
        """Return ``(x0, y0, x1, y1)`` pixel bounds clipped to the frame."""
        x0 = int(round(self.x * frame_w))
        y0 = int(round(self.y * frame_h))
        x1 = int(round((self.x + self.w) * frame_w))
        y1 = int(round((self.y + self.h) * frame_h))
        return max(0, x0), max(0, y0), min(frame_w, x1), min(frame_h, y1)

    def contains_px(self, px: float, py: float, frame_w: int, frame_h: int) -> bool:
        rx, ry = px / frame_w, py / frame_h
        return self.x <= rx < self.x + self.w and self.y <= ry < self.y + self.h

    @property
    def center(self) -> tuple[float, float]:
        return self.x + self.w / 2.0, self.y + self.h / 2.0

    def to_list(self) -> list[float]:
        return [self.x, self.y, self.w, self.h]

    @classmethod
    def from_any(cls, value: "Rect | Iterable[float] | dict") -> "Rect":
        if isinstance(value, Rect):
            return value
        if isinstance(value, dict):
            return cls(float(value["x"]), float(value["y"]), float(value["w"]), float(value["h"]))
        vals = [float(v) for v in value]
        if len(vals) != 4:
            raise ValueError(f"rect needs 4 values, got {vals}")
        return cls(*vals)


@dataclass
class Assignment:
    """A detection mapped onto the table geometry."""

    detection: "Detection"
    region: RegionKind
    seat: SeatId
    group: int  # visual hand group inside the seat (left -> right); 0 for dealer / burn
    order: int  # left -> right order inside the group
    n_groups: int  # number of visual hand groups in this seat in this frame


@dataclass
class TableLayout:
    """Regions of interest for one table view (relative coordinates)."""

    dealer: Rect
    seats: dict[int, Rect]
    burn: Optional[Rect] = None
    banner: Optional[Rect] = None
    cut_card: Optional[Rect] = None
    #: expected card height as a fraction of the frame height (``None`` = auto-estimate)
    card_height_rel: Optional[float] = 0.10
    #: card height / width
    card_aspect: float = 1.40
    #: minimum gap (in card widths) between two hands of the same seat
    hand_gap_rel: float = 0.08
    #: measured horizontal offset between consecutive fanned cards of one hand (in card widths), if
    #: known; the tracker never merges two detections closer than half of it as one card
    fan_offset_rel: Optional[float] = None
    name: str = "custom"
    notes: str = ""
    extra: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.dealer = Rect.from_any(self.dealer)
        self.seats = {int(k): Rect.from_any(v) for k, v in self.seats.items()}
        self.burn = Rect.from_any(self.burn) if self.burn is not None else None
        self.banner = Rect.from_any(self.banner) if self.banner is not None else None
        self.cut_card = Rect.from_any(self.cut_card) if self.cut_card is not None else None
        if self.card_aspect <= 0.5 or self.card_aspect >= 3.0:
            raise ValueError("card_aspect out of range")

    # ------------------------------------------------------------------ geometry
    def card_height_px(self, frame_h: int) -> Optional[float]:
        return None if self.card_height_rel is None else self.card_height_rel * frame_h

    def card_regions(self) -> list[tuple[RegionKind, SeatId, Rect]]:
        """All regions that can contain counted cards (dealer, seats, burn)."""
        out: list[tuple[RegionKind, SeatId, Rect]] = [("dealer", "dealer", self.dealer)]
        out.extend(("seat", s, r) for s, r in sorted(self.seats.items()))
        if self.burn is not None:
            out.append(("burn", "burn", self.burn))
        return out

    def roi_rects_px(self, frame_w: int, frame_h: int) -> list[tuple[int, int, int, int]]:
        """Pixel rectangles ``(x0, y0, x1, y1)`` of every card region."""
        return [r.to_px(frame_w, frame_h) for _, _, r in self.card_regions()]

    def region_of(self, px: float, py: float, frame_w: int, frame_h: int) -> Optional[tuple[RegionKind, SeatId]]:
        """Region containing pixel ``(px, py)``; ``None`` if outside every card ROI."""
        for kind, seat, rect in self.card_regions():
            if rect.contains_px(px, py, frame_w, frame_h):
                return kind, seat
        return None

    # ------------------------------------------------------------------ assignment
    def assign(self, detections: Iterable["Detection"], frame_shape: tuple[int, ...]) -> list[Assignment]:
        """Map detections to dealer / seat / burn, hand groups and left-to-right order."""
        frame_h, frame_w = int(frame_shape[0]), int(frame_shape[1])
        buckets: dict[tuple[RegionKind, SeatId], list["Detection"]] = {}
        for det in detections:
            reg = self.region_of(det.center[0], det.center[1], frame_w, frame_h)
            if reg is None:
                continue
            buckets.setdefault(reg, []).append(det)

        out: list[Assignment] = []
        seat_dets: list["Detection"] = []
        for (kind, seat), dets in buckets.items():
            if kind == "seat":
                seat_dets.extend(dets)
                continue
            dets = sorted(dets, key=lambda d: (d.bbox[0], d.bbox[1]))
            for i, d in enumerate(dets):
                out.append(Assignment(d, kind, seat, 0, i, 1))
        # Seat cards: cluster fanned hands over the whole seat row first, then give each hand to the
        # seat containing its centroid - a hand that pokes into the neighbouring seat's area (e.g. a
        # split at an outer seat) stays together.
        per_seat: dict[SeatId, list[list["Detection"]]] = {}
        for group in self.group_hands(seat_dets):
            cx = sum(d.center[0] for d in group) / len(group)
            cy = sum(d.center[1] for d in group) / len(group)
            reg = self.region_of(cx, cy, frame_w, frame_h)
            if reg is None or reg[0] != "seat":
                votes: dict[SeatId, int] = {}
                for d in group:
                    r = self.region_of(d.center[0], d.center[1], frame_w, frame_h)
                    if r is not None and r[0] == "seat":
                        votes[r[1]] = votes.get(r[1], 0) + 1
                if not votes:
                    continue
                seat = max(votes.items(), key=lambda kv: kv[1])[0]
            else:
                seat = reg[1]
            per_seat.setdefault(seat, []).append(group)
        for seat, groups in per_seat.items():
            groups.sort(key=lambda g: min(d.bbox[0] for d in g))
            for g, members in enumerate(groups):
                for i, d in enumerate(sorted(members, key=lambda d: d.bbox[0])):
                    out.append(Assignment(d, "seat", seat, g, i, len(groups)))
        return out

    def group_hands(self, dets: list["Detection"]) -> list[list["Detection"]]:
        """Split the detections of one seat into hand groups by horizontal gap clustering."""
        if not dets:
            return []
        dets = sorted(dets, key=lambda d: d.bbox[0])
        widths = sorted(min(d.card_size) for d in dets)
        card_w = widths[len(widths) // 2]
        gap_px = self.hand_gap_rel * card_w
        groups: list[list["Detection"]] = [[dets[0]]]
        right = dets[0].bbox[0] + dets[0].bbox[2]
        for d in dets[1:]:
            if d.bbox[0] - right > gap_px:
                groups.append([d])
                right = d.bbox[0] + d.bbox[2]
            else:
                groups[-1].append(d)
                right = max(right, d.bbox[0] + d.bbox[2])
        return groups

    # ------------------------------------------------------------------ serialisation
    def to_dict(self) -> dict:
        d = asdict(self)
        d["dealer"] = self.dealer.to_list()
        d["seats"] = {str(k): v.to_list() for k, v in sorted(self.seats.items())}
        for key in ("burn", "banner", "cut_card"):
            r = getattr(self, key)
            d[key] = r.to_list() if r is not None else None
        return d

    @classmethod
    def from_dict(cls, data: dict) -> "TableLayout":
        data = dict(data)
        allowed = set(cls.__dataclass_fields__)
        unknown = set(data) - allowed
        if unknown:
            raise ValueError(f"unknown layout keys: {sorted(unknown)}")
        return cls(**data)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    @classmethod
    def from_json(cls, text: str) -> "TableLayout":
        return cls.from_dict(json.loads(text))

    def save(self, path: str | Path) -> None:
        Path(path).write_text(self.to_json(), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "TableLayout":
        return cls.from_json(Path(path).read_text(encoding="utf-8"))


#: number of player seats in the default layout
DEFAULT_SEATS = 7


def default_seat_center(seat: int, n_seats: int = DEFAULT_SEATS) -> tuple[float, float]:
    """Relative centre of a seat in the default (synthetic) layout: seats lie on a shallow arc."""
    cx = (seat - 0.5) / n_seats
    t = (cx - 0.5) / 0.5
    cy = 0.705 + 0.085 * (1.0 - t * t)
    return cx, cy


def default_layout(n_seats: int = DEFAULT_SEATS) -> TableLayout:
    """Layout matching :mod:`bjradar.recognition.synth` (16:9 frame, seats numbered left to right)."""
    seat_w = 1.0 / n_seats
    seats = {}
    for s in range(1, n_seats + 1):
        cx, cy = default_seat_center(s, n_seats)
        seats[s] = Rect(cx - seat_w / 2.0, cy - 0.16, seat_w, 0.32)
    return TableLayout(
        name="synthetic-default",
        dealer=Rect(0.28, 0.05, 0.44, 0.25),
        seats=seats,
        burn=Rect(0.79, 0.05, 0.18, 0.25),
        banner=Rect(0.15, 0.355, 0.70, 0.15),
        cut_card=Rect(0.79, 0.05, 0.18, 0.25),
        card_height_rel=0.10,
        card_aspect=1.40,
        hand_gap_rel=0.08,
        notes="Default layout of the synthetic table renderer (bjradar.recognition.synth).",
    )
