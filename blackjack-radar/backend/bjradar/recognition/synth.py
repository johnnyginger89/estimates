"""Deterministic synthetic renderer for playing cards and live-dealer table frames.

This module exists because real live-dealer streams cannot be used for
development or tests. It renders *synthetic* frames with known ground truth so
that the recognition pipeline can be validated end to end:

* :func:`render_card` - one card face (rank index in two corners + suit pip,
  large centre pip / court "portrait") or card back, at any pixel size, in
  several styles (OpenCV Hershey fonts, stroke weights, index sizes, back
  designs).
* :func:`render_table` - a full table frame from a :class:`TableVisualState`:
  dealer cards, up to 7 seats each with one or more (split) hands, fanned /
  overlapping cards with the corner index visible, sideways doubled cards,
  face-down hole / burn cards, a burn area, a cut-card marker, banner text
  ("SHUFFLING", "NEW SHOE", ...), chips, partial occlusion of a card, felt
  texture, sensor noise, blur, JPEG compression and small scale / rotation /
  translation jitter.
* :func:`generate_session` - a scripted multi-round game (real dealing order,
  hits, doubles, splits, hole card hidden then revealed, burn cards, shoe
  change banners) expressed as a sequence of visual states with the exact
  ground-truth card list, used by the tests and by the platform's vision
  simulation table.
* :func:`write_html_player` - a tiny static HTML+JS page that plays a sequence
  of PNG frames (used by the Playwright integration test).

Everything is deterministic for a given seed.
"""

from __future__ import annotations

import functools
import hashlib
import json
import math
import random
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Iterable, Optional, Sequence, Union

import cv2
import numpy as np

from ..core.cards import RANKS, SUITS, Card, hand_total, parse_card, rank_index
from .layout import TableLayout, default_layout

# --------------------------------------------------------------------------------------
# Card styles
# --------------------------------------------------------------------------------------

BGR = tuple[int, int, int]


@dataclass(frozen=True)
class CardStyle:
    """Visual design of a deck. Geometry values are fractions of card width (w) / height (h)."""

    name: str
    font: int = cv2.FONT_HERSHEY_SIMPLEX
    italic: bool = False
    #: stroke thickness relative to the glyph height
    stroke: float = 0.11
    face_color: BGR = (247, 247, 247)
    border_color: BGR = (150, 150, 150)
    red: BGR = (35, 35, 200)
    black: BGR = (25, 25, 25)
    corner_radius: float = 0.075  # x w
    #: rank index box (x0, y0, x1, y1) as fractions of (w, h, w, h)
    rank_box: tuple[float, float, float, float] = (0.07, 0.04, 0.36, 0.225)
    #: suit pip under the rank: centre (x, y) as (w, h) fractions and size as fraction of w
    suit_center: tuple[float, float] = (0.215, 0.315)
    suit_size: float = 0.17
    #: card back
    back_color: BGR = (40, 30, 150)
    back_line_color: BGR = (90, 80, 215)
    back_border: bool = True
    court_color: BGR = (120, 190, 225)


#: styles used for the default classifier templates and for the synthetic test sets
STYLES: dict[str, CardStyle] = {
    "classic": CardStyle("classic", font=cv2.FONT_HERSHEY_SIMPLEX, stroke=0.11),
    "duplex": CardStyle("duplex", font=cv2.FONT_HERSHEY_DUPLEX, stroke=0.12, back_color=(130, 60, 25),
                        back_line_color=(200, 140, 90), back_border=False),
    "triplex": CardStyle("triplex", font=cv2.FONT_HERSHEY_TRIPLEX, stroke=0.10, face_color=(236, 244, 250)),
    "complex": CardStyle("complex", font=cv2.FONT_HERSHEY_COMPLEX, stroke=0.09, back_border=False),
    "bold": CardStyle("bold", font=cv2.FONT_HERSHEY_DUPLEX, stroke=0.16, rank_box=(0.065, 0.035, 0.37, 0.23),
                      suit_center=(0.215, 0.325)),
}

#: styles that are NOT used to build the default templates (generalisation check only)
HELD_OUT_STYLES: dict[str, CardStyle] = {
    "italic": CardStyle("italic", font=cv2.FONT_HERSHEY_SIMPLEX, italic=True, stroke=0.11),
    "script_plain": CardStyle("script_plain", font=cv2.FONT_HERSHEY_PLAIN, stroke=0.12),
}

CUT_CARD_COLOR: BGR = (0, 215, 250)  # yellow plastic cut card
SKIN_COLOR: BGR = (135, 165, 215)

_SS = 3  # supersampling factor for anti-aliased card rendering


def get_style(style: Union[str, CardStyle, None]) -> CardStyle:
    if style is None:
        return STYLES["classic"]
    if isinstance(style, CardStyle):
        return style
    if style in STYLES:
        return STYLES[style]
    if style in HELD_OUT_STYLES:
        return HELD_OUT_STYLES[style]
    raise KeyError(f"unknown card style {style!r}")


def rank_text(rank: str) -> str:
    """Text printed in the corner index for a canonical rank (``T`` -> ``10``)."""
    return "10" if rank == "T" else rank


def is_red(suit: str) -> bool:
    return suit in ("h", "d")


# --------------------------------------------------------------------------------------
# Glyphs and suit shapes
# --------------------------------------------------------------------------------------


@functools.lru_cache(maxsize=512)
def glyph_mask(text: str, font: int, stroke: float, italic: bool = False) -> np.ndarray:
    """Tight uint8 mask (255 = ink) of ``text`` rendered large with a Hershey font."""
    scale = 4.0
    f = font | (cv2.FONT_ITALIC if italic else 0)
    (tw, th), base = cv2.getTextSize(text, f, scale, 1)
    thickness = max(1, int(round(stroke * th)))
    pad = thickness * 2 + 10
    canvas = np.zeros((th + base + 2 * pad, tw + 2 * pad + thickness * 2), np.uint8)
    cv2.putText(canvas, text, (pad, pad + th), f, scale, 255, thickness, cv2.LINE_AA)
    ys, xs = np.nonzero(canvas > 40)
    if len(xs) == 0:  # pragma: no cover - every glyph renders
        raise ValueError(f"empty glyph for {text!r}")
    return canvas[ys.min(): ys.max() + 1, xs.min(): xs.max() + 1].copy()


def fit_glyph(mask: np.ndarray, box_w: int, box_h: int) -> np.ndarray:
    """Resize a glyph mask to fit ``box_h`` height (squeezed horizontally if wider than ``box_w``)."""
    gh, gw = mask.shape
    out_h = max(2, int(box_h))
    out_w = int(round(gw * out_h / gh))
    out_w = max(2, min(out_w, int(box_w)))
    return cv2.resize(mask, (out_w, out_h), interpolation=cv2.INTER_AREA)


def _draw_suit(img: np.ndarray, suit: str, cx: float, cy: float, size: float, color: BGR) -> None:
    """Filled suit symbol of height ``size`` centred at (cx, cy) (works on supersampled canvases)."""
    s = size
    aa = cv2.LINE_AA

    def pt(x: float, y: float) -> list[int]:
        return [int(round(x)), int(round(y))]

    if suit == "d":
        poly = np.array([pt(cx, cy - s / 2), pt(cx + 0.38 * s, cy), pt(cx, cy + s / 2), pt(cx - 0.38 * s, cy)], np.int32)
        cv2.fillPoly(img, [poly], color, aa)
    elif suit == "h":
        r = int(round(0.25 * s))
        cv2.circle(img, (int(cx - 0.22 * s), int(cy - 0.20 * s)), r, color, -1, aa)
        cv2.circle(img, (int(cx + 0.22 * s), int(cy - 0.20 * s)), r, color, -1, aa)
        poly = np.array([pt(cx - 0.47 * s, cy - 0.13 * s), pt(cx + 0.47 * s, cy - 0.13 * s), pt(cx, cy + 0.5 * s)], np.int32)
        cv2.fillPoly(img, [poly], color, aa)
    elif suit == "s":
        r = int(round(0.24 * s))
        cv2.circle(img, (int(cx - 0.21 * s), int(cy + 0.08 * s)), r, color, -1, aa)
        cv2.circle(img, (int(cx + 0.21 * s), int(cy + 0.08 * s)), r, color, -1, aa)
        poly = np.array([pt(cx - 0.45 * s, cy + 0.02 * s), pt(cx + 0.45 * s, cy + 0.02 * s), pt(cx, cy - 0.5 * s)], np.int32)
        cv2.fillPoly(img, [poly], color, aa)
        stem = np.array([pt(cx, cy + 0.05 * s), pt(cx - 0.16 * s, cy + 0.5 * s), pt(cx + 0.16 * s, cy + 0.5 * s)], np.int32)
        cv2.fillPoly(img, [stem], color, aa)
    elif suit == "c":
        r = int(round(0.2 * s))
        cv2.circle(img, (int(cx), int(cy - 0.27 * s)), r, color, -1, aa)
        cv2.circle(img, (int(cx - 0.24 * s), int(cy + 0.05 * s)), r, color, -1, aa)
        cv2.circle(img, (int(cx + 0.24 * s), int(cy + 0.05 * s)), r, color, -1, aa)
        cv2.circle(img, (int(cx), int(cy - 0.02 * s)), int(r * 0.8), color, -1, aa)
        stem = np.array([pt(cx, cy), pt(cx - 0.15 * s, cy + 0.5 * s), pt(cx + 0.15 * s, cy + 0.5 * s)], np.int32)
        cv2.fillPoly(img, [stem], color, aa)
    else:
        raise ValueError(f"unknown suit {suit!r}")


def rounded_rect_mask(width: int, height: int, radius: float) -> np.ndarray:
    """uint8 mask (255 inside) of a rounded rectangle."""
    m = np.zeros((height, width), np.uint8)
    r = int(max(0, min(radius, width / 2 - 1, height / 2 - 1)))
    if r <= 0:
        m[:] = 255
        return m
    cv2.rectangle(m, (r, 0), (width - 1 - r, height - 1), 255, -1)
    cv2.rectangle(m, (0, r), (width - 1, height - 1 - r), 255, -1)
    for cx, cy in ((r, r), (width - 1 - r, r), (r, height - 1 - r), (width - 1 - r, height - 1 - r)):
        cv2.circle(m, (cx, cy), r, 255, -1, cv2.LINE_AA)
    return m


def _composite(dst: np.ndarray, color: BGR, alpha: np.ndarray, x0: int, y0: int) -> None:
    """Alpha-blend a solid colour through ``alpha`` (float 0..1) onto ``dst`` at (x0, y0)."""
    h, w = alpha.shape
    H, W = dst.shape[:2]
    xa, ya = max(0, x0), max(0, y0)
    xb, yb = min(W, x0 + w), min(H, y0 + h)
    if xa >= xb or ya >= yb:
        return
    a = alpha[ya - y0: yb - y0, xa - x0: xb - x0, None]
    region = dst[ya:yb, xa:xb].astype(np.float32)
    region = region * (1.0 - a) + np.array(color, np.float32) * a
    dst[ya:yb, xa:xb] = np.clip(region, 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------------------
# Card rendering
# --------------------------------------------------------------------------------------


@functools.lru_cache(maxsize=2048)
def _render_card_cached(rank: Optional[str], suit: str, width: int, aspect: float, style: CardStyle) -> tuple[np.ndarray, np.ndarray]:
    W = width * _SS
    H = int(round(width * aspect)) * _SS
    r = style.corner_radius * W
    shape = rounded_rect_mask(W, H, r)
    img = np.zeros((H, W, 3), np.uint8)
    if rank is None:
        _paint_back(img, shape, W, H, style)
    else:
        _paint_face(img, rank, suit, W, H, style)
    # border
    border = np.zeros((H, W), np.uint8)
    cv2.rectangle(border, (0, 0), (W - 1, H - 1), 255, -1)
    inner = rounded_rect_mask(W - 2 * _SS, H - 2 * _SS, max(0.0, r - _SS))
    edge = shape.copy()
    edge[_SS: H - _SS, _SS: W - _SS] = np.where(inner > 127, 0, edge[_SS: H - _SS, _SS: W - _SS])
    img[edge > 127] = style.border_color
    out_w, out_h = W // _SS, H // _SS
    small = cv2.resize(img, (out_w, out_h), interpolation=cv2.INTER_AREA)
    alpha = cv2.resize(shape, (out_w, out_h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    small.setflags(write=False)
    alpha.setflags(write=False)
    return small, alpha


def _paint_face(img: np.ndarray, rank: str, suit: str, W: int, H: int, style: CardStyle) -> None:
    img[:] = style.face_color
    ink = style.red if is_red(suit) else style.black
    # index layer (top-left), duplicated rotated by 180 degrees for the bottom-right index
    layer = np.zeros((H, W), np.float32)
    x0, y0, x1, y1 = style.rank_box
    bw, bh = int((x1 - x0) * W), int((y1 - y0) * H)
    g = fit_glyph(glyph_mask(rank_text(rank), style.font, style.stroke, style.italic), bw, bh).astype(np.float32) / 255.0
    gx = int(x0 * W + (bw - g.shape[1]) / 2)
    gy = int(y0 * H)
    layer[gy: gy + g.shape[0], gx: gx + g.shape[1]] = np.maximum(layer[gy: gy + g.shape[0], gx: gx + g.shape[1]], g)
    pip = np.zeros((H, W), np.uint8)
    scx = (x0 + (x1 - x0) / 2) * W
    _draw_suit(pip, suit, scx, style.suit_center[1] * H, style.suit_size * W, 255)
    layer = np.maximum(layer, pip.astype(np.float32) / 255.0)
    layer = np.maximum(layer, layer[::-1, ::-1])
    # centre decoration
    centre = np.zeros((H, W), np.uint8)
    if rank in ("J", "Q", "K"):
        portrait = np.zeros((H, W), np.uint8)
        cv2.ellipse(portrait, (W // 2, H // 2), (int(0.27 * W), int(0.24 * H)), 0, 0, 360, 255, -1, cv2.LINE_AA)
        a = portrait.astype(np.float32)[..., None] / 255.0
        img[:] = (img.astype(np.float32) * (1 - a) + np.array(style.court_color, np.float32) * a).astype(np.uint8)
        _draw_suit(centre, suit, W / 2, H / 2, 0.30 * W, 255)
    elif rank == "A":
        _draw_suit(centre, suit, W / 2, H / 2, 0.50 * W, 255)
    else:
        _draw_suit(centre, suit, W / 2, H / 2, 0.34 * W, 255)
    layer = np.maximum(layer, centre.astype(np.float32) / 255.0)
    a = layer[..., None]
    img[:] = (img.astype(np.float32) * (1 - a) + np.array(ink, np.float32) * a).astype(np.uint8)


def _paint_back(img: np.ndarray, shape: np.ndarray, W: int, H: int, style: CardStyle) -> None:
    img[:] = style.face_color if style.back_border else style.back_color
    bw = int(0.06 * W) if style.back_border else 0
    inner = np.zeros((H, W), np.uint8)
    cv2.rectangle(inner, (bw, bw), (W - 1 - bw, H - 1 - bw), 255, -1)
    pattern = np.full((H, W, 3), style.back_color, np.uint8)
    step = max(4, int(0.12 * W))
    th = max(1, int(0.018 * W))
    for k in range(-H, W + H, step):
        cv2.line(pattern, (k, 0), (k + H, H), style.back_line_color, th, cv2.LINE_AA)
        cv2.line(pattern, (k, 0), (k - H, H), style.back_line_color, th, cv2.LINE_AA)
    cv2.circle(pattern, (W // 2, H // 2), int(0.2 * W), style.back_line_color, th * 2, cv2.LINE_AA)
    img[inner > 0] = pattern[inner > 0]


def render_card(card: Union[str, Card, None], width: int, style: Union[str, CardStyle, None] = None,
                aspect: float = 1.40, suit: Optional[str] = None) -> tuple[np.ndarray, np.ndarray]:
    """Render one card. ``card=None`` renders a face-down back.

    Returns ``(bgr uint8 (h, w, 3), alpha float32 (h, w))``. Results are cached; do not modify them.
    """
    st = get_style(style)
    if card is None:
        return _render_card_cached(None, "s", int(width), float(aspect), st)
    c = card if isinstance(card, Card) else parse_card(card)
    s = c.suit or suit or "s"
    return _render_card_cached(c.rank, s, int(width), float(aspect), st)


def render_cut_card(width: int, aspect: float = 1.40) -> tuple[np.ndarray, np.ndarray]:
    h = int(round(width * aspect))
    alpha = rounded_rect_mask(width, h, 0.05 * width).astype(np.float32) / 255.0
    img = np.zeros((h, width, 3), np.uint8)
    img[:] = CUT_CARD_COLOR
    return img, alpha


# --------------------------------------------------------------------------------------
# Table state
# --------------------------------------------------------------------------------------

CardSpec = Optional[str]  # "A", "Ah", "10d", "T", None (face-down)


@dataclass
class HandVisual:
    """Cards of one hand, left to right. ``None`` = face-down card."""

    cards: list[CardSpec] = field(default_factory=list)
    #: last card was doubled and is rendered sideways (landscape)
    doubled: bool = False


@dataclass
class Occlusion:
    """Something (e.g. the dealer's hand) covering part of the table.

    ``target`` identifies a card: ``("dealer", 0, pos)``, ``(seat, hand, pos)`` or ``("burn", 0, pos)``.
    ``part="index"`` covers the top-left corner index; ``"full"`` covers the whole card.
    Alternatively ``rect`` gives an arbitrary relative rectangle (x, y, w, h).
    """

    target: Optional[tuple] = None
    part: str = "index"
    rect: Optional[tuple[float, float, float, float]] = None
    color: BGR = SKIN_COLOR


@dataclass
class TableVisualState:
    """Everything visible on the table at one moment.

    * ``dealer`` - dealer cards left to right (``None`` = face-down hole card)
    * ``seats`` - seat number (1..7) -> list of hands (each a :class:`HandVisual` or a plain list of cards)
    * ``burn`` - cards in the burn / discard display area (``None`` = face-down burn card)
    * ``banner`` - banner text (``"SHUFFLING"``, ``"NEW SHOE"``, ``"PLACE YOUR BETS"``, ...)
    * ``cut_card`` - show the yellow cut card in the cut-card area
    * ``chips`` - seats with a chip stack in the betting spot
    * ``occlusions`` - partial occluders
    """

    dealer: list[CardSpec] = field(default_factory=list)
    seats: dict[int, list] = field(default_factory=dict)
    burn: list[CardSpec] = field(default_factory=list)
    banner: Optional[str] = None
    cut_card: bool = False
    chips: tuple[int, ...] = ()
    occlusions: list[Occlusion] = field(default_factory=list)

    def hands(self, seat: int) -> list[HandVisual]:
        out = []
        for h in self.seats.get(seat, []):
            out.append(h if isinstance(h, HandVisual) else HandVisual(list(h)))
        return out

    def is_empty(self) -> bool:
        return not self.dealer and not any(any(h.cards for h in self.hands(s)) for s in self.seats)

    def copy(self) -> "TableVisualState":
        return TableVisualState(
            dealer=list(self.dealer),
            seats={s: [HandVisual(list(h.cards), h.doubled) for h in self.hands(s)] for s in self.seats},
            burn=list(self.burn),
            banner=self.banner,
            cut_card=self.cut_card,
            chips=tuple(self.chips),
            occlusions=list(self.occlusions),
        )

    def to_dict(self) -> dict:
        return {
            "dealer": list(self.dealer),
            "seats": {str(s): [{"cards": list(h.cards), "doubled": h.doubled} for h in self.hands(s)] for s in self.seats},
            "burn": list(self.burn),
            "banner": self.banner,
            "cut_card": self.cut_card,
            "chips": list(self.chips),
            "occlusions": [{"target": list(o.target) if o.target is not None else None, "part": o.part,
                            "rect": list(o.rect) if o.rect is not None else None} for o in self.occlusions],
        }


@dataclass(frozen=True)
class RenderOptions:
    """Image degradation and jitter applied to rendered frames."""

    width: int = 1600
    height: int = 900
    style: Union[str, CardStyle] = "classic"
    noise_sigma: float = 4.0
    blur_sigma: float = 0.6
    jpeg_quality: int = 85
    #: global (camera) jitter per frame
    shift_px: float = 1.0
    rotation_deg: float = 0.2
    scale_jitter: float = 0.004
    brightness_jitter: float = 0.03
    #: per-card placement jitter (stable across frames for the same card)
    card_shift_px: float = 1.5
    card_rotation_deg: float = 1.2
    card_scale_jitter: float = 0.03
    #: horizontal fan offset between consecutive cards of a player hand / dealer hand (x card width)
    fan_dx: float = 0.50
    dealer_fan_dx: float = 0.55
    #: vertical offset between consecutive cards (x card height; negative = stair upwards)
    fan_dy: float = -0.04
    #: horizontal gap between split hands (x card width)
    split_gap: float = 0.22
    felt_color: BGR = (45, 105, 30)
    seed: int = 0


NOISE_PRESETS: dict[str, RenderOptions] = {
    "clean": RenderOptions(noise_sigma=1.5, blur_sigma=0.0, jpeg_quality=95, shift_px=0.5, rotation_deg=0.0,
                           scale_jitter=0.0, brightness_jitter=0.0),
    "medium": RenderOptions(noise_sigma=5.0, blur_sigma=0.7, jpeg_quality=80, shift_px=1.5, rotation_deg=0.25,
                            scale_jitter=0.005, brightness_jitter=0.04),
    "heavy": RenderOptions(noise_sigma=9.0, blur_sigma=1.05, jpeg_quality=55, shift_px=2.5, rotation_deg=0.4,
                           scale_jitter=0.008, brightness_jitter=0.08),
}


def preset(name: str, **overrides) -> RenderOptions:
    return replace(NOISE_PRESETS[name], **overrides)


@dataclass
class CardAnnotation:
    """Ground truth for one rendered card."""

    region: str  # dealer | seat | burn
    seat: Union[int, str]
    hand: int
    position: int
    rank: Optional[str]  # None for face-down
    face_up: bool
    landscape: bool
    center: tuple[float, float]
    corner: tuple[float, float]  # top-left corner (card orientation), frame pixels
    size: tuple[float, float]  # portrait (w, h)
    occluded: bool = False


@dataclass
class RenderedFrame:
    image: np.ndarray
    annotations: list[CardAnnotation]


# --------------------------------------------------------------------------------------
# Frame rendering
# --------------------------------------------------------------------------------------


def _stable_rng(*parts) -> random.Random:
    h = hashlib.sha256(repr(parts).encode()).digest()
    return random.Random(int.from_bytes(h[:8], "little"))


@functools.lru_cache(maxsize=8)
def _felt(width: int, height: int, color: BGR, seed: int, layout_key: str) -> np.ndarray:
    rng = np.random.default_rng(seed + 7919)
    base = np.empty((height, width, 3), np.float32)
    base[:] = color
    # vignette and smooth texture
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    d = ((xx / width - 0.5) ** 2 + (yy / height - 0.45) ** 2)
    base *= (1.08 - 0.35 * d)[..., None]
    tex = rng.normal(0, 1, (height // 8 + 1, width // 8 + 1)).astype(np.float32)
    tex = cv2.resize(cv2.GaussianBlur(tex, (0, 0), 1.2), (width, height), interpolation=cv2.INTER_CUBIC)
    base += tex[..., None] * 3.5
    felt = np.clip(base, 0, 255).astype(np.uint8)
    layout = default_layout() if layout_key == "default" else TableLayout.from_json(layout_key)
    # faint printed seat circles and table text (outside the card ROIs)
    line = tuple(int(min(255, c + 14)) for c in color)
    for s, r in layout.seats.items():
        cx, cy = r.center
        cv2.ellipse(felt, (int(cx * width), int((cy + 0.02) * height)), (int(0.055 * width), int(0.085 * height)),
                    0, 0, 360, line, 2, cv2.LINE_AA)
    gold = (60, 160, 200)
    txt = "BLACKJACK PAYS 3 TO 2"
    (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_TRIPLEX, 0.9, 2)
    cv2.putText(felt, txt, ((width - tw) // 2, int(0.335 * height)), cv2.FONT_HERSHEY_TRIPLEX, 0.9, gold, 2, cv2.LINE_AA)
    felt.setflags(write=False)
    return felt


def _place(dst: np.ndarray, img: np.ndarray, alpha: np.ndarray, tl: tuple[float, float], angle_deg: float,
           shadow: bool = True) -> tuple[np.ndarray, tuple[float, float]]:
    """Composite a card patch with its top-left corner at ``tl`` rotated by ``angle_deg`` (clockwise positive).

    Returns the 4 frame-space corner points (TL, TR, BR, BL) and the centre.
    """
    h, w = alpha.shape
    th = math.radians(angle_deg)
    ex = np.array([math.cos(th), math.sin(th)])  # card x axis in frame
    ey = np.array([-math.sin(th), math.cos(th)])  # card y axis in frame
    o = np.array(tl, dtype=np.float64)
    corners = np.array([o, o + ex * w, o + ex * w + ey * h, o + ey * h])
    x0 = int(math.floor(corners[:, 0].min())) - 4
    y0 = int(math.floor(corners[:, 1].min())) - 4
    x1 = int(math.ceil(corners[:, 0].max())) + 5
    y1 = int(math.ceil(corners[:, 1].max())) + 5
    H, W = dst.shape[:2]
    if x1 <= 0 or y1 <= 0 or x0 >= W or y0 >= H:
        return corners, tuple(corners.mean(axis=0))
    M = np.array([[ex[0], ey[0], o[0] - x0], [ex[1], ey[1], o[1] - y0]], np.float32)
    size = (x1 - x0, y1 - y0)
    warped = cv2.warpAffine(img, M, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    a = cv2.warpAffine(alpha, M, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    xa, ya, xb, yb = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    sl = (slice(ya - y0, yb - y0), slice(xa - x0, xb - x0))
    region = dst[ya:yb, xa:xb].astype(np.float32)
    if shadow:
        # soft drop shadow around the card (visible as a dark seam where cards overlap)
        sh = cv2.GaussianBlur(a, (0, 0), 1.4)
        region *= (1.0 - 0.4 * sh[sl])[..., None]
    aa = a[sl][..., None]
    region = region * (1.0 - aa) + warped[sl].astype(np.float32) * aa
    dst[ya:yb, xa:xb] = np.clip(region, 0, 255).astype(np.uint8)
    return corners, tuple(corners.mean(axis=0))


def _card_seed(opts: RenderOptions, *key) -> random.Random:
    return _stable_rng("card", opts.seed, *key)


def _resolve_card(spec: CardSpec, key: tuple, seed: int) -> Optional[Card]:
    if spec is None:
        return None
    c = parse_card(spec)
    if c.suit is None:
        c = Card(c.rank, SUITS[_stable_rng("suit", seed, *key).randrange(4)])
    return c


def render_table(state: TableVisualState, options: Optional[RenderOptions] = None, *, frame_index: int = 0,
                 layout: Optional[TableLayout] = None, with_annotations: bool = False
                 ) -> Union[np.ndarray, RenderedFrame]:
    """Render one BGR frame of the table described by ``state``.

    Card placement jitter is stable per card identity (seat/hand/position) so that the same
    physical card does not move between frames; sensor noise, compression and camera jitter
    change with ``frame_index``.
    """
    opts = options or RenderOptions()
    lay = layout or default_layout()
    style = get_style(opts.style)
    W, H = opts.width, opts.height
    layout_key = "default" if layout is None else lay.to_json()
    frame = _felt(W, H, opts.felt_color, opts.seed, layout_key).copy()
    card_h = (lay.card_height_rel or 0.10) * H
    card_w = int(round(card_h / lay.card_aspect))
    aspect = lay.card_aspect
    ann: list[CardAnnotation] = []
    index_boxes: dict[tuple, tuple[np.ndarray, float, float]] = {}

    def put(spec: CardSpec, key: tuple, tl: tuple[float, float], landscape: bool = False,
            region: str = "seat", seat=None, hand: int = 0, pos: int = 0) -> None:
        rng = _card_seed(opts, *key)
        cw = max(8, int(round(card_w * (1.0 + rng.uniform(-opts.card_scale_jitter, opts.card_scale_jitter)))))
        card = _resolve_card(spec, key, opts.seed)
        img, alpha = render_card(card, cw, style, aspect)
        ang = rng.uniform(-opts.card_rotation_deg, opts.card_rotation_deg)
        x, y = tl[0] + rng.uniform(-opts.card_shift_px, opts.card_shift_px), tl[1] + rng.uniform(-opts.card_shift_px, opts.card_shift_px)
        ch = alpha.shape[0]
        if landscape:
            k = 1 if rng.random() < 0.5 else 3
            img_l, alpha_l = np.ascontiguousarray(np.rot90(img, k)), np.ascontiguousarray(np.rot90(alpha, k))
            corners, center = _place(frame, img_l, alpha_l, (x, y), ang)
        else:
            corners, center = _place(frame, img, alpha, (x, y), ang)
        th = math.radians(ang)
        ann.append(CardAnnotation(region, seat, hand, pos, card.rank if card else None, card is not None, landscape,
                                  (float(center[0]), float(center[1])), (float(corners[0][0]), float(corners[0][1])),
                                  (float(cw), float(ch))))
        index_boxes[(region, seat, hand, pos)] = (corners[0], th, float(cw))

    # ---- dealer
    dx0 = lay.dealer.center[0] * W - 1.4 * card_w
    dy0 = (lay.dealer.y + lay.dealer.h * 0.5) * H - card_h * 0.5
    for i, spec in enumerate(state.dealer):
        put(spec, ("dealer", 0, i), (dx0 + i * opts.dealer_fan_dx * card_w, dy0), region="dealer", seat="dealer", pos=i)
    # ---- burn area
    if lay.burn is not None:
        bx0 = lay.burn.center[0] * W - 0.5 * card_w - 0.3 * card_w * max(0, len(state.burn) - 1)
        by0 = lay.burn.center[1] * H - 0.5 * card_h
        for i, spec in enumerate(state.burn):
            put(spec, ("burn", 0, i), (bx0 + i * 0.6 * card_w, by0), region="burn", seat="burn", pos=i)
    # ---- seats
    for seat in sorted(state.seats):
        rect = lay.seats.get(seat)
        if rect is None:
            raise KeyError(f"seat {seat} not in layout")
        hands = state.hands(seat)
        cx, cy = rect.center[0] * W, rect.center[1] * H
        n = len(hands)
        spacing, shift = 0.0, 0.0
        if n > 1:
            _, spacing, shift = _split_geometry(seat, lay, opts, W, H)
        for hi, hand in enumerate(hands):
            start_x = cx - 0.75 * card_w + shift
            if n > 1:  # split hands: spread around the seat centre
                start_x += (hi - (n - 1) / 2.0) * spacing
            top_y = cy - 0.55 * card_h
            for pi, spec in enumerate(hand.cards):
                is_double = hand.doubled and pi == len(hand.cards) - 1 and pi >= 2
                x = start_x + pi * opts.fan_dx * card_w
                y = top_y + pi * opts.fan_dy * card_h
                if is_double:
                    # doubled card lies sideways across the lower half of the hand (index corners stay visible)
                    x = start_x + 0.30 * card_w
                    y = top_y + 0.52 * card_h
                put(spec, (seat, hi, pi), (x, y), landscape=is_double, region="seat", seat=seat, hand=hi, pos=pi)
    # ---- chips
    for seat in state.chips:
        rect = lay.seats.get(seat)
        if rect is None:
            continue
        cx, cy = rect.center[0] * W, rect.center[1] * H
        rng = _stable_rng("chips", opts.seed, seat)
        colors = [(40, 40, 200), (30, 120, 30), (20, 20, 20), (170, 60, 30)]
        col = colors[rng.randrange(len(colors))]
        cc = (int(cx - 0.15 * card_w), int(cy + 0.95 * card_h))
        rr = int(0.32 * card_w)
        for k in range(3):
            c2 = (cc[0], cc[1] - 3 * k)
            cv2.circle(frame, c2, rr, col, -1, cv2.LINE_AA)
            for a in range(0, 360, 60):
                p = (int(c2[0] + 0.8 * rr * math.cos(math.radians(a))), int(c2[1] + 0.8 * rr * math.sin(math.radians(a))))
                cv2.circle(frame, p, max(1, rr // 6), (235, 235, 235), -1, cv2.LINE_AA)
    # ---- cut card
    if state.cut_card and (lay.cut_card or lay.burn) is not None:
        rect = lay.cut_card or lay.burn
        img, alpha = render_cut_card(card_w, aspect)
        _place(frame, img, alpha, (rect.x * W + 0.03 * rect.w * W, rect.y * H + 0.14 * rect.h * H), -4.0)
    # ---- occlusions
    for occ in state.occlusions:
        _draw_occlusion(frame, occ, index_boxes, card_w, card_h, ann, W, H)
    # ---- banner
    if state.banner and lay.banner is not None:
        _draw_banner(frame, state.banner, lay, W, H)

    frame, ann = _degrade(frame, ann, opts, frame_index)
    if with_annotations:
        return RenderedFrame(frame, ann)
    return frame


def _draw_occlusion(frame: np.ndarray, occ: Occlusion, boxes: dict, card_w: int, card_h: float,
                    ann: list[CardAnnotation], W: int, H: int) -> None:
    mask = np.zeros(frame.shape[:2], np.uint8)
    if occ.rect is not None:
        x, y, w, h = occ.rect
        cv2.ellipse(mask, (int((x + w / 2) * W), int((y + h / 2) * H)), (int(w * W / 2), int(h * H / 2)), 0, 0, 360, 255, -1)
    elif occ.target is not None:
        t = occ.target
        if t[0] == "dealer":
            key = ("dealer", "dealer", 0, int(t[2]))
        elif t[0] == "burn":
            key = ("burn", "burn", 0, int(t[2]))
        else:
            key = ("seat", int(t[0]), int(t[1]), int(t[2]))
        if key not in boxes:
            return
        tl, th, cw = boxes[key]
        ex = np.array([math.cos(th), math.sin(th)])
        ey = np.array([-math.sin(th), math.cos(th)])
        if occ.part == "full":
            c = tl + ex * cw * 0.5 + ey * card_h * 0.5
            axes = (int(cw * 0.75), int(card_h * 0.7))
        else:
            c = tl + ex * cw * 0.22 + ey * card_h * 0.15
            axes = (int(cw * 0.30), int(card_h * 0.20))
        cv2.ellipse(mask, (int(c[0]), int(c[1])), axes, math.degrees(th), 0, 360, 255, -1)
        for a in ann:
            if (a.region, a.seat, a.hand, a.position) == key:
                a.occluded = True
    m = cv2.GaussianBlur(mask, (0, 0), 1.0).astype(np.float32)[..., None] / 255.0
    frame[:] = np.clip(frame.astype(np.float32) * (1 - m) + np.array(occ.color, np.float32) * m, 0, 255).astype(np.uint8)


def _draw_banner(frame: np.ndarray, text: str, lay: TableLayout, W: int, H: int) -> None:
    assert lay.banner is not None
    x0, y0, x1, y1 = lay.banner.to_px(W, H)
    bh = y1 - y0
    by0 = y0 + int(0.15 * bh)
    by1 = y1 - int(0.15 * bh)
    region = frame[by0:by1, x0:x1].astype(np.float32)
    frame[by0:by1, x0:x1] = (region * 0.25 + np.array((25, 20, 15), np.float32) * 0.75).astype(np.uint8)
    font = cv2.FONT_HERSHEY_DUPLEX
    scale = 1.0
    target_h = 0.42 * (by1 - by0)
    (tw, th), _ = cv2.getTextSize(text, font, scale, 2)
    scale = target_h / th
    thickness = max(2, int(round(scale * 2.2)))
    (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
    if tw > 0.92 * (x1 - x0):
        scale *= 0.92 * (x1 - x0) / tw
        (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
    org = (x0 + (x1 - x0 - tw) // 2, by0 + (by1 - by0 + th) // 2)
    cv2.putText(frame, text, org, font, scale, (240, 240, 240), thickness, cv2.LINE_AA)


def _degrade(frame: np.ndarray, ann: list[CardAnnotation], opts: RenderOptions, frame_index: int
             ) -> tuple[np.ndarray, list[CardAnnotation]]:
    rng = np.random.default_rng(_stable_rng("frame", opts.seed, frame_index).getrandbits(64))
    H, W = frame.shape[:2]
    if opts.shift_px or opts.rotation_deg or opts.scale_jitter:
        ang = rng.uniform(-opts.rotation_deg, opts.rotation_deg)
        sc = 1.0 + rng.uniform(-opts.scale_jitter, opts.scale_jitter)
        M = cv2.getRotationMatrix2D((W / 2, H / 2), ang, sc)
        M[0, 2] += rng.uniform(-opts.shift_px, opts.shift_px)
        M[1, 2] += rng.uniform(-opts.shift_px, opts.shift_px)
        frame = cv2.warpAffine(frame, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

        def tf(p: tuple[float, float]) -> tuple[float, float]:
            return (float(M[0, 0] * p[0] + M[0, 1] * p[1] + M[0, 2]), float(M[1, 0] * p[0] + M[1, 1] * p[1] + M[1, 2]))

        ann = [replace(a, center=tf(a.center), corner=tf(a.corner)) for a in ann]
    f = frame.astype(np.float32)
    if opts.brightness_jitter:
        f = f * (1.0 + rng.uniform(-opts.brightness_jitter, opts.brightness_jitter)) + rng.uniform(-6, 6) * opts.brightness_jitter * 10
    if opts.blur_sigma > 0:
        f = cv2.GaussianBlur(f, (0, 0), opts.blur_sigma)
    if opts.noise_sigma > 0:
        # OpenCV's generator is ~3x faster than numpy's for full frames; seeded per frame -> deterministic
        cv2.setRNGSeed(int(rng.integers(0, 2**31 - 1)))
        noise = np.empty(f.shape, np.float32)
        cv2.randn(noise, 0.0, float(opts.noise_sigma))
        f = cv2.add(f, noise)
    frame = np.clip(f, 0, 255).astype(np.uint8)
    if opts.jpeg_quality < 100:
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, int(opts.jpeg_quality)])
        if ok:
            frame = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return frame, ann


# --------------------------------------------------------------------------------------
# Scripted game sessions with ground truth
# --------------------------------------------------------------------------------------


@dataclass
class TruthCard:
    """One card removed from the shoe, as the core :class:`~bjradar.core.shoe.ShoeTracker` should see it."""

    round_index: int  # 0-based round number in the session; -1 for shoe-start burn cards
    seat: Union[int, str]
    hand: int
    position: int
    rank: Optional[str]  # None = never exposed (face-down burn / unrevealed hole card)
    role: str
    shoe: int = 0  # 0-based shoe number within the session (increments at each shoe change)


@dataclass
class SessionStep:
    state: TableVisualState
    frames: int  # number of consecutive frames showing this state
    note: str = ""


@dataclass
class SyntheticSession:
    steps: list[SessionStep]
    truth: list[TruthCard]
    rounds: int
    shoe_changes: int = 0

    def frames(self) -> Iterable[tuple[int, TableVisualState]]:
        """Yield ``(frame_index, state)`` for every frame of the session."""
        idx = 0
        for step in self.steps:
            for _ in range(step.frames):
                yield idx, step.state
                idx += 1

    @property
    def n_frames(self) -> int:
        return sum(s.frames for s in self.steps)

    def exposed_ranks(self, shoe: Optional[int] = None) -> list[str]:
        """Ranks of all exposed cards (optionally only those of shoe number ``shoe``)."""
        return [c.rank for c in self.truth if c.rank is not None and (shoe is None or c.shoe == shoe)]


class _Shoe:
    def __init__(self, decks: int, rng: random.Random, forced: Optional[Sequence[str]] = None):
        cards = [r + s for r in RANKS for s in SUITS] * decks
        rng.shuffle(cards)
        self.cards = list(forced or []) + cards

    def draw(self) -> str:
        return self.cards.pop(0)


def _split_geometry(seat: int, layout: TableLayout, opts: RenderOptions, W: int, H: int
                    ) -> tuple[int, float, float]:
    """``(cards per hand, hand spacing px, x shift px)`` for two split hands at ``seat``.

    Split hands are sized for 3 cards each when that fits; at the outer seats of a crowded
    layout they are sized for 2 cards (and the scripted sessions stand split hands at 2 cards
    there) so that both hands stay inside the frame and mostly inside the seat's region.
    """
    rect = layout.seats[seat]
    card_w = layout.card_height_rel * H / layout.card_aspect
    cx = rect.center[0] * W
    margin = 0.012 * W
    lo, hi = rect.x * W + 0.1 * card_w, (rect.x + rect.w) * W - 0.1 * card_w
    for cap in (3, 2):
        hand_w = (1.0 + (cap - 1) * opts.fan_dx) * card_w
        spacing = hand_w + opts.split_gap * card_w
        left = cx - 0.75 * card_w - spacing / 2.0
        right = left + spacing + hand_w
        shift = 0.0
        if right > W - margin:
            shift = (W - margin) - right
        elif left < margin:
            shift = margin - left
        # every hand (also a lone card during the split) must have its centre inside the seat region,
        # because cards are assigned to seats by the centre of their hand
        first_alone = left + shift + 0.5 * card_w
        last_full = left + shift + spacing + 0.5 * hand_w
        if left + shift >= margin - 0.5 and right + shift <= W - margin + 0.5 and first_alone >= lo and last_full <= hi:
            return cap, spacing, shift
    return 2, spacing, shift


def _split_hand_capacity(seat: int, layout: Optional[TableLayout] = None,
                         options: Optional[RenderOptions] = None) -> int:
    """Max cards per hand after a split at ``seat`` (see :func:`_split_geometry`)."""
    lay = layout or default_layout()
    opts = options or RenderOptions()
    if seat not in lay.seats:
        return 3
    return _split_geometry(seat, lay, opts, opts.width, opts.height)[0]


def _hand_capacity(seat: int, layout: Optional[TableLayout] = None, options: Optional[RenderOptions] = None,
                   limit: int = 8) -> int:
    """Max cards of a single (unsplit) hand at ``seat`` that stay completely inside the frame.

    The scripted sessions stand a hand once it reaches this size (a real table view shows
    whole hands; cards cut by the frame edge are outside what the pipeline is built for).
    """
    lay = layout or default_layout()
    opts = options or RenderOptions()
    if seat not in lay.seats:
        return limit
    W, H = opts.width, opts.height
    card_w = lay.card_height_rel * H / lay.card_aspect
    start_x = lay.seats[seat].center[0] * W - 0.75 * card_w
    margin = 0.004 * W  # room for placement / camera jitter
    n = 1
    while n < limit and start_x + (n * opts.fan_dx + 1.0) * card_w <= W - margin:
        n += 1
    return n


def generate_session(
    seed: int = 0,
    n_rounds: int = 4,
    seats: Sequence[int] = (1, 3, 4, 6),
    *,
    decks: int = 6,
    hole_card: bool = True,
    burn: Optional[str] = "face_up",
    frames_per_step: int = 4,
    clear_frames: int = 6,
    forced_cards: Optional[Sequence[str]] = None,
    allow_split: bool = True,
    allow_double: bool = True,
    shoe_change_after: Optional[int] = None,
    chips: bool = False,
) -> SyntheticSession:
    """Script ``n_rounds`` of blackjack and return the visual states plus ground truth.

    Dealing order is the real one: one card to each seat left to right, dealer up card,
    second card to each seat, dealer hole card (face down when ``hole_card``; otherwise
    European no-hole-card: the dealer's second card is drawn after the players), then each
    seat plays (simple basic-strategy-like rules that produce hits, doubles on 9-11 and
    splits of pairs), then the dealer reveals the hole card and draws to 17.

    ``burn``: ``"face_up"`` / ``"face_down"`` / ``None`` - burn card shown at the start of the
    session (and after a shoe change). ``shoe_change_after``: after that many rounds show
    the cut card, then "SHUFFLING" and "NEW SHOE" banners and a new burn card. ``forced_cards`` are drawn first
    (to script exact situations such as a pair for a split).
    """
    rng = random.Random(seed)
    shoe = _Shoe(decks, rng, forced_cards)
    steps: list[SessionStep] = []
    truth: list[TruthCard] = []

    split_cap = {s: _split_hand_capacity(s) for s in seats}
    hand_cap = {s: _hand_capacity(s) for s in seats}

    def add_truth(tc: TruthCard) -> None:
        tc.shoe = shoe_changes
        truth.append(tc)

    burn_area: list[CardSpec] = []
    chip_seats = tuple(seats) if chips else ()
    fps = frames_per_step
    shoe_changes = 0
    burn_pos = 0

    def snap(state: TableVisualState, n: int, note: str = "") -> None:
        steps.append(SessionStep(state.copy(), n, note))

    def do_burn(state: TableVisualState) -> None:
        nonlocal burn_pos
        if burn is None:
            return
        c = shoe.draw()
        face_up = burn == "face_up"
        burn_area.append(c if face_up else None)
        add_truth(TruthCard(-1, "burn", 0, burn_pos, parse_card(c).rank if face_up else None, "burn"))
        burn_pos += 1
        state.burn = list(burn_area)
        snap(state, fps + 2, "burn")

    empty = TableVisualState(chips=chip_seats)
    snap(empty, clear_frames, "empty")
    st = empty.copy()
    do_burn(st)
    # burn card is then removed from view
    burn_area.clear()
    st = TableVisualState(chips=chip_seats)
    snap(st, clear_frames, "burn removed")

    for r in range(n_rounds):
        if shoe_change_after is not None and r == shoe_change_after:
            snap(TableVisualState(cut_card=True, chips=chip_seats), fps + 2, "cut card")
            snap(TableVisualState(banner="SHUFFLING", chips=chip_seats), fps + 2, "shuffle")
            snap(TableVisualState(banner="NEW SHOE", chips=chip_seats), fps + 2, "new shoe")
            shoe = _Shoe(decks, rng)
            shoe_changes += 1
            burn_pos = 0  # burn slots are per shoe (the tracker restarts them on a new shoe)
            st = TableVisualState(chips=chip_seats)
            snap(st, 3, "after shuffle")
            do_burn(st)
            burn_area.clear()
            snap(TableVisualState(chips=chip_seats), clear_frames, "burn removed")
        state = TableVisualState(chips=chip_seats)
        hands: dict[int, list[HandVisual]] = {s: [HandVisual([])] for s in seats}
        # logical (core) identities of each visual card: seat -> visual hand idx -> list of (hand_id, position)
        ident: dict[int, list[list[tuple[int, int]]]] = {s: [[]] for s in seats}
        next_hand: dict[int, int] = {s: 1 for s in seats}
        hand_ids: dict[int, list[int]] = {s: [0] for s in seats}
        state.seats = hands
        dealer: list[CardSpec] = []
        state.dealer = dealer

        def deal_player(seat: int, hv: int, role: str) -> str:
            c = shoe.draw()
            hands[seat][hv].cards.append(c)
            hid = hand_ids[seat][hv]
            pos = sum(1 for (h, _) in ident[seat][hv] if h == hid)
            ident[seat][hv].append((hid, pos))
            add_truth(TruthCard(r, seat, hid, pos, parse_card(c).rank, role))
            return c

        dealer_truth_hole: Optional[int] = None
        for s in seats:
            deal_player(s, 0, "initial")
            snap(state, fps)
        up = shoe.draw()
        dealer.append(up)
        add_truth(TruthCard(r, "dealer", 0, 0, parse_card(up).rank, "initial"))
        snap(state, fps)
        for s in seats:
            deal_player(s, 0, "initial")
            snap(state, fps)
        hole: Optional[str] = None
        if hole_card:
            hole = shoe.draw()
            dealer.append(None)
            dealer_truth_hole = len(truth)
            add_truth(TruthCard(r, "dealer", 0, 1, None, "hole"))
            snap(state, fps + 1, "hole card")
        # players act
        up_val = rank_index(parse_card(up).rank)
        for s in seats:
            hv = 0
            while hv < len(hands[s]):
                hand = hands[s][hv]
                while True:
                    ranks = [parse_card(c).rank for c in hand.cards]
                    total, soft = hand_total(ranks)
                    if len(ranks) == 1:  # split hand needs its second card
                        deal_player(s, hv, "split_draw")
                        snap(state, fps)
                        continue
                    if (allow_split and len(ranks) == 2 and len(hands[s]) == 1 and rank_index(ranks[0]) == rank_index(ranks[1])
                            and rank_index(ranks[0]) in (1, 8, 9, 7, 2, 3, 6)):
                        # split: second card moves to a new hand on the right
                        moved = hand.cards.pop()
                        hands[s].insert(hv + 1, HandVisual([moved]))
                        new_id = next_hand[s]
                        next_hand[s] += 1
                        hand_ids[s].insert(hv + 1, new_id)
                        old_ident = ident[s][hv].pop()
                        ident[s].insert(hv + 1, [(new_id, 0)])
                        # ground truth positions follow core HandSplit semantics: (hand, 1) -> (new, 0)
                        for tc in truth:
                            if tc.round_index == r and tc.seat == s and (tc.hand, tc.position) == old_ident:
                                tc.hand, tc.position = new_id, 0
                        snap(state, fps + 2, "split")
                        continue
                    if total >= 17 or (total >= 12 and 2 <= up_val <= 6 and not soft):
                        break
                    if len(hands[s]) > 1 and len(ranks) >= split_cap[s]:
                        break  # keep split hands within the seat area / frame of the synthetic layout
                    if len(ranks) >= hand_cap[s]:
                        break  # keep the hand inside the frame
                    if allow_double and len(ranks) == 2 and total in (9, 10, 11) and not soft:
                        deal_player(s, hv, "double")
                        hand.doubled = True
                        snap(state, fps)
                        break
                    deal_player(s, hv, "hit")
                    snap(state, fps)
                    if hand_total([parse_card(c).rank for c in hand.cards])[0] > 21:
                        break
                hv += 1
        # dealer
        if hole_card:
            assert hole is not None and dealer_truth_hole is not None
            dealer[1] = hole
            truth[dealer_truth_hole].rank = parse_card(hole).rank
            snap(state, fps + 1, "hole revealed")
        else:
            c = shoe.draw()
            dealer.append(c)
            add_truth(TruthCard(r, "dealer", 0, 1, parse_card(c).rank, "dealer_draw"))
            snap(state, fps)
        while hand_total([parse_card(c).rank for c in dealer if c is not None])[0] < 17:
            c = shoe.draw()
            dealer.append(c)
            add_truth(TruthCard(r, "dealer", 0, len(dealer) - 1, parse_card(c).rank, "dealer_draw"))
            snap(state, fps)
        snap(state, fps, "settle")
        snap(TableVisualState(chips=chip_seats), clear_frames, "clear")

    return SyntheticSession(steps, truth, n_rounds, shoe_changes)


def random_table_state(seed: int, *, max_seats: int = 7, p_split: float = 0.15, p_double: float = 0.15,
                       p_hole: float = 0.5, p_burn: float = 0.3, chips: bool = True) -> TableVisualState:
    """A random mid-round table (for detection statistics): random seats, fanned hands, splits, doubles."""
    rng = random.Random(seed)
    deck = [r + s for r in RANKS for s in SUITS] * 2
    rng.shuffle(deck)
    n_seats = rng.randint(1, max_seats)
    seats = sorted(rng.sample(range(1, 8), n_seats))
    state = TableVisualState(chips=tuple(seats) if chips else ())
    n_dealer = rng.randint(1, 4)
    state.dealer = [deck.pop() for _ in range(n_dealer)]
    if n_dealer == 2 and rng.random() < p_hole:
        state.dealer[1] = None
    for seat in seats:
        cap = _split_hand_capacity(seat)
        if rng.random() < p_split:
            state.seats[seat] = [HandVisual([deck.pop() for _ in range(rng.randint(1, cap))]) for _ in range(2)]
        else:
            n = rng.choice((2, 2, 3, 3, 4))
            doubled = n == 3 and rng.random() < p_double * 3
            state.seats[seat] = [HandVisual([deck.pop() for _ in range(n)], doubled=doubled)]
    if rng.random() < p_burn:
        state.burn = [deck.pop() if rng.random() < 0.5 else None]
    return state


def hilo_running_count(ranks: Iterable[Optional[str]]) -> int:
    """Hi-Lo running count of a list of ranks (``None`` ignored)."""
    rc = 0
    for r in ranks:
        if r is None:
            continue
        v = rank_index(r)
        rc += 1 if 2 <= v <= 6 else (-1 if v in (1, 10) else 0)
    return rc


# --------------------------------------------------------------------------------------
# HTML frame player (for browser-capture tests and demos)
# --------------------------------------------------------------------------------------


def write_html_player(frames: Sequence[np.ndarray], out_dir: Union[str, Path], *, frame_ms: Union[int, Sequence[int]] = 500,
                      loop: bool = False, title: str = "Synthetic blackjack table (SIMULATED)") -> Path:
    """Write ``frame_XXXX.png`` files plus an ``index.html`` that shows them one after another.

    The page displays one ``<img id="table">`` at its natural size (no scaling). ``frame_ms`` is
    the display time of each frame (single value or one per frame). The page exposes
    ``window.playerState = {index, done}`` for tests.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    names = []
    for i, f in enumerate(frames):
        name = f"frame_{i:04d}.png"
        cv2.imwrite(str(out / name), f)
        names.append(name)
    durations = [int(frame_ms)] * len(names) if isinstance(frame_ms, int) else [int(d) for d in frame_ms]
    if len(durations) != len(names):
        raise ValueError("frame_ms must have one entry per frame")
    h, w = frames[0].shape[:2] if frames else (0, 0)
    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>{title}</title>
<style>body{{margin:0;background:#111;color:#ddd;font-family:sans-serif}}
#badge{{position:fixed;right:8px;top:8px;background:#a33;color:#fff;padding:2px 8px;font-size:12px}}
#table{{display:block;width:{w}px;height:{h}px}}</style></head>
<body><div id="badge">SIMULATED</div>
<img id="table" src="{names[0] if names else ''}" width="{w}" height="{h}" alt="synthetic table">
<script>
const frames = {json.dumps(names)};
const durations = {json.dumps(durations)};
const loop = {json.dumps(loop)};
window.playerState = {{index: 0, done: false}};
const pre = frames.map(src => {{ const im = new Image(); im.src = src; return im; }});
let i = 0;
function next() {{
  i += 1;
  if (i >= frames.length) {{
    if (!loop) {{ window.playerState.done = true; return; }}
    i = 0;
  }}
  document.getElementById('table').src = frames[i];
  window.playerState.index = i;
  setTimeout(next, durations[i]);
}}
Promise.all(pre.map(im => im.decode().catch(() => null))).then(() => setTimeout(next, durations[0]));
</script></body></html>
"""
    page = out / "index.html"
    page.write_text(html, encoding="utf-8")
    return page
