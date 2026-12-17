"""Detection overlay images: layout regions + detected cards drawn on a frame (alignment checks)."""

from __future__ import annotations

import base64
from typing import Iterable, Optional

import cv2
import numpy as np

from .layout import TableLayout

__all__ = ["draw_overlay", "encode_image", "data_url", "detections_json", "downscale"]

_REGION_COLORS = {"dealer": (255, 200, 0), "seat": (0, 200, 255), "burn": (200, 0, 255), "banner": (0, 255, 120),
                  "cut_card": (0, 160, 255), "badge": (255, 80, 255), "icons": (80, 255, 255),
                  "player_badges": (255, 80, 255)}


def downscale(img: np.ndarray, max_width: int) -> tuple[np.ndarray, float]:
    """Image no wider than ``max_width`` and the factor ``original px / returned px`` (>= 1)."""
    h, w = img.shape[:2]
    if max_width <= 0 or w <= max_width:
        return img, 1.0
    f = w / float(max_width)
    return cv2.resize(img, (max_width, max(1, int(round(h / f)))), interpolation=cv2.INTER_AREA), f


def draw_overlay(frame: np.ndarray, layout: Optional[TableLayout], detections: Iterable = (), *,
                 note: Optional[str] = None, view_ok: Optional[bool] = None) -> np.ndarray:
    """Copy of ``frame`` with the layout regions (thin) and detections (rank + confidence)."""
    img = frame.copy()
    H, W = img.shape[:2]
    thick = max(1, int(round(W / 800)))
    font = 0.45 * max(1.0, W / 1200)
    if layout is not None:
        regs = [("dealer", "D", layout.dealer)] + [("seat", str(s), r) for s, r in sorted(layout.seats.items())]
        for kind in ("burn", "banner", "cut_card"):
            r = getattr(layout, kind)
            if r is not None:
                regs.append((kind, kind, r))
        try:
            from .digital_layout import DigitalLayout

            dig = DigitalLayout.from_layout(layout)
        except ValueError:
            dig = None
        if dig is not None:  # digital UI regions (total badges / card icons)
            for kind, owner, r in dig.regions():
                regs.append((kind, f"{'B' if kind != 'icons' else 'I'}{owner if owner != 'dealer' else 'D'}", r))
        for kind, label, r in regs:
            x, y, x1, y1 = r.to_px(W, H)  # Rect.to_px gives corner bounds (x0, y0, x1, y1)
            c = _REGION_COLORS.get(kind, (255, 255, 255))
            cv2.rectangle(img, (x, y), (x1, y1), c, thick)
            cv2.putText(img, label, (x + 3, y + int(14 * font / 0.45)), cv2.FONT_HERSHEY_SIMPLEX, font, c, thick, cv2.LINE_AA)
    for d in detections:
        x, y, w, h = (int(round(v)) for v in d.bbox)
        if not d.face_up:
            c, label = (180, 180, 180), "down"
        elif d.rank is None:
            c, label = (0, 0, 255), "?"
        else:
            c, label = (0, 255, 0) if d.confidence >= 0.9 else (0, 255, 255), f"{d.rank} {d.confidence:.2f}"
        cv2.rectangle(img, (x, y), (x + w, y + h), c, thick + 1)
        cv2.putText(img, label, (x, max(12, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, font * 1.2, c, thick + 1, cv2.LINE_AA)
    banner = note
    if view_ok is False:
        banner = (banner + " | " if banner else "") + "TABLE NOT IN VIEW"
    if banner:
        cv2.rectangle(img, (0, 0), (W, int(26 * font / 0.45)), (0, 0, 0), -1)
        cv2.putText(img, banner, (6, int(18 * font / 0.45)), cv2.FONT_HERSHEY_SIMPLEX, font, (255, 255, 255), thick, cv2.LINE_AA)
    return img


def encode_image(img: np.ndarray, fmt: str = "jpeg", quality: int = 85) -> bytes:
    fmt = fmt.lower()
    if fmt in ("jpg", "jpeg"):
        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    elif fmt == "png":
        ok, buf = cv2.imencode(".png", img, [int(cv2.IMWRITE_PNG_COMPRESSION), 3])
    else:
        raise ValueError("format must be jpeg or png")
    if not ok:
        raise ValueError("image encoding failed")
    return buf.tobytes()


def data_url(img: np.ndarray, fmt: str = "jpeg", quality: int = 85) -> str:
    mime = "image/png" if fmt.lower() == "png" else "image/jpeg"
    return f"data:{mime};base64," + base64.b64encode(encode_image(img, fmt, quality)).decode("ascii")


def detections_json(detections: Iterable, scale: float = 1.0) -> list[dict]:
    """Detections as JSON (bbox divided by ``scale``: e.g. frame px -> screen coordinates)."""
    out = []
    for d in detections:
        x, y, w, h = d.bbox
        out.append({"bbox": [round(x / scale, 1), round(y / scale, 1), round(w / scale, 1), round(h / scale, 1)],
                    "rank": d.rank, "confidence": round(float(d.confidence), 3), "face_up": bool(d.face_up)})
    return out
