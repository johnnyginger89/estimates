"""Read-only capture of a rectangle of the user's own screen (desktop watcher).

The user logs in to the casino in their own browser and opens the tables themselves; Blackjack
Radar only takes screenshots of screen regions the user marked. This module therefore contains
**no** input, window-management or browser-automation code of any kind: it never clicks, types,
moves the mouse, focuses or opens windows, navigates, logs in or sends any event to another
program. The only operating-system call it makes is "copy these screen pixels" (``mss``).

Pieces
------
* :class:`MonitorInfo` - geometry of one monitor (``index`` 1..N, as ``mss`` numbers them; 0, the
  union of all monitors, is not offered).
* :class:`Grabber` - pluggable "copy pixels" interface: :class:`MssGrabber` (the real screen, needs
  the optional ``mss`` package: ``pip install "bjradar[desktop]"``), :class:`ImageGrabber` (a fixed
  or callable fake screen, for tests) and :class:`~bjradar.recognition.desktop_fake.SyntheticScreen`
  (a fake screen of synthetic tables, development / tests only).
* :class:`DesktopFrameSource` - grabs one region at a fixed rate and yields ``(ts, frame)``; it
  raises :class:`DesktopCaptureError` on repeated grab failures or a region that stays blank, so the
  monitor sees a connection loss (and invalidates the count) instead of a silent gap.
* :func:`frame_is_blank` - a black / uniform frame (minimised or covered window, locked screen,
  protected video that screenshots as black) never shows cards.

Coordinates and HiDPI
---------------------
A region is ``(x, y, w, h)`` relative to the top-left corner of its monitor, in the monitor's
*screen coordinates* as the operating system reports them (``GET /api/desktop/status``):

* Windows: ``mss`` makes the process DPI-aware, so coordinates are physical pixels even with
  display scaling of 125 % / 150 %. (The browser's own zoom does not matter; only the pixels on
  screen do.)
* Linux (X11): physical pixels. Wayland sessions usually cannot be captured by ``mss`` at all
  (black frames or an error): use an X11 session.
* macOS: coordinates are *points*; on a Retina display the captured image has 2x the pixels of the
  region. :attr:`MonitorInfo.pixel_scale` (measured on the first grab) records that factor. The
  vision pipeline works in relative layout coordinates, so the scale does not change recognition.

A region that does not lie completely inside its monitor (monitor unplugged, resolution changed)
is a capture error, never a partial frame.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from dataclasses import asdict, dataclass
from typing import AsyncIterator, Callable, Optional, Protocol, Sequence, Union

import numpy as np

log = logging.getLogger(__name__)

__all__ = [
    "MonitorInfo",
    "Region",
    "Grabber",
    "MssGrabber",
    "ImageGrabber",
    "DesktopCaptureError",
    "DesktopUnavailable",
    "DesktopFrameSource",
    "frame_is_blank",
    "frame_signature",
    "frames_identical",
    "mss_available",
    "mss_version",
    "region_inside",
    "parse_region",
]

Region = tuple[int, int, int, int]

#: smallest region accepted (a table view smaller than this cannot be read)
MIN_REGION_W = 160
MIN_REGION_H = 90


class DesktopCaptureError(ConnectionError):
    """A grab failed (repeatedly), the region left its monitor, or it stayed blank."""


class DesktopUnavailable(RuntimeError):
    """Screen capture is not possible here (``mss`` missing, no display, Wayland, ...)."""


@dataclass
class MonitorInfo:
    index: int
    left: int
    top: int
    width: int
    height: int
    primary: bool = False
    #: captured pixels per screen coordinate (2.0 on a Retina display); ``None`` until measured
    pixel_scale: Optional[float] = None

    def to_dict(self) -> dict:
        return asdict(self)


def mss_available() -> bool:
    try:
        import mss  # noqa: F401
    except Exception:
        return False
    return True


def mss_version() -> Optional[str]:
    try:
        import mss
    except Exception:
        return None
    return str(getattr(mss, "__version__", "unknown"))


def parse_region(text: str) -> Region:
    """``"x,y,w,h"`` -> tuple of ints (``ValueError`` otherwise)."""
    parts = [p.strip() for p in str(text).split(",")]
    if len(parts) != 4:
        raise ValueError("region must be x,y,w,h")
    x, y, w, h = (int(float(p)) for p in parts)
    return x, y, w, h


def region_inside(region: Sequence[int], mon: MonitorInfo) -> bool:
    x, y, w, h = (int(v) for v in region)
    return x >= 0 and y >= 0 and w > 0 and h > 0 and x + w <= mon.width and y + h <= mon.height


def frame_is_blank(frame: np.ndarray, *, std_max: float = 3.0, dark_mean: float = 10.0, step: int = 4) -> bool:
    """A frame that cannot show a table: (almost) uniform or (almost) black.

    Minimised / covered windows usually show something else (handled by the vision pipeline's view
    check); this catches black captures (locked screen, protected video, Wayland) and blank fills.
    """
    if frame is None or frame.size == 0:
        return True
    g = frame[::step, ::step]
    if g.ndim == 3:
        g = g.mean(axis=2)
    return float(g.std()) <= std_max or float(g.mean()) <= dark_mean


def frame_signature(frame: np.ndarray, *, step: int = 6) -> np.ndarray:
    """A cheap fingerprint of a frame (sub-sampled grey levels) to notice a frozen picture."""
    g = frame[::step, ::step]
    if g.ndim == 3:
        g = g.mean(axis=2)
    return g.astype(np.float32)


def frames_identical(a: Optional[np.ndarray], b: Optional[np.ndarray], *, tol: float = 0.05) -> bool:
    """Whether two signatures show the same picture (mean absolute grey difference <= ``tol``).

    Live dealer video is never pixel-identical from one capture to the next (people move, the encoder
    adds noise), so (nearly) identical consecutive captures mean the picture is frozen: a stalled
    stream, a paused / throttled tab, a frozen video element or a stuck capture.
    """
    if a is None or b is None or a.shape != b.shape:
        return False
    return float(np.abs(a - b).mean()) <= tol


class Grabber(Protocol):
    """Copies screen pixels. Implementations must be read-only (no input / window APIs)."""

    #: shown in the UI and in descriptor notes
    kind: str

    def monitors(self) -> list[MonitorInfo]:
        """Monitors 1..N (fresh geometry on every call)."""

    def grab(self, monitor: int, region: Region) -> np.ndarray:
        """BGR ``uint8`` image of ``region`` on ``monitor`` (raises on failure)."""

    def close(self) -> None:
        """Release resources."""


def _monitor(grabber: Grabber, monitor: int) -> MonitorInfo:
    for m in grabber.monitors():
        if m.index == monitor:
            return m
    raise DesktopCaptureError(f"monitor {monitor} not found (connected monitors changed?)")


class MssGrabber:
    """The real screen via ``mss`` (one ``mss`` instance per thread: it is not thread-safe)."""

    kind = "mss"

    def __init__(self) -> None:
        try:
            import mss  # noqa: F401
        except Exception as exc:
            raise DesktopUnavailable(
                "the 'mss' package is not installed: pip install \"bjradar[desktop]\" (or pip install mss)"
            ) from exc
        self._local = threading.local()
        self._all: list = []
        self._lock = threading.Lock()
        self._scales: dict[int, float] = {}

    def _sct(self):
        sct = getattr(self._local, "sct", None)
        if sct is None:
            import mss

            try:
                sct = mss.mss()
            except Exception as exc:  # no display / permission denied
                raise DesktopUnavailable(f"screen capture is not available here: {exc}") from exc
            self._local.sct = sct
            with self._lock:
                self._all.append(sct)
        return sct

    def monitors(self) -> list[MonitorInfo]:
        mons = self._sct().monitors
        out = []
        for i, m in enumerate(mons[1:], start=1):
            out.append(MonitorInfo(index=i, left=int(m["left"]), top=int(m["top"]), width=int(m["width"]),
                                   height=int(m["height"]), primary=bool(m.get("is_primary", i == 1)),
                                   pixel_scale=self._scales.get(i)))
        return out

    def grab(self, monitor: int, region: Region) -> np.ndarray:
        mon = _monitor(self, monitor)
        if not region_inside(region, mon):
            raise DesktopCaptureError(
                f"region {tuple(region)} is not inside monitor {monitor} ({mon.width}x{mon.height}); "
                "the monitor layout or resolution changed - mark the region again")
        x, y, w, h = (int(v) for v in region)
        shot = self._sct().grab({"left": mon.left + x, "top": mon.top + y, "width": w, "height": h})
        img = np.asarray(shot, dtype=np.uint8)
        if img.ndim != 3 or img.shape[2] < 3:
            raise DesktopCaptureError("unexpected screenshot format")
        if monitor not in self._scales and w > 0:
            self._scales[monitor] = round(img.shape[1] / float(w), 3)
        return np.ascontiguousarray(img[:, :, :3])

    def close(self) -> None:
        with self._lock:
            for s in self._all:
                try:
                    s.close()
                except Exception:  # pragma: no cover - best effort
                    pass
            self._all.clear()
        self._local = threading.local()


ScreenFn = Callable[[int], np.ndarray]


class ImageGrabber:
    """Fake screen for tests: each monitor is a fixed image or a callable returning one.

    ``fail`` (callable returning an exception or ``None``) injects grab errors; the images are the
    whole monitor, regions are cropped from them.
    """

    kind = "fake"

    def __init__(self, screens: dict[int, Union[np.ndarray, Callable[[], np.ndarray]]], *,
                 fail: Optional[Callable[[], Optional[BaseException]]] = None,
                 origins: Optional[dict[int, tuple[int, int]]] = None) -> None:
        self.screens = dict(screens)
        self.fail = fail
        self.origins = origins or {}
        self.grabs = 0

    def _img(self, monitor: int) -> np.ndarray:
        s = self.screens[monitor]
        return s() if callable(s) else s

    def monitors(self) -> list[MonitorInfo]:
        out = []
        x0 = 0
        for i in sorted(self.screens):
            img = self._img(i)
            h, w = img.shape[:2]
            left, top = self.origins.get(i, (x0, 0))
            out.append(MonitorInfo(index=i, left=left, top=top, width=w, height=h, primary=i == 1, pixel_scale=1.0))
            x0 += w
        return out

    def grab(self, monitor: int, region: Region) -> np.ndarray:
        if self.fail is not None:
            exc = self.fail()
            if exc is not None:
                raise exc
        if monitor not in self.screens:
            raise DesktopCaptureError(f"monitor {monitor} not found")
        img = self._img(monitor)
        mon = MonitorInfo(monitor, 0, 0, img.shape[1], img.shape[0])
        if not region_inside(region, mon):
            raise DesktopCaptureError(f"region {tuple(region)} is not inside monitor {monitor}")
        x, y, w, h = (int(v) for v in region)
        self.grabs += 1
        return np.ascontiguousarray(img[y:y + h, x:x + w, :3])

    def close(self) -> None:
        pass


class DesktopFrameSource:
    """Frames of one screen region at ``fps`` (grabs run in a worker thread).

    :meth:`frames` yields ``(ts, frame, blank)``. It raises :class:`DesktopCaptureError` when
    ``max_consecutive_failures`` grabs in a row failed, no grab succeeded for ``max_failure_gap_s``,
    the region has been blank for ``max_blank_s``, or the picture has been frozen (consecutive
    captures identical, see :func:`frames_identical`) for ``max_frozen_s`` and at least
    ``max_frozen_frames`` captures (the caller turns that into a connection loss: cards dealt while
    nothing usable was captured would otherwise be lost without a signal). Blank and frozen frames are
    still yielded before that (a blank one is a view gap; a frozen one carries no new information).
    """

    def __init__(self, grabber: Grabber, monitor: int, region: Sequence[int], fps: float = 2.0, *,
                 max_consecutive_failures: int = 3, max_failure_gap_s: Optional[float] = None,
                 max_blank_s: Optional[float] = None, max_frozen_s: Optional[float] = None,
                 max_frozen_frames: int = 3, clock: Callable[[], float] = time.time,
                 sleep: Callable[[float], "asyncio.Future"] = asyncio.sleep) -> None:
        if fps <= 0:
            raise ValueError("fps must be > 0")
        x, y, w, h = (int(v) for v in region)
        if w < MIN_REGION_W or h < MIN_REGION_H:
            raise ValueError(f"region must be at least {MIN_REGION_W}x{MIN_REGION_H}")
        self.grabber = grabber
        self.monitor = int(monitor)
        self.region: Region = (x, y, w, h)
        self.fps = float(fps)
        self.max_consecutive_failures = max(1, int(max_consecutive_failures))
        self.max_failure_gap_s = float(max_failure_gap_s) if max_failure_gap_s is not None else max(2.0, 3.0 / self.fps)
        self.max_blank_s = float(max_blank_s) if max_blank_s is not None else max(3.0, 4.0 / self.fps)
        #: a live table is never a still picture for this long (stalled stream / paused tab / stuck capture)
        self.max_frozen_s = float(max_frozen_s) if max_frozen_s is not None else max(5.0, 10.0 / self.fps)
        self.max_frozen_frames = max(2, int(max_frozen_frames))
        self.clock = clock
        self.sleep = sleep
        self.frames_captured = 0
        self.frozen_frames = 0
        self.capture_errors = 0
        self.blank_frames = 0
        self.last_frame_ts: Optional[float] = None
        self.last_error: Optional[str] = None
        self.last_grab_ms: Optional[float] = None

    def grab_once(self) -> np.ndarray:
        """One synchronous grab (validated)."""
        t0 = time.perf_counter()
        img = self.grabber.grab(self.monitor, self.region)
        self.last_grab_ms = (time.perf_counter() - t0) * 1000.0
        if img is None or img.ndim != 3 or img.shape[2] != 3 or img.size == 0:
            raise DesktopCaptureError("grab returned no image")
        return img

    async def frames(self, max_frames: Optional[int] = None) -> AsyncIterator[tuple[float, np.ndarray, bool]]:
        period = 1.0 / self.fps
        n = 0
        consecutive = 0
        last_good = time.monotonic()
        blank_since: Optional[float] = None
        last_sig: Optional[np.ndarray] = None
        frozen_since: Optional[float] = None
        frozen_run = 0
        next_t = time.monotonic()
        while max_frames is None or n < max_frames:
            ts = self.clock()
            try:
                frame = await asyncio.to_thread(self.grab_once)
            except DesktopUnavailable:
                raise
            except Exception as exc:
                self.capture_errors += 1
                consecutive += 1
                self.last_error = f"{type(exc).__name__}: {exc}"
                gap = time.monotonic() - last_good
                log.warning("screen grab failed (monitor %s region %s): %s", self.monitor, self.region, exc)
                if consecutive >= self.max_consecutive_failures or gap >= self.max_failure_gap_s:
                    raise DesktopCaptureError(
                        f"screen grabs failing ({consecutive} in a row, no frame for {gap:.1f} s): {exc}") from exc
                frame = None
            if frame is not None:
                consecutive = 0
                last_good = time.monotonic()
                blank = frame_is_blank(frame)
                if blank:
                    self.blank_frames += 1
                    blank_since = blank_since if blank_since is not None else time.monotonic()
                    if time.monotonic() - blank_since >= self.max_blank_s:
                        raise DesktopCaptureError(
                            f"region blank for {time.monotonic() - blank_since:.1f} s (window minimised or covered, "
                            "screen locked, or capture blocked)")
                else:
                    blank_since = None
                sig = None if blank else frame_signature(frame)
                if sig is not None and frames_identical(sig, last_sig):
                    self.frozen_frames += 1
                    frozen_run += 1
                    frozen_since = frozen_since if frozen_since is not None else time.monotonic()
                    held = time.monotonic() - frozen_since
                    if frozen_run + 1 >= self.max_frozen_frames and held >= self.max_frozen_s:
                        raise DesktopCaptureError(
                            f"region frozen: the picture has not changed for {held:.1f} s ({frozen_run + 1} identical "
                            "captures; stalled stream, paused or background-throttled tab, or stuck capture)")
                else:
                    frozen_since = None
                    frozen_run = 0
                last_sig = sig
                self.frames_captured += 1
                self.last_frame_ts = ts
                self.last_error = None
                n += 1
                yield ts, frame, blank
            next_t += period
            delay = next_t - time.monotonic()
            if delay > 0:
                await self.sleep(delay)
            else:
                next_t = time.monotonic()  # running behind: never burst to catch up
                await self.sleep(0)
