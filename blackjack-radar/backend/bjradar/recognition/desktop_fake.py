"""A FAKE screen made of synthetic table "windows" (development, tests and the UI end-to-end run).

Nothing here touches the real screen. :class:`SyntheticScreen` implements the read-only
:class:`~bjradar.recognition.desktop_source.Grabber` interface: each monitor is a dark "desktop"
with table windows whose content is rendered by :func:`bjradar.recognition.synth.render_table`
from a scripted session (:func:`~bjradar.recognition.synth.generate_session`), with the
``SHUFFLING`` / ``NEW SHOE`` banners between shoes. Tables observed on it are synthetic data and
must be labelled ``SIMULATED`` (the desktop provider does so whenever this grabber is used).

Two clocks:

* ``realtime`` (``BJR_DESKTOP_FAKE=synthetic``): a window shows animation frame
  ``int((now - t0) * anim_fps)``; the script loops forever (new shoe after new shoe).
* ``lockstep`` (tests): a window advances by exactly one animation frame each time a grab covers
  it, so a capture sees every scripted frame once regardless of timing (deterministic tests).
"""

from __future__ import annotations

import random
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Iterator, Optional

import numpy as np

from .desktop_source import DesktopCaptureError, MonitorInfo, Region, region_inside
from .synth import RenderOptions, SyntheticSession, TableVisualState, generate_session, preset, render_table

__all__ = ["FakeWindow", "PragmaticStyleWindow", "SyntheticScreen", "default_fake_screen", "session_steps", "TITLE_BAR_PX"]

#: height of the fake window title bar (the table content starts below it)
TITLE_BAR_PX = 28


def session_steps(session: SyntheticSession) -> list[tuple[TableVisualState, int]]:
    return [(s.state, s.frames) for s in session.steps]


def _looping_script(seed: int, *, decks: int = 6, frames_per_step: int = 3) -> Iterator[tuple[TableVisualState, int]]:
    """Endless script: a shoe joined part-way, then shuffle banners + a new shoe, forever."""
    rng = random.Random(seed)
    first = True
    while True:
        seats = tuple(sorted(rng.sample(range(1, 8), rng.randint(2, 4))))
        # the first shoe is joined part-way (count incomplete) and kept short so a new shoe comes soon
        n_rounds = rng.randint(1, 2) if first else rng.randint(3, 6)
        s = generate_session(seed=rng.randrange(1 << 30), n_rounds=n_rounds, seats=seats, decks=decks,
                             hole_card=True, burn="face_down", frames_per_step=frames_per_step, clear_frames=5)
        if not first:
            yield TableVisualState(cut_card=True), 4
            yield TableVisualState(banner="SHUFFLING"), 6
            yield TableVisualState(banner="NEW SHOE"), 6
            yield TableVisualState(), 3
        first = False
        for st in s.steps:
            yield st.state, st.frames


@dataclass
class FakeWindow:
    """One fake browser window showing a synthetic table (``x``, ``y`` = outer top-left on its monitor)."""

    name: str
    monitor: int
    x: int
    y: int
    width: int  # content width
    height: int  # content height (the title bar is drawn above the content)
    seed: int = 1
    noise: str = "clean"
    script: Optional[list[tuple[TableVisualState, int]]] = None  # finite script (lockstep tests)
    visible: bool = True
    # runtime
    frame_index: int = 0
    _iter: Optional[Iterator] = field(default=None, repr=False)
    _cur: Optional[tuple[TableVisualState, int]] = field(default=None, repr=False)
    _cur_start: int = 0
    _cache: Optional[tuple[int, np.ndarray]] = field(default=None, repr=False)

    @property
    def content_region(self) -> Region:
        """Where the table content is on the monitor (what a user should mark)."""
        return (self.x, self.y + TITLE_BAR_PX, self.width, self.height)

    def _state_at(self, idx: int) -> TableVisualState:
        if self._iter is None:
            self._iter = iter(self.script) if self.script is not None else _looping_script(self.seed)
            self._cur, self._cur_start = None, 0
        if self._cur is None:
            self._cur = next(self._iter, None)
            if self._cur is None:
                return TableVisualState()
        while idx >= self._cur_start + self._cur[1]:
            nxt = next(self._iter, None)
            if nxt is None:  # finite script exhausted: an empty table from now on
                self._cur = (TableVisualState(), 1 << 60)
                return self._cur[0]
            self._cur_start += self._cur[1]
            self._cur = nxt
        return self._cur[0]

    @property
    def script_frames(self) -> Optional[int]:
        return None if self.script is None else sum(n for _, n in self.script)

    def render(self, idx: int) -> np.ndarray:
        if self._cache is not None and self._cache[0] == idx:
            return self._cache[1]
        state = self._state_at(idx)
        opts: RenderOptions = preset(self.noise, seed=self.seed, width=int(self.width), height=int(self.height))
        img = render_table(state, opts, frame_index=idx)
        self._cache = (idx, img)
        return img


@dataclass
class PragmaticStyleWindow(FakeWindow):
    """A fake window showing a SIMULATED Pragmatic-STYLE table (:mod:`~bjradar.recognition.pragmatic_synth`).

    ``variant`` ``"x"`` (seat total badges) or ``"one"`` (digital card icons). Endless: new shoe after
    new shoe. Not a real Pragmatic Play stream - a generic look-alike in layout terms only.
    """

    variant: str = "x"
    _stream: Optional[object] = field(default=None, repr=False)

    def render(self, idx: int) -> np.ndarray:
        if self._cache is not None and self._cache[0] == idx:
            return self._cache[1]
        from .pragmatic_synth import PPFrameStream, PPRender, render_pp_frame

        if self._stream is None:
            self._stream = PPFrameStream(self.variant, self.seed)
        noise = self.noise if self.noise in ("clean", "medium", "heavy") else "medium"
        img = render_pp_frame(self._stream.get(idx), PPRender(width=int(self.width), height=int(self.height),
                                                              noise=noise, seed=self.seed))
        self._cache = (idx, img)
        return img


class SyntheticScreen:
    """Fake monitors with synthetic table windows (see module docstring). Thread-safe."""

    kind = "fake-synthetic"

    def __init__(self, monitors: dict[int, tuple[int, int]], windows: list[FakeWindow], *, mode: str = "lockstep",
                 anim_fps: float = 2.0, clock: Callable[[], float] = time.monotonic) -> None:
        if mode not in ("lockstep", "realtime"):
            raise ValueError("mode must be 'lockstep' or 'realtime'")
        self.monitor_sizes = dict(monitors)
        self.windows = list(windows)
        self.mode = mode
        self.anim_fps = float(anim_fps)
        self.clock = clock
        self.t0 = clock()
        self._lock = threading.Lock()
        self._bg: dict[int, np.ndarray] = {}
        self.grabs = 0
        self.fail_next = 0  # tests: number of upcoming grabs that raise

    # ------------------------------------------------------------------ Grabber
    def monitors(self) -> list[MonitorInfo]:
        out = []
        x0 = 0
        for i in sorted(self.monitor_sizes):
            w, h = self.monitor_sizes[i]
            out.append(MonitorInfo(index=i, left=x0, top=0, width=w, height=h, primary=i == 1, pixel_scale=1.0))
            x0 += w
        return out

    def _background(self, monitor: int) -> np.ndarray:
        bg = self._bg.get(monitor)
        if bg is None:
            w, h = self.monitor_sizes[monitor]
            yy, xx = np.mgrid[0:h, 0:w]
            base = (40 + 30 * (xx / max(w, 1)) + 20 * (yy / max(h, 1))).astype(np.float32)
            bg = np.stack([base + 25, base + 5, base], axis=2).clip(0, 255).astype(np.uint8)
            # "desktop icons" so a region of bare desktop is not uniform
            rng = np.random.default_rng(monitor)
            for _ in range(12):
                cx, cy = int(rng.integers(20, max(21, w - 60))), int(rng.integers(20, max(21, h - 60)))
                bg[cy:cy + 40, cx:cx + 40] = rng.integers(60, 220, 3)
            self._bg[monitor] = bg
        return bg

    def window(self, name: str) -> FakeWindow:
        for w in self.windows:
            if w.name == name:
                return w
        raise KeyError(name)

    def move_window(self, name: str, x: int, y: int) -> None:
        with self._lock:
            w = self.window(name)
            w.x, w.y = int(x), int(y)

    def _index(self, w: FakeWindow) -> int:
        if self.mode == "realtime":
            return max(0, int((self.clock() - self.t0) * self.anim_fps))
        return w.frame_index

    def compose(self, monitor: int) -> np.ndarray:
        """The whole fake monitor (for snapshots); does not advance lockstep windows."""
        with self._lock:
            return self._compose(monitor, (0, 0, *self.monitor_sizes[monitor]), advance=False)

    def _compose(self, monitor: int, region: Region, *, advance: bool) -> np.ndarray:
        x, y, w, h = region
        canvas = self._background(monitor)[y:y + h, x:x + w].copy()
        for win in self.windows:
            if win.monitor != monitor or not win.visible:
                continue
            ox, oy = win.x, win.y
            ow, oh = win.width, win.height + TITLE_BAR_PX
            ix0, iy0 = max(x, ox), max(y, oy)
            ix1, iy1 = min(x + w, ox + ow), min(y + h, oy + oh)
            if ix0 >= ix1 or iy0 >= iy1:
                continue
            idx = self._index(win)
            content = win.render(idx)
            full = np.empty((oh, ow, 3), np.uint8)
            full[:TITLE_BAR_PX] = (70, 60, 55)
            full[TITLE_BAR_PX // 2 - 2:TITLE_BAR_PX // 2 + 2, 12:12 + min(200, ow - 24)] = (220, 220, 220)
            full[TITLE_BAR_PX:] = content
            canvas[iy0 - y:iy1 - y, ix0 - x:ix1 - x] = full[iy0 - oy:iy1 - oy, ix0 - ox:ix1 - ox]
            if advance and self.mode == "lockstep":
                win.frame_index += 1
        return canvas

    def grab(self, monitor: int, region: Region) -> np.ndarray:
        with self._lock:
            if self.fail_next > 0:
                self.fail_next -= 1
                raise DesktopCaptureError("simulated grab failure (fake screen)")
            if monitor not in self.monitor_sizes:
                raise DesktopCaptureError(f"monitor {monitor} not found")
            mw, mh = self.monitor_sizes[monitor]
            if not region_inside(region, MonitorInfo(monitor, 0, 0, mw, mh)):
                raise DesktopCaptureError(f"region {tuple(region)} is not inside monitor {monitor}")
            self.grabs += 1
            return self._compose(monitor, tuple(int(v) for v in region), advance=True)

    def close(self) -> None:
        pass

    # ------------------------------------------------------------------ helpers
    def describe(self) -> list[dict]:
        """Where the fake table windows are (for the UI / tests; marked FAKE)."""
        return [{"name": w.name, "monitor": w.monitor, "region": list(w.content_region), "fake": True,
                 "profile_hint": ("pragmatic-blackjack-x" if w.variant == "x" else "pragmatic-one-blackjack")
                 if isinstance(w, PragmaticStyleWindow) else "synthetic-demo"}
                for w in self.windows]


def default_fake_screen(*, anim_fps: float = 2.0, seed: int = 7) -> SyntheticScreen:
    """The ``BJR_DESKTOP_FAKE=synthetic`` scene: two fake monitors, four synthetic table windows and two
    SIMULATED Pragmatic-style windows (profiles ``pragmatic-blackjack-x`` / ``pragmatic-one-blackjack``)."""
    wins = [
        FakeWindow("FAKE table A", 1, 40, 40, 1200, 675, seed=seed + 1),
        FakeWindow("FAKE table B", 1, 1300, 40, 1200, 675, seed=seed + 2),
        FakeWindow("FAKE table C", 1, 40, 760, 1200, 675, seed=seed + 3),
        FakeWindow("FAKE table D", 2, 100, 100, 1280, 720, seed=seed + 4),
        PragmaticStyleWindow("FAKE Pragmatic-style X (SIMULATED)", 1, 1300, 760, 1200, 675, seed=seed + 5,
                             noise="medium", variant="x"),
        PragmaticStyleWindow("FAKE Pragmatic-style ONE (SIMULATED)", 1, 40, 1480, 1200, 675, seed=seed + 6,
                             noise="medium", variant="one"),
    ]
    return SyntheticScreen({1: (2560, 2200), 2: (1920, 1080)}, wins, mode="realtime", anim_fps=anim_fps)
