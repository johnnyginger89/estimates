"""Read-only frame capture from a web page with Playwright (optional dependency).

:class:`PlaywrightFrameSource` opens ``url`` in a (headless by default) Chromium, and
periodically screenshots either the whole viewport or one element (``selector``),
yielding BGR ``numpy`` frames for :class:`~bjradar.recognition.pipeline.VisionPipeline`.

What it does NOT do - by design, there is no code path for any of it:

* it never logs in, fills forms, clicks, types, scrolls or otherwise interacts with the page
  (in particular never with betting / wagering controls);
* it does not try to bypass authentication, CAPTCHAs, bot detection or geo restrictions;
* it does not modify page content or inject scripts beyond Playwright's own screenshot calls.

Responsibility: observing a third-party site with automated software may be prohibited
by that site's terms of service or by local law. The user is solely responsible for only
pointing this at pages they are authorised to observe this way (for example the bundled
synthetic table, a local demo, or a provider that explicitly permits it). If a page needs
a login, the user may supply a Playwright ``storage_state`` file created by themselves
interactively; this class will not create, request or handle credentials.

Playwright is imported lazily; if it (or a Chromium build) is missing a
:class:`ScreenSourceUnavailable` with installation instructions is raised. This module
never runs ``playwright install`` itself.
"""

from __future__ import annotations

import asyncio
import glob
import logging
import os
import time
from typing import Any, AsyncIterator, Optional

import cv2
import numpy as np

log = logging.getLogger(__name__)

_CHROMIUM_GLOBS = (
    "/opt/pw-browsers/chromium-*/chrome-linux64/chrome",
    "/opt/pw-browsers/chromium-*/chrome-linux/chrome",
    "/opt/pw-browsers/chromium-*/real/chrome-linux64/chrome",
    os.path.expanduser("~/.cache/ms-playwright/chromium-*/chrome-linux64/chrome"),
    os.path.expanduser("~/.cache/ms-playwright/chromium-*/chrome-linux/chrome"),
)


class ScreenSourceUnavailable(RuntimeError):
    """Playwright or a usable Chromium is not available."""


def find_chromium_executable() -> Optional[str]:
    """Locate an already-installed Chromium binary (``BJRADAR_CHROMIUM`` env var first)."""
    env = os.environ.get("BJRADAR_CHROMIUM")
    if env and os.path.isfile(env) and os.access(env, os.X_OK):
        return env
    for pattern in _CHROMIUM_GLOBS:
        for path in sorted(glob.glob(pattern), reverse=True):
            if os.path.isfile(path) and os.access(path, os.X_OK):
                return path
    return None


def _import_playwright() -> Any:
    try:
        from playwright.async_api import async_playwright  # type: ignore[import-not-found]
    except Exception as exc:  # pragma: no cover - depends on environment
        raise ScreenSourceUnavailable(
            "Playwright is not installed. Install it with `pip install playwright` and provide a Chromium "
            "build (`playwright install chromium`, or set BJRADAR_CHROMIUM to an existing chrome binary)."
        ) from exc
    return async_playwright


def decode_png(data: bytes) -> np.ndarray:
    """Decode screenshot bytes (PNG/JPEG) to a BGR image."""
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("could not decode screenshot")
    return img


class PlaywrightFrameSource:
    """Async iterator of BGR frames screenshotted from ``url`` (read-only observation).

    Usage::

        async with PlaywrightFrameSource("http://127.0.0.1:8000/index.html", selector="#table", fps=2) as src:
            async for ts, frame in src.frames(max_frames=100):
                events = pipeline.process_frame(frame, ts)

    ``async for frame in source`` (without ``frames()``) yields bare frames.

    Parameters: ``fps`` - capture rate (frames are paced, not bursted); ``selector`` - CSS
    selector of the element to capture (whole viewport if ``None``); ``viewport`` - browser
    viewport size; ``executable_path`` - Chromium binary (auto-detected when ``None``: the
    Playwright-managed build if present, else :func:`find_chromium_executable`);
    ``storage_state`` - optional path to a Playwright storage-state file the *user* created;
    ``navigation_timeout`` - seconds; ``max_consecutive_failures`` / ``max_failure_gap_s`` -
    :meth:`frames` raises :class:`ScreenSourceUnavailable` once that many screenshots in a row
    failed, or no screenshot succeeded for that long (default ``max(2 s, 3 frame periods)``), so the
    consumer sees the capture gap (the monitor then applies ``ConnectionLost``) instead of a stream
    that silently stops producing frames.
    """

    def __init__(self, url: str, selector: Optional[str] = None, fps: float = 2.0, headless: bool = True, *,
                 viewport: tuple[int, int] = (1600, 900), executable_path: Optional[str] = None,
                 storage_state: Optional[str] = None, navigation_timeout: float = 30.0,
                 device_scale_factor: float = 1.0, max_consecutive_failures: int = 3,
                 max_failure_gap_s: Optional[float] = None) -> None:
        if fps <= 0:
            raise ValueError("fps must be > 0")
        if max_consecutive_failures < 1:
            raise ValueError("max_consecutive_failures must be >= 1")
        self.url = url
        self.selector = selector
        self.fps = float(fps)
        self.headless = headless
        self.viewport = viewport
        self.executable_path = executable_path
        self.storage_state = storage_state
        self.navigation_timeout = navigation_timeout
        self.device_scale_factor = device_scale_factor
        self._pw_cm: Any = None
        self._pw: Any = None
        self._browser: Any = None
        self._context: Any = None
        self._page: Any = None
        self.max_consecutive_failures = int(max_consecutive_failures)
        self.max_failure_gap_s = float(max_failure_gap_s) if max_failure_gap_s is not None else max(2.0, 3.0 / self.fps)
        self.frames_captured = 0
        self.capture_errors = 0
        self.consecutive_errors = 0

    # ------------------------------------------------------------------ lifecycle
    async def start(self) -> None:
        """Launch the browser and open ``url`` (navigation only - no interaction)."""
        if self._page is not None:
            return
        async_playwright = _import_playwright()
        self._pw_cm = async_playwright()
        self._pw = await self._pw_cm.__aenter__()
        launch_kwargs: dict[str, Any] = {"headless": self.headless}
        exe = self.executable_path
        try:
            if exe is None:
                try:
                    self._browser = await self._pw.chromium.launch(**launch_kwargs)
                except Exception as first_exc:  # bundled browser missing: try an existing binary
                    exe = find_chromium_executable()
                    if exe is None:
                        raise ScreenSourceUnavailable(
                            f"Chromium could not be launched ({first_exc.__class__.__name__}); install it with "
                            "`playwright install chromium` or set BJRADAR_CHROMIUM") from first_exc
            if self._browser is None:
                self._browser = await self._pw.chromium.launch(executable_path=exe, **launch_kwargs)
            ctx_kwargs: dict[str, Any] = {
                "viewport": {"width": int(self.viewport[0]), "height": int(self.viewport[1])},
                "device_scale_factor": self.device_scale_factor,
            }
            if self.storage_state:
                ctx_kwargs["storage_state"] = self.storage_state
            self._context = await self._browser.new_context(**ctx_kwargs)
            self._page = await self._context.new_page()
            await self._page.goto(self.url, timeout=self.navigation_timeout * 1000.0, wait_until="load")
            if self.selector:
                await self._page.wait_for_selector(self.selector, state="visible",
                                                   timeout=self.navigation_timeout * 1000.0)
        except ScreenSourceUnavailable:
            await self.close()
            raise
        except Exception as exc:
            await self.close()
            raise ScreenSourceUnavailable(f"could not open {self.url!r}: {exc}") from exc

    async def close(self) -> None:
        for obj, meth in ((self._context, "close"), (self._browser, "close")):
            if obj is not None:
                try:
                    await getattr(obj, meth)()
                except Exception:  # pragma: no cover - best effort shutdown
                    pass
        if self._pw_cm is not None:
            try:
                await self._pw_cm.__aexit__(None, None, None)
            except Exception:  # pragma: no cover
                pass
        self._pw_cm = self._pw = self._browser = self._context = self._page = None

    async def __aenter__(self) -> "PlaywrightFrameSource":
        await self.start()
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.close()

    # ------------------------------------------------------------------ capture
    @property
    def page(self) -> Any:
        """The Playwright page (read access, e.g. ``evaluate`` of page state in tests)."""
        return self._page

    async def capture(self) -> np.ndarray:
        """Take one screenshot of the element (or viewport) and return it as BGR."""
        if self._page is None:
            await self.start()
        if self.selector:
            data = await self._page.locator(self.selector).first.screenshot(type="png", animations="disabled")
        else:
            data = await self._page.screenshot(type="png", animations="disabled")
        self.frames_captured += 1
        return decode_png(data)

    async def frames(self, max_frames: Optional[int] = None,
                     duration: Optional[float] = None) -> AsyncIterator[tuple[float, np.ndarray]]:
        """Yield ``(timestamp, frame)`` at ``fps`` until ``max_frames`` / ``duration`` (or forever).

        A failed screenshot is retried at the next frame time; ``max_consecutive_failures`` failures
        in a row, or ``max_failure_gap_s`` without a good frame, raise :class:`ScreenSourceUnavailable`
        (cards dealt while nothing was captured would otherwise be lost without any signal).
        """
        period = 1.0 / self.fps
        start = time.monotonic()
        n = 0
        next_t = start
        last_good = start
        self.consecutive_errors = 0
        while (max_frames is None or n < max_frames) and (duration is None or time.monotonic() - start < duration):
            ts = time.time()
            try:
                frame = await self.capture()
            except Exception as exc:
                self.capture_errors += 1
                self.consecutive_errors += 1
                log.warning("screenshot failed: %s", exc)
                gap = time.monotonic() - last_good
                if self.consecutive_errors >= self.max_consecutive_failures or gap >= self.max_failure_gap_s:
                    raise ScreenSourceUnavailable(
                        f"screenshots failing ({self.consecutive_errors} in a row, no frame for {gap:.1f} s): {exc}"
                    ) from exc
                frame = None
            if frame is not None:
                self.consecutive_errors = 0
                last_good = time.monotonic()
                n += 1
                yield ts, frame
            next_t += period
            delay = next_t - time.monotonic()
            if delay > 0:
                await asyncio.sleep(delay)
            else:
                next_t = time.monotonic()  # running behind: do not burst to catch up

    def __aiter__(self) -> AsyncIterator[np.ndarray]:
        return self._bare_frames()

    async def _bare_frames(self) -> AsyncIterator[np.ndarray]:
        async for _, frame in self.frames():
            yield frame
