"""Screen capture through a real (headless) Chromium.

The browser test serves a generated synthetic-table HTML page from a local
``http.server`` bound to 127.0.0.1, captures it with :class:`PlaywrightFrameSource`
(read-only screenshots, no interaction) and runs the full vision pipeline + core
tracker on the captured frames. It is skipped cleanly when Playwright or a Chromium
binary is not available.
"""

from __future__ import annotations

import functools
import http.server
import threading
from pathlib import Path

import cv2
import numpy as np
import pytest

from bjradar.core.events import CardMissed, CardObserved
from bjradar.core.shoe import CountStatus, ShoeTracker
from bjradar.recognition import VisionPipeline
from bjradar.recognition.evaluate import default_rules
from bjradar.recognition.screen_source import (
    PlaywrightFrameSource,
    ScreenSourceUnavailable,
    decode_png,
    find_chromium_executable,
)
from bjradar.recognition.synth import generate_session, hilo_running_count, preset, render_table, write_html_player


# ------------------------------------------------------------------ no browser needed

def test_decode_png_roundtrip():
    img = np.zeros((20, 30, 3), np.uint8)
    img[5:10, 5:20] = (10, 200, 30)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    assert np.array_equal(decode_png(buf.tobytes()), img)
    with pytest.raises(ValueError):
        decode_png(b"not an image")


def test_frame_source_validates_arguments():
    with pytest.raises(ValueError):
        PlaywrightFrameSource("http://127.0.0.1:1/", fps=0)
    src = PlaywrightFrameSource("http://127.0.0.1:1/", selector="#table", fps=4)
    assert src.page is None and src.frames_captured == 0


def test_find_chromium_respects_env(tmp_path, monkeypatch):
    fake = tmp_path / "chrome"
    fake.write_text("#!/bin/sh\n")
    fake.chmod(0o755)
    monkeypatch.setenv("BJRADAR_CHROMIUM", str(fake))
    assert find_chromium_executable() == str(fake)


def test_frame_source_has_no_interaction_api():
    # read-only by design: no click / fill / type / press helpers exist on the source
    for name in ("click", "fill", "type", "press", "login", "bet", "place_bet"):
        assert not hasattr(PlaywrightFrameSource, name)


# ------------------------------------------------------------------ real browser

class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:  # noqa: A002 - stdlib signature
        pass


@pytest.fixture()
def served_table(tmp_path: Path):
    session = generate_session(seed=21, n_rounds=1, seats=(2, 5), burn=None, frames_per_step=1, clear_frames=1)
    opts = preset("clean", seed=21)
    frames = [render_table(state, opts, frame_index=i) for i, state in session.frames()]
    # each frame stays on screen long enough for several screenshots
    write_html_player(frames, tmp_path, frame_ms=[1200] + [700] * (len(frames) - 2) + [1500])
    handler = functools.partial(_QuietHandler, directory=str(tmp_path))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}/index.html", session
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.browser
async def test_capture_and_recognise_served_table(served_table):
    url, session = served_table
    source = PlaywrightFrameSource(url, selector="#table", fps=6, viewport=(1700, 1000))
    try:
        await source.start()
    except ScreenSourceUnavailable as exc:
        pytest.skip(f"Chromium/Playwright not available: {exc}")
    pipe = VisionPipeline("browser", use_tesseract=False)
    core = ShoeTracker("browser", default_rules(), joined_at_shoe_start=True)
    events = []
    try:
        async for ts, frame in source.frames(duration=60.0):
            assert frame.shape == (900, 1600, 3)
            for e in pipe.process_frame(frame, ts):
                core.apply(e)
                events.append(e)
            state = await source.page.evaluate("window.playerState")
            if state and state.get("done"):
                break
        # a few more frames of the last (empty) table so the round closes
        for _ in range(4):
            frame = await source.capture()
            for e in pipe.process_frame(frame, None):
                core.apply(e)
                events.append(e)
    finally:
        await source.close()
    assert source.frames_captured >= 20
    assert not any(isinstance(e, CardMissed) for e in events)
    observed = sorted(e.rank for e in events if isinstance(e, CardObserved) and e.rank is not None)
    assert observed == sorted(session.exposed_ranks())
    snap = core.snapshot()
    assert snap.status == CountStatus.VALID
    assert snap.running_count == hilo_running_count(session.exposed_ranks())
