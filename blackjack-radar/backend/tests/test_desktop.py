"""Desktop watcher: read-only screen regions -> vision pipeline -> counts (fake grabbers only: no display here).

A fake screen made of synthetic table windows (:mod:`bjradar.recognition.desktop_fake`, lockstep clock:
each grab of a window shows its next scripted frame) stands in for the user's monitor.
"""

from __future__ import annotations

import ast
import asyncio
import json
import sys
import time
import types
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from bjradar.alerts.engine import AlertConfig, AlertEngine
from bjradar.api import create_app
from bjradar.betting.strategy import BettingConfig
from bjradar.config import Settings
from bjradar.core.events import CardObserved, EventSource, RoundEnded, RoundStarted
from bjradar.core.rules import ShuffleMethod, TableRules
from bjradar.core.shoe import CountStatus, ShoeTracker
from bjradar.monitor.manager import TableManager
from bjradar.monitor.rows import UNCALIBRATED_BLOCKER, evaluate_table
from bjradar.providers.base import ProviderConnectionError, ProviderRegistry, TableDescriptor
from bjradar.providers.desktop import DesktopAdapter, DesktopTableConfig, load_desktop_config, save_desktop_config
from bjradar.recognition import desktop_source
from bjradar.recognition.desktop_fake import FakeWindow, SyntheticScreen, session_steps
from bjradar.recognition.desktop_source import (
    DesktopCaptureError,
    DesktopFrameSource,
    DesktopUnavailable,
    ImageGrabber,
    MonitorInfo,
    frame_is_blank,
    parse_region,
    region_inside,
)
from bjradar.recognition.profiles import ProfileError, list_profiles, resolve_profile
from bjradar.recognition.recording import (
    convert_video,
    evaluate_recording,
    format_report,
    load_truth,
    read_frame_dir,
    record_screen,
    render_synthetic_recording,
)
from bjradar.recognition.synth import TableVisualState, generate_session, hilo_running_count

W, H = 1200, 675  # table window content size (the synthetic-demo profile is reliable from 1200 px wide)
LOCAL = ("127.0.0.1", 50000)
BASE = "http://127.0.0.1:8000"
JSON = {"Content-Type": "application/json"}


# ============================================================================ helpers
def _session(seed: int, seats, n_rounds: int = 3, shoe_change_after=1):
    return generate_session(seed=seed, n_rounds=n_rounds, seats=seats, burn="face_down",
                            shoe_change_after=shoe_change_after, frames_per_step=3, clear_frames=5)


def _three_table_screen():
    sessions, wins = [], []
    positions = [(20, 20), (W + 60, 20), (300, H + 80)]
    for i, (x, y) in enumerate(positions):
        s = _session(100 + i, (1 + i, 4, 6))
        sessions.append(s)
        wins.append(FakeWindow(f"w{i}", 1, x, y, W, H, seed=i, noise="clean", script=session_steps(s)))
    return SyntheticScreen({1: (2 * W + 120, 2 * H + 160)}, wins), sessions


def _adapter(tmp_path, grabber, tables, **kw) -> DesktopAdapter:
    cfg = tmp_path / "desktop_tables.json"
    save_desktop_config(cfg, [DesktopTableConfig.model_validate(t) for t in tables])
    kw.setdefault("authorized", True)
    kw.setdefault("fps", 200.0)
    kw.setdefault("use_tesseract", False)
    return DesktopAdapter(config_path=cfg, grabber=grabber, profiles_dir=tmp_path / "profiles", **kw)


def _settings(tmp_path, **kw) -> Settings:
    base = dict(database_url="none", providers_enabled=["desktop"], desktop_authorized=True, data_dir=tmp_path / "data",
                frontend_dist=tmp_path / "no-dist", reconnect_base_s=0.05, reconnect_max_s=0.2)
    base.update(kw)
    return Settings(**base)


class HookedScreen:
    """Wraps a grabber; ``hook(n)`` runs before the n-th grab (to move a window, inject errors, ...)."""

    def __init__(self, inner, hook):
        self.inner, self.hook, self.n = inner, hook, 0
        self.kind = inner.kind

    def monitors(self):
        return self.inner.monitors()

    def grab(self, monitor, region):
        self.hook(self.n)
        self.n += 1
        return self.inner.grab(monitor, region)

    def close(self):
        pass


async def _consume(adapter, desc, core, done, timeout=180.0, errors=None):
    """Feed the adapter's stream into ``core`` until ``done()``; stream errors are collected (and the stream
    re-opened, like the monitor does) when ``errors`` is a list."""

    async def run():
        while True:
            try:
                async for e in adapter.stream(desc):
                    core.apply(e)
            except ProviderConnectionError as exc:
                if errors is None:
                    raise
                errors.append(str(exc))
                from bjradar.core.events import ConnectionLost

                core.apply(ConnectionLost(table_id=desc.table_id, reason=str(exc), source=EventSource.VISION))
                await asyncio.sleep(0.01)

    task = asyncio.ensure_future(run())
    t0 = time.monotonic()
    try:
        while not done():
            if task.done():
                task.result()
                break
            if time.monotonic() - t0 > timeout:
                raise AssertionError("timeout")
            await asyncio.sleep(0.02)
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


# ============================================================================ end to end: 3 tables on one screen
async def test_three_screen_tables_exact_and_valid_through_the_monitor(tmp_path):
    screen, sessions = _three_table_screen()
    tables = [{"id": f"t{i}", "name": f"Table {i}", "monitor": 1, "region": list(w.content_region),
               "profile": "synthetic-demo"} for i, w in enumerate(screen.windows)]
    adapter = _adapter(tmp_path, screen, tables)
    reg = ProviderRegistry()
    reg.register(adapter)
    m = TableManager(_settings(tmp_path), reg)
    await m.start()
    try:
        assert sorted(m.tables) == ["desktop-t0", "desktop-t1", "desktop-t2"]
        ends = [w.script_frames + 12 for w in screen.windows]
        t0 = time.monotonic()
        while not all(w.frame_index >= e for w, e in zip(screen.windows, ends)):
            assert time.monotonic() - t0 < 240, [w.frame_index for w in screen.windows]
            await asyncio.sleep(0.1)
        for i, s in enumerate(sessions):
            row = m.row(f"desktop-t{i}")
            snap = row["count"]
            expected = float(hilo_running_count(s.exposed_ranks(shoe=1)))
            assert snap["status"] == "valid", (i, snap["status"], snap["issues"])
            assert snap["running_count"] == expected, (i, snap["running_count"], expected)
            assert snap["shoe_number"] == 2
            assert row["source"] == "vision" and row["provider"] == "desktop"
            assert row["is_simulated"] is True  # a fake screen is synthetic data
            assert row["uncalibrated"] is False and row["profile"] == "synthetic-demo"
            assert row["connection"] == "connected"
        rt = adapter.tables_view(m)
        assert all(t["runtime"]["frames"] > 50 and t["runtime"]["pipeline_ms"] > 0 for t in rt)
    finally:
        await m.stop()


async def test_first_shoe_joined_mid_shoe_is_incomplete(tmp_path):
    """Before the first shuffle banner the count is incomplete (monitoring joined mid-shoe), never valid."""
    s = _session(7, (2, 5), n_rounds=2, shoe_change_after=None)
    win = FakeWindow("w", 1, 10, 10, W, H, noise="clean", script=session_steps(s))
    screen = SyntheticScreen({1: (W + 40, H + 60)}, [win])
    adapter = _adapter(tmp_path, screen, [{"id": "a", "name": "A", "region": list(win.content_region),
                                           "profile": "synthetic-demo"}])
    (desc,) = await adapter.discover()
    core = ShoeTracker(desc.table_id, desc.rules)
    await _consume(adapter, desc, core, lambda: win.frame_index >= win.script_frames + 8)
    assert core.snapshot().status is CountStatus.INCOMPLETE
    assert core.snapshot().cards_counted == 0 or core.snapshot().status is not CountStatus.VALID


# ============================================================================ the user moves / covers the window
@pytest.mark.parametrize("dx,dy", [(260, 140), (W + 200, 0)])
async def test_window_moved_mid_shoe_is_never_valid_and_wrong(tmp_path, dx, dy):
    s = _session(21, (1, 3, 6), n_rounds=4, shoe_change_after=1)
    win = FakeWindow("w", 1, 20, 20, W, H, noise="clean", script=session_steps(s))
    screen = SyntheticScreen({1: (2 * W + 400, H + 400)}, [win])
    region = list(win.content_region)
    # shoe 1 starts after the banners; move the window in the middle of shoe 1
    move_at = int(win.script_frames * 0.65)
    moved = []

    def hook(n):
        if n == move_at:
            screen.move_window("w", 20 + dx, 20 + dy)
            moved.append(n)

    adapter = _adapter(tmp_path, HookedScreen(screen, hook), [{"id": "a", "name": "A", "region": region,
                                                                "profile": "synthetic-demo"}])
    (desc,) = await adapter.discover()
    core = ShoeTracker(desc.table_id, desc.rules)
    errors: list[str] = []
    await _consume(adapter, desc, core, lambda: win.frame_index >= win.script_frames + 8 or
                   (moved and screen.grabs > win.script_frames + 30), errors=errors)
    assert moved
    snap = core.snapshot()
    expected = float(hilo_running_count(s.exposed_ranks(shoe=1)))
    if snap.status is CountStatus.VALID:
        assert snap.running_count == expected, "VALID but wrong after the window moved"
    if dx > W:  # the table left the region entirely: the rest of the shoe was not observed
        assert snap.status is not CountStatus.VALID


class FreezingScreen:
    """The game keeps running underneath, but grabs ``start .. start+length-1`` all return the picture of grab
    ``start`` (a stalled stream / paused tab / frozen video element)."""

    def __init__(self, inner, start: int, length: int):
        self.inner, self.start, self.length, self.n, self.kind = inner, start, length, 0, inner.kind
        self.frozen = None

    def monitors(self):
        return self.inner.monitors()

    def grab(self, monitor, region):
        n = self.n
        self.n += 1
        f = self.inner.grab(monitor, region)  # the real table advances
        if self.start <= n < self.start + self.length:
            if self.frozen is None:
                self.frozen = f.copy()
            return self.frozen.copy()
        return f

    def close(self):
        pass


@pytest.mark.parametrize("start", [180, 200])
async def test_frozen_region_is_a_capture_loss_never_a_wrong_valid(tmp_path, start):
    """Regression (review DESK-1): a 100-capture freeze while the game went on, ending between rounds, used to leave
    a VALID count that had silently missed the rounds dealt during the freeze."""
    s = _session(21, (1, 3, 6), n_rounds=7, shoe_change_after=1)
    win = FakeWindow("w", 1, 20, 20, W, H, noise="clean", script=session_steps(s))
    screen = SyntheticScreen({1: (W + 100, H + 100)}, [win])
    grabber = FreezingScreen(screen, start, 100)
    # fps 200 in tests: time thresholds of seconds never pass, so the freeze is detected by capture count
    adapter = _adapter(tmp_path, grabber, [{"id": "a", "name": "A", "region": list(win.content_region),
                                            "profile": "synthetic-demo"}], max_frozen_s=0.0, max_frozen_frames=20)
    (desc,) = await adapter.discover()
    core = ShoeTracker(desc.table_id, desc.rules)
    errors: list[str] = []
    await _consume(adapter, desc, core, lambda: win.frame_index >= win.script_frames + 8, errors=errors)
    snap = core.snapshot()
    expected = float(hilo_running_count(s.exposed_ranks(shoe=1)))
    assert any("frozen" in e for e in errors), errors
    assert not (snap.status is CountStatus.VALID and snap.running_count != expected), (snap.running_count, expected)
    assert snap.status is not CountStatus.VALID  # rounds were dealt unseen: the count of this shoe is not usable
    assert adapter.runtime["a"]["frozen_frames"] >= 19


async def test_unfrozen_synthetic_session_is_not_mistaken_for_a_freeze(tmp_path):
    """The same session without a freeze (static between-round frames included) stays VALID and exact."""
    s = _session(21, (1, 3, 6), n_rounds=7, shoe_change_after=1)
    win = FakeWindow("w", 1, 20, 20, W, H, noise="clean", script=session_steps(s))
    screen = SyntheticScreen({1: (W + 100, H + 100)}, [win])
    adapter = _adapter(tmp_path, screen, [{"id": "a", "name": "A", "region": list(win.content_region),
                                           "profile": "synthetic-demo"}], max_frozen_s=0.0, max_frozen_frames=20)
    (desc,) = await adapter.discover()
    core = ShoeTracker(desc.table_id, desc.rules)
    errors: list[str] = []
    await _consume(adapter, desc, core, lambda: win.frame_index >= win.script_frames + 8, errors=errors)
    snap = core.snapshot()
    assert errors == []
    assert snap.status is CountStatus.VALID and snap.running_count == float(hilo_running_count(s.exposed_ranks(shoe=1)))


async def test_frame_source_freeze_needs_time_and_captures():
    img = np.random.default_rng(3).integers(0, 255, (400, 600, 3), dtype=np.uint8)
    # identical captures for longer than max_frozen_s -> capture error
    src = DesktopFrameSource(ImageGrabber({1: img}), 1, (0, 0, 300, 200), fps=500, max_frozen_s=0.02, max_frozen_frames=3)
    n = 0
    with pytest.raises(DesktopCaptureError, match="frozen"):
        async for _ in src.frames(max_frames=10_000):
            n += 1
    assert n >= 3 and src.frozen_frames >= 2
    # a changing picture never trips it; default threshold is several seconds at 2 fps
    rng = np.random.default_rng(4)
    moving = ImageGrabber({1: lambda: rng.integers(0, 255, (400, 600, 3), dtype=np.uint8)})
    src2 = DesktopFrameSource(moving, 1, (0, 0, 300, 200), fps=500, max_frozen_s=0.0, max_frozen_frames=2)
    got = [f async for f in src2.frames(max_frames=30)]
    assert len(got) == 30 and src2.frozen_frames == 0
    assert DesktopFrameSource(moving, 1, (0, 0, 300, 200), fps=2).max_frozen_s == 5.0


async def test_blank_region_is_a_capture_loss_not_a_count(tmp_path):
    black = np.zeros((900, 1600, 3), np.uint8)
    g = ImageGrabber({1: black})
    adapter = _adapter(tmp_path, g, [{"id": "a", "name": "A", "region": [100, 100, 1200, 675],
                                      "profile": "synthetic-demo"}], max_blank_s=0.05)
    (desc,) = await adapter.discover()
    seen = []
    with pytest.raises(ProviderConnectionError, match="blank"):
        async for e in adapter.stream(desc):
            seen.append(e)
    assert not any(isinstance(e, CardObserved) for e in seen)
    rt = adapter.runtime["a"]
    assert rt["state"] == "error" and "blank" in rt["last_error"] and rt["blank_frames"] >= 1


def test_frame_is_blank():
    assert frame_is_blank(np.zeros((90, 160, 3), np.uint8))
    assert frame_is_blank(np.full((90, 160, 3), 200, np.uint8))  # uniform fill
    rng = np.random.default_rng(0)
    assert not frame_is_blank(rng.integers(0, 255, (90, 160, 3), dtype=np.uint8))
    assert frame_is_blank(np.zeros((0, 0, 3), np.uint8))


async def test_grab_errors_lose_the_connection_and_reconnect_without_a_wrong_valid(tmp_path):
    """Grab failures mid-shoe -> ConnectionLost (count invalid) -> reconnect; the next shoe is valid again."""
    s1 = _session(31, (2, 5), n_rounds=3, shoe_change_after=1)
    s2 = _session(32, (3, 6), n_rounds=2, shoe_change_after=None)
    banners = [(TableVisualState(cut_card=True), 4), (TableVisualState(banner="SHUFFLING"), 6),
               (TableVisualState(banner="NEW SHOE"), 6), (TableVisualState(), 3)]
    script = session_steps(s1) + banners + session_steps(s2)
    win = FakeWindow("w", 1, 0, 0, W, H, noise="clean", script=script)
    screen = SyntheticScreen({1: (W, H + 40)}, [win])
    fail_at = len(session_steps(s1)) and int(sum(n for _, n in session_steps(s1)) * 0.75)

    def hook(n):
        if n == fail_at:
            screen.fail_next = 4

    adapter = _adapter(tmp_path, HookedScreen(screen, hook), [{"id": "a", "name": "A", "region": list(win.content_region),
                                                                "profile": "synthetic-demo"}])
    reg = ProviderRegistry()
    reg.register(adapter)
    m = TableManager(_settings(tmp_path), reg)
    await m.start()
    statuses = set()
    try:
        t0 = time.monotonic()
        while win.frame_index < win.script_frames + 10:
            assert time.monotonic() - t0 < 240
            st = m.tables["desktop-a"]
            statuses.add(st.tracker.snapshot().status.value)
            await asyncio.sleep(0.05)
        st = m.tables["desktop-a"]
        assert st.reconnect_attempts >= 1
        assert "invalid" in statuses
        snap = st.tracker.snapshot()
        # the shoe after the outage is fully observed: valid and exact
        assert snap.status is CountStatus.VALID, snap.issues
        assert snap.running_count == float(hilo_running_count(s2.exposed_ranks()))
        assert st.connection == "connected"
    finally:
        await m.stop()


async def test_desktop_frame_source_failures_and_region_checks():
    img = np.random.default_rng(1).integers(0, 255, (400, 600, 3), dtype=np.uint8)
    fails = {"n": 0}

    def fail():
        fails["n"] += 1
        return OSError("boom")

    src = DesktopFrameSource(ImageGrabber({1: img}, fail=fail), 1, (0, 0, 300, 200), fps=500,
                             max_consecutive_failures=3)
    with pytest.raises(DesktopCaptureError, match="3 in a row"):
        async for _ in src.frames():
            pass
    # a region that is not completely inside the monitor never yields a partial frame
    src = DesktopFrameSource(ImageGrabber({1: img}), 1, (400, 300, 300, 200), fps=500, max_consecutive_failures=2)
    with pytest.raises(DesktopCaptureError):
        async for _ in src.frames():
            pass
    with pytest.raises(ValueError):
        DesktopFrameSource(ImageGrabber({1: img}), 1, (0, 0, 50, 50))
    src = DesktopFrameSource(ImageGrabber({1: img}), 1, (10, 20, 300, 200), fps=500)
    got = [f async for f in src.frames(max_frames=3)]
    assert len(got) == 3 and got[0][1].shape == (200, 300, 3) and got[0][2] is False
    assert np.array_equal(got[0][1], img[20:220, 10:310])
    assert parse_region("1, 2,300,400") == (1, 2, 300, 400)
    with pytest.raises(ValueError):
        parse_region("1,2,3")
    mon = MonitorInfo(1, 0, 0, 1920, 1080)
    assert region_inside((0, 0, 1920, 1080), mon) and not region_inside((1, 0, 1920, 1080), mon)


def test_mss_grabber_with_a_stub_mss_hidpi(monkeypatch):
    """The real-screen grabber (no display here: a stub ``mss`` module): offsets, BGRA->BGR, HiDPI scale."""
    calls = []

    class Shot:
        def __init__(self, w, h):
            a = np.zeros((h, w, 4), np.uint8)
            a[..., 0], a[..., 1], a[..., 2], a[..., 3] = 10, 20, 30, 255
            self._a = a

        def __array__(self, dtype=None, copy=None):
            return self._a

    class Sct:
        monitors = [{"left": 0, "top": 0, "width": 3000, "height": 1000},
                    {"left": 0, "top": 0, "width": 1440, "height": 900},
                    {"left": 1440, "top": 0, "width": 1560, "height": 1000}]

        def grab(self, mon):
            calls.append(mon)
            return Shot(mon["width"] * 2, mon["height"] * 2)  # Retina: 2 pixels per point

        def close(self):
            pass

    stub = types.ModuleType("mss")
    stub.mss = lambda: Sct()
    stub.__version__ = "stub"
    monkeypatch.setitem(sys.modules, "mss", stub)
    g = desktop_source.MssGrabber()
    mons = g.monitors()
    assert [m.index for m in mons] == [1, 2] and mons[1].left == 1440
    img = g.grab(2, (100, 50, 400, 300))
    assert calls[-1] == {"left": 1540, "top": 50, "width": 400, "height": 300}
    assert img.shape == (600, 800, 3) and tuple(img[0, 0]) == (10, 20, 30)
    assert g.monitors()[1].pixel_scale == 2.0
    with pytest.raises(DesktopCaptureError):
        g.grab(2, (1500, 0, 400, 300))  # off the monitor
    with pytest.raises(DesktopCaptureError):
        g.grab(5, (0, 0, 400, 300))
    g.close()


def test_mss_missing_is_reported(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "mss", None)
    with pytest.raises(DesktopUnavailable, match="mss"):
        desktop_source.MssGrabber()
    a = DesktopAdapter(config_path=tmp_path / "x.json", authorized=True)
    assert not a.enabled and "bjradar[desktop]" in a.blocker


# ============================================================================ uncalibrated profiles
async def test_uncalibrated_profile_never_recommends_or_alerts(tmp_path):
    img = np.random.default_rng(2).integers(0, 255, (900, 1600, 3), dtype=np.uint8)
    adapter = _adapter(tmp_path, ImageGrabber({1: img}), [{"id": "p", "name": "P", "region": [0, 0, 1280, 720],
                                                           "profile": "pragmatic-UNCALIBRATED"}])
    (desc,) = await adapter.discover()
    assert desc.uncalibrated and desc.profile == "pragmatic-UNCALIBRATED" and not desc.rules.rules_confirmed
    assert any("UNCALIBRATED" in n for n in desc.notes)
    # the same table with confirmed rules and a strongly positive VALID count is still grey because of
    # the uncalibrated profile (calibrated twin: green)
    rules = TableRules(decks=1, shuffle_method=ShuffleMethod.SHOE, rules_confirmed=True)
    tr = ShoeTracker("x", rules, joined_at_shoe_start=True)
    rid = "r1"
    tr.apply(RoundStarted(table_id="x", ts=1.0, round_id=rid, source=EventSource.VISION))
    for i, r in enumerate(["2", "3", "4", "5", "6", "2", "3", "4", "5", "6", "2", "3", "4", "5"]):
        tr.apply(CardObserved(table_id="x", ts=1.0 + i, round_id=rid, seat=1 + i % 7, hand=0, position=i // 7,
                              rank=r, source=EventSource.VISION))
    tr.apply(RoundEnded(table_id="x", ts=30.0, round_id=rid, source=EventSource.VISION))
    snap = tr.snapshot()
    assert snap.status is CountStatus.VALID and snap.true_count > 5
    cal = desc.model_copy(update={"rules": rules, "uncalibrated": False, "min_bet": 1, "max_bet": 10000})
    unc = cal.model_copy(update={"uncalibrated": True})
    betting = BettingConfig(min_confidence=0.0)
    est_c, wag_c = evaluate_table(cal, tr, snap, stale=False, connected=True, betting=betting)
    est_u, wag_u = evaluate_table(unc, tr, snap, stale=False, connected=True, betting=betting)
    assert est_c.classification in ("green", "yellow") and est_c.mean > 0
    assert est_u.classification == "grey" and not est_u.recommendable and wag_u.amount == 0
    assert UNCALIBRATED_BLOCKER in est_u.blockers
    # alerts: an uncalibrated row never alerts (opportunity, new shoe, invalid count, disconnect)
    eng = AlertEngine(AlertConfig(include_simulated=True, require_green=False, true_count_threshold=1.0,
                                  advantage_threshold=0.0001), {})
    row = {"table_id": "desktop-p", "table_name": "P", "is_simulated": False, "uncalibrated": True,
           "condition": "green", "count": snap.to_dict(),
           "advantage": {**est_c.model_dump(mode="json"), "classification": "green"}, "wager": {"amount": 5}}
    assert eng.evaluate_row(row) == []
    assert eng.on_notice(row, "new_shoe") == [] and eng.on_notice(row, "count_invalidated") == []
    assert eng.on_connection(row, "connected", "reconnecting") == []
    assert eng.evaluate_row({**row, "uncalibrated": False}) != []  # the same row, calibrated, would alert
    assert eng.on_notice({**row, "uncalibrated": False}, "count_invalidated") != []


# ============================================================================ configuration
def test_table_config_validation(tmp_path):
    ok = {"id": "t1", "name": "T", "monitor": 1, "region": [0, 0, 1200, 675], "profile": "synthetic-demo"}
    DesktopTableConfig.model_validate(ok)
    for bad in ({"id": "bad id"}, {"id": ""}, {"region": [0, 0, 100, 50]}, {"region": [-1, 0, 1200, 675]},
                {"region": [0, 0, 1200]}, {"name": ""}, {"monitor": 0}, {"extra": 1}):
        with pytest.raises(Exception):
            DesktopTableConfig.model_validate({**ok, **bad})
    g = ImageGrabber({1: np.zeros((1080, 1920, 3), np.uint8), 2: np.zeros((900, 1600, 3), np.uint8)})
    a = _adapter(tmp_path, g, [])
    T = DesktopTableConfig.model_validate
    errs, warns = a.validate([T(ok), T({**ok, "id": "t2", "monitor": 2, "region": [0, 0, 1600, 900]})])
    assert errs == [] and warns == []
    errs, _ = a.validate([T(ok), T(ok)])
    assert any("duplicate" in e for e in errs)
    errs, _ = a.validate([T({**ok, "profile": "nope"})])
    assert any("unknown profile" in e for e in errs)
    errs, _ = a.validate([T({**ok, "region": [800, 500, 1200, 675]})])
    assert any("not completely inside monitor 1" in e for e in errs)
    errs, _ = a.validate([T({**ok, "monitor": 3})])
    assert any("monitor 3 not found" in e for e in errs)
    errs, warns = a.validate([T({**ok, "region": [0, 0, 800, 450]})])
    assert errs == [] and any("1200" in w for w in warns)
    a.max_tables = 1
    errs, _ = a.validate([T(ok), T({**ok, "id": "t2"})])
    assert any("at most 1" in e for e in errs)
    # files
    p = tmp_path / "cfg.json"
    save_desktop_config(p, [T(ok)])
    assert json.loads(p.read_text())["tables"][0]["id"] == "t1"
    assert [t.id for t in load_desktop_config(p)] == ["t1"]
    p.write_text(json.dumps({"tables": [ok, ok]}))
    with pytest.raises(ValueError):
        load_desktop_config(p)
    broken = DesktopAdapter(config_path=p, authorized=True, grabber=g)
    assert broken.config_error and broken.tables == {}
    assert load_desktop_config(tmp_path / "missing.json") == []


def test_profiles(tmp_path):
    keys = {p["key"]: p for p in list_profiles(tmp_path)}
    assert keys["synthetic-demo"]["calibrated"] is True and keys["synthetic-demo"]["rules_confirmed"] is True
    assert keys["pragmatic-UNCALIBRATED"]["calibrated"] is False
    assert keys["pragmatic-UNCALIBRATED"]["rules_confirmed"] is False
    # a user profile shadows nothing it does not name, is found first, and a broken one is listed with an error
    user = tmp_path / "mine"
    user.mkdir()
    src = resolve_profile("synthetic-demo").path
    for f in ("layout.json", "rules.json"):
        (user / f).write_text((src / f).read_text())
    (user / "profile.json").write_text(json.dumps({"name": "Mine", "calibrated": False, "notes": "x"}))
    (tmp_path / "broken").mkdir()
    (tmp_path / "broken" / "profile.json").write_text("{")
    keys = {p["key"]: p for p in list_profiles(tmp_path)}
    assert keys["mine"]["name"] == "Mine" and "error" in keys["broken"]
    assert resolve_profile("mine", tmp_path).calibrated is False
    assert resolve_profile(str(user)).name == "Mine"
    with pytest.raises(ProfileError):
        resolve_profile("broken", tmp_path)
    with pytest.raises(ProfileError):
        resolve_profile("../etc", tmp_path)


async def test_runtime_add_remove_edit_without_touching_other_tables(tmp_path):
    screen, _ = _three_table_screen()
    wins = screen.windows
    t = [{"id": f"t{i}", "name": f"T{i}", "monitor": 1, "region": list(w.content_region), "profile": "synthetic-demo"}
         for i, w in enumerate(wins)]
    adapter = _adapter(tmp_path, screen, t[:2], fps=20.0)
    reg = ProviderRegistry()
    reg.register(adapter)
    m = TableManager(_settings(tmp_path), reg)
    await m.start()
    try:
        assert set(m.tables) == {"desktop-t0", "desktop-t1"}
        keep = m.tables["desktop-t0"]
        T = DesktopTableConfig.model_validate
        diff = await adapter.apply_tables([T(t[0]), T({**t[1], "name": "renamed"}), T(t[2])], m)
        assert diff == {"added": ["t2"], "removed": [], "restarted": [], "renamed": ["t1"]}
        assert m.tables["desktop-t0"] is keep and m.tables["desktop-t1"].descriptor.table_name == "renamed"
        task1 = m.tables["desktop-t1"].task
        diff = await adapter.apply_tables([T(t[0]), T({**t[1], "region": [10, 10, 1200, 675]}),
                                           T({**t[2], "enabled": False})], m)
        assert diff["restarted"] == ["t1"] and diff["removed"] == ["t2"]
        assert m.tables["desktop-t0"] is keep and not keep.task.done()
        assert m.tables["desktop-t1"].task is not task1 and task1.done()
        assert "desktop-t2" not in m.tables
        diff = await adapter.apply_tables([T(t[0])], m)
        assert diff["removed"] == ["t1"] and set(m.tables) == {"desktop-t0"} and m.tables["desktop-t0"] is keep
        assert [c.id for c in load_desktop_config(adapter.config_path)] == ["t0"]
    finally:
        await m.stop()


# ============================================================================ API
@pytest.fixture
def fake_client(tmp_path):
    app = create_app(_settings(tmp_path, desktop_fake="synthetic", desktop_fps=2.0))
    with TestClient(app, client=LOCAL, base_url=BASE) as c:
        yield c


def test_api_status_profiles_snapshot_tables_preview(fake_client):
    c = fake_client
    st = c.get("/api/desktop/status").json()
    assert st["provider_enabled"] and st["available"] and st["authorized"] and st["fake"] == "synthetic"
    assert st["simulated"] is True and [m["index"] for m in st["monitors"]] == [1, 2]
    assert st["mss_installed"] in (True, False) and st["recommended_max_tables"] >= 1
    profs = {p["key"]: p for p in c.get("/api/desktop/profiles").json()}
    assert {"synthetic-demo", "pragmatic-UNCALIBRATED"} <= set(profs)
    snap = c.post("/api/desktop/snapshot", json={"monitor": 1, "max_width": 1280}, headers=JSON).json()
    assert snap["image"].startswith("data:image/jpeg;base64,") and snap["image_width"] == 1280
    assert snap["scale"] == pytest.approx(snap["monitor_width"] / 1280) and snap["simulated"] is True
    assert c.post("/api/desktop/snapshot", json={"monitor": 9}, headers=JSON).status_code == 404
    assert c.post("/api/desktop/snapshot", json={"monitor": 1, "max_width": 10}, headers=JSON).status_code == 422
    fw = snap["fake_windows"]
    tables = [{"id": "a", "name": "A", "monitor": fw[0]["monitor"], "region": fw[0]["region"], "profile": "synthetic-demo"},
              {"id": "b", "name": "B", "monitor": fw[1]["monitor"], "region": fw[1]["region"],
               "profile": "pragmatic-UNCALIBRATED"}]
    # validation errors
    r = c.put("/api/desktop/tables", json={"tables": [tables[0], tables[0]]}, headers=JSON)
    assert r.status_code == 422 and "duplicate" in json.dumps(r.json())
    r = c.put("/api/desktop/tables", json={"tables": [{**tables[0], "region": [2000, 1000, 1200, 675]}]}, headers=JSON)
    assert r.status_code == 422 and "not completely inside" in json.dumps(r.json())
    r = c.put("/api/desktop/tables", json={"tables": [{**tables[0], "profile": "missing"}]}, headers=JSON)
    assert r.status_code == 422
    r = c.put("/api/desktop/tables", json={"tables": [{**tables[0], "region": [0, 0, 10, 10]}]}, headers=JSON)
    assert r.status_code == 422
    assert c.put("/api/desktop/tables", json={"tables": "x"}, headers=JSON).status_code == 422
    r = c.put("/api/desktop/tables", json={"tables": tables}, headers=JSON)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["applied"]["added"] == ["a", "b"]
    view = {t["id"]: t for t in c.get("/api/desktop/tables").json()["tables"]}
    assert view["a"]["calibrated"] is True and view["b"]["calibrated"] is False and view["a"]["monitoring"]
    rows = {row["table_id"]: row for row in c.get("/api/tables").json()}
    assert rows["desktop-a"]["is_simulated"] is True and rows["desktop-a"]["source"] == "vision"
    assert rows["desktop-b"]["uncalibrated"] is True and rows["desktop-b"]["condition"] == "grey"
    # no advantage figure at all for an uncalibrated recogniser (review F3), only the grey reason
    assert rows["desktop-b"]["advantage"] is None and "UNCALIBRATED" in rows["desktop-b"]["condition_reason"]
    assert rows["desktop-a"]["advantage"] is not None
    detail_b = c.get("/api/tables/desktop-b").json()
    assert detail_b["advantage"] is None
    assert all(h.get("advantage") is None for h in detail_b["history"])
    assert rows["desktop-b"]["wager"]["amount"] == 0
    assert c.get("/api/health").json()["data_mode"] == "simulated"
    pv = c.post("/api/desktop/tables/a/preview", json={}, headers=JSON).json()
    assert pv["image"].startswith("data:image/jpeg;base64,") and pv["frame_width"] == fw[0]["region"][2]
    assert pv["calibrated"] is True and pv["blank"] is False and isinstance(pv["detections"], list)
    # preview of an unsaved rectangle (override) and of an unknown id
    pv2 = c.post("/api/desktop/tables/new/preview", json={"monitor": 1, "region": fw[2]["region"],
                                                          "profile": "synthetic-demo"}, headers=JSON)
    assert pv2.status_code == 200 and pv2.json()["region"] == fw[2]["region"]
    assert c.post("/api/desktop/tables/zzz/preview", json={}, headers=JSON).status_code == 404
    assert c.post("/api/desktop/tables/new/preview", json={"region": [5000, 0, 1200, 675], "profile": "synthetic-demo"},
                  headers=JSON).status_code == 422
    # remove one at run time
    r = c.put("/api/desktop/tables", json={"tables": tables[:1]}, headers=JSON)
    assert r.json()["applied"]["removed"] == ["b"]
    assert {row["table_id"] for row in c.get("/api/tables").json()} == {"desktop-a"}


def test_providers_list_reports_the_desktop_provider_status_as_a_string(fake_client):
    """Regression: DesktopAdapter's capture status must not shadow ProviderAdapter.status() (the
    providers page rendered the whole status object and crashed)."""
    provs = {p["key"]: p for p in fake_client.get("/api/providers").json()}
    assert provs["desktop"]["status"] == "active" and provs["desktop"]["simulated"] is True


def test_api_csrf_and_locality(fake_client, tmp_path):
    c = fake_client
    # CSRF guard: JSON content type and same origin are required for every unsafe request
    assert c.post("/api/desktop/snapshot", content=b'{"monitor": 1}').status_code == 415
    assert c.post("/api/desktop/snapshot", json={"monitor": 1},
                  headers={**JSON, "Origin": "https://evil.example"}).status_code == 403
    assert c.put("/api/desktop/tables", json={"tables": []},
                 headers={**JSON, "Origin": "https://evil.example"}).status_code == 403
    assert c.post("/api/desktop/tables/a/preview", content=b"{}").status_code == 415
    # screen images are only served to this computer
    app = c.app
    with TestClient(app, client=("192.168.1.20", 4000), base_url="http://192.168.1.5:8000") as remote:
        assert remote.post("/api/desktop/snapshot", json={"monitor": 1}, headers=JSON).status_code == 403
        assert remote.get("/api/desktop/status").status_code == 200


def test_api_refuses_foreign_host_names_dns_rebinding(fake_client):
    """Regression (review DESK-2 / F1): a page on attacker.example whose DNS name resolves to 127.0.0.1 sends
    same-origin requests (Origin == Host) from loopback. A foreign Host name is refused on every desktop endpoint."""
    c = fake_client
    evil = {"Host": "rebind.attacker.example:8000", "Origin": "http://rebind.attacker.example:8000"}
    r = c.post("/api/desktop/snapshot", json={"monitor": 1}, headers={**JSON, **evil})
    assert r.status_code == 403 and "Host" in r.json()["detail"]
    fw = c.get("/api/desktop/status").json()["fake_windows"][0]
    t = {"id": "x", "name": "X", "monitor": fw["monitor"], "region": fw["region"], "profile": "synthetic-demo"}
    assert c.put("/api/desktop/tables", json={"tables": [t]}, headers={**JSON, **evil}).status_code == 403
    assert c.post("/api/desktop/tables/x/preview", json={}, headers={**JSON, **evil}).status_code == 403
    assert c.get("/api/desktop/status", headers={"Host": "rebind.attacker.example:8000"}).status_code == 403
    assert c.get("/api/desktop/tables", headers={"Host": "rebind.attacker.example"}).status_code == 403
    # this computer's own names still work (with or without port; IPv6 literal)
    for host in ("localhost:8000", "127.0.0.1:8000", "[::1]:8000", "app.localhost"):
        assert c.get("/api/desktop/status", headers={"Host": host}).status_code == 200, host
    ok = c.post("/api/desktop/snapshot", json={"monitor": 1, "max_width": 400},
                headers={**JSON, "Host": "localhost:8000", "Origin": "http://localhost:8000"})
    assert ok.status_code == 200
    assert c.get("/api/health", headers={"Host": "rebind.attacker.example"}).status_code == 200  # rest unchanged


def test_host_trusted_helper():
    from bjradar.api.app import host_name, host_trusted

    assert host_name("[::1]:8000") == "::1" and host_name("LocalHost:80") == "localhost" and host_name("a.b.") == "a.b"
    assert host_trusted("127.0.0.1:8000") and host_trusted("192.168.1.5") and host_trusted("localhost")
    assert not host_trusted("") and not host_trusted("evil.example") and not host_trusted("localhost.evil.example")
    assert host_trusted("mybox.lan:8000", ["mybox.lan"]) and not host_trusted("other.lan", ["mybox.lan", "0.0.0.0"])
    assert Settings(allowed_hosts="a.lan, b.lan").allowed_hosts == ["a.lan", "b.lan"]


def test_api_table_changes_are_local_and_profiles_by_name_only(fake_client, tmp_path):
    """Regression (review DESK-5): remote clients could rewrite the watched regions, and any directory on disk
    (with its own profile.json claiming calibrated) could be used as a profile over the API."""
    c = fake_client
    fw = c.get("/api/desktop/status").json()["fake_windows"]
    t = {"id": "x", "name": "X", "monitor": fw[0]["monitor"], "region": fw[0]["region"], "profile": "synthetic-demo"}
    with TestClient(c.app, client=("192.168.1.20", 4000), base_url="http://192.168.1.5:8000") as remote:
        r = remote.put("/api/desktop/tables", json={"tables": [t]}, headers=JSON)
        assert r.status_code == 403 and "this computer" in r.json()["detail"]
        assert remote.get("/api/desktop/tables").status_code == 200
    import shutil

    from bjradar.recognition.profiles import builtin_profiles_dir

    copy = tmp_path / "elsewhere" / "myprof"
    shutil.copytree(builtin_profiles_dir() / "synthetic-demo", copy)
    r = c.put("/api/desktop/tables", json={"tables": [{**t, "profile": str(copy)}]}, headers=JSON)
    assert r.status_code == 422 and "not a path" in json.dumps(r.json())
    r = c.post("/api/desktop/tables/new/preview", json={"monitor": 1, "region": fw[0]["region"], "profile": str(copy)},
               headers=JSON)
    assert r.status_code == 422
    assert c.put("/api/desktop/tables", json={"tables": [t]}, headers=JSON).status_code == 200


def test_validation_rejects_the_same_window_marked_twice(fake_client):
    """Regression (review DESK-3): two regions over the same window became two VALID rows with the same count."""
    c = fake_client
    fw = c.get("/api/desktop/status").json()["fake_windows"]
    x, y, w, h = fw[0]["region"]
    a = {"id": "a", "name": "A", "monitor": fw[0]["monitor"], "region": [x, y, w, h], "profile": "synthetic-demo"}
    b = {**a, "id": "b", "name": "A again", "region": [x + 2, y + 1, w - 2, h - 2]}
    r = c.put("/api/desktop/tables", json={"tables": [a, b]}, headers=JSON)
    assert r.status_code == 422 and "overlap" in json.dumps(r.json())
    # disabled duplicates are allowed (only one is watched); a small overlap is a warning
    assert c.put("/api/desktop/tables", json={"tables": [a, {**b, "enabled": False}]}, headers=JSON).status_code == 200
    c2 = {**a, "id": "c", "name": "C", "region": [x + w - 100, y, w, h]}
    mon_w = c.get("/api/desktop/status").json()["monitors"][0]["width"]
    if x + w - 100 + w <= mon_w:
        r = c.put("/api/desktop/tables", json={"tables": [a, c2]}, headers=JSON)
        assert r.status_code == 200 and any("overlap" in wtxt for wtxt in r.json()["warnings"])


def test_region_overlap():
    from bjradar.providers.desktop import region_overlap

    assert region_overlap([0, 0, 100, 100], [200, 0, 100, 100]) == 0.0
    assert region_overlap([0, 0, 100, 100], [100, 0, 100, 100]) == 0.0  # touching edges
    assert region_overlap([0, 0, 100, 100], [10, 10, 50, 50]) == 1.0  # one inside the other
    assert region_overlap([0, 0, 100, 100], [50, 0, 100, 100]) == pytest.approx(0.5)


def test_api_refuses_capture_without_authorization(tmp_path):
    app = create_app(_settings(tmp_path, desktop_authorized=False, desktop_fake="synthetic"))
    with TestClient(app, client=LOCAL, base_url=BASE) as c:
        st = c.get("/api/desktop/status").json()
        assert st["provider_enabled"] is False and st["authorized"] is False and st["monitors"] == []
        assert "BJR_DESKTOP_AUTHORIZED" in st["blocker"]
        r = c.post("/api/desktop/snapshot", json={"monitor": 1}, headers=JSON)
        assert r.status_code == 403 and "BJR_DESKTOP_AUTHORIZED" in r.json()["detail"]
        assert c.post("/api/desktop/tables/a/preview", json={"monitor": 1, "region": [0, 0, 1200, 675],
                                                             "profile": "synthetic-demo"}, headers=JSON).status_code == 403
        assert c.put("/api/desktop/tables", json={"tables": []}, headers=JSON).status_code == 403
        assert c.get("/api/desktop/tables").status_code == 200
        provs = {p["key"]: p for p in c.get("/api/providers").json()}
        assert provs["desktop"]["enabled"] is False and provs["desktop"]["status"] == "disabled"


def test_desktop_not_in_enabled_providers_is_disabled(tmp_path):
    app = create_app(_settings(tmp_path, providers_enabled=["simulated"], sim_tables=1, desktop_fake="synthetic"))
    with TestClient(app, client=LOCAL, base_url=BASE) as c:
        st = c.get("/api/desktop/status").json()
        assert st["provider_enabled"] is False and "BJR_PROVIDERS_ENABLED" in st["blocker"]
        assert c.post("/api/desktop/snapshot", json={"monitor": 1}, headers=JSON).status_code == 403


def test_desktop_fake_setting_parses():
    assert Settings(desktop_fake="none").desktop_fake is None
    assert Settings(desktop_fake="SYNTHETIC").desktop_fake == "synthetic"
    with pytest.raises(Exception):
        Settings(desktop_fake="real")
    assert Settings().desktop_fake is None and Settings().desktop_authorized is False


# ============================================================================ recorder
def test_record_screen_with_a_fake_grabber(tmp_path):
    s = _session(5, (2, 4), n_rounds=1, shoe_change_after=None)
    win = FakeWindow("w", 1, 0, 0, 640, 360, noise="clean", script=session_steps(s))
    screen = SyntheticScreen({1: (700, 420)}, [win])
    logs: list[str] = []
    out = tmp_path / "rec"
    meta = record_screen(screen, 1, win.content_region, out, fps=200.0, max_frames=12, log=logs.append,
                         image_format="png")
    # a recording of the fake screen is synthetic data (review DESK-6), never a real screen recording
    assert meta["frames"] == 12 and meta["source"] == "fake-screen" and meta["simulated"] is True
    assert meta["capture_backend"] == "fake-synthetic" and meta["region"] == list(win.content_region)
    assert meta["frame_size"] == [640, 360] and meta["capture_errors"] == 0
    assert any("on disk" in m for m in logs)
    m2, frames = read_frame_dir(out)
    assert m2["frames"] == 12 and len(frames) == 12
    img = cv2.imread(str(out / frames[3]["file"]))
    assert img.shape == (360, 640, 3)
    assert frames[1]["ts"] >= frames[0]["ts"]
    with pytest.raises(FileExistsError):
        record_screen(screen, 1, win.content_region, out, fps=200.0, max_frames=1, log=logs.append)
    # failing grabs are gaps, counted in the meta; a run of failures stops the recording
    screen.fail_next = 2
    meta = record_screen(screen, 1, win.content_region, tmp_path / "rec2", fps=200.0, max_frames=4,
                         log=logs.append, image_format="jpg")
    assert meta["frames"] == 4 and meta["capture_errors"] == 2 and meta["image_format"] == "jpg"
    screen.fail_next = 100
    meta = record_screen(screen, 1, win.content_region, tmp_path / "rec3", fps=500.0, max_frames=4,
                         log=logs.append, max_consecutive_failures=3)
    assert meta["frames"] == 0 and meta["capture_errors"] == 3


def test_record_screen_of_a_real_backend_is_labelled_screen(tmp_path):
    img = np.random.default_rng(2).integers(0, 255, (400, 600, 3), dtype=np.uint8)

    class RealLike(ImageGrabber):
        kind = "mss"

    meta = record_screen(RealLike({1: img}), 1, (0, 0, 300, 200), tmp_path / "r", fps=500.0, max_frames=2,
                         log=lambda m: None)
    assert meta["source"] == "screen" and meta["simulated"] is False


def test_evaluator_marks_a_fake_screen_recording_synthetic(tmp_path):
    s = _session(5, (2, 4), n_rounds=1, shoe_change_after=None)
    win = FakeWindow("w", 1, 0, 0, W, H, noise="clean", script=session_steps(s))
    screen = SyntheticScreen({1: (W + 20, H + 60)}, [win])
    out = tmp_path / "rec"
    record_screen(screen, 1, win.content_region, out, fps=500.0, max_frames=3, log=lambda m: None, image_format="jpg")
    rep = evaluate_recording(out, resolve_profile("synthetic-demo"), use_tesseract=False)
    assert "SYNTHETIC" in format_report(rep).splitlines()[0]
    # older recordings without the flag: the fake capture backend alone marks them
    rep["meta"] = {"source": "screen", "capture_backend": "fake-synthetic"}
    assert "SYNTHETIC" in format_report(rep).splitlines()[0]


def test_from_video_round_trip(tmp_path):
    s = _session(9, (3,), n_rounds=1, shoe_change_after=None)
    win = FakeWindow("w", 1, 0, 0, 640, 360, noise="clean", script=session_steps(s))
    frames = [win.render(i) for i in range(20)]
    video = tmp_path / "screen.mp4"
    vw = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (640, 360))
    if not vw.isOpened():
        pytest.skip("mp4v codec not available in this OpenCV build")
    for f in frames:
        vw.write(f)
    vw.release()
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened() or not cap.read()[0]:
        pytest.skip("this OpenCV build cannot read back mp4 files")
    cap.release()
    out = tmp_path / "conv"
    meta = convert_video(video, out, fps=5.0, log=lambda m: None)
    assert meta["source"] == "video" and meta["video_fps"] == pytest.approx(10.0, abs=0.01)
    assert meta["frames"] == 10  # 2 s of video sampled at 5 fps
    _, idx = read_frame_dir(out)
    assert [r["video_frame"] for r in idx] == list(range(0, 20, 2))
    assert [r["ts"] for r in idx] == pytest.approx([i * 0.2 for i in range(10)])
    got = cv2.imread(str(out / idx[3]["file"]))
    assert got.shape == (360, 640, 3)
    assert float(np.abs(got.astype(int) - frames[6].astype(int)).mean()) < 6.0  # lossy codec, same picture
    meta = convert_video(video, tmp_path / "crop", fps=10.0, crop=(10, 20, 320, 180), start_s=1.0, log=lambda m: None)
    assert meta["frames"] == 10 and meta["frame_size"] == [320, 180]
    with pytest.raises(FileNotFoundError):
        convert_video(tmp_path / "nope.mp4", tmp_path / "x", log=lambda m: None)
    # a crop partly outside the picture is refused, never silently clipped (review DESK-7)
    with pytest.raises(ValueError, match="not completely inside"):
        convert_video(video, tmp_path / "crop2", fps=5.0, crop=(500, 300, 400, 200), log=lambda m: None)
    assert not (tmp_path / "crop2").exists()
    from bjradar.cli import main

    assert main(["record-screen", "--from-video", str(video), "--crop", "500,300,400,200",
                 "--out", str(tmp_path / "crop3")]) == 2


def test_record_screen_cli_fake_and_list_monitors(tmp_path, capsys):
    from bjradar.cli import main

    assert main(["record-screen", "--fake", "--list-monitors"]) == 0
    mons = json.loads(capsys.readouterr().out)
    assert [m["index"] for m in mons] == [1, 2]
    out = tmp_path / "cli-rec"
    assert main(["record-screen", "--fake", "--monitor", "1", "--region", "40,68,1200,675", "--minutes", "0.02",
                 "--fps", "4", "--format", "jpg", "--out", str(out)]) == 0
    meta = json.loads((out / "meta.json").read_text())
    assert meta["frames"] >= 3 and meta["region"] == [40, 68, 1200, 675]
    assert main(["record-screen", "--fake", "--region", "2500,0,1200,675", "--out", str(tmp_path / "bad")]) == 2


# ============================================================================ evaluator
@pytest.fixture(scope="module")
def synthetic_recording(tmp_path_factory):
    d = tmp_path_factory.mktemp("synrec") / "rec"
    render_synthetic_recording(d, seed=3, n_rounds=3, seats=(1, 3, 5), noise="clean", shoe_change_after=1,
                               width=W, height=H)
    return d


def test_evaluator_on_a_synthetic_recording_is_exact(synthetic_recording, tmp_path):
    d = synthetic_recording
    meta, frames = read_frame_dir(d)
    assert meta["source"] == "synthetic" and meta["simulated"] is True and len(frames) == meta["frames"]
    truth = load_truth(d / "truth.jsonl")
    rep = evaluate_recording(d, resolve_profile("synthetic-demo"), truth=truth, overlays=3,
                             overlay_dir=tmp_path / "ov", use_tesseract=False)
    acc = rep["accuracy"]
    assert acc["card_accuracy"] == 1.0, acc
    assert acc["cards_missed"] == 0 and acc["cards_wrong"] == 0 and acc["valid_and_wrong"] == 0
    assert acc["rounds_exact"] == acc["rounds_truth"] == rep["rounds_detected"] == 3
    assert acc["final_count_valid_and_wrong"] is False
    assert rep["final"]["status"] == "valid"
    assert rep["final"]["running_count"] == acc["expected_final_running_count"]
    assert [t["status"] for t in rep["status_timeline"]] == ["incomplete", "valid"]
    kinds = {e["kind"] for e in rep["events"]}
    assert "shuffle_evidence" in kinds and "notice:new_shoe" in kinds
    assert len(rep["overlays"]) == 3 and all(Path(p).is_file() for p in rep["overlays"])
    for key in ("rounds", "status_timeline", "events", "final", "frames_processed", "ms_per_frame"):
        assert key in rep
    assert set(acc) >= {"rounds_truth", "rounds_detected", "rounds_exact", "cards_truth", "cards_correct",
                        "cards_missed", "cards_wrong", "valid_and_wrong", "valid_and_wrong_rounds", "card_accuracy"}
    text = format_report(rep)
    assert "Accuracy against truth" in text and "VALID-and-wrong rounds: 0" in text and "SYNTHETIC" in text

    # rank-only truth (as a user would write it from a video) is scored the same
    plain = tmp_path / "plain.jsonl"
    plain.write_text("".join(json.dumps({**t, "cards": [c["rank"] for c in t["cards"] if c["rank"]]}) + "\n"
                             for t in truth))
    rep2 = evaluate_recording(d, resolve_profile("synthetic-demo"), truth=load_truth(plain), use_tesseract=False)
    assert rep2["accuracy"]["card_accuracy"] == 1.0 and rep2["accuracy"]["valid_and_wrong"] == 0

    # a truth card that differs from the read is a wrong read, and its VALID round is VALID-and-wrong
    bad = [dict(t) for t in truth]
    last = bad[-1]
    cards = [dict(c) for c in last["cards"]]
    i = next(k for k, c in enumerate(cards) if c["rank"])
    cards[i]["rank"] = "A" if cards[i]["rank"] != "A" else "2"
    bad[-1] = {**last, "cards": cards}
    rep3 = evaluate_recording(d, resolve_profile("synthetic-demo"), truth=bad, use_tesseract=False)
    a3 = rep3["accuracy"]
    assert a3["cards_missed"] == 0 and a3["cards_wrong"] == 1 and a3["valid_and_wrong_rounds"] == [last["round"]]
    assert a3["cards_correct"] == acc["cards_correct"] - 1


def test_evaluator_aligns_rounds_by_content_after_an_undetected_round(synthetic_recording, tmp_path):
    """Regression (review DESK-4): truth rounds were matched to detected rounds by position, so one round the
    pipeline never saw (a freeze) turned every later, correctly read round into 'wrong' cards."""
    import shutil

    d = tmp_path / "frozen"
    shutil.copytree(synthetic_recording, d)
    base = evaluate_recording(synthetic_recording, resolve_profile("synthetic-demo"), use_tesseract=False)
    r1, r2 = base["rounds"][1], base["rounds"][2]
    # the picture freezes on the last frame before round 1 and comes back just before round 2 starts
    lines = [json.loads(x) for x in (d / "frames.jsonl").read_text().splitlines() if x.strip()]
    hold = lines[r1["start_frame"] - 1]["file"]
    for rec in lines[r1["start_frame"]:r2["start_frame"] - 1]:
        rec["file"] = hold
    (d / "frames.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
    truth = load_truth(d / "truth.jsonl")
    rep = evaluate_recording(d, resolve_profile("synthetic-demo"), truth=truth, use_tesseract=False)
    acc = rep["accuracy"]
    assert rep["rounds_detected"] == 2
    assert acc["rounds_not_detected"] == [1] and acc["round_alignment"] == {"0": 0, "2": 1}
    assert acc["cards_wrong"] == 0  # the rounds that were seen were read correctly
    n1 = sum(1 for c in truth[[t["round"] for t in truth].index(1)]["cards"] if c["rank"])
    assert acc["cards_in_rounds_not_detected"] == n1 and acc["cards_missed"] >= n1
    assert "not detected at all" in format_report(rep)


def test_score_alignment_unit():
    from bjradar.recognition.recording import _align_rounds

    def obs(*ranks):
        return {("1", 0, i): {"rank": r, "state": "counted", "confidence": 1.0} for i, r in enumerate(ranks)}

    truth = [(0, False, Counter(["T", "5"])), (1, False, Counter(["A", "A"])), (2, False, Counter(["9", "2"]))]
    # detected: rounds 0 and 2 (round 1 missing) -> aligned by content
    assert _align_rounds(truth, [0, 1], {0: obs("T", "5"), 1: obs("9", "2")}) == {0: 0, 2: 1}
    # all detected, all correct -> identity
    assert _align_rounds(truth, [0, 1, 2], {0: obs("T", "5"), 1: obs("A", "A"), 2: obs("9", "2")}) == {0: 0, 1: 1, 2: 2}
    # no content evidence (all misread) -> still in order
    assert _align_rounds(truth, [0, 1, 2], {0: obs("K"), 1: obs("K"), 2: obs("K")}) == {0: 0, 1: 1, 2: 2}
    # an extra detected round (phantom) is left unmatched
    assert _align_rounds(truth, [0, 1, 2, 3], {0: obs("T", "5"), 1: obs("Q"), 2: obs("A", "A"), 3: obs("9", "2")}) == \
        {0: 0, 1: 2, 2: 3}


def test_evaluate_recording_cli(synthetic_recording, capsys):
    from bjradar.cli import main

    assert main(["evaluate-recording", str(synthetic_recording), "--profile", "synthetic-demo", "--no-tesseract",
                 "--json"]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["accuracy"]["card_accuracy"] == 1.0
    assert main(["evaluate-recording", str(synthetic_recording), "--profile", "nope"]) == 2


# ============================================================================ read-only by construction
def test_desktop_code_has_no_input_or_automation_apis():
    root = Path(__file__).resolve().parents[1] / "bjradar"
    files = [root / "recognition" / "desktop_source.py", root / "recognition" / "desktop_fake.py",
             root / "recognition" / "recording.py", root / "recognition" / "profiles.py",
             root / "recognition" / "overlay.py", root / "providers" / "desktop.py",
             root / "recognition" / "pragmatic_synth.py", root / "recognition" / "digital_layout.py",
             root / "recognition" / "digital_reader.py", root / "recognition" / "digital_events.py",
             root / "recognition" / "digital_pipeline.py", root / "recognition" / "self_calibration.py"]
    forbidden = {"pyautogui", "pynput", "keyboard", "mouse", "playwright", "selenium", "webbrowser", "subprocess",
                 "ctypes", "win32api", "win32gui", "Quartz", "AppKit", "Xlib", "pywinauto", "requests", "httpx",
                 "urllib", "socket"}
    for f in files:
        assert f.is_file(), f
        tree = ast.parse(f.read_text())
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name.split(".")[0] for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                names = [node.module.split(".")[0]]
            assert not (set(names) & forbidden), f"{f.name} imports {set(names) & forbidden}"
