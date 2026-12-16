#!/usr/bin/env python3
"""End-to-end check of the built UI against a REAL backend (no mocks).

Starts ``uvicorn bjradar.api.app:app_from_env`` from ../backend (simulated
providers only, in-memory database, temporary data dir), which serves
``frontend/dist`` at ``/``, then drives Chromium through every page:

* the dashboard receives live rows over the WebSocket (indicator shows LIVE)
* a table detail page renders the count, EV curve and strategy chart
* the paper ledger can be enabled from the UI (hypothetical, simulated outcomes)
* a test alert is sent from the Alerts page and arrives in the live feed
* a small simulation runs to completion from the Simulator page
* analytics, settings and providers render real backend payloads
* Screen tables (FAKE synthetic screen): two regions are dragged on the snapshot, saved and
  previewed; the calibrated one becomes VALID and both appear on the dashboard labelled
  VISION / SIMULATED (and UNCALIBRATED for the placeholder profile)

Fails (exit 1) on any uncaught page error, console error or failed /api call.
Screenshots go to ``frontend/screenshots/live-*.png``.

Usage:  npm run build && python3 scripts/e2e_live.py
Env:    BJR_E2E_PORT (default 8799), PLAYWRIGHT_CHROMIUM (browser executable)
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

from playwright.sync_api import Page, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT.parent / "backend"
OUT = ROOT / "screenshots"
PORT = int(os.environ.get("BJR_E2E_PORT", "8799"))
BASE = f"http://127.0.0.1:{PORT}"
CHROMIUM_CANDIDATES = [
    os.environ.get("PLAYWRIGHT_CHROMIUM", ""),
    "/opt/pw-browsers/chromium-1243/chrome-linux64/chrome",
]


def chromium_path() -> str | None:
    for c in CHROMIUM_CANDIDATES:
        if c and Path(c).exists():
            return c
    return None


def wait_http(url: str, timeout: float = 40.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                if r.status == 200:
                    return
        except OSError:
            time.sleep(0.3)
    raise RuntimeError(f"backend did not become ready at {url}")


def screen_tables(page: Page) -> None:
    """Mark two fake windows on the snapshot by dragging, save, preview, wait for a VALID count."""
    page.goto(f"{BASE}/screen")
    page.get_by_text("FAKE SCREEN.").wait_for(timeout=10000)
    canvas = page.get_by_test_id("region-canvas")
    canvas.wait_for(timeout=20000)
    status = page.request.get(f"{BASE}/api/desktop/status").json()
    mw, mh = status["monitors"][0]["width"], status["monitors"][0]["height"]
    wins = [w for w in status["fake_windows"] if w["monitor"] == status["monitors"][0]["index"]][:2]
    for i, (win, name, profile) in enumerate(zip(wins, ("E2E fake A", "E2E fake B"), ("synthetic-demo", "pragmatic-UNCALIBRATED"))):
        canvas.scroll_into_view_if_needed()
        # the snapshot image (inside the canvas' 1px border) is what maps onto the monitor
        box = page.get_by_test_id("region-canvas-image").bounding_box()
        assert box is not None
        x, y, w, h = win["region"]
        # drag exactly over the window's corners (review F2: the border used to shift regions by ~3 screen px)
        ax, ay = box["x"] + x / mw * box["width"], box["y"] + y / mh * box["height"]
        bx, by = box["x"] + (x + w) / mw * box["width"], box["y"] + (y + h) / mh * box["height"]
        page.mouse.move(ax, ay)
        page.mouse.down()
        page.mouse.move(bx, by, steps=8)
        page.mouse.up()
        card = page.get_by_test_id(f"table-editor-{i}")
        card.wait_for(timeout=5000)
        drawn = [int(card.get_by_label(f"Region {k}").input_value()) for k in "xywh"]
        # 1 CSS px is ~1.6-3.2 screen px here: allow one CSS pixel of mouse rounding, no systematic offset
        tol = max(2, int(mw / box["width"] + 1))
        assert all(abs(a - b) <= tol for a, b in zip(drawn, (x, y, w, h))), f"dragged region {drawn} vs window {win['region']}"
        card.get_by_label("Table name").fill(name)
        for k, v in zip("xywh", (x, y, w, h)):  # exact window, as a user would type it
            card.get_by_label(f"Region {k}").fill(str(v))
        card.get_by_label("Profile").select_option(profile)
    page.get_by_role("button", name="Save & apply").click()
    page.get_by_text(re.compile("Saved: started")).wait_for(timeout=10000)
    page.get_by_test_id("table-editor-0").get_by_role("button", name="Preview").click()
    page.get_by_alt_text("Capture of E2E fake A with detections").wait_for(timeout=15000)
    a = page.get_by_test_id("table-editor-0")
    a.get_by_text("valid", exact=True).wait_for(timeout=120000)  # after the first shuffle on the fake screen
    b = page.get_by_test_id("table-editor-1")
    assert b.get_by_text("uncalibrated", exact=True).count() == 1
    page.evaluate("window.scrollTo(0, 0)")


def main() -> int:
    if not (ROOT / "dist" / "index.html").exists():
        print("frontend/dist missing: run `npm run build` first", file=sys.stderr)
        return 2
    OUT.mkdir(exist_ok=True)
    data_dir = tempfile.mkdtemp(prefix="bjr-e2e-")
    env = {
        **os.environ,
        "BJR_DATA_DIR": data_dir,
        "BJR_DATABASE_URL": "none",
        "BJR_FRONTEND_DIST": str(ROOT / "dist"),
        # desktop watcher on the FAKE synthetic screen (dev/test only; its rows are SIMULATED)
        "BJR_PROVIDERS_ENABLED": "simulated,vision_sim,desktop",
        "BJR_DESKTOP_AUTHORIZED": "true",
        "BJR_DESKTOP_FAKE": "synthetic",
        "PYTHONPATH": str(BACKEND),
    }
    server = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "bjradar.api.app:app_from_env", "--factory", "--host", "127.0.0.1", "--port", str(PORT)],
        cwd=str(BACKEND),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    problems: list[str] = []
    try:
        wait_http(f"{BASE}/api/health")
        with sync_playwright() as pw:
            exe = chromium_path()
            browser = pw.chromium.launch(**({"executable_path": exe} if exe else {}))
            ctx = browser.new_context(viewport={"width": 1600, "height": 1000})
            page = ctx.new_page()
            page.on("pageerror", lambda e: problems.append(f"pageerror: {e}"))
            page.on("console", lambda m: problems.append(f"console.{m.type}: {m.text}") if m.type == "error" else None)
            page.on(
                "response",
                lambda r: problems.append(f"HTTP {r.status} {r.request.method} {r.url}") if "/api/" in r.url and r.status >= 400 else None,
            )
            page.on("dialog", lambda d: d.accept())

            def step(name: str) -> None:
                print(f"- {name}")

            def shot(name: str) -> None:
                page.screenshot(path=str(OUT / f"live-{name}.png"))

            try:
                step("dashboard over WebSocket")
                page.goto(f"{BASE}/")
                page.get_by_role("button", name="Connection: LIVE").wait_for(timeout=15000)
                page.locator("tbody tr").first.wait_for(timeout=15000)
                rows = page.locator("tbody tr").count()
                assert rows >= 4, f"expected simulated tables on the dashboard, got {rows}"
                assert page.get_by_text("SIMULATED DATA").count() >= 1, "simulated banner missing"
                page.wait_for_timeout(2500)
                shot("dashboard")

                step("table detail")
                page.locator("tbody tr").first.press("Enter")
                page.wait_for_url("**/table/**", timeout=5000)
                page.get_by_text("Basic strategy").first.wait_for(timeout=10000)
                page.wait_for_timeout(1500)
                shot("table-detail")

                step("paper ledger enable")
                page.goto(f"{BASE}/paper")
                page.get_by_text("Ledger is").wait_for(timeout=10000)
                btn = page.get_by_role("button", name="Enable paper ledger")
                if btn.count():
                    btn.click()
                page.get_by_text("RECORDING").wait_for(timeout=5000)
                shot("paper")

                step("alerts: send test")
                page.goto(f"{BASE}/alerts")
                page.get_by_role("button", name="Send test").click()
                page.get_by_text("Test alert: channels are working.").first.wait_for(timeout=8000)
                shot("alerts")

                step("simulator: run")
                page.goto(f"{BASE}/simulator")
                page.locator("#sim-rounds").fill("20000")
                page.locator("#sim-rounds").blur()
                page.get_by_role("button", name="Run simulation").first.click()
                page.get_by_text("EV / round").first.wait_for(timeout=60000)
                page.wait_for_function("() => !document.body.innerText.includes('running')", timeout=90000)
                page.evaluate("window.scrollTo(0, 0)")
                shot("simulator")

                for path, marker, name in [
                    ("/analytics", "Per-table statistics", "analytics"),
                    ("/settings", "Counting", "settings"),
                    ("/providers", "Blocked", "providers"),
                ]:
                    step(name)
                    page.goto(f"{BASE}{path}")
                    page.get_by_text(marker).first.wait_for(timeout=10000)
                    page.wait_for_timeout(800)
                    shot(name)

                step("screen tables (fake synthetic screen)")
                screen_tables(page)
                shot("screen-tables")
                page.get_by_role("link", name="Dashboard", exact=True).click()
                for name in ("E2E fake A", "E2E fake B"):
                    row = page.get_by_role("row", name=re.compile(f"^{name},"))
                    row.wait_for(timeout=15000)
                    assert row.get_by_text("VISION", exact=True).count() == 1, f"{name}: VISION label missing"
                    assert row.get_by_text("SIM", exact=True).count() == 1, f"{name}: SIM label missing"
                b = page.get_by_role("row", name=re.compile("^E2E fake B,"))
                assert b.get_by_text("UNCALIBRATED", exact=True).count() == 1, "UNCALIBRATED label missing"
                assert "condition grey" in (b.get_attribute("aria-label") or ""), "uncalibrated table must be grey"
                rows = {r["table_name"]: r for r in page.request.get(f"{BASE}/api/tables").json()}
                assert rows["E2E fake B"]["advantage"] is None, "uncalibrated table must carry no advantage estimate"
                assert rows["E2E fake A"]["advantage"] is not None

            except Exception as exc:  # record, screenshot and fall through to the report
                problems.append(f"step failed: {type(exc).__name__}: {str(exc).splitlines()[0]}")
                try:
                    shot("failure")
                except Exception:
                    pass
            browser.close()
    finally:
        server.terminate()
        try:
            out, _ = server.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            server.kill()
            out, _ = server.communicate()
        shutil.rmtree(data_dir, ignore_errors=True)
        tracebacks = [ln for ln in (out or "").splitlines() if "Traceback" in ln or " ERROR" in ln]
        problems.extend(f"backend: {ln}" for ln in tracebacks)

    if problems:
        print("\nPROBLEMS:")
        for p in dict.fromkeys(problems):
            print("  " + p)
        return 1
    print("\nlive e2e OK: no page, console, HTTP or backend errors")
    return 0


if __name__ == "__main__":
    sys.exit(main())
