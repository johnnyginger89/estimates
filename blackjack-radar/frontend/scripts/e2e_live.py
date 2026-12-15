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

Fails (exit 1) on any uncaught page error, console error or failed /api call.
Screenshots go to ``frontend/screenshots/live-*.png``.

Usage:  npm run build && python3 scripts/e2e_live.py
Env:    BJR_E2E_PORT (default 8799), PLAYWRIGHT_CHROMIUM (browser executable)
"""

from __future__ import annotations

import os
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
