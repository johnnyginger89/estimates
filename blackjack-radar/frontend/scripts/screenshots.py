#!/usr/bin/env python3
"""Visual verification harness for the Blackjack Radar frontend.

Serves the production build (``vite preview``), intercepts every ``/api``
request and the ``/ws`` WebSocket with Playwright routing, answers them with the
typed fixture set from ``src/mocks/fixtures.ts`` (dumped to JSON via
``scripts/dump-fixtures.ts``), and captures 1600x1000 screenshots of every
page into ``frontend/screenshots/``.

The mock lives only in this test harness; the shipped app has no demo mode.

Usage (from frontend/):  npm run build && python3 scripts/screenshots.py
"""

from __future__ import annotations

import glob
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from playwright.sync_api import Page, Route, WebSocketRoute, sync_playwright

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "screenshots"
PORT = int(os.environ.get("BJR_PREVIEW_PORT", "4178"))
BASE = f"http://127.0.0.1:{PORT}"
VIEWPORT = {"width": 1600, "height": 1000}


def chromium_path() -> str | None:
    """Prefer Playwright's bundled browser; fall back to the pre-installed one."""
    for pattern in ("/opt/pw-browsers/chromium-*/chrome-linux*/chrome",):
        hits = sorted(glob.glob(pattern))
        if hits:
            return hits[-1]
    return None


def dump_fixtures() -> dict:
    out = Path(tempfile.mkdtemp(prefix="bjr-fx-")) / "fixtures.json"
    subprocess.run(["npx", "vite-node", "scripts/dump-fixtures.ts", str(out)], cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
    return json.loads(out.read_text())


def start_preview() -> subprocess.Popen:
    if not (ROOT / "dist" / "index.html").exists():
        raise SystemExit("dist/ missing: run `npm run build` first")
    proc = subprocess.Popen(
        ["npx", "vite", "preview", "--port", str(PORT), "--strictPort", "--host", "127.0.0.1"],
        cwd=ROOT,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    deadline = time.time() + 30
    while time.time() < deadline:
        try:
            urllib.request.urlopen(BASE, timeout=1)
            return proc
        except OSError:
            time.sleep(0.2)
    proc.kill()
    raise SystemExit("vite preview did not start")


class MockApi:
    """Answers /api/* from the fixture set (GET) and echoes writes (PUT/POST)."""

    def __init__(self, fx: dict) -> None:
        self.fx = fx
        self.calls: list[str] = []

    def payload(self, method: str, path: str, query: dict, body: object) -> tuple[int, object]:
        fx = self.fx
        if method == "GET":
            static = {
                "/api/health": fx["health"],
                "/api/system": fx["system"],
                "/api/providers": fx["providers"],
                "/api/tables": fx["tables"],
                "/api/settings": fx["settings"],
                "/api/betting/config": fx["betting"],
                "/api/alerts": fx["alerts"],
                "/api/alerts/config": fx["alertConfig"],
                "/api/analytics/summary": fx["analytics"],
                "/api/paper/summary": fx["paperSummary"],
                "/api/paper/bets": fx["paperBets"],
                "/api/sim/runs": fx["simRunList"],
                "/api/ev/models": [],
            }
            if path in static:
                return 200, static[path]
            m = re.fullmatch(r"/api/tables/(.+)", path)
            if m:
                d = fx["details"].get(m.group(1))
                return (200, d) if d else (404, {"detail": "unknown table"})
            m = re.fullmatch(r"/api/sim/runs/(.+)", path)
            if m:
                for r in fx["simRuns"]:
                    if r["run_id"] == m.group(1):
                        return 200, r
                return 404, {"detail": "unknown run"}
        if method == "PUT":
            return 200, body
        if method == "POST":
            if path == "/api/sim/run":
                return 200, {"run_id": "run-0001"}
            if path == "/api/sim/compare-penetration":
                return 200, {"run_id": "run-0002"}
            if path == "/api/alerts/test":
                return 200, {**fx["alerts"][-1], "delivery": {"browser": True}}
            if path == "/api/paper/enable":
                return 200, {**fx["paperSummary"], "enabled": bool((body or {}).get("enabled"))}
            return 200, {"ok": True}
        return 404, {"detail": "not mocked"}

    def handle(self, route: Route) -> None:
        req = route.request
        url = urlparse(req.url)
        body = None
        if req.post_data:
            try:
                body = json.loads(req.post_data)
            except ValueError:
                body = req.post_data
        status, data = self.payload(req.method, url.path, parse_qs(url.query), body)
        self.calls.append(f"{req.method} {url.path} -> {status}")
        route.fulfill(status=status, content_type="application/json", body=json.dumps(data))


def shoot(page: Page, name: str, full_page: bool = False) -> Path:
    path = OUT / f"{name}.png"
    page.screenshot(path=str(path), full_page=full_page)
    print(f"  saved {path.relative_to(ROOT)}")
    return path


def main() -> int:
    OUT.mkdir(exist_ok=True)
    fx = dump_fixtures()
    preview = start_preview()
    errors: list[str] = []
    try:
        with sync_playwright() as p:
            exe = chromium_path()
            browser = p.chromium.launch(executable_path=exe) if exe else p.chromium.launch()

            # ---------------------------------------------------------------- live (WebSocket) session
            ctx = browser.new_context(viewport=VIEWPORT, device_scale_factor=1, color_scheme="dark")
            mock = MockApi(fx)
            ctx.route(re.compile(r".*/api/.*"), mock.handle)
            sockets: list[WebSocketRoute] = []

            def on_ws(ws: WebSocketRoute) -> None:
                sockets.append(ws)
                ws.send(json.dumps(fx["wsFrames"][0]))

            ctx.route_web_socket(re.compile(r".*/ws$"), on_ws)
            page = ctx.new_page()
            page.on("pageerror", lambda e: errors.append(f"pageerror: {e}"))
            page.on("console", lambda m: errors.append(f"console.{m.type}: {m.text}") if m.type == "error" else None)

            frames = fx["wsFrames"][1:]
            frame_i = 0

            def pump(n: int, delay_ms: int = 120) -> None:
                nonlocal frame_i
                for _ in range(n):
                    if sockets and frames:
                        sockets[-1].send(json.dumps(frames[frame_i % len(frames)]))
                        frame_i += 1
                    page.wait_for_timeout(delay_ms)

            print("dashboard")
            page.goto(f"{BASE}/")
            page.wait_for_selector("table.dt tbody tr")
            pump(12)
            page.wait_for_timeout(250)  # capture while some cells are flashing
            shoot(page, "01-dashboard")

            print("table detail")
            page.goto(f"{BASE}/table/sim-10")
            page.wait_for_selector("text=Live count")
            page.wait_for_timeout(800)
            shoot(page, "02-table-detail")
            shoot(page, "02-table-detail-full", full_page=True)
            page.mouse.wheel(0, 1150)
            page.wait_for_timeout(300)
            shoot(page, "03-table-detail-lower")

            print("analytics")
            page.goto(f"{BASE}/analytics")
            page.wait_for_selector("text=Per-table statistics")
            page.wait_for_timeout(800)
            shoot(page, "04-analytics")
            shoot(page, "04-analytics-full", full_page=True)

            print("simulator")
            page.goto(f"{BASE}/simulator")
            page.wait_for_selector("text=Recent runs")
            page.wait_for_timeout(500)
            page.get_by_role("button", name="Load").nth(1).click()  # list is newest first: run-0001 second
            page.get_by_role("button", name="Load").nth(0).click()
            page.wait_for_selector("text=Results by true count")
            page.evaluate("window.scrollTo(0, 0)")
            page.wait_for_timeout(800)
            shoot(page, "05-simulator")
            shoot(page, "05-simulator-full", full_page=True)

            print("paper")
            page.goto(f"{BASE}/paper")
            page.wait_for_selector("text=Equity curve")
            page.wait_for_timeout(800)
            shoot(page, "06-paper")

            print("alerts")
            page.goto(f"{BASE}/alerts")
            page.wait_for_selector("text=Alert rules")
            page.wait_for_timeout(600)
            shoot(page, "07-alerts")

            print("settings")
            page.goto(f"{BASE}/settings")
            page.wait_for_selector("text=Counting & monitoring")
            page.wait_for_timeout(600)
            shoot(page, "08-settings")

            print("providers")
            page.goto(f"{BASE}/providers")
            page.wait_for_selector("text=Pragmatic Play Live")
            page.wait_for_timeout(400)
            shoot(page, "09-providers")
            ctx.close()

            # ---------------------------------------------------------------- WebSocket refused -> polling fallback
            print("polling fallback")
            ctx2 = browser.new_context(viewport=VIEWPORT, device_scale_factor=1, color_scheme="dark")
            mock2 = MockApi(fx)
            ctx2.route(re.compile(r".*/api/.*"), mock2.handle)
            ctx2.route_web_socket(re.compile(r".*/ws$"), lambda ws: ws.close(code=1011, reason="backend unavailable"))
            page2 = ctx2.new_page()
            page2.on("pageerror", lambda e: errors.append(f"pageerror(polling): {e}"))
            page2.goto(f"{BASE}/")
            page2.wait_for_selector("text=WS POLLING", timeout=10_000)
            page2.wait_for_selector("table.dt tbody tr")
            page2.wait_for_timeout(3500)
            polls = sum(1 for c in mock2.calls if c.startswith("GET /api/tables "))
            print(f"  /api/tables polled {polls}x while the socket was refused")
            if polls < 2:
                errors.append("polling fallback did not poll /api/tables repeatedly")
            shoot(page2, "10-dashboard-polling-fallback")
            ctx2.close()
            browser.close()
    finally:
        os.killpg(preview.pid, signal.SIGTERM)
        preview.wait(timeout=10)

    if errors:
        print("\nBrowser errors:")
        for e in errors:
            print("  " + e)
        return 1
    print("\nno browser errors")
    return 0


if __name__ == "__main__":
    sys.exit(main())
