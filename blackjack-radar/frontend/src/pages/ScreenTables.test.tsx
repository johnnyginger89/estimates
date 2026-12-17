import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { DesktopProfile, DesktopSnapshot, DesktopStatus, DesktopTableConfig, DesktopTableView } from "../api/types";
import { LiveStore } from "../api/liveStore";
import { Layout } from "../components/Layout";
import { LiveProvider } from "../hooks/live";
import { buildFixtures } from "../mocks/fixtures";
import { FakeSocket } from "../test/fakeSocket";
import { Dashboard } from "./Dashboard";
import { ScreenTables, adoptSaved, defaultProfile, fakeWindowHint, type DraftTable } from "./ScreenTables";

const MON1 = { index: 1, left: 0, top: 0, width: 2560, height: 1500, primary: true, pixel_scale: 1 };

function makeStatus(over: Partial<DesktopStatus> = {}): DesktopStatus {
  return {
    provider_enabled: true,
    available: true,
    blocker: null,
    authorized: true,
    mss_installed: true,
    mss_version: "10.2.0",
    fake: "synthetic",
    simulated: true,
    capture_backend: "fake-synthetic",
    monitors: [MON1],
    monitor_error: null,
    fps: 2,
    max_tables: 12,
    recommended_max_tables: 6,
    config_path: "/tmp/desktop_tables.json",
    config_error: null,
    platform: "linux",
    coordinates: "screen coordinates",
    fake_windows: [{ name: "FAKE table A", monitor: 1, region: [40, 68, 1200, 675], fake: true }],
    tables_configured: 1,
    tables_monitored: 1,
    worker_limit: 64,
    ...over,
  };
}

const PROFILES: DesktopProfile[] = [
  { key: "pragmatic-UNCALIBRATED", name: "Pragmatic (UNCALIBRATED)", calibrated: false, builtin: true, rules_confirmed: false, rules_label: "8D S17", recommended_min_width: 1200 },
  { key: "synthetic-demo", name: "Synthetic demo", calibrated: true, builtin: true, rules_confirmed: true, rules_label: "6D S17", recommended_min_width: 1200 },
];

const SNAP: DesktopSnapshot = {
  monitor: 1,
  monitor_width: 2560,
  monitor_height: 1500,
  image_width: 1600,
  image_height: 938,
  scale: 1.6,
  pixel_scale: 1,
  format: "jpeg",
  image: "data:image/jpeg;base64,AAAA",
  ts: 1_700_000_000,
  simulated: true,
  fake_windows: [{ name: "FAKE table A", monitor: 1, region: [40, 68, 1200, 675], fake: true }],
};

function view(cfg: DesktopTableConfig, over: Partial<DesktopTableView> = {}): DesktopTableView {
  const prof = PROFILES.find((p) => p.key === cfg.profile)!;
  return {
    ...cfg,
    table_id: `desktop-${cfg.id}`,
    calibrated: prof.calibrated,
    profile_name: prof.name,
    profile_error: null,
    rules_confirmed: !!prof.rules_confirmed,
    monitoring: cfg.enabled,
    monitor_state: cfg.enabled ? "running" : null,
    connection: cfg.enabled ? "connected" : null,
    count_status: cfg.enabled ? "valid" : null,
    condition: cfg.enabled ? "red" : null,
    is_simulated: true,
    runtime: {
      state: cfg.enabled ? "running" : "disabled",
      frames: 42,
      blank_frames: 0,
      capture_errors: 0,
      last_frame_ts: Date.now() / 1000 - 1,
      last_error: null,
      grab_ms: 3,
      pipeline_ms: 55,
      cpu_pct_of_core: 11.6,
      frame_size: [1200, 675],
      profile_error: null,
    },
    ...over,
  };
}

interface Call {
  method: string;
  path: string;
  body: unknown;
  headers: Record<string, string>;
}

let status: DesktopStatus;
let saved: DesktopTableConfig[];
let calls: Call[];
let holdGetsMs = 0;
let heldGets = 0;

function mockFetch() {
  calls = [];
  const fetchMock = vi.fn(async (input: RequestInfo | URL, init: RequestInit = {}) => {
    const path = (typeof input === "string" ? input : input.toString()).split("?")[0]!;
    const method = (init.method ?? "GET").toUpperCase();
    const body = init.body ? JSON.parse(String(init.body)) : null;
    calls.push({ method, path, body, headers: (init.headers ?? {}) as Record<string, string> });
    const ok = (b: unknown) => new Response(JSON.stringify(b), { status: 200 });
    if (path === "/api/desktop/status") return ok(status);
    if (path === "/api/desktop/profiles") return ok(PROFILES);
    if (path === "/api/desktop/tables" && method === "GET") {
      const body = { tables: saved.map((t) => view(t)), config_path: "/tmp/x.json" };
      if (holdGetsMs > 0) {
        // a slow poll: answered later with the state at request time
        heldGets += 1;
        const ms = holdGetsMs;
        return new Promise<Response>((res) => setTimeout(() => res(ok(body)), ms));
      }
      return ok(body);
    }
    if (path === "/api/desktop/tables" && method === "PUT") {
      saved = (body as { tables: DesktopTableConfig[] }).tables;
      return ok({ tables: saved.map((t) => view(t)), warnings: [], applied: { added: [saved.at(-1)!.id], removed: [], restarted: [], renamed: [] }, config_path: "/tmp/x.json" });
    }
    if (path === "/api/desktop/snapshot") {
      if (!status.authorized) return new Response(JSON.stringify({ detail: "screen capture not allowed" }), { status: 403 });
      return ok(SNAP);
    }
    const pm = /^\/api\/desktop\/tables\/(.+)\/preview$/.exec(path);
    if (pm) {
      const b = body as { region: number[]; name: string; profile: string };
      return ok({
        table_id: decodeURIComponent(pm[1]!),
        name: b.name,
        profile: b.profile,
        calibrated: b.profile === "synthetic-demo",
        monitor: 1,
        region: b.region,
        image: "data:image/jpeg;base64,BBBB",
        image_width: 1200,
        image_height: 675,
        frame_width: 1200,
        frame_height: 675,
        image_scale: 1,
        pixel_scale: 1,
        blank: false,
        detections: [{ bbox: [1, 2, 3, 4], rank: "K", confidence: 0.97, face_up: true }],
        cards_detected: 1,
        grabbed_ts: 1_700_000_000,
        simulated: true,
      });
    }
    return new Response(JSON.stringify({ detail: "not found" }), { status: 404 });
  });
  vi.stubGlobal("fetch", fetchMock);
}

function renderPage() {
  return render(
    <MemoryRouter initialEntries={["/screen"]}>
      <Routes>
        <Route path="/screen" element={<ScreenTables />} />
      </Routes>
    </MemoryRouter>,
  );
}

const rect = (left: number, top: number, width: number, height: number) =>
  ({ left, top, width, height, right: left + width, bottom: top + height, x: left, y: top, toJSON: () => ({}) }) as DOMRect;

/**
 * jsdom has no layout: the snapshot <img> gets an 800x469 box at (100, 200); the canvas div around it is
 * 1px larger on every side (its CSS border), as in a browser.
 */
function layoutCanvas(el: HTMLElement) {
  el.getBoundingClientRect = () => rect(99, 199, 802, 471);
  const img = within(el).getByTestId("region-canvas-image");
  img.getBoundingClientRect = () => rect(100, 200, 800, 469);
}

function drag(el: HTMLElement, from: [number, number], to: [number, number]) {
  fireEvent.pointerDown(el, { button: 0, clientX: from[0], clientY: from[1], pointerId: 1 });
  fireEvent.pointerMove(el, { clientX: to[0], clientY: to[1], pointerId: 1 });
  fireEvent.pointerUp(el, { clientX: to[0], clientY: to[1], pointerId: 1 });
}

beforeEach(() => {
  holdGetsMs = 0;
  heldGets = 0;
  status = makeStatus();
  saved = [{ id: "a", name: "Fake A", monitor: 1, region: [40, 68, 1200, 675], profile: "synthetic-demo", enabled: true }];
  mockFetch();
});
afterEach(() => vi.unstubAllGlobals());

describe("ScreenTables page", () => {
  it("shows the capture status, the FAKE notice, the snapshot and the saved tables with their state", async () => {
    renderPage();
    expect(await screen.findByText(/FAKE SCREEN\./)).toBeTruthy();
    expect(screen.getByText("Desktop capture")).toBeTruthy();
    expect(screen.getByText("fake-synthetic")).toBeTruthy();
    expect(await screen.findByTestId("region-canvas")).toBeTruthy();
    expect(await screen.findByTestId("region-a")).toBeTruthy();
    const card = screen.getByRole("article", { name: "Screen table Fake A" });
    expect(within(card).getByText("calibrated")).toBeTruthy();
    expect(within(card).getByText("running")).toBeTruthy();
    expect(within(card).getByText("valid")).toBeTruthy();
    expect(within(card).getByText(/CPU ~12%/)).toBeTruthy();
    expect(within(card).getByText(/Open on dashboard/).getAttribute("href")).toBe("/table/desktop-a");
    expect(screen.getByText(/Read-only by design/)).toBeTruthy();
    // the snapshot request is a JSON POST (CSRF guard)
    const snap = calls.find((c) => c.path === "/api/desktop/snapshot")!;
    expect(snap.method).toBe("POST");
    expect(snap.headers["Content-Type"]).toBe("application/json");
    expect(snap.body).toEqual({ monitor: 1, max_width: 1600 });
  });

  it("creates a table by dragging on the snapshot and saves it in screen coordinates", async () => {
    renderPage();
    const canvas = await screen.findByTestId("region-canvas");
    await screen.findByTestId("region-a");
    layoutCanvas(canvas);
    // display px (100..487.5, 200..432.5) relative -> (0..387.5, 0..232.5) x 3.2 screen px per css px
    drag(canvas, [100 + 406.25, 200 + 21.25], [100 + 781.25, 200 + 232.5]);
    const card = await screen.findByRole("article", { name: "Screen table Table 2" });
    expect((within(card).getByLabelText("Region x") as HTMLInputElement).value).toBe("1300");
    expect((within(card).getByLabelText("Region y") as HTMLInputElement).value).toBe("68");
    expect((within(card).getByLabelText("Region w") as HTMLInputElement).value).toBe("1200");
    expect((within(card).getByLabelText("Region h") as HTMLInputElement).value).toBe("676");
    // on the fake screen a calibrated profile is the default
    expect((within(card).getByLabelText("Profile") as HTMLSelectElement).value).toBe("synthetic-demo");
    expect(screen.getByText("unsaved changes")).toBeTruthy();

    fireEvent.change(within(card).getByLabelText("Table name"), { target: { value: "Fake B" } });
    fireEvent.click(screen.getByRole("button", { name: "Save & apply" }));
    await waitFor(() => expect(calls.some((c) => c.method === "PUT")).toBe(true));
    const put = calls.find((c) => c.method === "PUT")!;
    expect(put.path).toBe("/api/desktop/tables");
    expect(put.headers["Content-Type"]).toBe("application/json");
    expect(put.body).toEqual({
      tables: [
        saved[0],
        { id: "table-2", name: "Fake B", monitor: 1, region: [1300, 68, 1200, 676], profile: "synthetic-demo", enabled: true },
      ],
    });
    expect(await screen.findByText(/Saved: started table-2/)).toBeTruthy();
    await waitFor(() => expect(screen.queryByText("unsaved changes")).toBeNull());
  });

  it("maps an exact drag over a window's corners to the exact region despite the canvas border (review F2)", async () => {
    renderPage();
    const canvas = await screen.findByTestId("region-canvas");
    await screen.findByTestId("region-a");
    layoutCanvas(canvas);
    // 3.2 screen px per css px: screen (1300, 68)..(2500, 743) is css (406.25, 21.25)..(781.25, 232.1875) in the image
    drag(canvas, [100 + 406.25, 200 + 21.25], [100 + 781.25, 200 + 232.1875]);
    const card = await screen.findByRole("article", { name: "Screen table Table 2" });
    const v = (k: string) => (within(card).getByLabelText(`Region ${k}`) as HTMLInputElement).value;
    expect([v("x"), v("y"), v("w"), v("h")]).toEqual(["1300", "68", "1200", "675"]);
    // reverse direction (bottom-right to top-left) gives the same region
    fireEvent.click(within(card).getByRole("button", { name: "Delete Table 2" }));
    drag(canvas, [100 + 781.25, 200 + 232.1875], [100 + 406.25, 200 + 21.25]);
    const card2 = await screen.findByRole("article", { name: "Screen table Table 2" });
    const v2 = (k: string) => (within(card2).getByLabelText(`Region ${k}`) as HTMLInputElement).value;
    expect([v2("x"), v2("y"), v2("w"), v2("h")]).toEqual(["1300", "68", "1200", "675"]);
  });

  it("a slow poll that started before a save does not overwrite the saved values (review F4)", async () => {
    renderPage();
    const card = await screen.findByRole("article", { name: "Screen table Fake A" });
    fireEvent.change(within(card).getByLabelText("Region x"), { target: { value: "45" } });
    holdGetsMs = 1200;
    // wait for the next poll to be in flight, then save while it is still pending
    await waitFor(() => expect(heldGets).toBeGreaterThan(0), { timeout: 4000 });
    holdGetsMs = 0;
    fireEvent.click(screen.getByRole("button", { name: "Save & apply" }));
    await waitFor(() => expect(calls.some((c) => c.method === "PUT")).toBe(true));
    await screen.findByText(/Saved:/);
    // let the stale answer (x = 40) arrive
    await act(async () => {
      await new Promise((r) => setTimeout(r, 1500));
    });
    expect((within(card).getByLabelText("Region x") as HTMLInputElement).value).toBe("45");
    expect(screen.queryByText("unsaved changes")).toBeNull();
    expect(saved[0]!.region[0]).toBe(45);
  }, 12000);

  it("explains why capture is unavailable in the region panel (review F5)", async () => {
    status = makeStatus({ available: false, fake: null, monitors: [], monitor_error: "Cannot connect to display :0 (check $DISPLAY)" });
    renderPage();
    const box = await screen.findByTestId("capture-unavailable");
    expect(within(box).getByText(/Cannot connect to display/)).toBeTruthy();
    expect(within(box).getByText(/Wayland/)).toBeTruthy();
    expect(within(box).getByText(/Screen Recording/)).toBeTruthy();
    expect(screen.queryByText("No snapshot yet.")).toBeNull();
    expect(calls.some((c) => c.path === "/api/desktop/snapshot")).toBe(false);
  });

  it("refuses a too-small drag and blocks saving an invalid region", async () => {
    renderPage();
    const canvas = await screen.findByTestId("region-canvas");
    await screen.findByTestId("region-a");
    layoutCanvas(canvas);
    drag(canvas, [500, 500], [530, 520]);
    expect(await screen.findByText(/Too small/)).toBeTruthy();
    expect(screen.queryByRole("article", { name: "Screen table Table 2" })).toBeNull();

    const card = screen.getByRole("article", { name: "Screen table Fake A" });
    fireEvent.change(within(card).getByLabelText("Region x"), { target: { value: "2000" } });
    expect(await within(card).findByText(/not completely inside the monitor/)).toBeTruthy();
    expect((screen.getByRole("button", { name: "Save & apply" }) as HTMLButtonElement).disabled).toBe(true);
    expect((within(card).getByRole("button", { name: "Preview" }) as HTMLButtonElement).disabled).toBe(true);
  });

  it("moves a region by dragging it", async () => {
    renderPage();
    const canvas = await screen.findByTestId("region-canvas");
    const box = await screen.findByTestId("region-a");
    layoutCanvas(canvas);
    fireEvent.pointerDown(box, { button: 0, clientX: 200, clientY: 300, pointerId: 1 });
    fireEvent.pointerMove(canvas, { clientX: 210, clientY: 305, pointerId: 1 });
    fireEvent.pointerUp(canvas, { clientX: 210, clientY: 305, pointerId: 1 });
    const card = screen.getByRole("article", { name: "Screen table Fake A" });
    await waitFor(() => expect((within(card).getByLabelText("Region x") as HTMLInputElement).value).toBe("72"));
    expect((within(card).getByLabelText("Region y") as HTMLInputElement).value).toBe("84");
  });

  it("previews a region with the draft geometry and shows the detections", async () => {
    renderPage();
    const card = await screen.findByRole("article", { name: "Screen table Fake A" });
    fireEvent.click(within(card).getByRole("button", { name: "Preview" }));
    expect(await screen.findByAltText("Capture of Fake A with detections")).toBeTruthy();
    const pv = calls.find((c) => c.path.endsWith("/preview"))!;
    expect(pv.path).toBe("/api/desktop/tables/a/preview");
    expect(pv.method).toBe("POST");
    expect(pv.body).toEqual({ monitor: 1, region: [40, 68, 1200, 675], profile: "synthetic-demo", name: "Fake A", max_width: 1280 });
    expect(screen.getByText(/K\(97%\)/)).toBeTruthy();
  });

  it("stops and starts a saved table", async () => {
    renderPage();
    const card = await screen.findByRole("article", { name: "Screen table Fake A" });
    fireEvent.click(within(card).getByRole("button", { name: "Stop Fake A" }));
    await waitFor(() => expect(calls.filter((c) => c.method === "PUT")).toHaveLength(1));
    expect((calls.find((c) => c.method === "PUT")!.body as { tables: DesktopTableConfig[] }).tables[0]!.enabled).toBe(false);
    const start = await within(card).findByRole("button", { name: "Start Fake A" });
    expect(within(card).getByText("disabled")).toBeTruthy();
    fireEvent.click(start);
    await waitFor(() => expect(calls.filter((c) => c.method === "PUT")).toHaveLength(2));
    expect((calls.filter((c) => c.method === "PUT")[1]!.body as { tables: DesktopTableConfig[] }).tables[0]!.enabled).toBe(true);
    expect(screen.queryByText("unsaved changes")).toBeNull();
  });

  it("flags uncalibrated profiles", async () => {
    saved = [{ id: "p", name: "Pragmatic 1", monitor: 1, region: [40, 68, 1200, 675], profile: "pragmatic-UNCALIBRATED", enabled: true }];
    renderPage();
    const card = await screen.findByRole("article", { name: "Screen table Pragmatic 1" });
    expect(within(card).getByText("uncalibrated")).toBeTruthy();
    expect(within(card).getByText("rules unconfirmed")).toBeTruthy();
    expect(within(card).getByText(/no advantage, no recommendation and no alerts/)).toBeTruthy();
  });

  it("explains the blocker and takes no snapshot when capture is not authorised", async () => {
    status = makeStatus({ authorized: false, provider_enabled: false, available: false, fake: null, monitors: [], blocker: "set BJR_DESKTOP_AUTHORIZED=true" });
    renderPage();
    expect(await screen.findByText("set BJR_DESKTOP_AUTHORIZED=true")).toBeTruthy();
    expect(screen.queryByTestId("region-canvas")).toBeNull();
    expect(screen.queryByText(/FAKE SCREEN\./)).toBeNull();
    await act(async () => {
      await new Promise((r) => setTimeout(r, 30));
    });
    expect(calls.some((c) => c.path === "/api/desktop/snapshot")).toBe(false);
  });
});

describe("ScreenTables helpers", () => {
  const cfg: DesktopTableConfig = { id: "a", name: "A", monitor: 1, region: [0, 0, 200, 100], profile: "synthetic-demo", enabled: true };
  const d = (c: DesktopTableConfig, key = "k-a"): DraftTable => ({ ...c, key });

  it("adoptSaved keeps unsaved edits and otherwise follows the saved list (keys kept by id)", () => {
    expect(adoptSaved(null, null, [cfg]).map((t) => t.id)).toEqual(["a"]);
    const stopped = { ...cfg, enabled: false };
    const adopted = adoptSaved([d(cfg)], [cfg], [stopped]);
    expect(adopted[0]!.enabled).toBe(false);
    expect(adopted[0]!.key).toBe("k-a");
    const edited = [d({ ...cfg, name: "edited" })];
    expect(adoptSaved(edited, [cfg], [stopped])).toBe(edited);
  });

  it("defaultProfile: calibrated on the fake screen, the casino profile otherwise", () => {
    expect(defaultProfile(PROFILES, true)).toBe("synthetic-demo");
    expect(defaultProfile(PROFILES, false)).toBe("pragmatic-UNCALIBRATED");
    expect(defaultProfile([], false)).toBe("");
    const withSelfCal: DesktopProfile[] = [
      ...PROFILES,
      { key: "pragmatic-blackjack-x", name: "PP X", calibrated: false, builtin: true, calibration_mode: "earned_per_table" },
    ];
    expect(defaultProfile(withSelfCal, false)).toBe("pragmatic-blackjack-x");
    expect(defaultProfile(withSelfCal, true)).toBe("synthetic-demo");
  });

  it("fakeWindowHint: the profile a fake window was drawn for, when the rectangle is inside it", () => {
    const profs: DesktopProfile[] = [
      ...PROFILES,
      { key: "pragmatic-one-blackjack", name: "PP ONE", calibrated: false, builtin: true, calibration_mode: "earned_per_table" },
    ];
    const wins = [
      { name: "A", monitor: 1, region: [40, 40, 1200, 675] as [number, number, number, number], fake: true as const, profile_hint: "synthetic-demo" },
      { name: "ONE", monitor: 1, region: [40, 1480, 1200, 675] as [number, number, number, number], fake: true as const, profile_hint: "pragmatic-one-blackjack" },
    ];
    expect(fakeWindowHint(wins, 1, [50, 1500, 1100, 600], profs)).toBe("pragmatic-one-blackjack");
    expect(fakeWindowHint(wins, 1, [50, 50, 1100, 600], profs)).toBe("synthetic-demo");
    expect(fakeWindowHint(wins, 2, [50, 50, 1100, 600], profs)).toBeNull();
    expect(fakeWindowHint(wins, 1, [2000, 50, 100, 100], profs)).toBeNull();
    expect(fakeWindowHint(undefined, 1, [50, 50, 100, 100], profs)).toBeNull();
  });
});

describe("Dashboard labels for screen tables", () => {
  it("labels desktop rows VISION and UNCALIBRATED", async () => {
    const fx = buildFixtures(Date.now() / 1000);
    const base = fx.tables[0]!;
    const rows = [
      { ...base, table_id: "desktop-p", table_name: "Pragmatic 1", source: "vision", uncalibrated: true, profile: "pragmatic-UNCALIBRATED", is_simulated: false },
      ...fx.tables.slice(1),
    ];
    FakeSocket.reset();
    const store = new LiveStore({
      url: "ws://test/ws",
      createSocket: (u) => new FakeSocket(u),
      fetchTables: async () => rows,
      fetchSystem: async () => fx.system,
      fetchHealth: async () => fx.health,
      fetchAlerts: async () => fx.alerts,
      emitThrottleMs: 0,
    });
    render(
      <MemoryRouter initialEntries={["/"]}>
        <LiveProvider store={store}>
          <Layout>
            <Routes>
              <Route path="/" element={<Dashboard />} />
            </Routes>
          </Layout>
        </LiveProvider>
      </MemoryRouter>,
    );
    act(() => {
      const s = FakeSocket.last();
      s.open();
      s.receive({ type: "snapshot", tables: rows });
    });
    const row = await screen.findByRole("row", { name: /Pragmatic 1,/ });
    expect(within(row).getByText("VISION")).toBeTruthy();
    expect(within(row).getByText("UNCALIBRATED")).toBeTruthy();
    expect(screen.getByRole("link", { name: "Screen tables" }).getAttribute("href")).toBe("/screen");
  });
});
