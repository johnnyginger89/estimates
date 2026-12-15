/** Regression tests for the frontend review fixes (rendered components). */
import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { useState } from "react";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { LiveStore } from "../api/liveStore";
import type { Alert, TableRow } from "../api/types";
import { Layout } from "../components/Layout";
import { RampEditor, type Ramp } from "../components/RampEditor";
import { LiveProvider } from "../hooks/live";
import { useDesktopAlertBridge, useDesktopNotificationPrefs } from "../hooks/useDesktopNotifications";
import { buildFixtures, type FixtureSet } from "../mocks/fixtures";
import { FakeSocket } from "../test/fakeSocket";
import { Dashboard } from "./Dashboard";
import { Settings } from "./Settings";
import { TableDetail } from "./TableDetail";

let fx: FixtureSet;
let tablesDown = false;
let detailDown = false;
let putBodies: Record<string, unknown>[] = [];

function mockFetch() {
  const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = typeof input === "string" ? input : input.toString();
    const path = url.split("?")[0]!;
    if (path === "/api/settings" && init?.method === "PUT") {
      const body = JSON.parse(String(init.body)) as Record<string, unknown>;
      putBodies.push(body);
      // the real backend rejects unknown keys (SettingsUpdate extra="forbid") and answers with counts_restarted
      const extra = Object.keys(body).filter((k) => !(k in fx.settings));
      if (extra.length) {
        return new Response(JSON.stringify({ detail: [{ type: "extra_forbidden", loc: ["body", extra[0]], msg: "Extra inputs are not permitted" }] }), { status: 422 });
      }
      return new Response(JSON.stringify({ ...body, counts_restarted: body.counting_system !== fx.settings.counting_system }), { status: 200 });
    }
    const routes: Record<string, unknown> = {
      "/api/tables": fx.tables,
      "/api/system": fx.system,
      "/api/health": fx.health,
      "/api/alerts": fx.alerts,
      "/api/settings": fx.settings,
      "/api/betting/config": fx.betting,
    };
    const m = /^\/api\/tables\/(.+)$/.exec(path);
    if (m && detailDown) throw new TypeError("Failed to fetch");
    const body = m ? fx.details[decodeURIComponent(m[1]!)] : routes[path];
    if (body === undefined) return new Response(JSON.stringify({ detail: "not found" }), { status: 404 });
    return new Response(JSON.stringify(body), { status: 200 });
  });
  vi.stubGlobal("fetch", fetchMock);
  return fetchMock;
}

function makeStore(over: Partial<ConstructorParameters<typeof LiveStore>[0]> = {}) {
  return new LiveStore({
    url: "ws://test/ws",
    createSocket: (u) => new FakeSocket(u),
    fetchTables: async () => {
      if (tablesDown) throw new Error("connection refused");
      return fx.tables;
    },
    fetchSystem: async () => fx.system,
    fetchHealth: async () => fx.health,
    fetchAlerts: async () => fx.alerts,
    emitThrottleMs: 0,
    ...over,
  });
}

function renderApp(path: string, store: LiveStore) {
  return render(
    <MemoryRouter initialEntries={[path]}>
      <LiveProvider store={store}>
        <Layout>
          <Routes>
            <Route path="/" element={<Dashboard />} />
            <Route path="/table/:id" element={<TableDetail />} />
            <Route path="/settings" element={<Settings />} />
          </Routes>
        </Layout>
      </LiveProvider>
    </MemoryRouter>,
  );
}

function openSocketWith(tables: TableRow[]) {
  act(() => {
    const s = FakeSocket.last();
    s.open();
    s.receive({ type: "snapshot", tables });
  });
}

beforeEach(() => {
  fx = buildFixtures(Date.now() / 1000);
  FakeSocket.reset();
  tablesDown = false;
  detailDown = false;
  putBodies = [];
  mockFetch();
});
afterEach(() => vi.unstubAllGlobals());

const greenRow = (table: HTMLElement) => within(table).getByRole("row", { name: /SIM Blackjack 10,/ });

describe("Dashboard stale/offline guard (safety#4 / frontend#0)", () => {
  it("greys green rows and hides wagers when the socket is closed and every poll fails", async () => {
    renderApp("/", makeStore());
    openSocketWith(fx.tables);
    const table = await screen.findByRole("table", { name: /monitored blackjack tables/i });
    expect(greenRow(table).getAttribute("aria-label")).toContain("condition green");
    expect(within(greenRow(table)).getByText("€60")).toBeTruthy();

    tablesDown = true;
    act(() => FakeSocket.last().serverClose(1011, "backend died"));
    await waitFor(() => expect(screen.getByLabelText(/Connection: OFFLINE/)).toBeTruthy());
    const row = greenRow(table);
    expect(row.getAttribute("aria-label")).toContain("condition grey");
    expect(row.className).toContain("row-grey");
    expect(within(row).getByText("no rec (stale/offline)")).toBeTruthy();
    expect(within(row).queryByText("€60")).toBeNull();
    // no table is reported green and no best advantage is offered
    expect(screen.queryByText(/€\d/, { selector: ".text-cond-green" })).toBeNull();
    expect(screen.getByText("no recommendable table")).toBeTruthy();
  });

  it("keeps rows green while REST polling still succeeds", async () => {
    renderApp("/", makeStore());
    openSocketWith(fx.tables);
    const table = await screen.findByRole("table", { name: /monitored blackjack tables/i });
    act(() => FakeSocket.last().serverClose(1011, "ws blocked"));
    expect(await screen.findByLabelText(/Connection: POLLING/)).toBeTruthy();
    await waitFor(() => expect(greenRow(table).getAttribute("aria-label")).toContain("condition green"));
  });

  it("greys a row whose age exceeds the backend stale_after_s", async () => {
    const tables = fx.tables.map((t) => (t.table_id === "sim-10" ? { ...t, staleness_s: 6, last_update_ts: Date.now() / 1000 - 6 } : t));
    renderApp("/", makeStore({ fetchSettings: async () => ({ stale_after_s: 5 }) }));
    openSocketWith(tables);
    const table = await screen.findByRole("table", { name: /monitored blackjack tables/i });
    await waitFor(() => expect(greenRow(table).getAttribute("aria-label")).toContain("condition grey"));
    expect(within(greenRow(table)).getByText("no rec (stale/offline)")).toBeTruthy();
    // sim-1 (fresh, green) is unaffected
    expect(within(table).getByRole("row", { name: /SIM Blackjack 1,/ }).getAttribute("aria-label")).toContain("condition green");
  });
});

describe("TableDetail stale/offline guard (safety#4 / frontend#0)", () => {
  it("shows grey and no wager amount when the live transport and the detail refresh both fail", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    try {
      renderApp("/table/sim-10", makeStore());
      openSocketWith(fx.tables);
      expect(await screen.findByRole("heading", { name: "SIM Blackjack 10" })).toBeTruthy();
      expect(screen.getByText("€60")).toBeTruthy();
      tablesDown = true;
      detailDown = true;
      act(() => FakeSocket.last().serverClose(1011, "backend died"));
      await act(async () => {
        await vi.advanceTimersByTimeAsync(3500);
      });
      await waitFor(() => expect(screen.getByText(/Detail refresh failed/)).toBeTruthy());
      expect(screen.getByText("no rec (stale/offline)")).toBeTruthy();
      expect(screen.queryByText("€60")).toBeNull();
      expect(screen.getAllByText("grey").length).toBeGreaterThan(0);
    } finally {
      vi.useRealTimers();
    }
  });
});

describe("grey rows never look green (frontend#1)", () => {
  it("mutes TC and range bar of a grey row with a valid count", async () => {
    renderApp("/", makeStore());
    openSocketWith(fx.tables);
    const table = await screen.findByRole("table", { name: /monitored blackjack tables/i });
    const row = within(table).getByRole("row", { name: /SIM Blackjack VIP,/ });
    expect(row.getAttribute("aria-label")).toContain("condition grey");
    expect(within(row).getByText("+3.1").getAttribute("style")).toContain("rgb(102, 113, 127)"); // fgMute, not green
    expect(within(row).getByRole("img", { name: /^range/ }).getAttribute("data-muted")).toBe("true");
    const greenOne = greenRow(table);
    expect(within(greenOne).getByRole("img", { name: /^range/ }).getAttribute("data-muted")).toBeNull();
  });
});

describe("replay rows (frontend#3)", () => {
  it("shows a REPLAY badge and never LIVE FEED", async () => {
    const tables = fx.tables.slice(0, 2).map((t) => ({ ...t, is_simulated: false, source: "replay", provider: "replay" }));
    fx.health = { ...fx.health, data_mode: "live" };
    renderApp("/", makeStore({ fetchHealth: async () => fx.health }));
    openSocketWith(tables);
    const table = await screen.findByRole("table", { name: /monitored blackjack tables/i });
    expect(within(table).getAllByText("REPLAY")).toHaveLength(2);
    expect(screen.queryByLabelText(/Data mode: LIVE FEED/)).toBeNull();
    expect(screen.getByLabelText(/Data mode: REPLAY/)).toBeTruthy();
    expect(screen.getByText("REPLAY DATA")).toBeTruthy();
  });
});

describe("Settings save (frontend#2)", () => {
  it("can save counting settings twice and never sends counts_restarted", async () => {
    renderApp("/settings", makeStore());
    const stale = (await screen.findByLabelText(/Stale after/)) as HTMLInputElement;
    const panel = stale.closest("section, div.panel") as HTMLElement;
    const saveBtn = () => within(panel).getByRole("button", { name: "Save" });
    fireEvent.change(screen.getByLabelText("Counting system"), { target: { value: "ko" } });
    fireEvent.click(saveBtn());
    await waitFor(() => expect(within(panel).getByText(/Saved — counts restarted/)).toBeTruthy());
    expect(document.getElementById("s-x-counts_restarted")).toBeNull();
    fireEvent.change(stale, { target: { value: "31" } });
    fireEvent.click(saveBtn());
    await waitFor(() => expect(putBodies).toHaveLength(2));
    await waitFor(() => expect(within(panel).getByText(/^Saved/)).toBeTruthy());
    for (const b of putBodies) expect(Object.keys(b)).not.toContain("counts_restarted");
    expect(putBodies[1]!.stale_after_s).toBe(31);
  });
});

describe("desktop notification prefs (frontend#4)", () => {
  function Bridge() {
    useDesktopAlertBridge();
    return null;
  }
  function Prefs() {
    const [prefs, setPrefs] = useDesktopNotificationPrefs();
    return (
      <button type="button" onClick={() => setPrefs({ ...prefs, enabled: !prefs.enabled })}>
        {prefs.enabled ? "on" : "off"}
      </button>
    );
  }
  it("applies a preference change to the mounted bridge without a reload", async () => {
    const created: string[] = [];
    class FakeNotification {
      static permission = "granted";
      onclick: (() => void) | null = null;
      constructor(title: string) {
        created.push(title);
      }
    }
    vi.stubGlobal("Notification", FakeNotification);
    const store = makeStore();
    render(
      <LiveProvider store={store}>
        <Bridge />
        <Prefs />
      </LiveProvider>,
    );
    act(() => FakeSocket.last().open());
    const alert = (id: string): Alert => ({ ...fx.alerts[0]!, id, severity: "opportunity", ts: Date.now() / 1000 });
    act(() => FakeSocket.last().receive({ type: "alert", alert: alert("n1") }));
    expect(created).toHaveLength(1);
    fireEvent.click(screen.getByRole("button", { name: "on" }));
    expect(screen.getByRole("button", { name: "off" })).toBeTruthy();
    act(() => FakeSocket.last().receive({ type: "alert", alert: alert("n2") }));
    expect(created).toHaveLength(1);
  });
});

describe("RampEditor duplicates (frontend#7)", () => {
  it("does not silently drop a row when a TC collides, and reports the error", () => {
    const onChange = vi.fn();
    const onErrors = vi.fn();
    function Host() {
      const [ramp, setRamp] = useState<Ramp>({ "1": 1, "2": 2, "3": 4, "4": 6 });
      return (
        <RampEditor
          value={ramp}
          onChange={(r) => {
            onChange(r);
            setRamp(r);
          }}
          onErrorsChange={onErrors}
        />
      );
    }
    render(<Host />);
    fireEvent.change(screen.getByLabelText("ramp row 2 true count"), { target: { value: "3" } });
    expect(onChange).not.toHaveBeenCalled();
    expect(screen.getAllByLabelText(/ramp row \d true count/)).toHaveLength(4);
    expect(screen.getByRole("alert").textContent).toMatch(/duplicate true counts: 3/);
    expect(onErrors).toHaveBeenLastCalledWith([expect.stringMatching(/duplicate/)]);
    // resolving the collision applies the edit and keeps all four rows
    fireEvent.change(screen.getByLabelText("ramp row 2 true count"), { target: { value: "2.5" } });
    expect(onChange).toHaveBeenLastCalledWith({ "1": 1, "2.5": 2, "3": 4, "4": 6 });
    expect(onErrors).toHaveBeenLastCalledWith([]);
  });
});
