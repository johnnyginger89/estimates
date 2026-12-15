import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { LiveStore } from "../api/liveStore";
import { Layout } from "../components/Layout";
import { LiveProvider } from "../hooks/live";
import { buildFixtures, type FixtureSet } from "../mocks/fixtures";
import { FakeSocket } from "../test/fakeSocket";
import { Dashboard } from "./Dashboard";
import { Providers } from "./Providers";
import { TableDetail } from "./TableDetail";

let fx: FixtureSet;

function mockFetch() {
  const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
    const url = typeof input === "string" ? input : input.toString();
    const path = url.split("?")[0]!;
    const routes: Record<string, unknown> = {
      "/api/tables": fx.tables,
      "/api/system": fx.system,
      "/api/health": fx.health,
      "/api/alerts": fx.alerts,
      "/api/providers": fx.providers,
    };
    const m = /^\/api\/tables\/(.+)$/.exec(path);
    const body = m ? fx.details[decodeURIComponent(m[1]!)] : routes[path];
    if (body === undefined) return new Response(JSON.stringify({ detail: "not found" }), { status: 404 });
    return new Response(JSON.stringify(body), { status: 200 });
  });
  vi.stubGlobal("fetch", fetchMock);
  return fetchMock;
}

function makeStore() {
  return new LiveStore({
    url: "ws://test/ws",
    createSocket: (u) => new FakeSocket(u),
    fetchTables: async () => fx.tables,
    fetchSystem: async () => fx.system,
    fetchHealth: async () => fx.health,
    fetchAlerts: async () => fx.alerts,
    emitThrottleMs: 0,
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
            <Route path="/providers" element={<Providers />} />
          </Routes>
        </Layout>
      </LiveProvider>
    </MemoryRouter>,
  );
}

function openSocketWithSnapshot() {
  act(() => {
    const s = FakeSocket.last();
    s.open();
    s.receive({ type: "snapshot", tables: fx.tables });
  });
}

beforeEach(() => {
  fx = buildFixtures(Date.now() / 1000);
  FakeSocket.reset();
  mockFetch();
});
afterEach(() => vi.unstubAllGlobals());

describe("Dashboard", () => {
  it("renders every table, the SIMULATED badge and the disclaimer", async () => {
    renderApp("/", makeStore());
    openSocketWithSnapshot();
    const table = await screen.findByRole("table", { name: /monitored blackjack tables/i });
    const rows = within(table).getAllByRole("row");
    expect(rows).toHaveLength(fx.tables.length + 1); // + header
    expect(screen.getByLabelText(/data mode: simulated/i)).toBeTruthy();
    expect(screen.getByText(/SIMULATED DATA/)).toBeTruthy();
    expect(screen.getByText(/No bets are placed by this software/)).toBeTruthy();
    expect(screen.getByLabelText(/Connection: LIVE/)).toBeTruthy();
  });

  it("sorts by a column header and exposes aria-sort", async () => {
    renderApp("/", makeStore());
    openSocketWithSnapshot();
    const table = await screen.findByRole("table", { name: /monitored blackjack tables/i });
    const tcHeader = within(table).getByRole("columnheader", { name: /^TC/ });
    fireEvent.click(within(tcHeader).getByRole("button"));
    expect(tcHeader.getAttribute("aria-sort")).toBe("descending");
    const firstRow = within(table).getAllByRole("row")[1]!;
    const best = [...fx.tables].filter((t) => t.count.status !== "unsupported").sort((a, b) => b.count.true_count! - a.count.true_count!)[0]!;
    expect(firstRow.getAttribute("aria-label")).toContain(best.table_name);
    fireEvent.click(within(tcHeader).getByRole("button"));
    expect(tcHeader.getAttribute("aria-sort")).toBe("ascending");
  });

  it("filters by search text", async () => {
    renderApp("/", makeStore());
    openSocketWithSnapshot();
    const table = await screen.findByRole("table", { name: /monitored blackjack tables/i });
    fireEvent.change(screen.getByLabelText("Search"), { target: { value: "vision" } });
    expect(within(table).getAllByRole("row")).toHaveLength(2);
    expect(screen.getByText("1/12 shown")).toBeTruthy();
  });

  it("opens the table detail with the keyboard", async () => {
    renderApp("/", makeStore());
    openSocketWithSnapshot();
    const row = await screen.findByRole("row", { name: /SIM Blackjack 10,/ });
    fireEvent.keyDown(row, { key: "Enter" });
    expect(await screen.findByText("Live count")).toBeTruthy();
  });

  it("merges table_update messages into the view", async () => {
    renderApp("/", makeStore());
    openSocketWithSnapshot();
    await screen.findByRole("table", { name: /monitored blackjack tables/i });
    act(() => FakeSocket.last().receive({ type: "table_update", table: { ...fx.tables[0]!, table_name: "Renamed Live Table" } }));
    await waitFor(() => expect(screen.getByText("Renamed Live Table")).toBeTruthy());
  });

  it("falls back to polling when the socket closes", async () => {
    renderApp("/", makeStore());
    act(() => FakeSocket.last().serverClose(1011, "down"));
    expect(await screen.findByLabelText(/Connection: POLLING/)).toBeTruthy();
    expect(await screen.findByRole("table", { name: /monitored blackjack tables/i })).toBeTruthy();
  });
});

describe("TableDetail", () => {
  it("shows count, advantage, wager, rules, shoes and strategy for a table", async () => {
    renderApp("/table/sim-10", makeStore());
    expect(await screen.findByRole("heading", { name: "SIM Blackjack 10" })).toBeTruthy();
    expect(screen.getByText("Live count")).toBeTruthy();
    expect(screen.getByText("Estimated advantage")).toBeTruthy();
    expect(screen.getAllByText(/hypothetical/i).length).toBeGreaterThan(0);
    expect(screen.getByText("Table rules")).toBeTruthy();
    expect(screen.getByRole("table", { name: /hard totals basic strategy/i })).toBeTruthy();
    expect(screen.getByText(/Shoe \/ shuffle history/)).toBeTruthy();
    // no source link when the table has no url
    expect(screen.queryByText(/Open table page/)).toBeNull();
  });

  it("lists blocked reasons for a grey table", async () => {
    renderApp("/table/sim-5", makeStore());
    expect(await screen.findByRole("heading", { name: "SIM Blackjack 5" })).toBeTruthy();
    expect(screen.getByText("No recommendation")).toBeTruthy();
    expect(screen.getByText("Blocked because")).toBeTruthy();
    expect(screen.getByText(/Composition is only shown while the count is valid/)).toBeTruthy();
  });

  it("shows an error for an unknown table", async () => {
    renderApp("/table/nope", makeStore());
    expect(await screen.findByRole("alert")).toBeTruthy();
  });

  it("renders the source link only when a url is present", async () => {
    fx.details["sim-10"] = { ...fx.details["sim-10"]!, url: "https://example.org/table" };
    renderApp("/table/sim-10", makeStore());
    const link = await screen.findByText(/Open table page/);
    expect(link.getAttribute("href")).toBe("https://example.org/table");
    expect(link.getAttribute("rel")).toContain("noopener");
  });
});

describe("Providers", () => {
  it("shows blockers for disabled real providers", async () => {
    renderApp("/providers", makeStore());
    for (const name of ["Pragmatic Play Live", "Evolution", "Playtech Live"]) {
      const card = await screen.findByRole("article", { name: new RegExp(`^${name} provider`) });
      expect(within(card).getByText(/Blocked — why this provider is disabled/)).toBeTruthy();
    }
  });
});
