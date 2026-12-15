/** Regression tests for the frontend review fixes (pure logic). */
import { afterEach, describe, expect, it, vi } from "vitest";
import { api, pickSettings } from "../api/client";
import { LiveStore, initialLiveState } from "../api/liveStore";
import type { TableRow } from "../api/types";
import { effectiveDataMode } from "../components/Layout";
import { validateRamp, validateRampEntries } from "../components/RampEditor";
import { buildFixtures } from "../mocks/fixtures";
import { netResultChart } from "../pages/Simulator";
import { FakeSocket } from "../test/fakeSocket";
import { isReplayRow } from "./dataSource";
import { DEFAULT_STALE_AFTER_S, effectiveRow, freshnessOf, isTransportDown } from "./effective";
import { filterRows, EMPTY_FILTERS, sortRows, summarize } from "./tableQuery";

const fx = buildFixtures(1_765_800_000);
const byId = (id: string): TableRow => fx.tables.find((t) => t.table_id === id)!;
const green = () => byId("sim-10"); // green, valid count, wager 60
const greyValid = () => byId("sim-9"); // grey (rules unconfirmed) with a valid count, TC +3.1, adv lo > 0

afterEach(() => vi.unstubAllGlobals());

describe("client-side stale/offline guard (safety#4 / frontend#0)", () => {
  it("treats a failing polling transport as down", () => {
    const base = initialLiveState();
    expect(isTransportDown({ ...base, wsStatus: "open", transport: "websocket" })).toBe(false);
    expect(isTransportDown({ ...base, wsStatus: "reconnecting", transport: "polling", pollFailed: false })).toBe(false);
    expect(isTransportDown({ ...base, wsStatus: "reconnecting", transport: "polling", pollFailed: true })).toBe(true);
    // socket closed and no successful poll yet
    expect(isTransportDown({ ...base, wsStatus: "reconnecting", transport: "websocket" })).toBe(true);
  });

  it("greys a green row and removes its wager once age > stale_after_s", () => {
    const row = green();
    expect(row.condition).toBe("green");
    expect(row.wager!.amount).toBeGreaterThan(0);
    const fresh = effectiveRow(row, 5, { staleAfterS: 30, offline: false });
    expect(fresh).toBe(row);
    const stale = effectiveRow(row, 31, { staleAfterS: 30, offline: false });
    expect(stale.condition).toBe("grey");
    expect(stale.wager!.amount).toBe(0);
    expect(stale.wager!.units).toBe(0);
    expect(stale.wager!.kelly_optimal).toBe(0);
    expect(stale.client_block).toMatch(/stale/);
    expect(stale.stale).toBe(true);
    // the threshold comes from the backend setting
    expect(effectiveRow(row, 6, { staleAfterS: 5, offline: false }).condition).toBe("grey");
  });

  it("greys every row while the transport is down", () => {
    const rows = fx.tables.map((r) => effectiveRow(r, 0, { staleAfterS: 30, offline: true }));
    expect(rows.every((r) => r.condition === "grey" && (r.wager?.amount ?? 0) === 0)).toBe(true);
    const s = summarize(rows);
    expect(s.green).toBe(0);
    expect(s.bestAdvantage).toBeNull();
    // and they sort as grey
    const sorted = sortRows(rows, { key: "condition", dir: "desc" });
    expect(sorted.every((r) => r.condition === "grey")).toBe(true);
  });

  it("falls back to the backend default stale_after_s and reads the live value", () => {
    expect(freshnessOf({ ...initialLiveState(), wsStatus: "open" }).staleAfterS).toBe(DEFAULT_STALE_AFTER_S);
    expect(freshnessOf({ ...initialLiveState(), wsStatus: "open", staleAfterS: 7 }).staleAfterS).toBe(7);
  });

  it("LiveStore records failed polls and the backend stale_after_s", async () => {
    vi.useFakeTimers();
    try {
      let down = false;
      const store = new LiveStore({
        url: "ws://t/ws",
        createSocket: (u) => new FakeSocket(u),
        fetchTables: async () => {
          if (down) throw new Error("connection refused");
          return fx.tables;
        },
        fetchSystem: async () => fx.system,
        fetchHealth: async () => fx.health,
        fetchAlerts: async () => fx.alerts,
        fetchSettings: async () => ({ stale_after_s: 12 }),
        random: () => 0.5,
        emitThrottleMs: 0,
      });
      FakeSocket.reset();
      store.start();
      await vi.advanceTimersByTimeAsync(0);
      expect(store.getState().staleAfterS).toBe(12);
      FakeSocket.last().serverClose(1011, "down");
      await vi.advanceTimersByTimeAsync(0);
      expect(store.getState().transport).toBe("polling");
      expect(isTransportDown(store.getState())).toBe(false);
      down = true;
      await store.pollTables();
      expect(store.getState().pollFailed).toBe(true);
      expect(isTransportDown(store.getState())).toBe(true);
      down = false;
      await store.pollTables();
      expect(store.getState().pollFailed).toBe(false);
      store.stop();
    } finally {
      vi.useRealTimers();
    }
  });
});

describe("grey rows never look favourable (frontend#1)", () => {
  it("excludes grey rows from best true count, advantage ranking and the min-advantage filter", () => {
    const g = greyValid();
    expect(g.condition).toBe("grey");
    expect(g.count.status).toBe("valid");
    const only = summarize([g, byId("sim-3")]);
    expect(only.bestTc?.row.table_id).toBe("sim-3"); // the grey table is not the "best true count"
    const ranked = sortRows([g, byId("sim-1")], { key: "advantage", dir: "desc" });
    expect(ranked[0]!.table_id).toBe("sim-1");
    const filtered = filterRows([g, byId("sim-1")], { ...EMPTY_FILTERS, minAdvantage: 0.001 });
    expect(filtered.map((r) => r.table_id)).toEqual(["sim-1"]);
  });
});

describe("replay data is never live (frontend#3)", () => {
  const asLive = (r: TableRow): TableRow => ({ ...r, is_simulated: false, provider: "structured_feed", source: "structured" });
  it("labels replay rows and never reports LIVE for them", () => {
    const replayRow: TableRow = { ...asLive(green()), table_id: "rp", source: "replay" };
    expect(isReplayRow(replayRow)).toBe(true);
    expect(effectiveDataMode({ tables: { rp: replayRow }, health: { ...fx.health, data_mode: "live" } }).mode).toBe("replay");
    const liveRow = asLive(byId("sim-1"));
    const dm = effectiveDataMode({ tables: { rp: replayRow, lv: liveRow }, health: { ...fx.health, data_mode: "live" } });
    expect(dm.mode).toBe("mixed");
    expect(dm.replay).toBe(1);
    // provider "replay" or is_replay alone also count
    expect(isReplayRow({ ...liveRow, source: undefined, provider: "replay" })).toBe(true);
    expect(isReplayRow({ ...liveRow, source: undefined, is_replay: true })).toBe(true);
  });
  it("treats backend replay / mixed / unknown data modes as non-live", () => {
    const tables = { lv: asLive(byId("sim-1")) };
    for (const mode of ["replay", "mixed", "something_new"]) {
      expect(effectiveDataMode({ tables, health: { ...fx.health, data_mode: mode } }).mode).not.toBe("live");
    }
    expect(effectiveDataMode({ tables, health: { ...fx.health, data_mode: "live" } }).mode).toBe("live");
    expect(effectiveDataMode({ tables: {}, health: { ...fx.health, data_mode: "something_new" } }).mode).not.toBe("live");
  });
});

describe("settings PUT whitelist (frontend#2)", () => {
  it("strips response-only fields before PUT and from the stored result", async () => {
    const bodies: unknown[] = [];
    vi.stubGlobal(
      "fetch",
      vi.fn(async (_u: string, init?: RequestInit) => {
        const body = JSON.parse(String(init?.body)) as Record<string, unknown>;
        bodies.push(body);
        return new Response(JSON.stringify({ ...body, counts_restarted: true }), { status: 200 });
      }),
    );
    const withExtra = { ...fx.settings, counts_restarted: false } as unknown as typeof fx.settings;
    const r = await api.saveSettings(withExtra);
    expect(Object.keys(bodies[0] as object)).not.toContain("counts_restarted");
    expect(Object.keys(r.settings)).not.toContain("counts_restarted");
    expect(r.countsRestarted).toBe(true);
    expect(Object.keys(pickSettings({ ...fx.settings, foo: 1 })).sort()).toEqual(Object.keys(fx.settings).sort());
  });
});

describe("ramp duplicates (frontend#7)", () => {
  it("detects duplicate true counts in edited rows", () => {
    expect(validateRampEntries([[1, 1], [3, 2], [3, 4], [4, 6]])[0]).toMatch(/duplicate true counts: 3/);
    expect(validateRamp({ "1": 1, "2": 2 }, 12)).toEqual([]);
  });
});

describe("simulator net curve (frontend#6)", () => {
  it("draws the break-even line at 0 net units", () => {
    const c = netResultChart({ bankroll_curve: [0, -150, 200, 450], bankroll_curve_rounds: [0, 10, 20, 30] });
    expect(c.zeroLine).toBe(0);
    expect(c.data[1]).toEqual({ round: 10, net: -150 });
  });
});
