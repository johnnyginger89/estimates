import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { buildFixtures } from "../mocks/fixtures";
import { FakeSocket } from "../test/fakeSocket";
import { LiveStore, MAX_ALERTS, applyMessage, backoffDelay, initialLiveState, mergeAlerts, parseWsMessage } from "./liveStore";
import type { Alert } from "./types";

const fx = buildFixtures(1_765_800_000);

function makeStore(over: Partial<ConstructorParameters<typeof LiveStore>[0]> = {}) {
  const fetchTables = vi.fn(async () => fx.tables);
  const fetchSystem = vi.fn(async () => fx.system);
  const fetchHealth = vi.fn(async () => fx.health);
  const fetchAlerts = vi.fn(async () => fx.alerts);
  const store = new LiveStore({
    url: "ws://test/ws",
    createSocket: (url) => new FakeSocket(url),
    fetchTables,
    fetchSystem,
    fetchHealth,
    fetchAlerts,
    random: () => 0.5,
    emitThrottleMs: 0,
    ...over,
  });
  return { store, fetchTables, fetchSystem, fetchHealth, fetchAlerts };
}

const alert = (id: string, ts: number): Alert => ({
  id,
  ts,
  kind: "true_count",
  table_id: "sim-1",
  table_name: "SIM 1",
  severity: "opportunity",
  message: "m",
  url: null,
  is_simulated: true,
  channels: ["browser"],
});

describe("backoffDelay", () => {
  it("doubles from 500 ms and caps at 30 s with +/-20% jitter", () => {
    expect(backoffDelay(0, () => 0.5)).toBe(500);
    expect(backoffDelay(1, () => 0.5)).toBe(1000);
    expect(backoffDelay(3, () => 0.5)).toBe(4000);
    expect(backoffDelay(20, () => 0.5)).toBe(30000);
    expect(backoffDelay(2, () => 0)).toBe(1600);
    expect(backoffDelay(2, () => 1)).toBe(2400);
  });
});

describe("parseWsMessage", () => {
  it("accepts the contract message types", () => {
    expect(parseWsMessage(JSON.stringify({ type: "snapshot", tables: fx.tables }))?.type).toBe("snapshot");
    expect(parseWsMessage({ type: "table_update", table: fx.tables[0] })?.type).toBe("table_update");
    expect(parseWsMessage({ type: "alert", alert: fx.alerts[0] })?.type).toBe("alert");
    expect(parseWsMessage({ type: "system", system: fx.system })?.type).toBe("system");
  });

  it("rejects malformed or unknown payloads", () => {
    expect(parseWsMessage("not json")).toBeNull();
    expect(parseWsMessage({ type: "unknown" })).toBeNull();
    expect(parseWsMessage({ type: "table_update", table: { table_id: 1 } })).toBeNull();
    expect(parseWsMessage({ type: "snapshot", tables: [{}] })).toBeNull();
    expect(parseWsMessage({ type: "alert", alert: { message: "x" } })).toBeNull();
    expect(parseWsMessage(null)).toBeNull();
    expect(parseWsMessage([1, 2])).toBeNull();
  });
});

describe("mergeAlerts", () => {
  it("de-duplicates by id, sorts newest first and reports only new alerts", () => {
    const a = mergeAlerts([], [alert("a", 1), alert("b", 3)]);
    expect(a.alerts.map((x) => x.id)).toEqual(["b", "a"]);
    const b = mergeAlerts(a.alerts, [alert("a", 1), alert("c", 2)]);
    expect(b.added.map((x) => x.id)).toEqual(["c"]);
    expect(b.alerts.map((x) => x.id)).toEqual(["b", "c", "a"]);
    const same = mergeAlerts(b.alerts, [alert("b", 3)]);
    expect(same.alerts).toBe(b.alerts);
    expect(same.added).toHaveLength(0);
  });

  it("caps the list", () => {
    const many = Array.from({ length: MAX_ALERTS + 20 }, (_, i) => alert(`x${i}`, i));
    expect(mergeAlerts([], many).alerts).toHaveLength(MAX_ALERTS);
  });
});

describe("applyMessage", () => {
  it("replaces tables on snapshot and merges table_update", () => {
    let s = applyMessage(initialLiveState(), { type: "snapshot", tables: fx.tables }, 1000);
    expect(Object.keys(s.tables)).toHaveLength(fx.tables.length);
    expect(s.loaded).toBe(true);
    const upd = { ...fx.tables[0]!, condition: "red" as const };
    const before = s.tables;
    s = applyMessage(s, { type: "table_update", table: upd }, 2000);
    expect(s.tables[upd.table_id]!.condition).toBe("red");
    expect(s.receivedAt[upd.table_id]).toBe(2000);
    expect(s.tables).not.toBe(before); // immutable update
    expect(Object.keys(s.tables)).toHaveLength(fx.tables.length);
    s = applyMessage(s, { type: "snapshot", tables: fx.tables.slice(0, 2) }, 3000);
    expect(Object.keys(s.tables)).toHaveLength(2);
  });

  it("records system samples", () => {
    const s = applyMessage(initialLiveState(), { type: "system", system: fx.system }, 5);
    expect(s.system).toEqual(fx.system);
    expect(s.systemAt).toBe(5);
  });
});

describe("LiveStore", () => {
  beforeEach(() => {
    vi.useFakeTimers();
    FakeSocket.reset();
  });
  afterEach(() => {
    vi.useRealTimers();
  });

  it("streams snapshot + updates over the WebSocket", async () => {
    const { store } = makeStore();
    store.start();
    expect(store.getState().wsStatus).toBe("connecting");
    const sock = FakeSocket.last();
    sock.open();
    expect(store.getState().wsStatus).toBe("open");
    expect(store.getState().transport).toBe("websocket");
    sock.receive({ type: "snapshot", tables: fx.tables });
    expect(Object.keys(store.getState().tables)).toHaveLength(fx.tables.length);
    sock.receive({ type: "table_update", table: { ...fx.tables[1]!, table_name: "Renamed" } });
    await vi.advanceTimersByTimeAsync(5);
    expect(store.getState().tables[fx.tables[1]!.table_id]!.table_name).toBe("Renamed");
    store.stop();
    expect(store.getState().wsStatus).toBe("closed");
  });

  it("notifies new alerts once (dedupe by id) and not for REST history", async () => {
    const { store } = makeStore();
    const seen: string[] = [];
    store.onNewAlerts((list) => seen.push(...list.map((a) => a.id)));
    store.start();
    await vi.advanceTimersByTimeAsync(1);
    expect(store.getState().alerts.length).toBe(fx.alerts.length);
    const sock = FakeSocket.last();
    sock.open();
    sock.receive({ type: "alert", alert: fx.alerts[0] }); // already known from REST
    sock.receive({ type: "alert", alert: alert("new-1", 2e9) });
    sock.receive({ type: "alert", alert: alert("new-1", 2e9) });
    expect(seen).toEqual(["new-1"]);
    expect(store.getState().alerts[0]!.id).toBe("new-1");
    store.stop();
  });

  it("reconnects with backoff and polls /api/tables while disconnected", async () => {
    const { store, fetchTables } = makeStore({ pollTablesMs: 1000 });
    store.start();
    const first = FakeSocket.last();
    first.serverClose(1006, "gone");
    expect(store.getState().wsStatus).toBe("reconnecting");
    expect(store.getState().reconnectAttempt).toBe(1);
    await vi.advanceTimersByTimeAsync(1);
    expect(fetchTables).toHaveBeenCalledTimes(1);
    expect(store.getState().transport).toBe("polling");
    expect(Object.keys(store.getState().tables)).toHaveLength(fx.tables.length);

    // first retry after 500 ms
    await vi.advanceTimersByTimeAsync(500);
    expect(FakeSocket.instances).toHaveLength(2);
    FakeSocket.last().serverClose(1006);
    expect(store.getState().reconnectAttempt).toBe(2);
    // second retry after 1000 ms; polling continues meanwhile
    await vi.advanceTimersByTimeAsync(999);
    expect(FakeSocket.instances).toHaveLength(2);
    expect(fetchTables.mock.calls.length).toBeGreaterThanOrEqual(2);
    await vi.advanceTimersByTimeAsync(1);
    expect(FakeSocket.instances).toHaveLength(3);

    // recovery stops polling and resets the attempt counter
    FakeSocket.last().open();
    expect(store.getState().reconnectAttempt).toBe(0);
    expect(store.getState().transport).toBe("websocket");
    const calls = fetchTables.mock.calls.length;
    await vi.advanceTimersByTimeAsync(5000);
    expect(fetchTables.mock.calls.length).toBe(calls);
    store.stop();
  });

  it("reconnects a silent socket via the watchdog", async () => {
    const { store } = makeStore({ watchdogMs: 3000 });
    store.start();
    FakeSocket.last().open();
    await vi.advanceTimersByTimeAsync(4100);
    expect(FakeSocket.instances[0]!.closed).not.toBeNull();
    expect(store.getState().wsStatus).toBe("reconnecting");
    await vi.advanceTimersByTimeAsync(600);
    expect(FakeSocket.instances.length).toBeGreaterThanOrEqual(2);
    store.stop();
  });

  it("keeps the last data and reports an error when polling fails", async () => {
    const fetchTables = vi.fn().mockResolvedValueOnce(fx.tables).mockRejectedValue(new Error("502 bad gateway"));
    const { store } = makeStore({ fetchTables, pollTablesMs: 1000 });
    store.start();
    FakeSocket.last().serverClose();
    await vi.advanceTimersByTimeAsync(1);
    expect(Object.keys(store.getState().tables)).toHaveLength(fx.tables.length);
    await vi.advanceTimersByTimeAsync(1000);
    expect(store.getState().error).toContain("502");
    expect(Object.keys(store.getState().tables)).toHaveLength(fx.tables.length);
    store.stop();
  });

  it("reconnectNow forces an immediate attempt", async () => {
    const { store } = makeStore();
    store.start();
    FakeSocket.last().serverClose();
    expect(FakeSocket.instances).toHaveLength(1);
    store.reconnectNow();
    expect(FakeSocket.instances).toHaveLength(2);
    store.stop();
  });

  it("falls back to polling when the WebSocket constructor throws", async () => {
    const { store, fetchTables } = makeStore({
      createSocket: () => {
        throw new Error("blocked");
      },
    });
    store.start();
    await vi.advanceTimersByTimeAsync(1);
    expect(store.getState().wsStatus).toBe("reconnecting");
    expect(fetchTables).toHaveBeenCalled();
    store.stop();
  });

  it("ignores events from a superseded socket", async () => {
    const { store } = makeStore();
    store.start();
    const old = FakeSocket.last();
    store.reconnectNow();
    old.receive({ type: "snapshot", tables: fx.tables });
    expect(Object.keys(store.getState().tables)).toHaveLength(0);
    store.stop();
  });
});
