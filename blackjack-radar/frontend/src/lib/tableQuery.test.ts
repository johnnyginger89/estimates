import { describe, expect, it } from "vitest";
import { buildFixtures } from "../mocks/fixtures";
import type { TableRow } from "../api/types";
import { EMPTY_FILTERS, activeFilterCount, compareValues, filterRows, isUnsupported, rowAge, sortRows, summarize } from "./tableQuery";

const fx = buildFixtures(1_765_800_000);
const rows = fx.tables;
const byId = (id: string): TableRow => {
  const r = rows.find((t) => t.table_id === id);
  if (!r) throw new Error(id);
  return r;
};

describe("compareValues", () => {
  it("orders numbers and strings, nulls last", () => {
    expect(compareValues(1, 2)).toBeLessThan(0);
    expect(compareValues("b", "a")).toBeGreaterThan(0);
    expect(compareValues(null, 1)).toBeGreaterThan(0);
    expect(compareValues(1, null)).toBeLessThan(0);
    expect(compareValues(null, null)).toBe(0);
  });
});

describe("sortRows", () => {
  it("sorts by true count descending with unsupported (null) rows last", () => {
    const sorted = sortRows(rows, { key: "true_count", dir: "desc" });
    const tcs = sorted.map((r) => (r.count.status === "unsupported" ? null : r.count.true_count));
    const nonNull = tcs.filter((v): v is number => v !== null);
    expect(nonNull).toEqual([...nonNull].sort((a, b) => b - a));
    expect(tcs[tcs.length - 1]).toBeNull();
  });

  it("keeps nulls last for ascending order too", () => {
    const sorted = sortRows(rows, { key: "true_count", dir: "asc" });
    expect(sorted[sorted.length - 1]!.count.status).toBe("unsupported");
    const first = sorted[0]!.count.true_count!;
    expect(sorted.every((r) => r.count.status === "unsupported" || r.count.true_count! >= first)).toBe(true);
  });

  it("sorts by condition with green first and ties broken by advantage", () => {
    const sorted = sortRows(rows, { key: "condition", dir: "desc" });
    expect(sorted[0]!.condition).toBe("green");
    expect(sorted[sorted.length - 1]!.condition).toBe("grey");
    const greens = sorted.filter((r) => r.condition === "green");
    for (let i = 1; i < greens.length; i++) expect(greens[i - 1]!.advantage!.mean).toBeGreaterThanOrEqual(greens[i]!.advantage!.mean);
  });

  it("sorts by text columns and by age", () => {
    const byName = sortRows(rows, { key: "table", dir: "asc" }).map((r) => r.table_name.toLowerCase());
    expect(byName).toEqual([...byName].sort((a, b) => a.localeCompare(b)));
    const ages: Record<string, number> = {};
    rows.forEach((r, i) => (ages[r.table_id] = 100 - i));
    const byAge = sortRows(rows, { key: "age", dir: "asc" }, ages);
    expect(byAge[0]!.table_id).toBe(rows[rows.length - 1]!.table_id);
  });

  it("does not mutate its input", () => {
    const copy = rows.map((r) => r.table_id);
    sortRows(rows, { key: "penetration", dir: "desc" });
    expect(rows.map((r) => r.table_id)).toEqual(copy);
  });
});

describe("filterRows", () => {
  it("returns everything with empty filters", () => {
    expect(filterRows(rows, EMPTY_FILTERS)).toHaveLength(rows.length);
    expect(activeFilterCount(EMPTY_FILTERS)).toBe(0);
  });

  it("filters by search, provider and condition", () => {
    expect(filterRows(rows, { ...EMPTY_FILTERS, search: "vision" }).map((r) => r.table_id)).toEqual(["vision-1"]);
    expect(filterRows(rows, { ...EMPTY_FILTERS, providers: ["vision_demo"] })).toHaveLength(1);
    const greens = filterRows(rows, { ...EMPTY_FILTERS, conditions: ["green"] });
    expect(greens.length).toBeGreaterThan(0);
    expect(greens.every((r) => r.condition === "green")).toBe(true);
  });

  it("applies numeric thresholds and excludes rows without the value", () => {
    const f = { ...EMPTY_FILTERS, minTrueCount: 2, minPenetration: 50, minConfidence: 0.9 };
    const out = filterRows(rows, f);
    expect(out.every((r) => r.count.true_count! >= 2 && r.count.penetration_pct >= 50 && r.count.confidence >= 0.9)).toBe(true);
    expect(out.some((r) => r.count.status === "unsupported")).toBe(false);
    expect(activeFilterCount(f)).toBe(3);
    const adv = filterRows(rows, { ...EMPTY_FILTERS, minAdvantage: 0.005 });
    expect(adv.every((r) => r.advantage!.mean >= 0.005)).toBe(true);
  });

  it("filters by table-minimum range and hides unsupported tables", () => {
    const out = filterRows(rows, { ...EMPTY_FILTERS, minBetFrom: 5, minBetTo: 10 });
    expect(out.every((r) => r.min_bet! >= 5 && r.min_bet! <= 10)).toBe(true);
    const supported = filterRows(rows, { ...EMPTY_FILTERS, hideUnsupported: true });
    expect(supported.some(isUnsupported)).toBe(false);
    expect(isUnsupported(byId("sim-6"))).toBe(true);
  });
});

describe("rowAge", () => {
  it("adds client-side elapsed time to the server staleness", () => {
    const r = { ...byId("sim-1"), staleness_s: 0.5 };
    expect(rowAge(r, 10_000, 12_000)).toBeCloseTo(2.5);
    expect(rowAge(r, undefined, 12_000)).toBeCloseTo(0.5);
  });

  it("falls back to last_update_ts when staleness is missing", () => {
    const r = { ...byId("sim-1"), staleness_s: null, last_update_ts: 100 };
    expect(rowAge(r, undefined, 103_000)).toBeCloseTo(3);
    expect(rowAge({ ...r, last_update_ts: null }, undefined, 0)).toBeNull();
  });
});

describe("summarize", () => {
  it("counts conditions and finds the best valid true count and recommendable advantage", () => {
    const s = summarize(rows);
    expect(s.total).toBe(rows.length);
    expect(s.green + s.yellow + s.red + s.grey).toBe(rows.length);
    expect(s.simulated).toBe(rows.filter((r) => r.is_simulated).length);
    const validTcs = rows.filter((r) => r.count.status === "valid").map((r) => r.count.true_count!);
    expect(s.bestTc!.value).toBe(Math.max(...validTcs));
    // grey rows never win "best advantage" even if their raw mean is higher
    expect(s.bestAdvantage!.row.condition).not.toBe("grey");
  });

  it("handles an empty list", () => {
    const s = summarize([]);
    expect(s.total).toBe(0);
    expect(s.bestTc).toBeNull();
    expect(s.bestAdvantage).toBeNull();
  });
});
