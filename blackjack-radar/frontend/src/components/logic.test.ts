import { describe, expect, it } from "vitest";
import { buildFixtures } from "../mocks/fixtures";
import { compositionColor, compositionRows, interpolate, toCountSeries } from "./charts";
import { effectiveDataMode } from "./Layout";
import { entriesToRamp, rampEntries, validateRamp } from "./RampEditor";
import { DEFAULT_RULES, rulesLabel } from "./RulesForm";
import { visibleRange } from "./VirtualList";
import { extraKeys } from "./ExtraFields";

const fx = buildFixtures(1_765_800_000);

describe("visibleRange", () => {
  it("returns the rows in view plus overscan, clamped", () => {
    expect(visibleRange(0, 300, 20, 1000, 5)).toEqual([0, 20]);
    expect(visibleRange(2000, 300, 20, 1000, 5)).toEqual([95, 120]);
    expect(visibleRange(19900, 300, 20, 1000, 5)).toEqual([990, 1000]);
    expect(visibleRange(0, 300, 20, 0)).toEqual([0, 0]);
  });
});

describe("ramp helpers", () => {
  it("round-trips and sorts entries", () => {
    const r = { "3": 4, "1": 1, "2": 2 };
    expect(rampEntries(r)).toEqual([
      [1, 1],
      [2, 2],
      [3, 4],
    ]);
    expect(entriesToRamp(rampEntries(r))).toEqual({ "1": 1, "2": 2, "3": 4 });
  });

  it("validates negative, decreasing and over-spread ramps", () => {
    expect(validateRamp({ "1": 1, "2": 2 }, 12)).toEqual([]);
    expect(validateRamp({ "1": -1 })).toContain("TC 1: units must be ≥ 0");
    expect(validateRamp({ "1": 4, "2": 2 })).toContain("ramp should be non-decreasing in true count");
    expect(validateRamp({ "1": 20 }, 12)[0]).toContain("exceeds the maximum");
  });
});

describe("rulesLabel", () => {
  it("mirrors TableRules.short_label()", () => {
    expect(rulesLabel(DEFAULT_RULES)).toBe("8D S17 3:2 DAS ENHC SP4");
    expect(
      rulesLabel({ ...DEFAULT_RULES, decks: 6, dealer_hits_soft17: true, blackjack_payout: 1.2, double_after_split: false, surrender: "late", hole_card: "peek", max_split_hands: 2, double_on: "10-11", resplit_aces: true }),
    ).toBe("6D H17 6:5 D10-11 LS RSA");
  });
});

describe("chart helpers", () => {
  it("interpolates the EV curve and clamps outside the range", () => {
    const curve = [
      { tc: 0, ev: -0.005, se: 0 },
      { tc: 2, ev: 0.005, se: 0 },
    ];
    expect(interpolate(curve, 1)).toBeCloseTo(0);
    expect(interpolate(curve, -3)).toBe(-0.005);
    expect(interpolate(curve, 9)).toBe(0.005);
    expect(interpolate([], 1)).toBeNull();
  });

  it("marks shoe boundaries in count history", () => {
    const d = fx.details["sim-10"]!;
    const { points, shoeStarts } = toCountSeries(d.history);
    expect(points).toHaveLength(d.history.length);
    expect(shoeStarts.map((s) => s.label)).toEqual(["sim-10-shoe-1", "sim-10-shoe-2", "sim-10-shoe-3"]);
    // invalid points are not drawn on the "valid" series
    const t = fx.details["sim-5"]!;
    const series = toCountSeries(t.history).points;
    expect(series.some((p) => p.status !== "valid" && p.valid === null)).toBe(true);
  });

  it("computes composition share and colours richness from the player's perspective", () => {
    const rows = compositionRows({ A: 16, "2": 32, T: 64 }, 8);
    const ten = rows.find((r) => r.rank === "10")!;
    expect(ten.pctRemaining).toBeCloseTo(0.5);
    expect(compositionColor("10", 3)).toBe("#22c55e");
    expect(compositionColor("5", 3)).toBe("#ef4444");
    expect(compositionColor("5", -3)).toBe("#22c55e");
    expect(compositionColor("8", 5)).toBe("#38bdf8");
    expect(compositionColor("A", 0.2)).toBe("#38bdf8");
  });
});

describe("effectiveDataMode", () => {
  const tables = Object.fromEntries(fx.tables.map((t) => [t.table_id, t]));
  it("labels simulated data even if the backend says live", () => {
    expect(effectiveDataMode({ tables, health: { ...fx.health, data_mode: "live" } }).mode).toBe("simulated");
  });
  it("detects mixed data", () => {
    const first = fx.tables[0]!;
    const mixed = { ...tables, real: { ...first, table_id: "real", is_simulated: false } };
    const dm = effectiveDataMode({ tables: mixed, health: null });
    expect(dm.mode).toBe("mixed");
    expect(dm.simulated).toBe(fx.tables.length);
  });
  it("reports none with no tables", () => {
    expect(effectiveDataMode({ tables: {}, health: null }).mode).toBe("none");
  });
});

describe("extraKeys", () => {
  it("lists unknown config fields", () => {
    expect(extraKeys({ a: 1, b: 2, c: 3 }, ["a"])).toEqual(["b", "c"]);
  });
});
