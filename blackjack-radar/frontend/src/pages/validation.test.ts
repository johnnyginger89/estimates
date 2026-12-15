import { describe, expect, it } from "vitest";
import { FIXTURE_BETTING, buildFixtures } from "../mocks/fixtures";
import { validateBetting, validateSettings } from "./Settings";
import { DEFAULT_SIM, isComparison, parsePenetrations, validateSim } from "./Simulator";

const fx = buildFixtures(1_765_800_000);

describe("simulator form", () => {
  it("accepts the defaults", () => {
    expect(validateSim(DEFAULT_SIM)).toEqual([]);
  });

  it("rejects out-of-range values", () => {
    const errs = validateSim({ ...DEFAULT_SIM, penetration: 0.01, max_units: 0.5, workers: 0, other_players: 7 });
    expect(errs.join(" ")).toMatch(/penetration/);
    expect(errs.join(" ")).toMatch(/max units/);
    expect(errs.join(" ")).toMatch(/workers/);
    expect(errs.join(" ")).toMatch(/other players/);
  });

  it("parses penetration lists in fractions or percent", () => {
    expect(parsePenetrations("0.6, 65%, 70 0.75;0.75, 2, abc")).toEqual([0.6, 0.65, 0.7, 0.75]);
    expect(parsePenetrations("")).toEqual([]);
  });

  it("distinguishes comparison results", () => {
    const single = fx.simRuns.find((r) => r.kind === "simulation");
    const cmp = fx.simRuns.find((r) => r.kind === "compare_penetration");
    expect(isComparison(single!.result)).toBe(false);
    expect(isComparison(cmp!.result)).toBe(true);
  });
});

describe("settings forms", () => {
  it("accepts fixture settings and flags bad thresholds", () => {
    expect(validateSettings(fx.settings)).toEqual([]);
    const errs = validateSettings({ ...fx.settings, min_card_confidence: 0.95, flag_card_confidence: 0.9, worker_limit: 0, stale_after_s: 0 });
    expect(errs).toHaveLength(3);
  });

  it("validates betting config", () => {
    expect(validateBetting(FIXTURE_BETTING)).toEqual([]);
    const errs = validateBetting({ ...FIXTURE_BETTING, base_unit: 0, kelly_fraction: 2, max_risk_of_ruin: 0, ramp: { "1": 50 } });
    expect(errs.join(" ")).toMatch(/base unit/);
    expect(errs.join(" ")).toMatch(/Kelly/);
    expect(errs.join(" ")).toMatch(/risk of ruin/);
    expect(errs.join(" ")).toMatch(/exceeds the maximum/);
  });
});
