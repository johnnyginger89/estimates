import { describe, expect, it } from "vitest";
import { fmtAge, fmtCompact, fmtInt, fmtMoney, fmtNum, fmtPct, fmtPctValue, fmtSigned, fmtSignedInt, fmtSignedPct, payoutLabel, titleCase } from "./format";

const M = "−";

describe("format", () => {
  it("renders missing / non-finite values as a dash", () => {
    for (const f of [fmtNum, fmtSigned, fmtInt, fmtPct, fmtSignedPct, fmtPctValue, fmtAge, fmtSignedInt, fmtCompact]) {
      expect(f(null)).toBe("—");
      expect(f(undefined)).toBe("—");
      expect(f(Number.NaN)).toBe("—");
      expect(f(Number.POSITIVE_INFINITY)).toBe("—");
    }
    expect(fmtMoney(null, "EUR")).toBe("—");
  });

  it("uses a true minus sign and never shows -0", () => {
    expect(fmtNum(-1.25, 1)).toBe(`${M}1.3`);
    expect(fmtNum(-0.01, 1)).toBe("0.0");
    expect(fmtSigned(1.5)).toBe("+1.5");
    expect(fmtSigned(-2)).toBe(`${M}2.0`);
    expect(fmtSigned(0.04)).toBe("0.0");
    expect(fmtSigned(-0.04)).toBe("0.0");
  });

  it("formats fractions as percentages", () => {
    expect(fmtPct(0.0123)).toBe("1.23%");
    expect(fmtSignedPct(0.0123)).toBe("+1.23%");
    expect(fmtSignedPct(-0.005, 1)).toBe(`${M}0.5%`);
    expect(fmtPctValue(62.54)).toBe("62.5%");
  });

  it("formats money in the table currency", () => {
    expect(fmtMoney(2500, "EUR")).toBe("€2,500");
    expect(fmtMoney(12.5, "USD")).toBe("$12.50");
    expect(fmtMoney(-40, "EUR")).toBe(`${M}€40`);
    expect(fmtMoney(5, "SEK")).toBe("SEK 5");
  });

  it("formats integers and compact numbers", () => {
    expect(fmtInt(1234567)).toBe("1,234,567");
    expect(fmtSignedInt(45794.2)).toBe("+45,794");
    expect(fmtSignedInt(-1203)).toBe(`${M}1,203`);
    expect(fmtSignedInt(0.3)).toBe("0");
    expect(fmtCompact(2_000_000)).toBe("2.0M");
    expect(fmtCompact(45_000)).toBe("45k");
    expect(fmtCompact(1_500)).toBe("1.5k");
    expect(fmtCompact(-999)).toBe(`${M}999`);
  });

  it("formats ages compactly", () => {
    expect(fmtAge(0.42)).toBe("0.4s");
    expect(fmtAge(12.9)).toBe("12s");
    expect(fmtAge(185)).toBe("3m 05s");
    expect(fmtAge(7800)).toBe("2h 10m");
    expect(fmtAge(-3)).toBe("0.0s");
  });

  it("labels payouts and titles", () => {
    expect(payoutLabel(1.5)).toBe("3:2");
    expect(payoutLabel(1.2)).toBe("6:5");
    expect(payoutLabel(1)).toBe("1:1");
    expect(payoutLabel(1.4)).toBe("×1.4");
    expect(titleCase("player_turns")).toBe("Player Turns");
  });
});
