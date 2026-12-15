import { describe, expect, it } from "vitest";
import type { PaperBet } from "../api/types";
import { aggregateTcHistogram, equityCurve, paperOutcome, verdictLabel, verdictRank } from "./analytics";
import { fmtSignedMoney } from "./format";
import { runSummaryEv } from "../pages/Simulator";
import { channelReady } from "../pages/Alerts";

function bet(p: Partial<PaperBet>): PaperBet {
  return {
    id: "x",
    ts: 0,
    table_id: "t",
    table_name: "T",
    round_id: "r",
    amount: 10,
    units: 1,
    true_count: 2,
    advantage: 0.005,
    expected_value: 0.05,
    status: "settled",
    outcome_net: 0,
    settled_ts: null,
    outcome_basis: "simulated outcome",
    is_simulated: true,
    ...p,
  };
}

describe("aggregateTcHistogram", () => {
  it("weights buckets by count when available", () => {
    const out = aggregateTcHistogram([
      { valid_rounds: 100, tc_histogram: [{ tc: 0, count: 75, freq: 0.75 }, { tc: 1, count: 25, freq: 0.25 }] },
      { valid_rounds: 300, tc_histogram: [{ tc: 1, count: 300, freq: 1 }] },
    ]);
    expect(out.map((b) => b.tc)).toEqual([0, 1]);
    expect(out[0]!.freq).toBeCloseTo(75 / 400);
    expect(out[1]!.freq).toBeCloseTo(325 / 400);
  });
  it("falls back to freq x valid_rounds and ignores empty tables", () => {
    const out = aggregateTcHistogram([
      { valid_rounds: 200, tc_histogram: [{ tc: -1, freq: 0.5 }, { tc: 2, freq: 0.5 }] },
      { valid_rounds: 0, tc_histogram: [] },
    ]);
    expect(out).toHaveLength(2);
    expect(out.reduce((a, b) => a + b.freq, 0)).toBeCloseTo(1);
  });
  it("returns [] without data", () => {
    expect(aggregateTcHistogram([])).toEqual([]);
  });
});

describe("equityCurve", () => {
  it("ignores open/void bets, orders by settlement and ends at the current bankroll", () => {
    const bets = [
      bet({ id: "3", ts: 30, settled_ts: 31, outcome_net: -20 }),
      bet({ id: "o", ts: 40, status: "open", outcome_net: null }),
      bet({ id: "v", ts: 25, status: "void", outcome_net: null }),
      bet({ id: "1", ts: 10, settled_ts: 11, outcome_net: 10 }),
      bet({ id: "2", ts: 20, settled_ts: 21, outcome_net: 15 }),
    ];
    const c = equityCurve(bets, 1005);
    expect(c.map((p) => p.bankroll)).toEqual([1000, 1010, 1025, 1005]);
    expect(c.at(-1)!.net).toBe(5);
    expect(c[0]!.ts).toBe(11);
  });
  it("is empty without settled bets", () => {
    expect(equityCurve([bet({ status: "open", outcome_net: null })], 100)).toEqual([]);
  });
});

describe("paperOutcome / verdicts / money", () => {
  it("derives the outcome from status and net", () => {
    expect(paperOutcome({ status: "open", outcome_net: null })).toBe("open");
    expect(paperOutcome({ status: "void", outcome_net: null })).toBe("void");
    expect(paperOutcome({ status: "settled", outcome_net: 15 })).toBe("win");
    expect(paperOutcome({ status: "settled", outcome_net: -10 })).toBe("loss");
    expect(paperOutcome({ status: "settled", outcome_net: 0 })).toBe("push");
  });
  it("labels and ranks verdicts", () => {
    expect(verdictLabel("worth_studying")).toBe("Worth studying");
    expect(verdictLabel("something_new")).toBe("something new");
    expect(verdictLabel(null)).toBe("—");
    expect(verdictRank("worth_studying")).toBeGreaterThan(verdictRank("insufficient_data"));
    expect(verdictRank("insufficient_data")).toBeGreaterThan(verdictRank("unfavourable"));
  });
  it("signs money", () => {
    expect(fmtSignedMoney(12.5)).toBe("+12.50");
    expect(fmtSignedMoney(-3)).toBe("−3");
    expect(fmtSignedMoney(0)).toBe("0");
    expect(fmtSignedMoney(null)).toBe("—");
  });
});

describe("page helpers", () => {
  it("summarises sim run EV for single and comparison runs", () => {
    expect(runSummaryEv({ summary: null }).text).toBe("—");
    expect(runSummaryEv({ summary: { ev_per_round: 0.0123 } }).value).toBe(0.0123);
    const cmp = runSummaryEv({ summary: [{ penetration: 0.6, ev_per_round: -0.001 }, { penetration: 0.8, ev_per_round: 0.004 }] });
    expect(cmp.value).toBe(0.004);
    expect(cmp.text).toContain("@80%");
  });
  it("only lets 'ready' (or unreported) alert channels be enabled", () => {
    expect(channelReady("ready")).toBe(true);
    expect(channelReady(undefined)).toBe(true);
    expect(channelReady("not configured (set token)")).toBe(false);
  });
});
