/**
 * Pure helpers for the analytics and paper-betting views (unit-tested).
 *
 * The backend reports per-table TC histograms and a flat list of paper bets;
 * the overall distribution and the equity curve are derived here.
 */
import type { AnalyticsVerdict, PaperBet, TableAnalytics, TcBucket } from "../api/types";
import { COLORS } from "./theme";

/**
 * Combine per-table TC histograms into one distribution weighted by the
 * number of valid rounds behind each bucket. Uses ``count`` when the backend
 * provides it, otherwise ``freq x valid_rounds``. Returns buckets sorted by TC
 * with ``freq`` summing to 1 (empty when there is no data).
 */
export function aggregateTcHistogram(tables: readonly Pick<TableAnalytics, "tc_histogram" | "valid_rounds">[]): TcBucket[] {
  const acc = new Map<number, number>();
  for (const t of tables) {
    for (const b of t.tc_histogram ?? []) {
      const w = typeof b.count === "number" ? b.count : b.freq * (t.valid_rounds ?? 0);
      if (!(w > 0)) continue;
      acc.set(b.tc, (acc.get(b.tc) ?? 0) + w);
    }
  }
  const total = [...acc.values()].reduce((a, b) => a + b, 0);
  if (total <= 0) return [];
  return [...acc.entries()].sort((a, b) => a[0] - b[0]).map(([tc, count]) => ({ tc, count, freq: count / total }));
}

export type EquityPoint = {
  ts: number;
  bankroll: number;
  net: number;
};

/**
 * Hypothetical bankroll after each settled paper bet, in settlement order,
 * anchored so that the last point equals ``endBankroll`` (the ledger's current
 * bankroll). Anchoring at the end keeps the curve correct when ``bets`` is only
 * the most recent part of the ledger. A leading point before the first bet is
 * included. Open and void bets are ignored.
 */
export function equityCurve(bets: readonly PaperBet[], endBankroll: number): EquityPoint[] {
  const settled = bets
    .filter((b) => b.status === "settled" && typeof b.outcome_net === "number")
    .map((b) => ({ ts: b.settled_ts ?? b.ts, net: b.outcome_net as number }))
    .sort((a, b) => a.ts - b.ts);
  if (!settled.length) return [];
  const total = settled.reduce((a, b) => a + b.net, 0);
  const start = endBankroll - total;
  const out: EquityPoint[] = [{ ts: settled[0]!.ts, bankroll: start, net: 0 }];
  let cum = 0;
  for (const s of settled) {
    cum += s.net;
    out.push({ ts: s.ts, bankroll: start + cum, net: cum });
  }
  return out;
}

export type PaperOutcome = "open" | "void" | "win" | "loss" | "push";

/** Display outcome of a paper bet, derived from its status and simulated net. */
export function paperOutcome(b: Pick<PaperBet, "status" | "outcome_net">): PaperOutcome {
  if (b.status === "open") return "open";
  if (b.status === "void" || b.outcome_net === null) return "void";
  return b.outcome_net > 0 ? "win" : b.outcome_net < 0 ? "loss" : "push";
}

const VERDICT_LABEL: Record<AnalyticsVerdict, string> = {
  worth_studying: "Worth studying",
  unfavourable: "Unfavourable",
  insufficient_data: "Insufficient data",
};

export function verdictLabel(v: string | null | undefined): string {
  if (!v) return "—";
  return VERDICT_LABEL[v as AnalyticsVerdict] ?? v.replace(/_/g, " ");
}

export function verdictColor(v: string | null | undefined): string {
  switch (v) {
    case "worth_studying":
      return COLORS.green;
    case "unfavourable":
      return COLORS.red;
    case "insufficient_data":
      return COLORS.grey;
    default:
      return COLORS.fgDim;
  }
}

/** Sort rank: worth studying first, unknown verdicts last. */
export function verdictRank(v: string | null | undefined): number {
  return v === "worth_studying" ? 3 : v === "insufficient_data" ? 2 : v === "unfavourable" ? 1 : 0;
}
