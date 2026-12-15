/**
 * Sorting and filtering of dashboard table rows. Pure functions (unit tested).
 */
import type { Condition, CountStatus, TableRow } from "../api/types";

export type SortKey =
  | "provider"
  | "table"
  | "running_count"
  | "true_count"
  | "decks_remaining"
  | "penetration"
  | "advantage"
  | "confidence"
  | "wager"
  | "min_bet"
  | "seats"
  | "phase"
  | "connection"
  | "age"
  | "condition";

export type SortDir = "asc" | "desc";

export interface SortState {
  key: SortKey;
  dir: SortDir;
}

export interface TableFilters {
  search: string;
  /** empty = all providers */
  providers: string[];
  /** empty = all conditions */
  conditions: Condition[];
  minTrueCount: number | null;
  /** fraction, e.g. 0.005 = +0.5% */
  minAdvantage: number | null;
  /** percent 0..100 */
  minPenetration: number | null;
  /** fraction 0..1 */
  minConfidence: number | null;
  minBetFrom: number | null;
  minBetTo: number | null;
  hideUnsupported: boolean;
}

export const EMPTY_FILTERS: TableFilters = {
  search: "",
  providers: [],
  conditions: [],
  minTrueCount: null,
  minAdvantage: null,
  minPenetration: null,
  minConfidence: null,
  minBetFrom: null,
  minBetTo: null,
  hideUnsupported: false,
};

/**
 * Estimated advantage usable for ranking / filtering: a grey row has no
 * trustworthy signal, so its (possibly positive) estimate never ranks it.
 */
export function rankableAdvantage(row: TableRow): number | null {
  return row.advantage && row.condition !== "grey" ? row.advantage.mean : null;
}

export const CONDITION_RANK: Record<Condition, number> = { green: 3, yellow: 2, red: 1, grey: 0 };
const CONNECTION_RANK: Record<string, number> = { connected: 2, reconnecting: 1, disconnected: 0 };

/** Age in seconds of a row: server staleness at receipt + client time elapsed since. */
export function rowAge(row: TableRow, receivedAtMs: number | undefined, nowMs: number): number | null {
  if (row.staleness_s === null || row.staleness_s === undefined) {
    return row.last_update_ts ? Math.max(0, nowMs / 1000 - row.last_update_ts) : null;
  }
  const since = receivedAtMs !== undefined ? Math.max(0, (nowMs - receivedAtMs) / 1000) : 0;
  return row.staleness_s + since;
}

/** Sort value for a column; null sorts last regardless of direction. */
export function sortValue(row: TableRow, key: SortKey, age: number | null): number | string | null {
  const c = row.count;
  switch (key) {
    case "provider":
      return (row.provider_name || row.provider).toLowerCase();
    case "table":
      return row.table_name.toLowerCase();
    case "running_count":
      return c.status === "unsupported" ? null : c.running_count;
    case "true_count":
      return c.status === "unsupported" ? null : c.true_count;
    case "decks_remaining":
      return c.decks_remaining;
    case "penetration":
      return c.penetration_pct;
    case "advantage":
      return rankableAdvantage(row);
    case "confidence":
      return c.confidence;
    case "wager":
      return row.wager ? row.wager.amount : null;
    case "min_bet":
      return row.min_bet;
    case "seats":
      return row.seats_available;
    case "phase":
      return String(row.phase);
    case "connection":
      return CONNECTION_RANK[row.connection] ?? -1;
    case "age":
      return age;
    case "condition":
      return CONDITION_RANK[row.condition];
  }
}

export function compareValues(a: number | string | null, b: number | string | null): number {
  if (a === null && b === null) return 0;
  if (a === null) return 1;
  if (b === null) return -1;
  if (typeof a === "number" && typeof b === "number") return a - b;
  return String(a).localeCompare(String(b));
}

/** Stable sort; nulls always last; ties broken by condition then table name. */
export function sortRows(rows: TableRow[], sort: SortState, ages: Record<string, number | null> = {}): TableRow[] {
  const sign = sort.dir === "asc" ? 1 : -1;
  return rows
    .map((row, i) => ({ row, i, v: sortValue(row, sort.key, ages[row.table_id] ?? null) }))
    .sort((x, y) => {
      if (x.v === null || y.v === null) {
        const c = compareValues(x.v, y.v);
        if (c !== 0) return c;
      } else {
        const c = compareValues(x.v, y.v) * sign;
        if (c !== 0) return c;
      }
      const cond = CONDITION_RANK[y.row.condition] - CONDITION_RANK[x.row.condition];
      if (cond !== 0) return cond;
      const adv = (rankableAdvantage(y.row) ?? -Infinity) - (rankableAdvantage(x.row) ?? -Infinity);
      if (adv !== 0 && Number.isFinite(adv)) return adv;
      const name = x.row.table_name.localeCompare(y.row.table_name);
      return name !== 0 ? name : x.i - y.i;
    })
    .map((x) => x.row);
}

export function isUnsupported(row: TableRow): boolean {
  const st: CountStatus = row.count.status;
  return st === "unsupported" || row.rules.unsupported_variations.length > 0 || row.shuffle_method === "csm" || row.shuffle_method === "every_round";
}

export function filterRows(rows: TableRow[], f: TableFilters): TableRow[] {
  const q = f.search.trim().toLowerCase();
  return rows.filter((r) => {
    if (q) {
      const hay = `${r.table_name} ${r.provider_name} ${r.provider} ${r.casino ?? ""} ${r.table_id} ${r.rules_label}`.toLowerCase();
      if (!hay.includes(q)) return false;
    }
    if (f.providers.length && !f.providers.includes(r.provider)) return false;
    if (f.conditions.length && !f.conditions.includes(r.condition)) return false;
    if (f.hideUnsupported && isUnsupported(r)) return false;
    if (f.minTrueCount !== null) {
      if (r.count.true_count === null || r.count.status === "unsupported" || r.count.true_count < f.minTrueCount) return false;
    }
    if (f.minAdvantage !== null) {
      const a = rankableAdvantage(r);
      if (a === null || a < f.minAdvantage) return false;
    }
    if (f.minPenetration !== null && r.count.penetration_pct < f.minPenetration) return false;
    if (f.minConfidence !== null && r.count.confidence < f.minConfidence) return false;
    if (f.minBetFrom !== null && (r.min_bet === null || r.min_bet < f.minBetFrom)) return false;
    if (f.minBetTo !== null && (r.min_bet === null || r.min_bet > f.minBetTo)) return false;
    return true;
  });
}

export function activeFilterCount(f: TableFilters): number {
  let n = 0;
  if (f.search.trim()) n++;
  if (f.providers.length) n++;
  if (f.conditions.length) n++;
  for (const v of [f.minTrueCount, f.minAdvantage, f.minPenetration, f.minConfidence, f.minBetFrom, f.minBetTo]) if (v !== null) n++;
  if (f.hideUnsupported) n++;
  return n;
}

export interface Summary {
  total: number;
  green: number;
  yellow: number;
  red: number;
  grey: number;
  /** best true count among non-grey rows with a valid count */
  bestTc: { value: number; row: TableRow } | null;
  /** best mean advantage among recommendable (non-grey) rows */
  bestAdvantage: { value: number; row: TableRow } | null;
  simulated: number;
}

export function summarize(rows: TableRow[]): Summary {
  const s: Summary = { total: rows.length, green: 0, yellow: 0, red: 0, grey: 0, bestTc: null, bestAdvantage: null, simulated: 0 };
  for (const r of rows) {
    s[r.condition]++;
    if (r.is_simulated) s.simulated++;
    if (r.count.status === "valid" && r.count.true_count !== null && r.condition !== "grey") {
      if (!s.bestTc || r.count.true_count > s.bestTc.value) s.bestTc = { value: r.count.true_count, row: r };
    }
    if (r.advantage && r.condition !== "grey") {
      if (!s.bestAdvantage || r.advantage.mean > s.bestAdvantage.value) s.bestAdvantage = { value: r.advantage.mean, row: r };
    }
  }
  return s;
}
