/**
 * Client-side effective condition of a table row (README "How it works", rule:
 * no recommendation when the data is stale or the table is disconnected).
 *
 * The backend greys stale rows itself, but it cannot do so while it is
 * unreachable: the last row received (possibly GREEN with a modelled wager)
 * would otherwise stay on screen indefinitely. The client therefore blocks a
 * row itself when
 *   - its age exceeds the backend `stale_after_s` (GET /api/settings, falling
 *     back to DEFAULT_STALE_AFTER_S), or
 *   - the live transport is down: the WebSocket is not open and REST polling
 *     is not currently succeeding.
 * A blocked row is rendered grey, carries no wager amount and sorts as grey.
 * When unsure, the row is blocked (safety first).
 */
import type { LiveState } from "../api/liveStore";
import type { TableRow } from "../api/types";

/** Backend default `stale_after_s` (bjradar.config), used until /api/settings is known. */
export const DEFAULT_STALE_AFTER_S = 30;

/** Short label shown instead of a wager for client-blocked rows. */
export const NO_REC_STALE = "no rec (stale/offline)";

export interface Freshness {
  /** staleness threshold in seconds */
  staleAfterS: number;
  /** the live transport is down (no data can currently arrive) */
  offline: boolean;
}

/** A table row as it must be rendered; `client_block` is set when the client blocked it. */
export type EffectiveRow = TableRow & { client_block?: string };

/**
 * True when no table data can currently arrive: the WebSocket is not open and
 * REST polling is not succeeding (never started, or the last poll failed).
 */
export function isTransportDown(live: Pick<LiveState, "wsStatus" | "transport" | "pollFailed">): boolean {
  if (live.wsStatus === "open") return false;
  return !(live.transport === "polling" && !live.pollFailed);
}

export function freshnessOf(live: Pick<LiveState, "wsStatus" | "transport" | "pollFailed" | "staleAfterS">): Freshness {
  return { staleAfterS: live.staleAfterS ?? DEFAULT_STALE_AFTER_S, offline: isTransportDown(live) };
}

/** Why the client blocks this row (null = not blocked by the client). */
export function clientBlockReason(row: TableRow, age: number | null, f: Freshness): string | null {
  if (f.offline) return "Backend unreachable (connection lost) — no recommendation";
  if (age !== null && age > f.staleAfterS) return `No update for ${Math.round(age)} s (> ${f.staleAfterS} s) — data stale, no recommendation`;
  if (row.stale) return row.condition_reason || "Table data is stale — no recommendation";
  return null;
}

/** Apply the client-side staleness / offline guard to a row. Returns the same object when nothing changes. */
export function effectiveRow<T extends TableRow>(row: T, age: number | null, f: Freshness): T & { client_block?: string } {
  const reason = clientBlockReason(row, age, f);
  if (reason === null) return row;
  const w = row.wager;
  return {
    ...row,
    stale: true,
    condition: "grey",
    condition_reason: row.condition === "grey" && row.stale && !f.offline && !(age !== null && age > f.staleAfterS) ? row.condition_reason : reason,
    wager: w
      ? {
          ...w,
          amount: 0,
          units: 0,
          kelly_optimal: 0,
          blocked_reasons: w.blocked_reasons.includes(reason) ? w.blocked_reasons : [reason, ...w.blocked_reasons],
        }
      : null,
    client_block: reason,
  };
}
