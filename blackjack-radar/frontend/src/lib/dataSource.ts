/** Data-source classification of table rows (simulated / replay / live). */
import type { TableRow } from "../api/types";

/** A row replaying a recorded session: never live data, whatever `is_simulated` says. */
export function isReplayRow(row: Pick<TableRow, "source" | "is_replay" | "provider">): boolean {
  return row.source === "replay" || row.is_replay === true || row.provider === "replay";
}
