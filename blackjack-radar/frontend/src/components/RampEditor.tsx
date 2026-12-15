/** Editor for a bet ramp: true-count floor -> units (JSON object with string keys). */
import { useEffect, useMemo, useState } from "react";
import { COLORS } from "../lib/theme";
import { NumberInput } from "./ui";

export type Ramp = Record<string, number>;

/** Sorted [tc, units] pairs of a ramp. */
export function rampEntries(ramp: Ramp): [number, number][] {
  return Object.entries(ramp)
    .map(([k, v]) => [Number(k), v] as [number, number])
    .filter(([k, v]) => Number.isFinite(k) && Number.isFinite(v))
    .sort((a, b) => a[0] - b[0]);
}

export function entriesToRamp(entries: [number, number][]): Ramp {
  const out: Ramp = {};
  for (const [k, v] of entries) out[String(k)] = v;
  return out;
}

/** Validation messages for ramp rows as edited (empty = OK). Rows may contain duplicate true counts. */
export function validateRampEntries(entries: [number, number][], maxUnits?: number): string[] {
  const errs: string[] = [];
  const tcs = entries.map(([tc]) => tc);
  const dups = [...new Set(tcs.filter((tc, i) => tcs.indexOf(tc) !== i))];
  if (dups.length) errs.push(`duplicate true counts: ${dups.join(", ")}`);
  const e = [...entries].filter(([k, v]) => Number.isFinite(k) && Number.isFinite(v)).sort((a, b) => a[0] - b[0]);
  for (const [tc, u] of e) {
    if (u < 0) errs.push(`TC ${tc}: units must be ≥ 0`);
    if (maxUnits !== undefined && u > maxUnits) errs.push(`TC ${tc}: ${u} units exceeds the maximum of ${maxUnits}`);
  }
  for (let i = 1; i < e.length; i++) {
    if (e[i]![0] !== e[i - 1]![0] && e[i]![1] < e[i - 1]![1]) errs.push("ramp should be non-decreasing in true count");
  }
  return [...new Set(errs)];
}

/** Validation messages for a ramp (empty = OK). */
export function validateRamp(ramp: Ramp, maxUnits?: number): string[] {
  return validateRampEntries(rampEntries(ramp), maxUnits);
}

function sameRamp(a: [number, number][], b: [number, number][]): boolean {
  const sa = [...a].sort((x, y) => x[0] - y[0] || x[1] - y[1]);
  const sb = [...b].sort((x, y) => x[0] - y[0] || x[1] - y[1]);
  return sa.length === sb.length && sa.every((e, i) => e[0] === sb[i]![0] && e[1] === sb[i]![1]);
}

/**
 * The rows are edited locally (in their own order, no re-sorting under the
 * cursor). A change is only emitted through `onChange` while no two rows share
 * a true count: a ramp object cannot hold duplicates, so emitting would
 * silently drop a row. While rows collide, `onErrorsChange` reports the error
 * so the parent can block saving / running.
 */
export function RampEditor({
  value,
  onChange,
  maxUnits,
  idPrefix = "ramp",
  onErrorsChange,
}: {
  value: Ramp;
  onChange: (r: Ramp) => void;
  maxUnits?: number;
  idPrefix?: string;
  /** local (not yet emitted) validation errors, e.g. duplicate true counts; [] when the rows are consistent */
  onErrorsChange?: (errors: string[]) => void;
}) {
  const [rows, setRows] = useState<[number, number][]>(() => rampEntries(value));
  // adopt external changes (load, revert); our own emitted value compares equal and is ignored
  useEffect(() => {
    setRows((cur) => (sameRamp(cur, rampEntries(value)) ? cur : rampEntries(value)));
  }, [value]);
  const errors = useMemo(() => validateRampEntries(rows, maxUnits), [rows, maxUnits]);
  const hasDuplicates = useMemo(() => new Set(rows.map((r) => r[0])).size !== rows.length, [rows]);
  const localErrors = useMemo(() => (hasDuplicates ? errors.filter((e) => e.startsWith("duplicate")) : []), [hasDuplicates, errors]);
  const localKey = localErrors.join("|");
  useEffect(() => {
    onErrorsChange?.(localKey ? localKey.split("|") : []);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [localKey]);
  useEffect(() => () => onErrorsChange?.([]), []); // eslint-disable-line react-hooks/exhaustive-deps
  const peak = Math.max(1, ...rows.map((e) => e[1]));
  const commit = (next: [number, number][]) => {
    setRows(next);
    if (new Set(next.map((r) => r[0])).size === next.length) onChange(entriesToRamp(next));
  };
  const update = (i: number, tc: number | null, units: number | null) => {
    const next = rows.map((e) => [...e] as [number, number]);
    const row = next[i];
    if (!row) return;
    if (tc !== null) row[0] = tc;
    if (units !== null) row[1] = units;
    commit(next);
  };
  return (
    <div className="flex flex-col gap-1">
      <div className="grid grid-cols-[64px_64px_1fr_24px] gap-1.5 label">
        <span>TC ≥</span>
        <span>Units</span>
        <span />
        <span />
      </div>
      {rows.map(([tc, u], i) => (
        <div key={`${i}`} className="grid grid-cols-[64px_64px_1fr_24px] gap-1.5 items-center">
          <NumberInput ariaLabel={`ramp row ${i + 1} true count`} id={`${idPrefix}-tc-${i}`} value={tc} step={1} onChange={(v) => update(i, v, null)} />
          <NumberInput ariaLabel={`ramp row ${i + 1} units`} id={`${idPrefix}-u-${i}`} value={u} step={0.5} min={0} onChange={(v) => update(i, null, v)} />
          <span className="h-2 bg-ink-700 rounded-[1px] overflow-hidden">
            <span className="block h-full" style={{ width: `${(u / peak) * 100}%`, background: COLORS.accent, opacity: 0.7 }} />
          </span>
          <button type="button" className="text-fg-mute hover:text-cond-red cursor-pointer" aria-label={`remove ramp row ${i + 1}`} onClick={() => commit(rows.filter((_, k) => k !== i))}>
            ✕
          </button>
        </div>
      ))}
      <div className="flex gap-2 mt-1">
        <button
          type="button"
          className="btn h-6"
          onClick={() => {
            const maxTc = rows.length ? Math.max(...rows.map((r) => r[0])) : null;
            const last = rows.find((r) => r[0] === maxTc);
            commit([...rows, last ? [last[0] + 1, last[1]] : [1, 1]]);
          }}
        >
          + Row
        </button>
      </div>
      {errors.length ? (
        <div className="text-[11px] text-cond-yellow" role={hasDuplicates ? "alert" : undefined}>
          {errors.join(" · ")}
          {hasDuplicates ? " — not applied until every row has a different true count" : ""}
        </div>
      ) : null}
    </div>
  );
}
