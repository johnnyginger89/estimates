/** Editor for a bet ramp: true-count floor -> units (JSON object with string keys). */
import { useMemo } from "react";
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

/** Validation messages for a ramp (empty = OK). */
export function validateRamp(ramp: Ramp, maxUnits?: number): string[] {
  const e = rampEntries(ramp);
  const errs: string[] = [];
  const keys = Object.keys(ramp).map(Number);
  if (new Set(keys).size !== keys.length) errs.push("duplicate true counts");
  for (const [tc, u] of e) {
    if (u < 0) errs.push(`TC ${tc}: units must be ≥ 0`);
    if (maxUnits !== undefined && u > maxUnits) errs.push(`TC ${tc}: ${u} units exceeds the maximum of ${maxUnits}`);
  }
  for (let i = 1; i < e.length; i++) {
    if (e[i]![1] < e[i - 1]![1]) errs.push("ramp should be non-decreasing in true count");
  }
  return [...new Set(errs)];
}

export function RampEditor({ value, onChange, maxUnits, idPrefix = "ramp" }: { value: Ramp; onChange: (r: Ramp) => void; maxUnits?: number; idPrefix?: string }) {
  const entries = useMemo(() => rampEntries(value), [value]);
  const errors = validateRamp(value, maxUnits);
  const peak = Math.max(1, ...entries.map((e) => e[1]));
  const update = (i: number, tc: number | null, units: number | null) => {
    const next = entries.map((e) => [...e] as [number, number]);
    const row = next[i];
    if (!row) return;
    if (tc !== null) row[0] = tc;
    if (units !== null) row[1] = units;
    onChange(entriesToRamp(next));
  };
  return (
    <div className="flex flex-col gap-1">
      <div className="grid grid-cols-[64px_64px_1fr_24px] gap-1.5 label">
        <span>TC ≥</span>
        <span>Units</span>
        <span />
        <span />
      </div>
      {entries.map(([tc, u], i) => (
        <div key={`${i}`} className="grid grid-cols-[64px_64px_1fr_24px] gap-1.5 items-center">
          <NumberInput ariaLabel={`ramp row ${i + 1} true count`} id={`${idPrefix}-tc-${i}`} value={tc} step={1} onChange={(v) => update(i, v, null)} />
          <NumberInput ariaLabel={`ramp row ${i + 1} units`} id={`${idPrefix}-u-${i}`} value={u} step={0.5} min={0} onChange={(v) => update(i, null, v)} />
          <span className="h-2 bg-ink-700 rounded-[1px] overflow-hidden">
            <span className="block h-full" style={{ width: `${(u / peak) * 100}%`, background: COLORS.accent, opacity: 0.7 }} />
          </span>
          <button type="button" className="text-fg-mute hover:text-cond-red cursor-pointer" aria-label={`remove ramp row ${i + 1}`} onClick={() => onChange(entriesToRamp(entries.filter((_, k) => k !== i)))}>
            ✕
          </button>
        </div>
      ))}
      <div className="flex gap-2 mt-1">
        <button
          type="button"
          className="btn h-6"
          onClick={() => {
            const last = entries[entries.length - 1];
            onChange(entriesToRamp([...entries, last ? [last[0] + 1, last[1]] : [1, 1]]));
          }}
        >
          + Row
        </button>
      </div>
      {errors.length ? <div className="text-[11px] text-cond-yellow">{errors.join(" · ")}</div> : null}
    </div>
  );
}
