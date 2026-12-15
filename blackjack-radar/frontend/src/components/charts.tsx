/** Recharts wrappers styled for the dark terminal theme. */
import {
  Area,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ComposedChart,
  Legend,
  Line,
  LineChart,
  ReferenceArea,
  ReferenceDot,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { AdvantageCurvePoint, CompositionRank, HistoryPoint } from "../api/types";
import { fmtNum, fmtPct, fmtSigned, fmtSignedPct, fmtTime } from "../lib/format";
import { COLORS, TOOLTIP_STYLE } from "../lib/theme";

const AXIS = { stroke: COLORS.lineStrong, tickLine: false, tick: { fontSize: 10.5 } } as const;

// ------------------------------------------------------------------ count history
export interface CountSeriesPoint {
  i: number;
  ts: number;
  tc: number | null;
  rc: number;
  valid: number | null;
  shoe: string;
  status: string;
}

/** Converts tracker history into chart points; invalid/incomplete TCs are kept but drawn separately. */
export function toCountSeries(history: HistoryPoint[]): { points: CountSeriesPoint[]; shoeStarts: { i: number; label: string }[] } {
  const points: CountSeriesPoint[] = [];
  const shoeStarts: { i: number; label: string }[] = [];
  let lastShoe: string | null = null;
  history.forEach((h, i) => {
    if (h.shoe_id !== lastShoe) {
      if (lastShoe !== null || h.kind === "new_shoe") shoeStarts.push({ i, label: h.shoe_id });
      lastShoe = h.shoe_id;
    }
    const tc = h.true_count_raw ?? h.true_count;
    points.push({
      i,
      ts: h.ts,
      tc,
      rc: h.running_count,
      valid: h.status === "valid" ? tc : null,
      shoe: h.shoe_id,
      status: h.status,
    });
  });
  return { points, shoeStarts };
}

function shoeLabel(id: string): string {
  const m = /(\d+)$/.exec(id);
  return m ? `S${m[1]}` : "shoe";
}

export function CountHistoryChart({
  history,
  field,
  height = 190,
}: {
  history: HistoryPoint[];
  field: "tc" | "rc";
  height?: number;
}) {
  const { points, shoeStarts } = toCountSeries(history);
  const color = field === "tc" ? COLORS.accent : "#a78bfa";
  return (
    <ResponsiveContainer width="100%" height={height}>
      <ComposedChart data={points} margin={{ top: 8, right: 12, bottom: 0, left: -12 }}>
        <CartesianGrid vertical={false} />
        <XAxis dataKey="i" {...AXIS} type="number" domain={["dataMin", "dataMax"]} tickFormatter={(i: number) => fmtTime(points[i]?.ts)} minTickGap={60} />
        <YAxis {...AXIS} width={44} tickFormatter={(v: number) => fmtNum(v, field === "tc" ? 0 : 0)} allowDecimals={false} />
        <ReferenceLine y={0} stroke={COLORS.fgMute} strokeDasharray="3 3" />
        {field === "tc" ? (
          <>
            <ReferenceArea y1={2} y2={99} fill={COLORS.green} fillOpacity={0.05} ifOverflow="hidden" />
            <ReferenceLine y={1} stroke={COLORS.green} strokeOpacity={0.35} strokeDasharray="2 4" />
          </>
        ) : null}
        {shoeStarts.map((s) => (
          <ReferenceLine
            key={`${s.i}-${s.label}`}
            x={s.i}
            stroke={COLORS.yellow}
            strokeOpacity={0.7}
            strokeDasharray="4 3"
            label={{ value: shoeLabel(s.label), position: "insideTopLeft", fill: COLORS.yellow, fontSize: 10 }}
          />
        ))}
        <Tooltip
          {...TOOLTIP_STYLE}
          labelFormatter={(i) => {
            const p = points[Number(i)];
            return p ? `${fmtTime(p.ts)} · ${p.shoe} · ${p.status}` : "";
          }}
          formatter={(v, name) => [typeof v === "number" ? fmtSigned(v, field === "tc" ? 2 : 1) : "—", String(name)]}
        />
        {field === "tc" ? (
          <>
            <Line type="stepAfter" dataKey="tc" name="TC (any status)" stroke={COLORS.fgMute} strokeWidth={1} dot={false} isAnimationActive={false} connectNulls={false} />
            <Line type="stepAfter" dataKey="valid" name="True count" stroke={color} strokeWidth={1.6} dot={false} isAnimationActive={false} connectNulls={false} />
          </>
        ) : (
          <>
            <Area type="stepAfter" dataKey="rc" name="Running count" stroke={color} fill={color} fillOpacity={0.08} strokeWidth={1.5} isAnimationActive={false} />
          </>
        )}
      </ComposedChart>
    </ResponsiveContainer>
  );
}

// ------------------------------------------------------------------ EV vs TC
export function EvCurveChart({
  curve,
  currentTc,
  breakEvenTc,
  height = 190,
}: {
  curve: AdvantageCurvePoint[];
  currentTc: number | null;
  breakEvenTc?: number | null;
  height?: number;
}) {
  const data = curve.map((p) => ({ tc: p.tc, ev: p.ev, band: [p.ev - 1.96 * p.se, p.ev + 1.96 * p.se] as [number, number] }));
  const cur = currentTc !== null ? interpolate(curve, currentTc) : null;
  return (
    <ResponsiveContainer width="100%" height={height}>
      <ComposedChart data={data} margin={{ top: 8, right: 12, bottom: 0, left: -4 }}>
        <CartesianGrid vertical={false} />
        <XAxis dataKey="tc" {...AXIS} type="number" domain={["dataMin", "dataMax"]} ticks={evTicks(curve)} tickFormatter={(v: number) => fmtSigned(v, 0)} />
        <YAxis {...AXIS} width={52} tickFormatter={(v: number) => fmtSignedPct(v, 1)} />
        <ReferenceLine y={0} stroke={COLORS.fgMute} strokeDasharray="3 3" />
        {breakEvenTc !== null && breakEvenTc !== undefined ? (
          <ReferenceLine x={breakEvenTc} stroke={COLORS.yellow} strokeDasharray="2 3" label={{ value: "break-even", fill: COLORS.yellow, fontSize: 10, position: "insideTopRight" }} />
        ) : null}
        <Tooltip
          {...TOOLTIP_STYLE}
          labelFormatter={(v) => `TC ${fmtSigned(Number(v), 1)}`}
          formatter={(v, name) => {
            if (Array.isArray(v)) return [`${fmtSignedPct(Number(v[0]))} … ${fmtSignedPct(Number(v[1]))}`, "95% band"];
            return [fmtSignedPct(Number(v), 2), String(name)];
          }}
        />
        <Area dataKey="band" name="95% band" stroke="none" fill={COLORS.accent} fillOpacity={0.12} isAnimationActive={false} />
        <Line dataKey="ev" name="EV" stroke={COLORS.accent} strokeWidth={1.8} dot={false} isAnimationActive={false} />
        {cur !== null && currentTc !== null ? (
          <ReferenceDot x={currentTc} y={cur} r={4} fill={cur > 0 ? COLORS.green : COLORS.red} stroke="#05070a" ifOverflow="extendDomain" />
        ) : null}
        {currentTc !== null ? <ReferenceLine x={currentTc} stroke={COLORS.fgDim} strokeOpacity={0.5} label={{ value: "now", fill: COLORS.fgDim, fontSize: 10, position: "insideBottomRight" }} /> : null}
      </ComposedChart>
    </ResponsiveContainer>
  );
}

/** Even integer ticks across the curve's TC range. */
function evTicks(curve: AdvantageCurvePoint[]): number[] {
  if (!curve.length) return [];
  const lo = Math.ceil(Math.min(...curve.map((p) => p.tc)) / 2) * 2;
  const hi = Math.floor(Math.max(...curve.map((p) => p.tc)) / 2) * 2;
  const out: number[] = [];
  for (let t = lo; t <= hi; t += 2) out.push(t);
  return out;
}

/** Linear interpolation of the EV curve at `tc` (clamped). */
export function interpolate(curve: AdvantageCurvePoint[], tc: number): number | null {
  if (!curve.length) return null;
  const sorted = [...curve].sort((a, b) => a.tc - b.tc);
  const first = sorted[0]!;
  const last = sorted[sorted.length - 1]!;
  if (tc <= first.tc) return first.ev;
  if (tc >= last.tc) return last.ev;
  for (let k = 1; k < sorted.length; k++) {
    const a = sorted[k - 1]!;
    const b = sorted[k]!;
    if (tc <= b.tc) return a.ev + ((b.ev - a.ev) * (tc - a.tc)) / (b.tc - a.tc);
  }
  return last.ev;
}

// ------------------------------------------------------------------ composition
/** Colour a rank by whether its surplus/deficit vs a neutral shoe favours the player (high cards rich = good). */
export function compositionColor(rank: string, rich: number): string {
  const high = rank === "10" || rank === "T" || rank === "A";
  const low = ["2", "3", "4", "5", "6"].includes(rank);
  if (Math.abs(rich) <= 0.5 || (!high && !low)) return COLORS.accent;
  const good = high ? rich > 0 : rich < 0;
  return good ? COLORS.green : COLORS.red;
}

export const COMPOSITION_RANKS: CompositionRank[] = ["2", "3", "4", "5", "6", "7", "8", "9", "T", "A"];

/** Per-rank composition rows: remaining vs initial, and surplus vs a neutral (proportional) shoe. */
export function compositionRows(remaining: Partial<Record<CompositionRank, number>>, decks: number) {
  const totalRemaining = COMPOSITION_RANKS.reduce((a, r) => a + (remaining[r] ?? 0), 0);
  const share = totalRemaining / (52 * decks);
  return COMPOSITION_RANKS.map((r) => {
    const initial = (r === "T" ? 16 : 4) * decks;
    const rem = remaining[r] ?? 0;
    const expected = initial * share;
    return {
      rank: r === "T" ? "10" : r,
      initial,
      remaining: rem,
      pctRemaining: initial ? rem / initial : 0,
      expected,
      rich: rem - expected,
    };
  });
}

/**
 * Remaining share of each rank vs its initial count. The dashed line is the
 * share of the whole shoe remaining: bars above it are ranks the remaining
 * shoe is rich in (green = favourable for the player, red = unfavourable).
 */
export function CompositionChart({
  remaining,
  decks,
  height = 200,
}: {
  remaining: Partial<Record<CompositionRank, number>>;
  decks: number;
  height?: number;
}) {
  const data = compositionRows(remaining, decks);
  const totalRemaining = data.reduce((a, d) => a + d.remaining, 0);
  const share = totalRemaining / (52 * decks);
  return (
    <ResponsiveContainer width="100%" height={height}>
      <BarChart data={data} margin={{ top: 14, right: 8, bottom: 0, left: -8 }} barCategoryGap="22%">
        <CartesianGrid vertical={false} />
        <XAxis dataKey="rank" {...AXIS} />
        <YAxis {...AXIS} width={44} domain={[0, 1]} ticks={[0, 0.25, 0.5, 0.75, 1]} tickFormatter={(v: number) => fmtPct(v, 0)} />
        <ReferenceLine
          y={share}
          stroke={COLORS.yellow}
          strokeDasharray="4 3"
        />
        <Tooltip
          {...TOOLTIP_STYLE}
          labelFormatter={(r) => `Rank ${String(r)}`}
          formatter={(_v, _n, item) => {
            const p = (item as { payload?: (typeof data)[number] }).payload;
            if (!p) return ["", ""];
            return [`${p.remaining} of ${p.initial} (${fmtPct(p.pctRemaining, 0)}) · ${fmtSigned(p.rich, 1)} vs neutral`, "Remaining"];
          }}
        />
        <Bar dataKey="pctRemaining" name="Remaining" isAnimationActive={false} radius={[1, 1, 0, 0]}>
          {data.map((d) => (
            <Cell key={d.rank} fill={compositionColor(d.rank, d.rich)} fillOpacity={0.85} />
          ))}
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  );
}

/** Horizontal bar chart (category on the Y axis) for per-table comparisons. */
export function HBarChart({
  data,
  labelKey,
  valueKey,
  name,
  height,
  valueFormat,
  colorFor,
  domain,
}: {
  data: Record<string, number | string>[];
  labelKey: string;
  valueKey: string;
  name: string;
  height?: number;
  valueFormat?: (v: number) => string;
  colorFor?: (row: Record<string, number | string>) => string;
  domain?: [number, number];
}) {
  const h = height ?? Math.max(120, data.length * 22 + 30);
  return (
    <ResponsiveContainer width="100%" height={h}>
      <BarChart data={data} layout="vertical" margin={{ top: 4, right: 16, bottom: 0, left: 4 }} barCategoryGap="22%">
        <CartesianGrid horizontal={false} />
        <XAxis type="number" {...AXIS} domain={domain ?? [0, "auto"]} tickFormatter={valueFormat ? (v: number) => valueFormat(v) : undefined} />
        <YAxis type="category" dataKey={labelKey} {...AXIS} width={130} interval={0} />
        <Tooltip {...TOOLTIP_STYLE} formatter={(v) => [valueFormat ? valueFormat(Number(v)) : String(v), name]} />
        <Bar dataKey={valueKey} name={name} isAnimationActive={false}>
          {data.map((d, i) => (
            <Cell key={i} fill={colorFor ? colorFor(d) : COLORS.accent} fillOpacity={0.85} />
          ))}
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  );
}

// ------------------------------------------------------------------ histogram / series
export function Histogram({
  data,
  xKey,
  yKey,
  height = 200,
  xFormat,
  yFormat,
  colorFor,
  name,
}: {
  data: Record<string, number | string>[];
  xKey: string;
  yKey: string;
  height?: number;
  xFormat?: (v: number | string) => string;
  yFormat?: (v: number) => string;
  colorFor?: (row: Record<string, number | string>) => string;
  name: string;
}) {
  return (
    <ResponsiveContainer width="100%" height={height}>
      <BarChart data={data} margin={{ top: 8, right: 8, bottom: 0, left: -6 }}>
        <CartesianGrid vertical={false} />
        <XAxis dataKey={xKey} {...AXIS} tickFormatter={xFormat ? (v: number | string) => xFormat(v) : undefined} interval="preserveStartEnd" />
        <YAxis {...AXIS} width={48} tickFormatter={yFormat ? (v: number) => yFormat(v) : undefined} />
        <Tooltip
          {...TOOLTIP_STYLE}
          labelFormatter={(v) => (xFormat ? xFormat(v as number | string) : String(v))}
          formatter={(v) => [yFormat ? yFormat(Number(v)) : String(v), name]}
        />
        <Bar dataKey={yKey} name={name} isAnimationActive={false}>
          {data.map((d, i) => (
            <Cell key={i} fill={colorFor ? colorFor(d) : COLORS.accent} fillOpacity={0.85} />
          ))}
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  );
}

export interface SeriesSpec {
  key: string;
  name: string;
  color: string;
  dashed?: boolean;
}

export function SeriesChart({
  data,
  xKey,
  series,
  height = 220,
  xFormat,
  yFormat,
  zeroLine,
  xType = "number",
}: {
  data: Record<string, number | string | null>[];
  xKey: string;
  series: SeriesSpec[];
  height?: number;
  xFormat?: (v: number) => string;
  yFormat?: (v: number) => string;
  zeroLine?: number;
  xType?: "number" | "category";
}) {
  return (
    <ResponsiveContainer width="100%" height={height}>
      <LineChart data={data} margin={{ top: 8, right: 12, bottom: 0, left: -4 }}>
        <CartesianGrid vertical={false} />
        <XAxis dataKey={xKey} {...AXIS} type={xType} domain={xType === "number" ? ["dataMin", "dataMax"] : undefined} tickFormatter={xFormat ? (v: number) => xFormat(v) : undefined} minTickGap={40} />
        <YAxis {...AXIS} width={56} tickFormatter={yFormat ? (v: number) => yFormat(v) : undefined} domain={["auto", "auto"]} />
        {zeroLine !== undefined ? <ReferenceLine y={zeroLine} stroke={COLORS.fgMute} strokeDasharray="3 3" /> : null}
        <Tooltip
          {...TOOLTIP_STYLE}
          labelFormatter={(v) => (xFormat ? xFormat(Number(v)) : String(v))}
          formatter={(v, name) => [yFormat ? yFormat(Number(v)) : String(v), String(name)]}
        />
        {series.length > 1 ? <Legend iconSize={8} wrapperStyle={{ fontSize: 11 }} /> : null}
        {series.map((s) => (
          <Line
            key={s.key}
            type="monotone"
            dataKey={s.key}
            name={s.name}
            stroke={s.color}
            strokeWidth={1.6}
            strokeDasharray={s.dashed ? "4 3" : undefined}
            dot={false}
            isAnimationActive={false}
            connectNulls
          />
        ))}
      </LineChart>
    </ResponsiveContainer>
  );
}
