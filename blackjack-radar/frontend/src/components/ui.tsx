/** Small presentational building blocks for the terminal UI. */
import { useEffect, useRef, useState, type CSSProperties, type ReactNode, type ThHTMLAttributes } from "react";
import type { Condition, ConnectionState, CountStatus, SelfCalibration } from "../api/types";
import { CONDITION_COLOR, CONDITION_LABEL, COLORS, STATUS_COLOR } from "../lib/theme";

export function cx(...parts: (string | false | null | undefined)[]): string {
  return parts.filter(Boolean).join(" ");
}

// ------------------------------------------------------------------ panel
export function Panel({
  title,
  right,
  children,
  className,
  bodyClassName,
  id,
}: {
  title: ReactNode;
  right?: ReactNode;
  children: ReactNode;
  className?: string;
  bodyClassName?: string;
  id?: string;
}) {
  return (
    <section className={cx("panel flex flex-col min-w-0", className)} aria-labelledby={id ? `${id}-title` : undefined}>
      <header className="panel-head shrink-0">
        <h2 id={id ? `${id}-title` : undefined} className="truncate">
          {title}
        </h2>
        {right ? <div className="flex items-center gap-2 normal-case tracking-normal font-normal text-[11px]">{right}</div> : null}
      </header>
      <div className={cx("min-h-0 flex-1", bodyClassName ?? "p-3")}>{children}</div>
    </section>
  );
}

// ------------------------------------------------------------------ chips / badges
export function Chip({ color, children, title, solid }: { color: string; children: ReactNode; title?: string; solid?: boolean }) {
  return (
    <span
      className={cx("chip", title && "tip")}
      data-tip={title}
      tabIndex={title ? 0 : undefined}
      style={{
        color: solid ? "#05070a" : color,
        borderColor: `${color}${solid ? "" : "66"}`,
        background: solid ? color : `${color}14`,
      }}
    >
      {children}
    </span>
  );
}

export function SimBadge({ compact }: { compact?: boolean }) {
  return (
    <Chip color={COLORS.sim} title="Simulated data (synthetic game). Not a real casino table.">
      {compact ? "SIM" : "SIMULATED"}
    </Chip>
  );
}

export function ReplayBadge() {
  return (
    <Chip color={COLORS.sim} title="Replay of a recorded session. Not live data.">
      REPLAY
    </Chip>
  );
}

/** Row read by computer vision from screen pixels (a real observation unless also SIMULATED). */
export function VisionBadge() {
  return (
    <Chip color={COLORS.accent} title="Read by computer vision from screen captures (card recognition can miss or misread cards).">
      VISION
    </Chip>
  );
}

/** Row read with a recognition profile that has not been validated on real recordings. */
export function UncalibratedBadge() {
  return (
    <Chip
      color={COLORS.yellow}
      title="UNCALIBRATED profile: card recognition for this game has not been validated on real recordings. No advantage, no recommendation, no alerts."
    >
      UNCALIBRATED
    </Chip>
  );
}

/** Per-table self-calibration of a digital-UI profile: LEARNING n/N (behaves as uncalibrated) or SELF-CALIBRATED. */
export function SelfCalibrationBadge({ sc, showMismatches = true }: { sc: SelfCalibration; showMismatches?: boolean }) {
  const cal = sc.status === "calibrated";
  const acc = sc.accuracy == null ? "n/a" : `${(sc.accuracy * 100).toFixed(1)}%`;
  const tip =
    `${cal ? "SELF-CALIBRATED" : "LEARNING"}: ${sc.streak}/${sc.required} consecutive hands verified by the self-check ` +
    `(${sc.verified} verified, ${sc.mismatches} mismatches, ${sc.unverified} unverified; accuracy ${acc}). ` +
    (cal
      ? "Any mismatch relocks the table."
      : "Until the table proves itself it behaves as uncalibrated: no advantage, no recommendation, no alerts.") +
    " Not tested on a real Pragmatic Play stream.";
  return (
    <span className="inline-flex items-center gap-1" data-testid="self-calibration">
      <Chip color={cal ? COLORS.green : COLORS.yellow} title={tip}>
        {cal ? "SELF-CALIBRATED" : `LEARNING ${Math.min(sc.streak, sc.required)}/${sc.required}`}
      </Chip>
      {showMismatches ? (
        <Chip color={sc.mismatches > 0 ? COLORS.red : COLORS.grey} title="Self-check mismatches on this table (each one relocks it)">
          {sc.mismatches} mismatch{sc.mismatches === 1 ? "" : "es"}
        </Chip>
      ) : null}
    </span>
  );
}

/** Accuracy meter of the self-check: verified / (verified + mismatches), plus progress to unlock. */
export function SelfCalibrationMeter({ sc }: { sc: SelfCalibration }) {
  const pct = Math.max(0, Math.min(100, (100 * Math.min(sc.streak, sc.required)) / Math.max(1, sc.required)));
  const acc = sc.accuracy == null ? null : sc.accuracy * 100;
  return (
    <span className="inline-flex items-center gap-2 font-mono text-[11px] text-fg-dim" aria-label="Self-calibration progress">
      <span
        className="inline-block h-1.5 w-20 rounded-sm overflow-hidden"
        style={{ background: `${COLORS.grey}33` }}
        role="meter"
        aria-valuemin={0}
        aria-valuemax={sc.required}
        aria-valuenow={Math.min(sc.streak, sc.required)}
        aria-label="Hands verified in a row"
      >
        <span className="block h-full" style={{ width: `${pct}%`, background: sc.status === "calibrated" ? COLORS.green : COLORS.yellow }} />
      </span>
      <span>
        verified {sc.verified} · mismatches {sc.mismatches} · accuracy {acc == null ? "n/a" : `${acc.toFixed(1)}%`}
      </span>
    </span>
  );
}

export function ConditionChip({ condition, reason }: { condition: Condition; reason?: string }) {
  return (
    <Chip color={CONDITION_COLOR[condition]} title={reason || CONDITION_LABEL[condition]}>
      <span className="inline-block w-1.5 h-1.5 rounded-full" style={{ background: CONDITION_COLOR[condition] }} />
      {condition}
    </Chip>
  );
}

export function ConditionDot({ condition }: { condition: Condition }) {
  return (
    <span
      aria-label={`condition ${condition}`}
      className="inline-block w-2 h-2 rounded-full shrink-0"
      style={{ background: CONDITION_COLOR[condition], boxShadow: condition === "green" ? `0 0 6px ${COLORS.green}` : undefined }}
    />
  );
}

const STATUS_HELP: Record<CountStatus, string> = {
  valid: "Every exposed card since a confirmed shuffle has been observed.",
  incomplete: "Monitoring started mid-shoe; waiting for a confirmed shuffle.",
  invalid: "Cards may have been missed (recognition miss, disconnect, gap or unconfirmed shuffle).",
  unsupported: "Continuous shuffling / reshuffle every round or unsupported variant: counting not applicable.",
};

export function CountStatusChip({ status, issues }: { status: CountStatus; issues?: string[] }) {
  const tip = issues && issues.length ? `${STATUS_HELP[status]}\n• ${issues.join("\n• ")}` : STATUS_HELP[status];
  return (
    <Chip color={STATUS_COLOR[status]} title={tip}>
      {status}
    </Chip>
  );
}

const CONN_COLOR: Record<ConnectionState, string> = {
  connected: COLORS.green,
  reconnecting: COLORS.yellow,
  disconnected: COLORS.red,
};

export function ConnectionLabel({ state, latencyMs }: { state: ConnectionState; latencyMs?: number | null }) {
  return (
    <span className="inline-flex items-center gap-1.5 text-[11.5px]" title={state}>
      <span
        className={cx("inline-block w-1.5 h-1.5 rounded-full", state === "reconnecting" && "pulse-dot")}
        style={{ background: CONN_COLOR[state] }}
      />
      <span style={{ color: state === "connected" ? COLORS.fgDim : CONN_COLOR[state] }}>
        {state === "connected" && latencyMs !== null && latencyMs !== undefined ? (
          <span className="num">{Math.round(latencyMs)}ms</span>
        ) : (
          state === "reconnecting" ? "reconn." : state
        )}
      </span>
    </span>
  );
}

// ------------------------------------------------------------------ tiles
export function StatTile({
  label,
  value,
  sub,
  color,
  className,
}: {
  label: ReactNode;
  value: ReactNode;
  sub?: ReactNode;
  color?: string;
  className?: string;
}) {
  return (
    <div className={cx("panel px-3 py-2 min-w-0", className)}>
      <div className="label truncate">{label}</div>
      <div className="num text-[22px] leading-7 font-semibold truncate" style={{ color: color ?? COLORS.fg }}>
        {value}
      </div>
      {sub ? <div className="text-[11px] text-fg-mute truncate">{sub}</div> : null}
    </div>
  );
}

/** Key/value line inside panels. */
export function KV({ k, v, title }: { k: ReactNode; v: ReactNode; title?: string }) {
  return (
    <div className="flex items-baseline justify-between gap-3 py-[3px] border-b border-line/50 last:border-0" title={title}>
      <span className="text-fg-mute text-[11.5px] shrink-0">{k}</span>
      <span className="num text-[12px] text-right truncate">{v}</span>
    </div>
  );
}

// ------------------------------------------------------------------ flash on change
/**
 * Renders `children` and briefly flashes the background when `value` changes:
 * green when a numeric value rises, red when it falls, blue otherwise.
 */
export function Flash({
  value,
  children,
  className,
  style,
}: {
  value: number | string | null | undefined;
  children: ReactNode;
  className?: string;
  style?: CSSProperties;
}) {
  const prev = useRef(value);
  const [flash, setFlash] = useState<{ cls: string; n: number } | null>(null);
  useEffect(() => {
    const p = prev.current;
    prev.current = value;
    if (p === value || p === undefined) return;
    const cls =
      typeof p === "number" && typeof value === "number" ? (value > p ? "flash-up" : "flash-down") : "flash-neutral";
    setFlash((f) => ({ cls, n: (f?.n ?? 0) + 1 }));
  }, [value]);
  return (
    <span key={flash?.n ?? 0} className={cx("inline-block rounded-[2px] px-0.5 -mx-0.5", flash?.cls, className)} style={style}>
      {children}
    </span>
  );
}

// ------------------------------------------------------------------ bars
export function PenetrationBar({ pct, cut, width = 64 }: { pct: number; cut?: number | null; width?: number }) {
  const p = Math.max(0, Math.min(100, pct));
  const color = p >= 70 ? COLORS.green : p >= 45 ? COLORS.accent : COLORS.fgMute;
  return (
    <span className="inline-flex items-center gap-2">
      <span
        className="relative inline-block h-[6px] rounded-[1px] bg-ink-700 border border-line overflow-hidden"
        style={{ width }}
        role="meter"
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={Math.round(p)}
        aria-label="penetration"
      >
        <span className="absolute inset-y-0 left-0" style={{ width: `${p}%`, background: color }} />
        {cut !== null && cut !== undefined ? (
          <span className="absolute inset-y-0 w-px bg-cond-yellow" style={{ left: `${Math.min(100, cut * 100)}%` }} title="cut card" />
        ) : null}
      </span>
      <span className="num w-[42px] text-right">{p.toFixed(1)}%</span>
    </span>
  );
}

/**
 * Horizontal interval bar for an estimate with a 95% range, on a symmetric
 * scale [-span, +span] with a zero line.
 */
export function RangeBar({
  mean,
  lo,
  hi,
  span = 0.03,
  width = 90,
  height = 8,
  muted = false,
}: {
  mean: number;
  lo: number;
  hi: number;
  span?: number;
  width?: number;
  height?: number;
  /** no trustworthy signal (grey condition): never colour the range as favourable */
  muted?: boolean;
}) {
  const x = (v: number) => ((Math.max(-span, Math.min(span, v)) + span) / (2 * span)) * width;
  const color = muted ? COLORS.fgMute : lo > 0 ? COLORS.green : mean > 0 ? COLORS.yellow : COLORS.red;
  return (
    <svg width={width} height={height + 4} role="img" aria-label={`range ${lo} to ${hi}`} data-muted={muted ? "true" : undefined} className="shrink-0 overflow-visible">
      <rect x={0} y={2} width={width} height={height} fill="#141a23" stroke="#222b37" />
      <rect x={x(lo)} y={2} width={Math.max(1, x(hi) - x(lo))} height={height} fill={`${color}55`} />
      <line x1={x(0)} x2={x(0)} y1={0} y2={height + 4} stroke="#66717f" strokeDasharray="2 1" />
      <rect x={x(mean) - 1} y={0} width={2} height={height + 4} fill={color} />
    </svg>
  );
}

// ------------------------------------------------------------------ sortable header
export function SortTh<K extends string>({
  label,
  sortKey,
  current,
  dir,
  onSort,
  align = "left",
  title,
  ...rest
}: {
  label: ReactNode;
  sortKey: K;
  current: K;
  dir: "asc" | "desc";
  onSort: (k: K) => void;
  align?: "left" | "right";
  title?: string;
} & Omit<ThHTMLAttributes<HTMLTableCellElement>, "title">) {
  const active = current === sortKey;
  return (
    <th
      scope="col"
      aria-sort={active ? (dir === "asc" ? "ascending" : "descending") : "none"}
      className={cx(align === "right" && "r")}
      {...rest}
    >
      <button
        type="button"
        onClick={() => onSort(sortKey)}
        title={title ? `${title} — click to sort` : "Click to sort"}
        className={cx(
          "inline-flex items-center gap-1 uppercase tracking-[0.06em] cursor-pointer hover:text-fg",
          align === "right" && "flex-row-reverse",
          active && "text-accent",
        )}
      >
        <span>{label}</span>
        <span aria-hidden className="text-[9px] w-2">
          {active ? (dir === "asc" ? "▲" : "▼") : ""}
        </span>
      </button>
    </th>
  );
}

// ------------------------------------------------------------------ states
export function ErrorBanner({ error, onRetry }: { error: string; onRetry?: () => void }) {
  return (
    <div role="alert" className="flex items-center gap-3 border border-red-500/40 bg-red-500/10 text-red-200 px-3 py-2 rounded-[3px] text-[12px]">
      <span className="font-semibold uppercase tracking-wider text-[10.5px]">Error</span>
      <span className="num truncate flex-1">{error}</span>
      {onRetry ? (
        <button type="button" className="btn" onClick={onRetry}>
          Retry
        </button>
      ) : null}
    </div>
  );
}

export function Empty({ children }: { children: ReactNode }) {
  return <div className="flex items-center justify-center text-fg-mute text-[12px] py-8 px-4 text-center">{children}</div>;
}

export function Loading({ label = "Loading" }: { label?: string }) {
  return (
    <div className="flex items-center justify-center gap-2 text-fg-mute text-[12px] py-8" role="status">
      <span className="w-1.5 h-1.5 rounded-full bg-accent pulse-dot" />
      {label}…
    </div>
  );
}

/** Notice box for hypothetical / simulated content. */
export function Notice({ tone = "info", children }: { tone?: "info" | "warn" | "sim"; children: ReactNode }) {
  const c = tone === "warn" ? COLORS.yellow : tone === "sim" ? COLORS.sim : COLORS.accent;
  return (
    <div
      className="flex items-start gap-2 px-3 py-2 rounded-[3px] text-[12px] leading-relaxed"
      style={{ border: `1px solid ${c}55`, background: `${c}10`, color: COLORS.fg }}
    >
      <span className="mt-[5px] inline-block w-1.5 h-1.5 rounded-full shrink-0" style={{ background: c }} />
      <div className="min-w-0">{children}</div>
    </div>
  );
}

// ------------------------------------------------------------------ form helpers
export function Field({ label, hint, children, htmlFor }: { label: ReactNode; hint?: ReactNode; children: ReactNode; htmlFor?: string }) {
  return (
    <div className="flex flex-col gap-1 min-w-0">
      <label className="label" htmlFor={htmlFor}>
        {label}
      </label>
      {children}
      {hint ? <span className="text-[10.5px] text-fg-mute leading-snug">{hint}</span> : null}
    </div>
  );
}

/** Numeric input that allows an empty value (null). */
export function NumberInput({
  value,
  onChange,
  step = "any",
  min,
  max,
  id,
  placeholder,
  className,
  disabled,
  ariaLabel,
}: {
  value: number | null;
  onChange: (v: number | null) => void;
  step?: number | "any";
  min?: number;
  max?: number;
  id?: string;
  placeholder?: string;
  className?: string;
  disabled?: boolean;
  ariaLabel?: string;
}) {
  const [text, setText] = useState(value === null ? "" : String(value));
  const sync = () => {
    const parsed = text.trim() === "" ? null : Number(text);
    if (parsed !== value) setText(value === null ? "" : String(value));
  };
  // eslint-disable-next-line react-hooks/exhaustive-deps
  useEffect(sync, [value]);
  return (
    <input
      id={id}
      type="number"
      inputMode="decimal"
      step={step}
      min={min}
      max={max}
      placeholder={placeholder}
      disabled={disabled}
      aria-label={ariaLabel}
      className={className ?? "w-full"}
      value={text}
      // on leaving the field show what was actually accepted (a parent may clamp or ignore the input)
      onBlur={sync}
      onChange={(e) => {
        setText(e.target.value);
        const t = e.target.value.trim();
        if (t === "") onChange(null);
        else {
          const n = Number(t);
          if (Number.isFinite(n)) onChange(n);
        }
      }}
    />
  );
}

export function Toggle({ checked, onChange, label, id, disabled }: { checked: boolean; onChange: (v: boolean) => void; label: ReactNode; id?: string; disabled?: boolean }) {
  return (
    <label className={cx("inline-flex items-center gap-2 text-[12px] cursor-pointer select-none", disabled && "opacity-50")} htmlFor={id}>
      <input id={id} type="checkbox" checked={checked} disabled={disabled} onChange={(e) => onChange(e.target.checked)} />
      {label}
    </label>
  );
}
