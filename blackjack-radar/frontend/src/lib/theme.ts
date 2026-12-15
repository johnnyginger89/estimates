/** Shared colour tokens (mirrors @theme in index.css) for charts and inline styles. */
import type { Condition, CountStatus } from "../api/types";

export const COLORS = {
  green: "#22c55e",
  yellow: "#f5b014",
  red: "#ef4444",
  grey: "#6b7686",
  accent: "#38bdf8",
  sim: "#c084fc",
  fg: "#d4dae2",
  fgDim: "#9aa5b4",
  fgMute: "#66717f",
  line: "#222b37",
  lineStrong: "#2e3947",
  panel: "#0c1016",
  tooltipBg: "#0b0f15",
} as const;

export const CONDITION_COLOR: Record<Condition, string> = {
  green: COLORS.green,
  yellow: COLORS.yellow,
  red: COLORS.red,
  grey: COLORS.grey,
};

export const CONDITION_LABEL: Record<Condition, string> = {
  green: "Favourable",
  yellow: "Marginal",
  red: "Unfavourable",
  grey: "No signal",
};

export const STATUS_COLOR: Record<CountStatus, string> = {
  valid: COLORS.green,
  incomplete: COLORS.yellow,
  invalid: COLORS.red,
  unsupported: COLORS.grey,
};

/** Recharts tooltip styling for the dark terminal theme. */
export const TOOLTIP_STYLE = {
  contentStyle: {
    background: COLORS.tooltipBg,
    border: `1px solid ${COLORS.lineStrong}`,
    borderRadius: 3,
    fontFamily: "var(--font-mono)",
    fontSize: 11,
    color: COLORS.fg,
    padding: "6px 8px",
  },
  labelStyle: { color: COLORS.fgDim, marginBottom: 2 },
  itemStyle: { padding: 0 },
} as const;

/** Colour for a true count value (diverging around zero). */
export function tcColor(tc: number | null | undefined): string {
  if (tc === null || tc === undefined || !Number.isFinite(tc)) return COLORS.fgMute;
  if (tc >= 2) return COLORS.green;
  if (tc >= 1) return "#86efac";
  if (tc > -1) return COLORS.fg;
  if (tc > -2) return "#fca5a5";
  return COLORS.red;
}

/** Colour for a signed fraction (advantage / EV). */
export function signedColor(v: number | null | undefined): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return COLORS.fgMute;
  if (v > 0) return COLORS.green;
  if (v < 0) return COLORS.red;
  return COLORS.fg;
}
