/** Display formatting helpers. All return "—" for missing / non-finite values. */

export const DASH = "—";

const isNum = (v: number | null | undefined): v is number => typeof v === "number" && Number.isFinite(v);

/** Fixed decimals with a real minus sign. */
export function fmtNum(v: number | null | undefined, digits = 1): string {
  if (!isNum(v)) return DASH;
  const s = Math.abs(v).toFixed(digits);
  return v < 0 && Number(s) !== 0 ? `−${s}` : s;
}

/** Signed number (+1.5 / −0.3 / 0.0). */
export function fmtSigned(v: number | null | undefined, digits = 1): string {
  if (!isNum(v)) return DASH;
  const s = Math.abs(v).toFixed(digits);
  if (Number(s) === 0) return s;
  return v > 0 ? `+${s}` : `−${s}`;
}

/** Integer with thousands separators. */
export function fmtInt(v: number | null | undefined): string {
  if (!isNum(v)) return DASH;
  const s = Math.round(Math.abs(v)).toLocaleString("en-US");
  return v < 0 && Math.round(v) !== 0 ? `−${s}` : s;
}

/** Signed integer with thousands separators (+45,794 / −1,203). */
export function fmtSignedInt(v: number | null | undefined): string {
  if (!isNum(v)) return DASH;
  const r = Math.round(v);
  if (r === 0) return "0";
  return `${r > 0 ? "+" : "\u2212"}${Math.abs(r).toLocaleString("en-US")}`;
}

/** Compact number: 1.2k, 3.4M. */
export function fmtCompact(v: number | null | undefined): string {
  if (!isNum(v)) return DASH;
  const a = Math.abs(v);
  const sign = v < 0 ? "\u2212" : "";
  if (a >= 1e6) return `${sign}${(a / 1e6).toFixed(a >= 1e7 ? 0 : 1)}M`;
  if (a >= 1e3) return `${sign}${(a / 1e3).toFixed(a >= 1e4 ? 0 : 1)}k`;
  return `${sign}${a.toFixed(0)}`;
}

/** Fraction -> percent (0.0123 -> "1.23%"). */
export function fmtPct(v: number | null | undefined, digits = 2): string {
  if (!isNum(v)) return DASH;
  return `${fmtNum(v * 100, digits)}%`;
}

/** Fraction -> signed percent (0.0123 -> "+1.23%"). */
export function fmtSignedPct(v: number | null | undefined, digits = 2): string {
  if (!isNum(v)) return DASH;
  return `${fmtSigned(v * 100, digits)}%`;
}

/** Value already in percent (e.g. penetration_pct 62.5 -> "62.5%"). */
export function fmtPctValue(v: number | null | undefined, digits = 1): string {
  if (!isNum(v)) return DASH;
  return `${fmtNum(v, digits)}%`;
}

const CURRENCY_SYMBOL: Record<string, string> = { EUR: "€", USD: "$", GBP: "£", CAD: "C$", AUD: "A$", JPY: "¥" };

/** Money in the table currency (no currency conversion). */
export function fmtMoney(v: number | null | undefined, currency = "", digits?: number): string {
  if (!isNum(v)) return DASH;
  const d = digits ?? (Math.abs(v) >= 1000 || Number.isInteger(v) ? 0 : 2);
  const abs = Math.abs(v).toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d });
  const sym = CURRENCY_SYMBOL[currency] ?? (currency ? `${currency} ` : "");
  return `${v < 0 ? "−" : ""}${sym}${abs}`;
}

/** Money with an explicit sign for non-zero values: +1,234, −56.50, 0. */
export function fmtSignedMoney(v: number | null | undefined, currency = "", digits?: number): string {
  if (!isNum(v)) return DASH;
  const s = fmtMoney(v, currency, digits);
  return v > 0 && !/^[0.,]*$/.test(s.replace(/[^\d.,]/g, "")) ? `+${s}` : s;
}

/** Compact age: 0.4s, 12s, 3m 05s, 2h 10m. */
export function fmtAge(seconds: number | null | undefined): string {
  if (!isNum(seconds)) return DASH;
  const s = Math.max(0, seconds);
  if (s < 10) return `${s.toFixed(1)}s`;
  if (s < 60) return `${Math.floor(s)}s`;
  if (s < 3600) return `${Math.floor(s / 60)}m ${String(Math.floor(s % 60)).padStart(2, "0")}s`;
  if (s < 86400) return `${Math.floor(s / 3600)}h ${String(Math.floor((s % 3600) / 60)).padStart(2, "0")}m`;
  return `${Math.floor(s / 86400)}d ${Math.floor((s % 86400) / 3600)}h`;
}

/** Duration (e.g. uptime / shoe duration): 1h 02m, 4m 10s. */
export const fmtDuration = fmtAge;

/** Epoch seconds -> HH:MM:SS (local). */
export function fmtTime(ts: number | null | undefined): string {
  if (!isNum(ts)) return DASH;
  const d = new Date(ts * 1000);
  return d.toLocaleTimeString("en-GB", { hour12: false });
}

/** Epoch seconds -> YYYY-MM-DD HH:MM:SS (local). */
export function fmtDateTime(ts: number | null | undefined): string {
  if (!isNum(ts)) return DASH;
  const d = new Date(ts * 1000);
  const pad = (n: number) => String(n).padStart(2, "0");
  return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}`;
}

export function titleCase(s: string): string {
  return s
    .replace(/[_-]+/g, " ")
    .replace(/\s+/g, " ")
    .trim()
    .replace(/\b\w/g, (c) => c.toUpperCase());
}

/** Payout label for TableRules.blackjack_payout. */
export function payoutLabel(p: number): string {
  if (Math.abs(p - 1.5) < 1e-6) return "3:2";
  if (Math.abs(p - 1.2) < 1e-6) return "6:5";
  if (Math.abs(p - 1) < 1e-6) return "1:1";
  return `×${p}`;
}
