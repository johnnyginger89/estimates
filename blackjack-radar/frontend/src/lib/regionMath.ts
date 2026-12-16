/**
 * Region-editor maths for the Screen tables page.
 *
 * Three coordinate systems are involved:
 * - screen: the monitor's screen coordinates, as stored in desktop_tables.json
 *   (physical px on Windows/Linux, points on macOS) — what the backend captures;
 * - image: pixels of the downscaled snapshot returned by POST /api/desktop/snapshot,
 *   where `screen = image_px * snapshot.scale`;
 * - display: CSS pixels of the snapshot <img> as laid out on the page
 *   (it is shrunk / stretched to the panel width).
 *
 * All conversions here are pure so they can be unit-tested.
 */
import type { DesktopTableConfig } from "../api/types";

/** Mirrors MIN_REGION_W / MIN_REGION_H in bjradar/recognition/desktop_source.py */
export const MIN_REGION_W = 160;
export const MIN_REGION_H = 90;
/** Mirrors the backend id pattern of a desktop table */
export const TABLE_ID_RE = /^[A-Za-z0-9][A-Za-z0-9_-]{0,39}$/;

export type Region = [number, number, number, number];

export interface Rect {
  x: number;
  y: number;
  w: number;
  h: number;
}

/** How a snapshot is mapped onto the page. */
export interface ViewGeometry {
  /** screen coordinates per snapshot image pixel (DesktopSnapshot.scale) */
  scale: number;
  /** snapshot natural size */
  imageWidth: number;
  imageHeight: number;
  /** laid-out size of the <img> in CSS px */
  displayWidth: number;
  displayHeight: number;
  /** monitor size in screen coordinates */
  monitorWidth: number;
  monitorHeight: number;
}

/** Screen coordinates per CSS pixel along x / y. */
export function screenPerDisplay(g: ViewGeometry): { sx: number; sy: number } {
  const sx = g.displayWidth > 0 ? (g.imageWidth / g.displayWidth) * g.scale : g.scale;
  const sy = g.displayHeight > 0 ? (g.imageHeight / g.displayHeight) * g.scale : g.scale;
  return { sx, sy };
}

/** A point in display (CSS) px -> screen coordinates (not rounded, not clamped). */
export function displayToScreen(g: ViewGeometry, px: number, py: number): { x: number; y: number } {
  const { sx, sy } = screenPerDisplay(g);
  return { x: px * sx, y: py * sy };
}

/** A screen region -> a rectangle in display (CSS) px, for drawing. */
export function screenToDisplay(g: ViewGeometry, r: Region | Rect): Rect {
  const [x, y, w, h] = Array.isArray(r) ? r : [r.x, r.y, r.w, r.h];
  const { sx, sy } = screenPerDisplay(g);
  return { x: x / sx, y: y / sy, w: w / sx, h: h / sy };
}

/** Normalised rectangle spanned by two points (any drag direction). */
export function rectFromPoints(ax: number, ay: number, bx: number, by: number): Rect {
  return { x: Math.min(ax, bx), y: Math.min(ay, by), w: Math.abs(bx - ax), h: Math.abs(by - ay) };
}

/**
 * Clamp a screen rectangle into the monitor and round it to whole screen coordinates.
 * The backend rejects (never crops) a region outside the monitor, so the editor clamps first.
 */
export function clampRegion(r: Rect, monitorWidth: number, monitorHeight: number): Region {
  let x0 = Math.round(Math.max(0, Math.min(r.x, monitorWidth)));
  let y0 = Math.round(Math.max(0, Math.min(r.y, monitorHeight)));
  let x1 = Math.round(Math.max(0, Math.min(r.x + r.w, monitorWidth)));
  let y1 = Math.round(Math.max(0, Math.min(r.y + r.h, monitorHeight)));
  if (x1 < x0) [x0, x1] = [x1, x0];
  if (y1 < y0) [y0, y1] = [y1, y0];
  return [x0, y0, x1 - x0, y1 - y0];
}

/** Drag in display px -> a clamped, rounded screen region. */
export function dragToRegion(g: ViewGeometry, ax: number, ay: number, bx: number, by: number): Region {
  const a = displayToScreen(g, ax, ay);
  const b = displayToScreen(g, bx, by);
  return clampRegion(rectFromPoints(a.x, a.y, b.x, b.y), g.monitorWidth, g.monitorHeight);
}

/** Move a region by a display-px delta, kept fully inside the monitor (size unchanged). */
export function moveRegion(g: ViewGeometry, region: Region, dxDisplay: number, dyDisplay: number): Region {
  const { sx, sy } = screenPerDisplay(g);
  const [x, y, w, h] = region;
  const nx = Math.round(Math.max(0, Math.min(x + dxDisplay * sx, g.monitorWidth - w)));
  const ny = Math.round(Math.max(0, Math.min(y + dyDisplay * sy, g.monitorHeight - h)));
  return [nx, ny, w, h];
}

export function regionInside(region: Region, monitorWidth: number, monitorHeight: number): boolean {
  const [x, y, w, h] = region;
  return x >= 0 && y >= 0 && w > 0 && h > 0 && x + w <= monitorWidth && y + h <= monitorHeight;
}

/** Problems of one region (empty when valid), the same rules the backend enforces. */
export function regionProblems(region: Region, monitor: { width: number; height: number } | undefined): string[] {
  const out: string[] = [];
  const [x, y, w, h] = region;
  if (![x, y, w, h].every((v) => Number.isInteger(v))) out.push("region values must be whole numbers");
  if (x < 0 || y < 0) out.push("x / y must be ≥ 0");
  if (w < MIN_REGION_W || h < MIN_REGION_H) out.push(`region must be at least ${MIN_REGION_W}×${MIN_REGION_H}`);
  if (!monitor) out.push("monitor not found");
  else if (!regionInside(region, monitor.width, monitor.height))
    out.push(`region is not completely inside the monitor (${monitor.width}×${monitor.height})`);
  return out;
}

/** Mirrors OVERLAP_MAX in bjradar/providers/desktop.py: more than this share = the same table marked twice. */
export const OVERLAP_MAX = 0.5;

/** Intersection area / area of the smaller region (0 = disjoint, 1 = one inside the other). */
export function regionOverlap(a: Region, b: Region): number {
  const iw = Math.min(a[0] + a[2], b[0] + b[2]) - Math.max(a[0], b[0]);
  const ih = Math.min(a[1] + a[3], b[1] + b[3]) - Math.max(a[1], b[1]);
  if (iw <= 0 || ih <= 0) return 0;
  return (iw * ih) / Math.max(1, Math.min(a[2] * a[3], b[2] * b[3]));
}

/** Client-side validation of a table list: map of table index -> problems. */
export function tableProblems(
  tables: readonly DesktopTableConfig[],
  monitors: readonly { index: number; width: number; height: number }[],
  profileKeys: readonly string[] | null,
): Map<number, string[]> {
  const out = new Map<number, string[]>();
  const counts = new Map<string, number>();
  for (const t of tables) counts.set(t.id, (counts.get(t.id) ?? 0) + 1);
  tables.forEach((t, i) => {
    const p: string[] = [];
    if (!TABLE_ID_RE.test(t.id)) p.push("id: letters, digits, _ or - (max 40, starting with a letter or digit)");
    else if ((counts.get(t.id) ?? 0) > 1) p.push(`duplicate id ${t.id}`);
    if (!t.name.trim()) p.push("name is required");
    if (!t.profile) p.push("choose a profile");
    else if (profileKeys && !profileKeys.includes(t.profile)) p.push(`unknown profile ${t.profile}`);
    const m = monitors.find((mm) => mm.index === t.monitor);
    p.push(...regionProblems(t.region, m));
    if (t.enabled) {
      tables.forEach((o, j) => {
        if (j === i || !o.enabled || o.monitor !== t.monitor) return;
        const share = regionOverlap(t.region, o.region);
        if (share > OVERLAP_MAX) p.push(`overlaps ${o.id || o.name} by ${Math.round(share * 100)}% — the same table marked twice?`);
      });
    }
    if (p.length) out.set(i, p);
  });
  return out;
}

/** A free id derived from a name ("Blackjack 3" -> "blackjack-3", "-2" suffix if taken). */
export function suggestId(name: string, taken: readonly string[]): string {
  let base = name
    .toLowerCase()
    .replace(/[^a-z0-9_-]+/g, "-")
    .replace(/^[-_]+|[-_]+$/g, "")
    .slice(0, 32);
  if (!base) base = "table";
  let id = base;
  for (let n = 2; taken.includes(id); n++) id = `${base}-${n}`;
  return id;
}

/** Whether two table configs differ (what a save would change). */
export function sameTable(a: DesktopTableConfig, b: DesktopTableConfig): boolean {
  return (
    a.id === b.id &&
    a.name === b.name &&
    a.monitor === b.monitor &&
    a.profile === b.profile &&
    a.enabled === b.enabled &&
    a.region.length === b.region.length &&
    a.region.every((v, i) => v === b.region[i])
  );
}

export function sameTables(a: readonly DesktopTableConfig[], b: readonly DesktopTableConfig[]): boolean {
  return a.length === b.length && a.every((t, i) => sameTable(t, b[i]!));
}

/** Only the config fields of a table view (what PUT /api/desktop/tables accepts). */
export function configOf(t: DesktopTableConfig): DesktopTableConfig {
  return { id: t.id, name: t.name, monitor: t.monitor, region: [...t.region] as Region, profile: t.profile, enabled: t.enabled };
}
