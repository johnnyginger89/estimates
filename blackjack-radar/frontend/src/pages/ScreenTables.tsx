/**
 * Screen tables: watch casino tables that the user opened in their own browser windows.
 *
 * Read-only by design: the backend only takes screenshots of the screen regions marked here.
 * Nothing on this page (or in the backend) clicks, types, navigates or logs in anywhere.
 */
import { useCallback, useEffect, useMemo, useRef, useState, type KeyboardEvent, type PointerEvent } from "react";
import { Link } from "react-router-dom";
import { api } from "../api/client";
import type {
  DesktopFakeWindow,
  DesktopMonitor,
  DesktopPreview,
  DesktopProfile,
  DesktopSnapshot,
  DesktopStatus,
  DesktopTableConfig,
  DesktopTableView,
} from "../api/types";
import {
  Chip,
  ConditionChip,
  CountStatusChip,
  Empty,
  ErrorBanner,
  KV,
  Loading,
  Notice,
  Panel,
  SimBadge,
  SelfCalibrationBadge,
  SelfCalibrationMeter,
  UncalibratedBadge,
  VisionBadge,
  cx,
} from "../components/ui";
import { useApi } from "../hooks/useApi";
import { useNow } from "../hooks/useNow";
import { fmtAge, fmtNum, fmtTime } from "../lib/format";
import { COLORS } from "../lib/theme";
import {
  MIN_REGION_H,
  MIN_REGION_W,
  configOf,
  dragToRegion,
  moveRegion,
  sameTables,
  suggestId,
  tableProblems,
  type Region,
  type ViewGeometry,
} from "../lib/regionMath";

/** A table being edited; `key` stays stable while the id is edited. */
export type DraftTable = DesktopTableConfig & { key: string };

let keySeq = 0;
const newKey = () => `k${++keySeq}`;

const toDraft = (t: DesktopTableConfig): DraftTable => ({ ...configOf(t), key: newKey() });

/**
 * Profile chosen for a new rectangle: a calibrated one on the fake screen, else a non-synthetic one,
 * preferring a self-calibrating (digital UI) profile over the legacy uncalibrated one.
 */
export function defaultProfile(profiles: readonly DesktopProfile[], fake: boolean): string {
  const ok = profiles.filter((p) => !p.error);
  if (fake) return (ok.find((p) => p.calibrated) ?? ok[0])?.key ?? "";
  const casino = ok.filter((p) => !p.key.startsWith("synthetic"));
  return (casino.find((p) => p.calibration_mode === "earned_per_table") ?? casino[0] ?? ok[0])?.key ?? "";
}

/** Profile a FAKE screen window was drawn for, when the new rectangle's centre lies inside it. */
export function fakeWindowHint(
  windows: readonly DesktopFakeWindow[] | null | undefined,
  monitor: number,
  region: Region,
  profiles: readonly DesktopProfile[],
): string | null {
  const cx = region[0] + region[2] / 2;
  const cy = region[1] + region[3] / 2;
  for (const w of windows ?? []) {
    const [x, y, ww, hh] = w.region;
    if (w.monitor === monitor && cx >= x && cx < x + ww && cy >= y && cy < y + hh) {
      const hint = w.profile_hint;
      if (hint && profiles.some((p) => p.key === hint && !p.error)) return hint;
    }
  }
  return null;
}

/**
 * The draft after the saved table list changed from `prev` to `saved`: unchanged when it holds
 * unsaved edits (it differs from `prev`), else the new saved list (editing keys kept by id).
 */
export function adoptSaved(draft: DraftTable[] | null, prev: DesktopTableConfig[] | null, saved: DesktopTableConfig[]): DraftTable[] {
  if (draft !== null) {
    const cfg = draft.map(configOf);
    if (sameTables(cfg, saved)) return draft;
    if (prev === null || !sameTables(cfg, prev)) return draft; // unsaved edits win
  }
  const keys = new Map((draft ?? []).map((t) => [t.id, t.key]));
  return saved.map((t) => ({ ...configOf(t), key: keys.get(t.id) ?? newKey() }));
}

const STATE_COLOR: Record<string, string> = {
  running: COLORS.green,
  starting: COLORS.accent,
  idle: COLORS.grey,
  stopped: COLORS.grey,
  disabled: COLORS.grey,
  error: COLORS.red,
};

// ================================================================== status
function StatusPanel({ status }: { status: DesktopStatus }) {
  const yes = (b: boolean) => <span style={{ color: b ? COLORS.green : COLORS.red }}>{b ? "yes" : "no"}</span>;
  return (
    <Panel
      title="Desktop capture"
      right={
        <>
          {status.fake ? <SimBadge /> : null}
          <Chip color={status.available ? COLORS.green : COLORS.red}>{status.available ? "available" : "unavailable"}</Chip>
        </>
      }
    >
      <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-4 gap-x-6">
        <div>
          <KV k="Provider enabled" v={yes(status.provider_enabled)} title="'desktop' in BJR_PROVIDERS_ENABLED" />
          <KV k="Authorised" v={yes(status.authorized)} title="BJR_DESKTOP_AUTHORIZED=true: you confirmed you may observe these windows" />
          <KV k="mss installed" v={status.mss_installed ? `yes ${status.mss_version ?? ""}` : yes(false)} />
        </div>
        <div>
          <KV k="Capture" v={status.capture_backend ?? "—"} />
          <KV k="Frame rate" v={`${fmtNum(status.fps, 1)} fps`} />
          <KV k="Platform" v={status.platform} />
        </div>
        <div>
          <KV k="Tables configured / running" v={`${status.tables_configured} / ${status.tables_monitored}`} />
          <KV k="Recommended max" v={`${status.recommended_max_tables} (hard limit ${status.max_tables})`} title="Accuracy over table count" />
          <KV k="Worker limit" v={status.worker_limit} />
        </div>
        <div>
          {status.monitors.length === 0 ? (
            <KV k="Monitors" v={status.monitor_error ?? "—"} />
          ) : (
            status.monitors.map((m) => (
              <KV
                key={m.index}
                k={`Monitor ${m.index}${m.primary ? " (primary)" : ""}`}
                v={`${m.width}×${m.height}${m.pixel_scale && m.pixel_scale !== 1 ? ` · ${m.pixel_scale}× px` : ""}`}
                title={`origin ${m.left},${m.top}; ${status.coordinates}`}
              />
            ))
          )}
        </div>
      </div>
      <div className="mt-2 text-[11px] text-fg-mute font-mono truncate" title={status.config_path}>
        config {status.config_path}
      </div>
      {status.config_error ? <div className="mt-2"><ErrorBanner error={`config file: ${status.config_error}`} /></div> : null}
    </Panel>
  );
}

// ================================================================== capture unavailable
/** Why no snapshot can be taken (no display, Wayland, permission), with the platform hints (review F5). */
export function CaptureUnavailable({ status }: { status: DesktopStatus }) {
  const reason = status.monitor_error ?? status.blocker ?? "screen capture is not available on this computer";
  return (
    <div className="flex flex-col gap-2" data-testid="capture-unavailable">
      <ErrorBanner error={`Screen capture is not available: ${reason}`} />
      <ul className="text-[11.5px] text-fg-dim list-disc pl-5 leading-relaxed">
        <li>
          Linux: run the backend inside your desktop session (X11, <code className="font-mono">$DISPLAY</code> set). Wayland sessions usually cannot be captured —
          log in with an “X11 / Xorg” session.
        </li>
        <li>
          macOS: allow Screen Recording for the terminal (or Python) in System Settings → Privacy &amp; Security → Screen Recording, then restart the backend.
        </li>
        <li>Windows: run it in your normal (unlocked) desktop session, not as a service or over a disconnected remote desktop.</li>
        <li>Black previews of a visible window usually mean protected video (the browser blocks screenshots of it): it cannot be watched.</li>
      </ul>
      <p className="text-[11px] text-fg-mute">See README, “Watching your own casino windows (desktop)”. The status is refreshed every few seconds.</p>
    </div>
  );
}

// ================================================================== region canvas
type Drag =
  | { kind: "new"; ax: number; ay: number; bx: number; by: number }
  | { kind: "move"; key: string; ax: number; ay: number; start: Region; region: Region };

function RegionCanvas({
  snapshot,
  monitor,
  tables,
  selected,
  fakeWindows,
  onSelect,
  onCreate,
  onChangeRegion,
}: {
  snapshot: DesktopSnapshot;
  monitor: DesktopMonitor;
  tables: DraftTable[];
  selected: string | null;
  fakeWindows: { name: string; region: [number, number, number, number] }[];
  onSelect: (key: string | null) => void;
  onCreate: (region: Region) => void;
  onChangeRegion: (key: string, region: Region) => void;
}) {
  const box = useRef<HTMLDivElement>(null);
  const img = useRef<HTMLImageElement>(null);
  const [drag, setDrag] = useState<Drag | null>(null);
  const [hint, setHint] = useState<string | null>(null);
  const mw = snapshot.monitor_width;
  const mh = snapshot.monitor_height;

  const geometry = (): { g: ViewGeometry; left: number; top: number } | null => {
    // the snapshot <img> fills the canvas' padding box: measure it, not the bordered div (whose 1px
    // border would shift every point by one CSS px and widen the scale; review F2)
    const el = img.current ?? box.current;
    if (!el) return null;
    const r = el.getBoundingClientRect();
    if (r.width <= 0 || r.height <= 0) return null;
    return {
      left: r.left,
      top: r.top,
      g: {
        scale: snapshot.scale,
        imageWidth: snapshot.image_width,
        imageHeight: snapshot.image_height,
        displayWidth: r.width,
        displayHeight: r.height,
        monitorWidth: mw,
        monitorHeight: mh,
      },
    };
  };

  const pct = (r: readonly number[]) => ({
    left: `${(r[0]! / mw) * 100}%`,
    top: `${(r[1]! / mh) * 100}%`,
    width: `${(r[2]! / mw) * 100}%`,
    height: `${(r[3]! / mh) * 100}%`,
  });

  const onDown = (e: PointerEvent<HTMLDivElement>, moveKey?: string) => {
    if (e.button !== 0) return;
    const geo = geometry();
    if (!geo) return;
    e.preventDefault();
    e.stopPropagation();
    (e.currentTarget as HTMLElement).setPointerCapture?.(e.pointerId);
    const x = e.clientX - geo.left;
    const y = e.clientY - geo.top;
    setHint(null);
    if (moveKey) {
      const t = tables.find((tt) => tt.key === moveKey);
      if (!t) return;
      onSelect(moveKey);
      setDrag({ kind: "move", key: moveKey, ax: x, ay: y, start: t.region, region: t.region });
    } else setDrag({ kind: "new", ax: x, ay: y, bx: x, by: y });
  };

  const onMove = (e: PointerEvent<HTMLDivElement>) => {
    if (!drag) return;
    const geo = geometry();
    if (!geo) return;
    const x = e.clientX - geo.left;
    const y = e.clientY - geo.top;
    if (drag.kind === "new") setDrag({ ...drag, bx: x, by: y });
    else setDrag({ ...drag, region: moveRegion(geo.g, drag.start, x - drag.ax, y - drag.ay) });
  };

  const onUp = () => {
    const d = drag;
    setDrag(null);
    if (!d) return;
    const geo = geometry();
    if (!geo) return;
    if (d.kind === "move") {
      if (d.region.some((v, i) => v !== d.start[i])) onChangeRegion(d.key, d.region);
      return;
    }
    if (Math.abs(d.bx - d.ax) < 6 && Math.abs(d.by - d.ay) < 6) {
      onSelect(null); // a click, not a drag
      return;
    }
    const region = dragToRegion(geo.g, d.ax, d.ay, d.bx, d.by);
    if (region[2] < MIN_REGION_W || region[3] < MIN_REGION_H) {
      setHint(`Too small: a table region must be at least ${MIN_REGION_W}×${MIN_REGION_H} screen px (this one is ${region[2]}×${region[3]}).`);
      return;
    }
    onCreate(region);
  };

  const onKey = (e: KeyboardEvent<HTMLDivElement>) => {
    if (!selected) return;
    const t = tables.find((tt) => tt.key === selected);
    if (!t) return;
    const step = e.shiftKey ? 10 : 1;
    const d: Record<string, [number, number]> = { ArrowLeft: [-step, 0], ArrowRight: [step, 0], ArrowUp: [0, -step], ArrowDown: [0, step] };
    const mv = d[e.key];
    if (!mv) return;
    e.preventDefault();
    const [x, y, w, h] = t.region;
    onChangeRegion(t.key, [Math.max(0, Math.min(x + mv[0], mw - w)), Math.max(0, Math.min(y + mv[1], mh - h)), w, h]);
  };

  let preview: Region | null = null;
  const geo = drag?.kind === "new" ? geometry() : null;
  if (drag?.kind === "new" && geo) preview = dragToRegion(geo.g, drag.ax, drag.ay, drag.bx, drag.by);

  return (
    <div>
      <div
        ref={box}
        data-testid="region-canvas"
        role="application"
        aria-label={`Snapshot of monitor ${monitor.index}: drag to mark a table region`}
        tabIndex={0}
        onKeyDown={onKey}
        className="relative select-none cursor-crosshair border border-line-strong bg-ink-950 touch-none"
        style={{
          aspectRatio: `${snapshot.image_width} / ${snapshot.image_height}`,
          // keep the whole monitor visible: at most half the viewport height
          width: `min(100%, calc(50vh * ${snapshot.image_width / snapshot.image_height}))`,
        }}
        onPointerDown={(e) => onDown(e)}
        onPointerMove={onMove}
        onPointerUp={onUp}
        onPointerCancel={() => setDrag(null)}
      >
        <img ref={img} data-testid="region-canvas-image" src={snapshot.image} alt="" draggable={false} className="absolute inset-0 w-full h-full pointer-events-none" />
        {fakeWindows.map((f) => (
          <div
            key={f.name}
            className="absolute pointer-events-none border border-dashed"
            style={{ ...pct(f.region), borderColor: `${COLORS.sim}99` }}
            title={`${f.name} (fake window)`}
          >
            <span className="absolute -top-[15px] left-0 text-[9.5px] font-mono px-1" style={{ color: COLORS.sim, background: "#05070acc" }}>
              {f.name} · {f.region.join(",")}
            </span>
          </div>
        ))}
        {tables.map((t) => {
          const r = drag?.kind === "move" && drag.key === t.key ? drag.region : t.region;
          const sel = t.key === selected;
          const color = sel ? COLORS.accent : t.enabled ? COLORS.green : COLORS.grey;
          return (
            <div
              key={t.key}
              data-testid={`region-${t.id}`}
              className={cx("absolute cursor-move", sel && "z-10")}
              style={{ ...pct(r), border: `2px solid ${color}`, background: `${color}${sel ? "22" : "12"}` }}
              onPointerDown={(e) => onDown(e, t.key)}
              title={`${t.name}: ${r.join(", ")}`}
            >
              <span className="absolute left-0 top-0 text-[10.5px] font-mono font-semibold px-1 leading-[16px] whitespace-nowrap" style={{ background: color, color: "#05070a" }}>
                {t.name}
              </span>
            </div>
          );
        })}
        {preview ? (
          <div className="absolute pointer-events-none border-2 border-dashed" style={{ ...pct(preview), borderColor: COLORS.yellow, background: `${COLORS.yellow}14` }}>
            <span className="absolute right-0 bottom-0 text-[10.5px] font-mono px-1" style={{ background: COLORS.yellow, color: "#05070a" }}>
              {preview[2]}×{preview[3]}
            </span>
          </div>
        ) : null}
      </div>
      <div className="mt-1.5 flex flex-wrap items-center gap-x-4 gap-y-1 text-[11px] text-fg-mute">
        <span>Drag on the snapshot to mark a table · drag a box to move it · arrow keys nudge the selected box (Shift = 10 px)</span>
        <span className="num">
          snapshot {snapshot.image_width}×{snapshot.image_height} · 1 px = {fmtNum(snapshot.scale, 3)} screen px · taken {fmtTime(snapshot.ts)}
        </span>
      </div>
      {hint ? <div className="mt-1 text-[11.5px]" style={{ color: COLORS.yellow }} role="status">{hint}</div> : null}
    </div>
  );
}

// ================================================================== preview
function PreviewPanel({ preview, error, loading, onClose }: { preview: DesktopPreview | null; error: string | null; loading: boolean; onClose: () => void }) {
  if (!preview && !error && !loading) return null;
  return (
    <Panel
      title={preview ? `Preview · ${preview.name}` : "Preview"}
      right={
        <>
          {preview?.simulated ? <SimBadge compact /> : null}
          {preview && !preview.calibrated ? <UncalibratedBadge /> : null}
          <button type="button" className="btn" onClick={onClose}>
            Close
          </button>
        </>
      }
    >
      {error ? <ErrorBanner error={error} /> : null}
      {loading && !preview ? <Loading label="Capturing" /> : null}
      {preview ? (
        <div className="flex flex-col xl:flex-row gap-3">
          <img src={preview.image} alt={`Capture of ${preview.name} with detections`} className="max-w-full xl:max-w-[70%] border border-line-strong" />
          <div className="min-w-[220px] flex-1">
            <KV k="Cards detected" v={preview.cards_detected} />
            <KV k="Blank / black" v={<span style={{ color: preview.blank ? COLORS.red : COLORS.fgDim }}>{preview.blank ? "yes — not counted" : "no"}</span>} />
            <KV k="Region" v={preview.region.join(", ")} />
            <KV k="Frame" v={`${preview.frame_width}×${preview.frame_height}`} />
            <KV k="Pixel scale" v={`${preview.pixel_scale}×`} title="captured pixels per screen coordinate" />
            <KV k="Profile" v={preview.profile} />
            <KV k="Captured" v={fmtTime(preview.grabbed_ts)} />
            <p className="mt-2 text-[11.5px] text-fg-dim leading-relaxed">
              The profile's dealer, seat, burn and banner boxes must sit on the card positions of the game. If they do not, adjust the region (or the
              window size) and preview again. This capture does not touch the running count.
            </p>
            {preview.detections.length > 0 ? (
              <div className="mt-2 text-[11px] font-mono text-fg-mute">
                {preview.detections
                  .filter((d) => d.face_up && d.rank)
                  .map((d) => `${d.rank}(${fmtNum(d.confidence * 100, 0)}%)`)
                  .join(" ")}
              </div>
            ) : null}
          </div>
        </div>
      ) : null}
    </Panel>
  );
}

// ================================================================== table editor rows
function RuntimeCells({ view, now }: { view: DesktopTableView | undefined; now: number }) {
  if (!view) return <span className="text-fg-mute text-[11.5px]">not saved</span>;
  const rt = view.runtime;
  const state = view.enabled ? (view.monitoring ? rt.state || "running" : rt.state || "stopped") : "disabled";
  const age = rt.last_frame_ts ? now / 1000 - rt.last_frame_ts : null;
  return (
    <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-[11.5px]">
      <Chip color={STATE_COLOR[state] ?? COLORS.fgDim}>{state}</Chip>
      {view.connection ? (
        <span style={{ color: view.connection === "connected" ? COLORS.fgDim : COLORS.yellow }}>{view.connection}</span>
      ) : null}
      {view.count_status ? <CountStatusChip status={view.count_status} /> : null}
      {view.condition ? <ConditionChip condition={view.condition} /> : null}
      <span className="num text-fg-dim" title="frames captured (blank frames)">
        {rt.frames} fr{rt.blank_frames ? ` (${rt.blank_frames} blank)` : ""}
        {rt.frozen_frames ? ` (${rt.frozen_frames} frozen)` : ""}
      </span>
      <span className="num text-fg-dim" title="age of the last captured frame">last {age === null ? "—" : fmtAge(age)}</span>
      {rt.cpu_pct_of_core !== null ? (
        <span
          className="num text-fg-mute"
          title={`grab ${fmtNum(rt.grab_ms, 0)} ms + recognition ${fmtNum(rt.pipeline_ms, 0)} ms per frame, estimated % of one CPU core at the configured fps`}
        >
          CPU ~{fmtNum(rt.cpu_pct_of_core, 0)}%
        </span>
      ) : null}
      {rt.capture_errors ? <span style={{ color: COLORS.yellow }}>{rt.capture_errors} capture errors</span> : null}
      {rt.last_error ? (
        <span className="truncate max-w-[360px]" style={{ color: COLORS.red }} title={rt.last_error}>
          {rt.last_error}
        </span>
      ) : null}
      {view.profile_error ? <span style={{ color: COLORS.red }}>{view.profile_error}</span> : null}
    </div>
  );
}

function TableEditor({
  t,
  index,
  selected,
  monitors,
  profiles,
  problems,
  view,
  savedIds,
  now,
  busy,
  onSelect,
  onChange,
  onDelete,
  onPreview,
  onStartStop,
}: {
  t: DraftTable;
  index: number;
  selected: boolean;
  monitors: DesktopMonitor[];
  profiles: DesktopProfile[];
  problems: string[] | undefined;
  view: DesktopTableView | undefined;
  savedIds: Set<string>;
  now: number;
  busy: boolean;
  onSelect: () => void;
  onChange: (patch: Partial<DesktopTableConfig>) => void;
  onDelete: () => void;
  onPreview: () => void;
  onStartStop: (enabled: boolean) => void;
}) {
  const prof = profiles.find((p) => p.key === t.profile);
  const sc = view?.self_calibration ?? null;
  // digital-UI profiles earn calibration per table: the gate decides, not the profile file
  const uncal = sc ? sc.status !== "calibrated" : prof ? !prof.calibrated : false;
  const setRegion = (i: number, v: string) => {
    const n = Math.round(Number(v));
    if (!Number.isFinite(n)) return;
    const r = [...t.region] as Region;
    r[i] = n;
    onChange({ region: r });
  };
  const idp = `dt-${t.key}`;
  return (
    <article
      className={cx("panel p-2.5 flex flex-col gap-2", selected && "ring-1 ring-accent")}
      style={{ boxShadow: `inset 3px 0 0 ${t.enabled ? COLORS.green : COLORS.grey}` }}
      aria-label={`Screen table ${t.name}`}
      data-testid={`table-editor-${index}`}
      onFocusCapture={onSelect}
      onClick={onSelect}
    >
      <div className="flex flex-wrap items-end gap-2">
        <label className="flex flex-col gap-0.5">
          <span className="label">Name</span>
          <input id={`${idp}-name`} aria-label="Table name" className="w-44" value={t.name} maxLength={80} onChange={(e) => onChange({ name: e.target.value })} />
        </label>
        <label className="flex flex-col gap-0.5">
          <span className="label">Id</span>
          <input
            aria-label="Table id"
            className="w-32"
            value={t.id}
            maxLength={40}
            onChange={(e) => onChange({ id: e.target.value })}
            title={savedIds.has(t.id) ? "Changing the id of a saved table removes it and starts a new one" : undefined}
          />
        </label>
        <label className="flex flex-col gap-0.5">
          <span className="label">Monitor</span>
          <select aria-label="Monitor" value={t.monitor} onChange={(e) => onChange({ monitor: Number(e.target.value) })}>
            {monitors.map((m) => (
              <option key={m.index} value={m.index}>
                {m.index}
              </option>
            ))}
            {monitors.some((m) => m.index === t.monitor) ? null : <option value={t.monitor}>{t.monitor} (missing)</option>}
          </select>
        </label>
        {(["x", "y", "w", "h"] as const).map((k, i) => (
          <label key={k} className="flex flex-col gap-0.5">
            <span className="label">{k}</span>
            <input aria-label={`Region ${k}`} type="number" step={1} className="w-[74px]" value={t.region[i]} onChange={(e) => setRegion(i, e.target.value)} />
          </label>
        ))}
        <label className="flex flex-col gap-0.5">
          <span className="label">Profile</span>
          <select aria-label="Profile" className="max-w-[260px]" value={t.profile} onChange={(e) => onChange({ profile: e.target.value })}>
            {profiles.some((p) => p.key === t.profile) ? null : <option value={t.profile}>{t.profile || "choose…"}</option>}
            {profiles.map((p) => (
              <option key={p.key} value={p.key} disabled={!!p.error}>
                {p.key}
                {p.calibrated ? "" : " (uncalibrated)"}
                {p.error ? " (error)" : ""}
              </option>
            ))}
          </select>
        </label>
        <label className="inline-flex items-center gap-1.5 h-7 text-[12px]">
          <input type="checkbox" aria-label="Enabled" checked={t.enabled} onChange={(e) => onChange({ enabled: e.target.checked })} />
          enabled
        </label>
        <div className="flex-1" />
        <div className="flex items-center gap-1.5">
          <button type="button" className="btn" onClick={onPreview} disabled={busy || !!problems} title="Capture this region now and draw the detections">
            Preview
          </button>
          {view ? (
            view.enabled ? (
              <button type="button" className="btn" onClick={() => onStartStop(false)} disabled={busy} aria-label={`Stop ${t.name}`}>
                Stop
              </button>
            ) : (
              <button type="button" className="btn btn-primary" onClick={() => onStartStop(true)} disabled={busy} aria-label={`Start ${t.name}`}>
                Start
              </button>
            )
          ) : null}
          <button type="button" className="btn btn-danger" onClick={onDelete} aria-label={`Delete ${t.name}`}>
            Delete
          </button>
        </div>
      </div>
      <div className="flex flex-wrap items-center gap-2 text-[11.5px]">
        {prof ? (
          <>
            {sc ? (
              <>
                <SelfCalibrationBadge sc={sc} />
                <SelfCalibrationMeter sc={sc} />
              </>
            ) : (
              <Chip color={uncal ? COLORS.yellow : COLORS.green} title={prof.notes}>
                {uncal ? "uncalibrated" : "calibrated"}
              </Chip>
            )}
            {prof.rules_confirmed ? null : <Chip color={COLORS.yellow} title="Rules are not confirmed: no recommendation">rules unconfirmed</Chip>}
            <span className="font-mono text-fg-mute">{prof.rules_label}</span>
            {prof.recommended_min_width && t.region[2] < prof.recommended_min_width ? (
              <span style={{ color: COLORS.yellow }}>
                {t.region[2]} px wide: this profile is only reliable from {prof.recommended_min_width} px (make the window larger)
              </span>
            ) : null}
          </>
        ) : null}
        {view?.monitoring ? (
          <Link to={`/table/${encodeURIComponent(view.table_id)}`} className="text-accent hover:underline ml-auto">
            Open on dashboard →
          </Link>
        ) : null}
      </div>
      <RuntimeCells view={view} now={now} />
      {uncal ? (
        <div className="text-[11.5px]" style={{ color: "#fde68a" }}>
          {sc
            ? `Learning: the table checks itself every hand and unlocks only after ${sc.required} hands in a row pass the self-check (any mismatch starts again). Until then it stays grey: no advantage, no recommendation and no alerts. Not tested on a real Pragmatic Play stream.`
            : "Uncalibrated: this table runs only so you can check the alignment. It stays grey: no advantage, no recommendation and no alerts."}
        </div>
      ) : null}
      {problems ? (
        <ul className="text-[11.5px] list-disc pl-5" style={{ color: "#fca5a5" }} aria-label="Problems">
          {problems.map((p) => (
            <li key={p}>{p}</li>
          ))}
        </ul>
      ) : null}
    </article>
  );
}

// ================================================================== page
export function ScreenTables() {
  const status = useApi((s) => api.desktopStatus(s), [], 5000);
  const profilesState = useApi((s) => api.desktopProfiles(s), [], null);
  const tablesState = useApi((s) => api.desktopTables(s), [], 2000);
  const now = useNow(1000);

  const st = status.data;
  const profiles = profilesState.data ?? [];
  const views = tablesState.data?.tables ?? null;
  const monitors = st?.monitors ?? [];

  const saved = useMemo(() => (views ? views.map(configOf) : null), [views]);
  const [draft, setDraft] = useState<DraftTable[] | null>(null);
  const [selected, setSelected] = useState<string | null>(null);
  const [monitorIdx, setMonitorIdx] = useState<number | null>(null);
  const [snapshot, setSnapshot] = useState<DesktopSnapshot | null>(null);
  const [snapErr, setSnapErr] = useState<string | null>(null);
  const [snapBusy, setSnapBusy] = useState(false);
  const [saveBusy, setSaveBusy] = useState(false);
  const [saveErr, setSaveErr] = useState<string | null>(null);
  const [saveMsg, setSaveMsg] = useState<{ warnings: string[]; applied: string } | null>(null);
  const [preview, setPreview] = useState<DesktopPreview | null>(null);
  const [previewErr, setPreviewErr] = useState<string | null>(null);
  const [previewBusy, setPreviewBusy] = useState(false);
  const [lastProfile, setLastProfile] = useState<string | null>(null);

  const dirty = draft !== null && saved !== null && !sameTables(draft.map(configOf), saved);

  // adopt the saved config (another tab, start / stop, save) while the draft has no unsaved edits
  const prevSaved = useRef<DesktopTableConfig[] | null>(null);
  useEffect(() => {
    if (!saved) return;
    const prev = prevSaved.current;
    prevSaved.current = saved;
    setDraft((d) => adoptSaved(d, prev, saved));
  }, [saved]);

  // default monitor: the primary one
  useEffect(() => {
    if (monitorIdx === null && monitors.length) setMonitorIdx((monitors.find((m) => m.primary) ?? monitors[0]!).index);
  }, [monitors, monitorIdx]);

  const monitor = monitors.find((m) => m.index === monitorIdx);
  const canCapture = !!st?.available;

  const takeSnapshot = useCallback(async () => {
    if (monitorIdx === null) return;
    setSnapBusy(true);
    setSnapErr(null);
    try {
      setSnapshot(await api.desktopSnapshot({ monitor: monitorIdx, max_width: 1600 }));
    } catch (e) {
      setSnapErr(e instanceof Error ? e.message : String(e));
    } finally {
      setSnapBusy(false);
    }
  }, [monitorIdx]);

  // a snapshot of the chosen monitor as soon as capture is possible
  useEffect(() => {
    if (canCapture && monitorIdx !== null && snapshot?.monitor !== monitorIdx) void takeSnapshot();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [canCapture, monitorIdx]);

  const profileKeys = profilesState.data ? profiles.map((p) => p.key) : null;
  const problems = useMemo(() => tableProblems(draft ?? [], monitors, profileKeys), [draft, monitors, profileKeys]);
  const viewById = useMemo(() => new Map((views ?? []).map((v) => [v.id, v])), [views]);
  const savedIds = useMemo(() => new Set((saved ?? []).map((t) => t.id)), [saved]);

  const update = (key: string, patch: Partial<DesktopTableConfig>) => {
    if (patch.profile) setLastProfile(patch.profile);
    setDraft((d) => (d ?? []).map((t) => (t.key === key ? { ...t, ...patch } : t)));
  };

  const create = (region: Region) => {
    if (monitorIdx === null) return;
    const list = draft ?? [];
    const n = list.length + 1;
    let name = `Table ${n}`;
    for (let i = n; list.some((t) => t.name === name); i++) name = `Table ${i + 1}`;
    const t: DraftTable = {
      key: newKey(),
      id: suggestId(name, list.map((x) => x.id)),
      name,
      monitor: monitorIdx,
      region,
      profile:
        fakeWindowHint(st?.fake_windows, monitorIdx, region, profiles) ??
        (lastProfile && profiles.some((p) => p.key === lastProfile) ? lastProfile : defaultProfile(profiles, !!st?.fake)),
      enabled: true,
    };
    setDraft([...list, t]);
    setSelected(t.key);
  };

  const remove = (key: string) => {
    setDraft((d) => (d ?? []).filter((t) => t.key !== key));
    if (selected === key) setSelected(null);
  };

  const put = async (tables: DesktopTableConfig[]) => {
    setSaveBusy(true);
    setSaveErr(null);
    try {
      const res = await api.saveDesktopTables(tables);
      const a = res.applied;
      const parts = [
        a.added.length ? `started ${a.added.join(", ")}` : "",
        a.restarted.length ? `restarted ${a.restarted.join(", ")}` : "",
        a.removed.length ? `stopped ${a.removed.join(", ")}` : "",
        a.renamed.length ? `renamed ${a.renamed.join(", ")}` : "",
      ].filter(Boolean);
      setSaveMsg({ warnings: res.warnings, applied: parts.length ? parts.join(" · ") : "no running table changed" });
      tablesState.setData({ tables: res.tables, config_path: res.config_path });
      return res;
    } catch (e) {
      setSaveErr(e instanceof Error ? e.message : String(e));
      return null;
    } finally {
      setSaveBusy(false);
      void status.reload();
    }
  };

  const save = async () => {
    if (!draft) return;
    await put(draft.map(configOf));
  };

  const startStop = async (t: DraftTable, enabled: boolean) => {
    if (!saved) return;
    const res = await put(saved.map((s) => (s.id === t.id ? { ...s, enabled } : s)));
    if (res) setDraft((d) => (d ?? []).map((x) => (x.id === t.id ? { ...x, enabled } : x)));
  };

  const runPreview = async (t: DraftTable) => {
    setPreviewBusy(true);
    setPreviewErr(null);
    try {
      setPreview(await api.desktopPreview(t.id || "preview", { monitor: t.monitor, region: t.region, profile: t.profile, name: t.name, max_width: 1280 }));
    } catch (e) {
      setPreview(null);
      setPreviewErr(e instanceof Error ? e.message : String(e));
    } finally {
      setPreviewBusy(false);
    }
  };

  // ------------------------------------------------------------------ render
  if (status.error && !st) {
    return (
      <div className="flex flex-col gap-3">
        <h1 className="text-[15px] font-semibold">Screen tables</h1>
        <ErrorBanner error={status.error} onRetry={() => void status.reload()} />
        <Notice>The desktop watcher is not available from this backend. See README, “Watching your own casino windows (desktop)”.</Notice>
      </div>
    );
  }
  if (!st) return <Loading />;

  const onMonitor = (draft ?? []).filter((t) => t.monitor === monitorIdx);
  const fakeWindows = (snapshot?.fake_windows ?? st.fake_windows ?? []).filter((f) => f.monitor === monitorIdx);
  const enabledCount = (draft ?? []).filter((t) => t.enabled).length;

  return (
    <div className="flex flex-col gap-3">
      <div className="flex items-baseline gap-3 flex-wrap">
        <h1 className="text-[15px] font-semibold">Screen tables</h1>
        <span className="text-[12px] text-fg-mute">
          Watch tables you opened yourself, in your own browser windows, from read-only screenshots of the regions you mark.
        </span>
        <span className="flex items-center gap-1.5">
          <VisionBadge />
          {st.fake ? <SimBadge /> : null}
        </span>
      </div>

      {st.fake ? (
        <Notice tone="sim">
          <strong>FAKE SCREEN.</strong> The backend runs with <code className="font-mono">BJR_DESKTOP_FAKE=synthetic</code>: the “monitors” below are
          synthetic tables drawn by the test renderer, not your screen. Every row it produces is labelled SIMULATED.
        </Notice>
      ) : null}
      <Notice tone="warn">
        Read-only by design: Blackjack Radar only takes screenshots of the regions marked here. It never logs in, clicks, types, navigates or places bets —
        you open the tables and play yourself. Casino terms commonly prohibit software aids; using it is your decision. Tables on an{" "}
        <strong>uncalibrated</strong> profile are for checking the alignment only and never give a recommendation.
      </Notice>

      <StatusPanel status={st} />

      {!st.provider_enabled || !st.authorized ? (
        <Panel title="Not enabled">
          <div className="text-[12px] text-fg-dim leading-relaxed">
            <p style={{ color: "#fca5a5" }}>{st.blocker ?? "The desktop provider is disabled."}</p>
            <p className="mt-2">
              Start the backend on your own computer with <code className="font-mono">scripts/start-desktop.sh</code> (macOS / Linux) or{" "}
              <code className="font-mono">scripts\start-desktop.bat</code> (Windows). They ask you to confirm that you are allowed to observe the windows and set{" "}
              <code className="font-mono">BJR_PROVIDERS_ENABLED=desktop</code> and <code className="font-mono">BJR_DESKTOP_AUTHORIZED=true</code>. Snapshots and
              previews are refused until then.
            </p>
          </div>
        </Panel>
      ) : (
        <>
          <Panel
            title="Mark table regions"
            right={
              <>
                <label className="inline-flex items-center gap-1.5">
                  <span className="text-fg-mute">Monitor</span>
                  <select aria-label="Snapshot monitor" value={monitorIdx ?? ""} onChange={(e) => setMonitorIdx(Number(e.target.value))}>
                    {monitors.map((m) => (
                      <option key={m.index} value={m.index}>
                        {m.index} · {m.width}×{m.height}
                        {m.primary ? " · primary" : ""}
                      </option>
                    ))}
                  </select>
                </label>
                <button type="button" className="btn" onClick={() => void takeSnapshot()} disabled={snapBusy || monitorIdx === null}>
                  {snapBusy ? "Capturing…" : "New snapshot"}
                </button>
              </>
            }
          >
            {snapErr ? <ErrorBanner error={snapErr} onRetry={() => void takeSnapshot()} /> : null}
            {!st.available || monitors.length === 0 ? <CaptureUnavailable status={st} /> : null}
            {snapshot && monitor && snapshot.monitor === monitorIdx ? (
              <RegionCanvas
                snapshot={snapshot}
                monitor={monitor}
                tables={onMonitor}
                selected={selected}
                fakeWindows={fakeWindows}
                onSelect={setSelected}
                onCreate={create}
                onChangeRegion={(k, r) => update(k, { region: r })}
              />
            ) : snapBusy ? (
              <Loading label="Capturing the monitor" />
            ) : !snapErr && st.available && monitors.length > 0 ? (
              <Empty>No snapshot yet.</Empty>
            ) : null}
          </Panel>

          <Panel
            title={`Tables (${(draft ?? []).length})`}
            right={
              <>
                {dirty ? <Chip color={COLORS.yellow}>unsaved changes</Chip> : saved ? <span className="text-fg-mute">saved</span> : null}
                <button type="button" className="btn" onClick={() => saved && setDraft(saved.map(toDraft))} disabled={!dirty || saveBusy}>
                  Revert
                </button>
                <button type="button" className="btn btn-primary" onClick={() => void save()} disabled={!dirty || saveBusy || problems.size > 0}>
                  {saveBusy ? "Saving…" : "Save & apply"}
                </button>
              </>
            }
            bodyClassName="p-3 flex flex-col gap-2"
          >
            {saveErr ? <ErrorBanner error={saveErr} /> : null}
            {saveMsg ? (
              <div className="text-[11.5px] text-fg-dim" role="status">
                Saved: {saveMsg.applied}.
                {saveMsg.warnings.map((w) => (
                  <div key={w} style={{ color: COLORS.yellow }}>
                    ⚠ {w}
                  </div>
                ))}
              </div>
            ) : null}
            {enabledCount > st.recommended_max_tables ? (
              <Notice tone="warn">
                {enabledCount} tables enabled. More than {st.recommended_max_tables} at once is not recommended: accuracy matters more than the number of tables.
              </Notice>
            ) : null}
            {tablesState.error && !views ? <ErrorBanner error={tablesState.error} onRetry={() => void tablesState.reload()} /> : null}
            {draft === null ? (
              <Loading />
            ) : draft.length === 0 ? (
              <Empty>No tables yet. Open a casino table in a browser window yourself, then drag a rectangle around it on the snapshot above.</Empty>
            ) : (
              draft.map((t, i) => (
                <TableEditor
                  key={t.key}
                  t={t}
                  index={i}
                  selected={t.key === selected}
                  monitors={monitors}
                  profiles={profiles}
                  problems={problems.get(i)}
                  view={viewById.get(t.id)}
                  savedIds={savedIds}
                  now={now}
                  busy={saveBusy || previewBusy}
                  onSelect={() => {
                    setSelected(t.key);
                    if (t.monitor !== monitorIdx && monitors.some((m) => m.index === t.monitor)) setMonitorIdx(t.monitor);
                  }}
                  onChange={(p) => update(t.key, p)}
                  onDelete={() => remove(t.key)}
                  onPreview={() => void runPreview(t)}
                  onStartStop={(en) => void startStop(t, en)}
                />
              ))
            )}
            {dirty ? (
              <div className="text-[11px] text-fg-mute">Start / Stop apply to the saved list; save your other edits first to start a new table.</div>
            ) : null}
          </Panel>

          <PreviewPanel
            preview={preview}
            error={previewErr}
            loading={previewBusy}
            onClose={() => {
              setPreview(null);
              setPreviewErr(null);
            }}
          />
        </>
      )}
    </div>
  );
}
