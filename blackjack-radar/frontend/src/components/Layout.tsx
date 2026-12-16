/** App shell: header strip (nav, data mode, WS status, system health, clock), content, disclaimer footer. */
import { useMemo, type ReactNode } from "react";
import { NavLink } from "react-router-dom";
import type { DataMode, SystemStats } from "../api/types";
import type { LiveState } from "../api/liveStore";
import { useLive, useLiveStore } from "../hooks/live";
import { useNow } from "../hooks/useNow";
import { fmtAge, fmtNum } from "../lib/format";
import { COLORS } from "../lib/theme";
import { isTransportDown } from "../lib/effective";
import { isReplayRow } from "../lib/dataSource";
import { cx } from "./ui";

const NAV: { to: string; label: string; end?: boolean }[] = [
  { to: "/", label: "Dashboard", end: true },
  { to: "/analytics", label: "Analytics" },
  { to: "/simulator", label: "Simulator" },
  { to: "/paper", label: "Paper" },
  { to: "/alerts", label: "Alerts" },
  { to: "/screen", label: "Screen tables" },
  { to: "/providers", label: "Providers" },
  { to: "/settings", label: "Settings" },
];

const KNOWN_MODES: readonly string[] = ["simulated", "live", "mixed", "replay", "none"];

/**
 * Effective data mode: the backend's view, downgraded to simulated / mixed /
 * replay whenever a table row says so. "live" is only shown when every row is a
 * non-simulated, non-replay source AND the backend does not report a non-live
 * mode; an unknown backend value is never treated as live.
 */
export function effectiveDataMode(live: Pick<LiveState, "tables" | "health">): { mode: DataMode; simulated: number; replay: number; total: number } {
  const rows = Object.values(live.tables);
  const simulated = rows.filter((r) => r.is_simulated).length;
  const replay = rows.filter((r) => !r.is_simulated && isReplayRow(r)).length;
  const total = rows.length;
  const backend = live.health?.data_mode ?? "none";
  // unknown backend values (a newer backend) are non-live: show them as mixed
  let mode: DataMode = KNOWN_MODES.includes(backend) ? (backend as DataMode) : "mixed";
  if (total > 0) {
    if (simulated === total) mode = "simulated";
    else if (simulated > 0) mode = "mixed";
    else if (replay > 0) mode = replay === total ? "replay" : "mixed";
    else if (mode === "none" || mode === "simulated") mode = "live";
    // backend "live" stays live; backend "mixed" / "replay" / unknown stay non-live
  }
  return { mode, simulated, replay, total };
}

function DataModeBadge({ mode, simulated, replay }: { mode: DataMode; simulated: number; replay: number }) {
  const map: Record<DataMode, { label: string; color: string; tip: string }> = {
    simulated: { label: "SIMULATED", color: COLORS.sim, tip: "All monitored tables are synthetic simulations." },
    mixed: {
      label: simulated > 0 && replay === 0 ? "MIXED · SIMULATED" : "MIXED · NOT LIVE",
      color: COLORS.sim,
      tip: "Some monitored tables are simulations or replays of recorded sessions — not live data.",
    },
    replay: { label: "REPLAY", color: COLORS.sim, tip: "All monitored tables replay recorded sessions — not live data." },
    live: { label: "LIVE FEED", color: COLORS.green, tip: "Data from authorised live sources." },
    none: { label: "NO DATA", color: COLORS.grey, tip: "No tables are being monitored." },
  };
  const m = map[mode] ?? map.mixed;
  const sim = mode !== "live" && mode !== "none";
  return (
    <span
      className={cx("tip inline-flex items-center h-6 px-2.5 rounded-[2px] font-mono text-[11px] font-bold tracking-[0.12em] border", sim && "sim-banner")}
      data-tip={m.tip}
      tabIndex={0}
      style={{ color: sim ? "#f3e8ff" : m.color, borderColor: m.color, background: sim ? undefined : `${m.color}18` }}
      aria-label={`Data mode: ${m.label}`}
    >
      {m.label}
    </span>
  );
}

function WsIndicator() {
  const live = useLive();
  const store = useLiveStore();
  const now = useNow(1000);
  const { wsStatus, transport, nextRetryAt, reconnectAttempt, error } = live;
  // polling only counts as a working transport while the polls succeed
  const down = isTransportDown(live);
  const color = wsStatus === "open" ? COLORS.green : wsStatus === "connecting" ? COLORS.accent : !down ? COLORS.yellow : COLORS.red;
  const label = wsStatus === "open" ? "LIVE" : wsStatus === "connecting" ? "CONNECTING" : !down ? "POLLING" : "OFFLINE";
  const retryIn = nextRetryAt ? Math.max(0, (nextRetryAt - now) / 1000) : null;
  const tip =
    wsStatus === "open"
      ? "WebSocket connected — streaming table updates."
      : `WebSocket ${wsStatus}${reconnectAttempt ? ` (attempt ${reconnectAttempt})` : ""}.${
          retryIn !== null ? ` Retry in ${retryIn.toFixed(0)}s.` : ""
        }${transport === "polling" ? (down ? " REST polling is failing — no recommendations." : " Falling back to REST polling every 3 s.") : ""}${error ? `\nLast error: ${error}` : ""}\nClick to reconnect now.`;
  return (
    <button
      type="button"
      onClick={() => store.reconnectNow()}
      className="tip inline-flex items-center gap-1.5 h-6 px-2 rounded-[2px] border border-line bg-ink-800 font-mono text-[11px] cursor-pointer hover:border-line-strong"
      data-tip={tip}
      aria-label={`Connection: ${label}`}
    >
      <span className={cx("w-1.5 h-1.5 rounded-full", wsStatus !== "open" && "pulse-dot")} style={{ background: color }} />
      <span style={{ color }}>WS {label}</span>
      {retryIn !== null && wsStatus !== "open" ? <span className="text-fg-mute">{retryIn.toFixed(0)}s</span> : null}
    </button>
  );
}

function Metric({ label, value, warn, title }: { label: string; value: ReactNode; warn?: boolean; title?: string }) {
  return (
    <span className="inline-flex items-baseline gap-1" title={title}>
      <span className="text-fg-mute text-[10px] tracking-wider">{label}</span>
      <span className="num text-[11.5px]" style={{ color: warn ? COLORS.yellow : COLORS.fg }}>
        {value}
      </span>
    </span>
  );
}

function SystemHealth({ system, systemAt }: { system: SystemStats | null; systemAt: number | null }) {
  const now = useNow(2000);
  if (!system) return <span className="text-fg-mute text-[11px] font-mono">SYS —</span>;
  const stale = systemAt !== null && now - systemAt > 12_000;
  return (
    <div className={cx("hidden xl:flex items-center gap-3 h-6 px-2 border border-line rounded-[2px] bg-ink-800", stale && "opacity-50")} title={stale ? "System metrics are stale" : "System health"}>
      <Metric label="CPU" value={`${fmtNum(system.cpu_pct, 0)}%`} warn={system.cpu_pct > 85} />
      <Metric label="RAM" value={`${fmtNum(system.ram_pct, 0)}%`} warn={system.ram_pct > 85} />
      <Metric label="LAT" value={system.latency_ms_avg === null ? "—" : `${fmtNum(system.latency_ms_avg, 0)}ms`} warn={(system.latency_ms_p95 ?? 0) > 1000} title={`p95 ${fmtNum(system.latency_ms_p95, 0)} ms`} />
      <Metric label="TBL" value={system.tables_monitored} />
      <Metric label="EV/S" value={fmtNum(system.events_per_s, 1)} title="events per second" />
      <Metric label="WRK" value={`${system.workers_active}/${system.worker_limit}`} />
    </div>
  );
}

function Clock() {
  const now = useNow(1000);
  const d = new Date(now);
  const time = d.toLocaleTimeString("en-GB", { hour12: false });
  const date = d.toISOString().slice(0, 10);
  return (
    <div className="flex flex-col items-end leading-none font-mono" aria-label="Local time">
      <span className="text-[13px] text-fg tabular-nums">{time}</span>
      <span className="text-[9.5px] text-fg-mute mt-0.5">{date}</span>
    </div>
  );
}

export function SimulatedBanner({ simulated, total }: { simulated: number; total: number }) {
  if (simulated === 0) return null;
  return (
    <div className="sim-banner border-y border-sim/60 text-[11.5px] font-mono tracking-wide text-purple-100 px-4 h-6 flex items-center gap-3" role="status">
      <span className="font-bold tracking-[0.18em]">SIMULATED DATA</span>
      <span className="text-purple-200/90">
        {simulated === total ? "All" : `${simulated} of ${total}`} monitored table{total === 1 ? "" : "s"} {simulated === 1 && simulated !== total ? "is" : "are"} synthetic
        simulations — not real casino play.
      </span>
    </div>
  );
}

export function ReplayBanner({ replay, total }: { replay: number; total: number }) {
  if (replay === 0) return null;
  return (
    <div className="sim-banner border-y border-sim/60 text-[11.5px] font-mono tracking-wide text-purple-100 px-4 h-6 flex items-center gap-3" role="status">
      <span className="font-bold tracking-[0.18em]">REPLAY DATA</span>
      <span className="text-purple-200/90">
        {replay === total ? "All" : `${replay} of ${total}`} monitored table{total === 1 ? "" : "s"} {replay === 1 && replay !== total ? "replays" : "replay"} a recorded
        session — not live play.
      </span>
    </div>
  );
}

export function Layout({ children }: { children: ReactNode }) {
  const live = useLive();
  const dm = useMemo(() => effectiveDataMode(live), [live]);
  const uptime = live.health?.uptime_s;
  return (
    <div className="min-h-full flex flex-col">
      <header className="sticky top-0 z-40 bg-ink-900/95 backdrop-blur border-b border-line-strong">
        <div className="flex items-center gap-4 h-11 px-4">
          <div className="flex items-center gap-2 shrink-0">
            <svg width="18" height="18" viewBox="0 0 32 32" aria-hidden>
              <circle cx="16" cy="16" r="12" fill="none" stroke={COLORS.green} strokeWidth="2" />
              <circle cx="16" cy="16" r="6" fill="none" stroke={COLORS.green} strokeWidth="1.5" opacity=".55" />
              <path d="M16 16 L25 8" stroke={COLORS.green} strokeWidth="2.2" strokeLinecap="round" />
            </svg>
            <span className="font-mono font-bold tracking-[0.16em] text-[12.5px]">
              BJ<span className="text-cond-green">RADAR</span>
            </span>
            {live.health?.version ? <span className="text-fg-mute font-mono text-[10px]">v{live.health.version}</span> : null}
          </div>
          <nav aria-label="Main" className="flex items-center h-full">
            {NAV.map((n) => (
              <NavLink
                key={n.to}
                to={n.to}
                end={n.end}
                className={({ isActive }) =>
                  cx(
                    "h-full flex items-center px-3 text-[12px] font-medium border-b-2 -mb-px transition-colors",
                    isActive ? "border-accent text-fg bg-ink-800/60" : "border-transparent text-fg-dim hover:text-fg hover:bg-ink-800/40",
                  )
                }
              >
                {n.label}
              </NavLink>
            ))}
          </nav>
          <div className="flex-1" />
          <DataModeBadge mode={dm.mode} simulated={dm.simulated} replay={dm.replay} />
          <WsIndicator />
          <SystemHealth system={live.system} systemAt={live.systemAt} />
          {uptime !== undefined ? <span className="hidden 2xl:inline text-fg-mute font-mono text-[10.5px]" title="Backend uptime">UP {fmtAge(uptime)}</span> : null}
          <Clock />
        </div>
        <SimulatedBanner simulated={dm.simulated} total={dm.total} />
        <ReplayBanner replay={dm.replay} total={dm.total} />
      </header>
      <main className="flex-1 min-h-0 px-4 py-3">{children}</main>
      <Footer />
    </div>
  );
}

export function Footer() {
  return (
    <footer className="sticky bottom-0 z-30 border-t border-line-strong bg-ink-900/95 backdrop-blur px-4 h-7 flex items-center gap-3 text-[11px] text-fg-mute">
      <span className="chip border-cond-yellow/50 text-cond-yellow bg-cond-yellow/10">Analytics only</span>
      <span className="truncate">
        No bets are placed by this software. Modelled wagers are hypothetical. Check the casino&apos;s terms of service and your local law before
        acting on any information. Card counting estimates carry statistical uncertainty.
      </span>
    </footer>
  );
}
