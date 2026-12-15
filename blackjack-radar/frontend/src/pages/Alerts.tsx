/** Alerts: live feed (de-duplicated by id), alert configuration and desktop notifications. */
import { useEffect, useMemo, useState } from "react";
import { Link } from "react-router-dom";
import { api } from "../api/client";
import type { Alert, AlertChannelKey, AlertConfig, AlertKind, AlertSeverity, ConfigurableAlertKind } from "../api/types";
import { ExtraFields } from "../components/ExtraFields";
import { Empty, ErrorBanner, Field, Loading, Notice, NumberInput, Panel, SimBadge, Toggle, cx } from "../components/ui";
import { useLive } from "../hooks/live";
import { useApi } from "../hooks/useApi";
import { useDesktopNotificationPrefs, useNotificationPermission } from "../hooks/useDesktopNotifications";
import { useNow } from "../hooks/useNow";
import { fmtAge, fmtDateTime } from "../lib/format";
import { COLORS } from "../lib/theme";

const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));

const SEVERITY_COLOR: Record<AlertSeverity, string> = { opportunity: COLORS.green, warning: COLORS.yellow, info: COLORS.accent };
const ALL_KINDS: { kind: AlertKind; label: string }[] = [
  { kind: "true_count", label: "True count threshold" },
  { kind: "advantage", label: "Estimated advantage" },
  { kind: "new_shoe", label: "New shoe" },
  { kind: "count_invalid", label: "Count invalidated" },
  { kind: "disconnect", label: "Disconnect" },
  { kind: "test", label: "Test" },
];
const CONFIG_KINDS: { kind: ConfigurableAlertKind; label: string }[] = [
  { kind: "true_count", label: "True count threshold" },
  { kind: "advantage", label: "Estimated advantage" },
  { kind: "new_shoe", label: "New shoe" },
  { kind: "count_invalid", label: "Count invalidated" },
  { kind: "disconnect", label: "Disconnect" },
];
const CHANNELS: { key: AlertChannelKey; label: string; hint: string }[] = [
  { key: "browser", label: "Browser", hint: "WebSocket feed shown in this UI" },
  { key: "desktop", label: "Desktop", hint: "Native notification on the server host" },
  { key: "telegram", label: "Telegram", hint: "Bot configured in the server environment" },
];
const KNOWN_FIELDS = [
  "enabled",
  "true_count_threshold",
  "true_count_rearm",
  "advantage_threshold",
  "require_green",
  "cooldown_s",
  "include_simulated",
  "kinds",
  "channels",
  "channel_status",
] as const;

/** A channel can be enabled only when the server reports it "ready" (or reports nothing for it). */
export function channelReady(status: string | undefined): boolean {
  return status === undefined || status === "ready";
}

/** The editable part of the config (``channel_status`` is read-only and ignored by PUT). */
function editable(c: AlertConfig | null): string {
  if (!c) return "";
  const { channel_status: _ignored, ...rest } = c;
  return JSON.stringify(rest);
}

function AlertRow({ a, now }: { a: Alert; now: number }) {
  const c = SEVERITY_COLOR[a.severity] ?? COLORS.fgDim;
  return (
    <li className="flex items-start gap-3 px-3 py-2 border-b border-line/60" style={{ boxShadow: `inset 3px 0 0 ${c}` }}>
      <div className="flex flex-col items-start gap-1 w-[92px] shrink-0">
        <span className="chip" style={{ color: c, borderColor: `${c}66`, background: `${c}12` }}>
          {a.severity}
        </span>
        <span className="num text-[10.5px] text-fg-mute" title={fmtDateTime(a.ts)}>
          {fmtAge(now / 1000 - a.ts)} ago
        </span>
      </div>
      <div className="min-w-0 flex-1">
        <div className="flex items-center gap-2 flex-wrap">
          {a.table_id ? (
            <Link to={`/table/${encodeURIComponent(a.table_id)}`} className="font-medium hover:text-accent">
              {a.table_name ?? a.table_id}
            </Link>
          ) : (
            <span className="font-medium">{a.table_name ?? "System"}</span>
          )}
          {a.is_simulated ? <SimBadge compact /> : null}
          <span className="text-[10.5px] text-fg-mute font-mono">{a.kind}</span>
        </div>
        <div className="text-[12px] text-fg-dim mt-0.5">{a.message}</div>
      </div>
      <div className="flex flex-col items-end gap-1 shrink-0">
        <span className="text-[10.5px] text-fg-mute font-mono">{a.channels.join(" · ") || "—"}</span>
        {a.url ? (
          <a href={a.url} target="_blank" rel="noopener noreferrer" className="text-[11px] text-accent hover:underline">
            source ↗
          </a>
        ) : null}
      </div>
    </li>
  );
}

function DesktopNotifications() {
  const [perm, request] = useNotificationPermission();
  const [prefs, setPrefs] = useDesktopNotificationPrefs();
  const permColor = perm === "granted" ? COLORS.green : perm === "denied" ? COLORS.red : COLORS.yellow;
  return (
    <Panel title="Browser desktop notifications">
      <div className="flex flex-col gap-2">
        <div className="flex items-center gap-3">
          <span className="text-fg-dim text-[12px]">Permission</span>
          <span className="chip" style={{ color: permColor, borderColor: `${permColor}66` }}>
            {perm}
          </span>
          <div className="flex-1" />
          {perm === "default" ? (
            <button type="button" className="btn btn-primary" onClick={() => void request()}>
              Request permission
            </button>
          ) : null}
        </div>
        {perm === "denied" ? <span className="text-[11px] text-fg-mute">Blocked in browser settings. Re-allow notifications for this site to enable.</span> : null}
        {perm === "unsupported" ? <span className="text-[11px] text-fg-mute">This browser does not support the Notification API.</span> : null}
        <Toggle id="dn-enabled" checked={prefs.enabled} onChange={(v) => setPrefs({ ...prefs, enabled: v })} label="Show desktop notifications for new alerts in this browser" disabled={perm !== "granted"} />
        <div className="flex gap-3">
          {(["opportunity", "warning", "info"] as AlertSeverity[]).map((s) => (
            <Toggle
              key={s}
              id={`dn-${s}`}
              checked={prefs.severities.includes(s)}
              onChange={(v) => setPrefs({ ...prefs, severities: v ? [...prefs.severities, s] : prefs.severities.filter((x) => x !== s) })}
              label={s}
              disabled={perm !== "granted"}
            />
          ))}
        </div>
        <span className="text-[11px] text-fg-mute">Alerts are de-duplicated by id: each alert notifies at most once per browser session.</span>
      </div>
    </Panel>
  );
}

function AlertConfigForm() {
  const cfg = useApi((s) => api.alertConfig(s), []);
  const [draft, setDraft] = useState<AlertConfig | null>(null);
  const [saving, setSaving] = useState(false);
  const [msg, setMsg] = useState<{ ok: boolean; text: string } | null>(null);
  useEffect(() => {
    if (cfg.data) setDraft(cfg.data);
  }, [cfg.data]);

  if (!draft) return <Panel title="Alert rules">{cfg.error ? <ErrorBanner error={cfg.error} onRetry={() => void cfg.reload()} /> : <Loading />}</Panel>;

  const set = (k: string, v: unknown) => setDraft({ ...draft, [k]: v });
  const status = draft.channel_status ?? {};
  const dirty = editable(draft) !== editable(cfg.data);

  const save = async () => {
    setSaving(true);
    setMsg(null);
    try {
      const { channel_status: _ro, ...body } = draft;
      const saved = await api.saveAlertConfig(body as AlertConfig);
      cfg.setData(saved);
      setMsg({ ok: true, text: "Saved" });
    } catch (e) {
      setMsg({ ok: false, text: e instanceof Error ? e.message : String(e) });
    } finally {
      setSaving(false);
    }
  };
  const test = async () => {
    setMsg(null);
    try {
      const res = await api.testAlert();
      const delivered = Object.entries(res.delivery ?? {});
      const failed = delivered.filter(([, ok]) => !ok).map(([k]) => k);
      setMsg(
        failed.length
          ? { ok: false, text: `Test sent; failed on: ${failed.join(", ")}` }
          : { ok: true, text: delivered.length ? `Test delivered via ${delivered.map(([k]) => k).join(", ")}` : "Test alert created (no channel enabled)" },
      );
    } catch (e) {
      setMsg({ ok: false, text: e instanceof Error ? e.message : String(e) });
    }
  };

  return (
    <Panel
      title="Alert rules"
      right={
        <>
          {msg ? <span style={{ color: msg.ok ? COLORS.green : COLORS.red }}>{msg.text}</span> : null}
          <button type="button" className="btn h-6" onClick={() => void test()}>
            Send test
          </button>
          <button type="button" className="btn btn-primary h-6" disabled={!dirty || saving} onClick={() => void save()}>
            Save
          </button>
        </>
      }
    >
      <div className="flex flex-col gap-3">
        <Toggle id="ac-enabled" checked={draft.enabled} onChange={(v) => set("enabled", v)} label="Alerts enabled" />
        <div className="grid grid-cols-2 gap-2">
          <Field label="True count threshold" htmlFor="ac-tc" hint="alert when TC rises to ≥ this">
            <NumberInput id="ac-tc" value={draft.true_count_threshold} step={0.5} min={-20} max={20} onChange={(v) => set("true_count_threshold", clamp(v ?? 0, -20, 20))} />
          </Field>
          <Field label="Re-arm hysteresis (TC)" htmlFor="ac-rearm" hint="re-arms below threshold − this">
            <NumberInput id="ac-rearm" value={draft.true_count_rearm} step={0.25} min={0} max={20} onChange={(v) => set("true_count_rearm", clamp(v ?? 0, 0, 20))} />
          </Field>
          <Field label="Advantage threshold (%)" htmlFor="ac-adv">
            <NumberInput
              id="ac-adv"
              value={+(draft.advantage_threshold * 100).toFixed(4)}
              step={0.1}
              min={0.01}
              max={100}
              // the server refuses ≤ 0: an "advantage" alert at or below break-even would be noise
              onChange={(v) => set("advantage_threshold", clamp(v ?? 0.01, 0.01, 100) / 100)}
            />
          </Field>
          <Field label="Cooldown per table (s)" htmlFor="ac-cd">
            <NumberInput id="ac-cd" value={draft.cooldown_s} step={10} min={0} max={604800} onChange={(v) => set("cooldown_s", clamp(v ?? 0, 0, 604800))} />
          </Field>
        </div>
        <Toggle id="ac-green" checked={draft.require_green} onChange={(v) => set("require_green", v)} label="Advantage alerts only when the 95% interval is above zero (green)" />
        <Toggle id="ac-sim" checked={draft.include_simulated} onChange={(v) => set("include_simulated", v)} label="Alert on simulated tables (labelled SIMULATED)" />
        <div className="flex flex-col gap-1">
          <span className="label">Alert kinds</span>
          <div className="grid grid-cols-2 gap-1">
            {CONFIG_KINDS.map((k) => (
              <Toggle
                key={k.kind}
                id={`ac-k-${k.kind}`}
                checked={draft.kinds[k.kind] ?? false}
                onChange={(v) => set("kinds", { ...draft.kinds, [k.kind]: v })}
                label={k.label}
              />
            ))}
          </div>
        </div>
        <div className="flex flex-col gap-1">
          <span className="label">Channels</span>
          {CHANNELS.map((c) => {
            const st = status[c.key];
            const ready = channelReady(st);
            const on = draft.channels[c.key] ?? false;
            const color = st === undefined ? COLORS.fgMute : ready ? COLORS.green : COLORS.grey;
            return (
              <div key={c.key} className="flex items-center gap-3 min-w-0">
                <Toggle
                  id={`ac-c-${c.key}`}
                  checked={on}
                  // a channel that cannot deliver may still be switched off, never on
                  disabled={!ready && !on}
                  onChange={(v) => set("channels", { ...draft.channels, [c.key]: v })}
                  label={c.label}
                />
                <span className="chip shrink-0" style={{ color, borderColor: `${color}66` }} title={st ?? "status not reported"}>
                  {st === undefined ? "unknown" : ready ? "ready" : "unavailable"}
                </span>
                <span className="text-[11px] text-fg-mute truncate" title={st && !ready ? st : c.hint}>
                  {st && !ready ? st : c.hint}
                </span>
              </div>
            );
          })}
          <span className="text-[11px] text-fg-mute">Secrets (e.g. the Telegram bot token) live only in the server environment and are never sent to the browser.</span>
        </div>
        <ExtraFields obj={draft} known={KNOWN_FIELDS} onChange={set} idPrefix="ac-x" />
      </div>
    </Panel>
  );
}

export function Alerts() {
  const live = useLive();
  const now = useNow(1000);
  const [sev, setSev] = useState<AlertSeverity | "all">("all");
  const [kind, setKind] = useState<AlertKind | "all">("all");
  const [hideSim, setHideSim] = useState(false);
  const alerts = useMemo(
    () => live.alerts.filter((a) => (sev === "all" || a.severity === sev) && (kind === "all" || a.kind === kind) && (!hideSim || !a.is_simulated)),
    [live.alerts, sev, kind, hideSim],
  );
  const counts = useMemo(() => {
    const c: Record<AlertSeverity, number> = { opportunity: 0, warning: 0, info: 0 };
    for (const a of live.alerts) c[a.severity] = (c[a.severity] ?? 0) + 1;
    return c;
  }, [live.alerts]);

  return (
    <div className="grid grid-cols-1 xl:grid-cols-[1fr_460px] gap-3 items-start">
      <Panel
        title={`Live alert feed (${live.alerts.length})`}
        bodyClassName="p-0"
        right={
          <>
            {(["opportunity", "warning", "info"] as AlertSeverity[]).map((s) => (
              <button
                key={s}
                type="button"
                aria-pressed={sev === s}
                onClick={() => setSev(sev === s ? "all" : s)}
                className={cx("btn h-6 px-2 text-[11px]")}
                style={sev === s ? { borderColor: SEVERITY_COLOR[s], color: SEVERITY_COLOR[s] } : undefined}
              >
                {s} <span className="num text-fg-mute">{counts[s]}</span>
              </button>
            ))}
            <select aria-label="Filter by kind" className="h-6 py-0 text-[11px]" value={kind} onChange={(e) => setKind(e.target.value as AlertKind | "all")}>
              <option value="all">all kinds</option>
              {ALL_KINDS.map((k) => (
                <option key={k.kind} value={k.kind}>
                  {k.kind}
                </option>
              ))}
            </select>
            <label className="inline-flex items-center gap-1 text-fg-dim">
              <input type="checkbox" checked={hideSim} onChange={(e) => setHideSim(e.target.checked)} /> hide simulated
            </label>
          </>
        }
      >
        {alerts.length === 0 ? (
          <Empty>No alerts{live.alerts.length ? " match the filters" : " yet"}.</Empty>
        ) : (
          <ul className="overflow-auto max-h-[calc(100vh-190px)]" aria-live="polite">
            {alerts.map((a) => (
              <AlertRow key={a.id} a={a} now={now} />
            ))}
          </ul>
        )}
      </Panel>
      <div className="flex flex-col gap-3">
        <Notice>
          Alerts are informational. An &ldquo;opportunity&rdquo; means the model&apos;s estimated advantage crossed your threshold — it is not an instruction to bet.
        </Notice>
        <DesktopNotifications />
        <AlertConfigForm />
      </div>
    </div>
  );
}
