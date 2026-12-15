/** Providers: adapter status, simulated flag and documented blockers for disabled real providers. */
import { api } from "../api/client";
import type { ProviderInfo } from "../api/types";
import { Empty, ErrorBanner, Loading, Notice, Panel, SimBadge } from "../components/ui";
import { useApi } from "../hooks/useApi";
import { COLORS } from "../lib/theme";

const STATUS_COLOR: Record<string, string> = { active: COLORS.green, disabled: COLORS.grey, error: COLORS.red };

function ProviderCard({ p }: { p: ProviderInfo }) {
  const color = STATUS_COLOR[p.status] ?? COLORS.fgDim;
  const blocked = !p.enabled && !!p.blocker;
  return (
    <article
      className="panel flex flex-col"
      style={{ boxShadow: `inset 3px 0 0 ${color}` }}
      aria-label={`${p.name} provider, ${p.status}`}
    >
      <header className="flex items-center gap-2 px-3 h-9 border-b border-line bg-ink-800">
        <h2 className="font-semibold text-[13px]">{p.name}</h2>
        <span className="font-mono text-[10.5px] text-fg-mute">{p.key}</span>
        {p.simulated ? <SimBadge /> : null}
        <div className="flex-1" />
        <span className="chip" style={{ color, borderColor: `${color}66`, background: `${color}12` }}>
          {p.status}
        </span>
      </header>
      <div className="p-3 flex flex-col gap-2 flex-1">
        <p className="text-[12px] text-fg-dim leading-relaxed">{p.description}</p>
        <div className="flex items-center gap-4 text-[11.5px]">
          <span>
            <span className="text-fg-mute">enabled </span>
            <span className="num" style={{ color: p.enabled ? COLORS.green : COLORS.fgMute }}>
              {p.enabled ? "yes" : "no"}
            </span>
          </span>
          <span>
            <span className="text-fg-mute">tables </span>
            <span className="num">{p.tables}</span>
          </span>
          <span>
            <span className="text-fg-mute">data </span>
            <span className="num" style={{ color: p.simulated ? COLORS.sim : COLORS.fg }}>
              {p.simulated ? "synthetic" : "real source"}
            </span>
          </span>
        </div>
        {p.blocker ? (
          <div
            className="mt-auto px-3 py-2 rounded-[3px] text-[12px] leading-relaxed"
            style={{ border: `1px solid ${blocked ? COLORS.red : COLORS.yellow}66`, background: `${blocked ? COLORS.red : COLORS.yellow}10` }}
          >
            <div className="label mb-0.5" style={{ color: blocked ? "#fca5a5" : "#fde68a" }}>
              {blocked ? "Blocked — why this provider is disabled" : "Note"}
            </div>
            <div className="text-fg">{p.blocker}</div>
          </div>
        ) : null}
      </div>
    </article>
  );
}

export function Providers() {
  const state = useApi((s) => api.providers(s), [], 10000);
  const list = state.data ?? [];
  const order = (p: ProviderInfo) => (p.status === "active" ? 0 : p.status === "error" ? 1 : 2);
  const sorted = [...list].sort((a, b) => order(a) - order(b) || a.name.localeCompare(b.name));
  const blocked = list.filter((p) => !p.enabled && p.blocker && !p.simulated);
  return (
    <div className="flex flex-col gap-3">
      <div className="flex items-baseline gap-3">
        <h1 className="text-[15px] font-semibold">Data providers</h1>
        <span className="text-[12px] text-fg-mute">
          {list.filter((p) => p.status === "active").length} active · {blocked.length} blocked real providers
        </span>
      </div>
      <Notice tone="warn">
        Blackjack Radar never logs in to casino accounts, never bypasses authentication or anti-bot protection, and never automates wagering controls.
        Real casino providers stay <strong>disabled</strong> unless an authorised data feed is configured. No provider API is fabricated: where no
        authorised access exists the adapter is disabled and the reason is shown below.
      </Notice>
      {state.error ? <ErrorBanner error={state.error} onRetry={() => void state.reload()} /> : null}
      {state.loading && !state.data ? (
        <Loading />
      ) : sorted.length === 0 ? (
        <Empty>No providers registered.</Empty>
      ) : (
        <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-3">
          {sorted.map((p) => (
            <ProviderCard key={p.key} p={p} />
          ))}
        </div>
      )}
      <Panel title="How to add an authorised source">
        <ul className="list-disc pl-5 text-[12px] text-fg-dim leading-relaxed">
          <li>
            <strong className="text-fg">Structured feed</strong> — point the generic structured-feed adapter at a JSON WebSocket/HTTP feed you are authorised to
            consume and provide a field mapping.
          </li>
          <li>
            <strong className="text-fg">Replay</strong> — load recorded JSONL sessions for offline analysis.
          </li>
          <li>
            <strong className="text-fg">Screen / vision</strong> — computer vision on a page you are permitted to view; disabled until configured and the
            authorisation acknowledgement is set.
          </li>
        </ul>
      </Panel>
    </div>
  );
}
