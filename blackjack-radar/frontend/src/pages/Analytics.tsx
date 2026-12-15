/** Historical analytics per table, distributions, paper performance and CSV exports. */
import { useMemo, useState } from "react";
import { Link } from "react-router-dom";
import { api, exportUrl } from "../api/client";
import type { ExportKind, TableAnalytics, TcBucket } from "../api/types";
import { Histogram, SeriesChart } from "../components/charts";
import { Empty, ErrorBanner, Loading, Panel, SimBadge, SortTh, StatTile } from "../components/ui";
import { useApi } from "../hooks/useApi";
import { fmtAge, fmtDateTime, fmtMoney, fmtNum, fmtPct, fmtPctValue, fmtSigned } from "../lib/format";
import { compareValues } from "../lib/tableQuery";
import { COLORS, signedColor } from "../lib/theme";

type AKey =
  | "table"
  | "shoes"
  | "pen"
  | "tcpos"
  | "advpos"
  | "dur"
  | "hph"
  | "sph"
  | "acc"
  | "verdict";

function aValue(t: TableAnalytics, k: AKey): number | string | null {
  switch (k) {
    case "table":
      return (t.table_name ?? t.table_id).toLowerCase();
    case "shoes":
      return t.shoes ?? null;
    case "pen":
      return t.avg_penetration_pct ?? null;
    case "tcpos":
      return t.freq_tc_positive ?? null;
    case "advpos":
      return t.freq_advantage_positive ?? null;
    case "dur":
      return t.avg_shoe_duration_s ?? null;
    case "hph":
      return t.hands_per_hour ?? null;
    case "sph":
      return t.shuffles_per_hour ?? null;
    case "acc":
      return t.recognition_accuracy ?? null;
    case "verdict":
      return t.verdict ?? null;
  }
}

/** Tiny inline TC-distribution sparkline. */
function TcSpark({ dist }: { dist: TcBucket[] | undefined }) {
  if (!dist || !dist.length) return <span className="text-fg-mute">—</span>;
  const sorted = [...dist].sort((a, b) => a.tc - b.tc);
  const max = Math.max(...sorted.map((d) => d.freq), 1e-9);
  const w = 4;
  return (
    <svg width={sorted.length * (w + 1)} height={18} role="img" aria-label="true count distribution">
      {sorted.map((d, i) => {
        const h = Math.max(1, (d.freq / max) * 16);
        return <rect key={d.tc} x={i * (w + 1)} y={18 - h} width={w} height={h} fill={d.tc > 0 ? COLORS.green : d.tc < 0 ? COLORS.red : COLORS.fgDim} fillOpacity={0.8} />;
      })}
    </svg>
  );
}

function verdictColor(v: string | null | undefined): string {
  const s = (v ?? "").toLowerCase();
  if (/(good|favou?rable|green|worth)/.test(s)) return COLORS.green;
  if (/(poor|avoid|bad|unsupported|red)/.test(s)) return COLORS.red;
  if (/(marginal|fair|yellow|insufficient)/.test(s)) return COLORS.yellow;
  return COLORS.fgDim;
}

const EXPORTS: { kind: ExportKind; label: string }[] = [
  { kind: "tables", label: "Tables" },
  { kind: "shoes", label: "Shoes" },
  { kind: "history", label: "Count history" },
  { kind: "cards", label: "Cards" },
  { kind: "alerts", label: "Alerts" },
  { kind: "paper", label: "Paper bets" },
];

export function Analytics() {
  const summary = useApi((s) => api.analytics(s), [], 15000);
  const paper = useApi((s) => api.paperSummary(s), [], 15000);
  const [sort, setSort] = useState<{ key: AKey; dir: "asc" | "desc" }>({ key: "advpos", dir: "desc" });

  const tables = useMemo(() => {
    const list = summary.data?.tables ?? [];
    const sign = sort.dir === "asc" ? 1 : -1;
    return [...list].sort((a, b) => {
      const va = aValue(a, sort.key);
      const vb = aValue(b, sort.key);
      if (va === null || vb === null) return compareValues(va, vb);
      return compareValues(va, vb) * sign;
    });
  }, [summary.data, sort]);

  const onSort = (k: AKey) => setSort((s) => (s.key === k ? { key: k, dir: s.dir === "asc" ? "desc" : "asc" } : { key: k, dir: k === "table" ? "asc" : "desc" }));

  const overall = summary.data?.overall;
  const tcDist = useMemo(() => {
    const d = overall?.tc_distribution ?? [];
    return [...d].sort((a, b) => a.tc - b.tc).map((b) => ({ tc: b.tc, freq: b.freq }));
  }, [overall]);
  const penByTable = useMemo(
    () =>
      tables
        .filter((t) => t.avg_penetration_pct !== null && t.avg_penetration_pct !== undefined)
        .map((t) => ({ name: t.table_name ?? t.table_id, pen: t.avg_penetration_pct ?? 0 }))
        .sort((a, b) => b.pen - a.pen),
    [tables],
  );
  const equity = useMemo(() => (paper.data?.equity_curve ?? []).map((p) => ({ ts: p.ts, bankroll: p.bankroll })), [paper.data]);
  const p = paper.data;

  return (
    <div className="flex flex-col gap-3">
      <div className="flex items-center gap-3">
        <h1 className="text-[15px] font-semibold">Analytics</h1>
        <span className="text-fg-mute text-[12px]">Historical aggregates of all monitored tables (persisted by the backend).</span>
        <div className="flex-1" />
        <span className="label">Export CSV</span>
        {EXPORTS.map((e) => (
          <a key={e.kind} className="btn" href={exportUrl(e.kind)} download>
            ⤓ {e.label}
          </a>
        ))}
      </div>
      {summary.error ? <ErrorBanner error={summary.error} onRetry={() => void summary.reload()} /> : null}

      <div className="grid grid-cols-2 md:grid-cols-4 xl:grid-cols-7 gap-2">
        <StatTile label="Tables" value={overall?.tables ?? tables.length} />
        <StatTile label="Shoes observed" value={overall?.shoes ?? "—"} />
        <StatTile label="Rounds observed" value={overall?.rounds !== undefined ? overall.rounds.toLocaleString("en-US") : "—"} />
        <StatTile label="Avg penetration" value={fmtPctValue(overall?.avg_penetration_pct, 1)} />
        <StatTile label="Freq TC > 0" value={fmtPct(overall?.freq_tc_positive, 1)} />
        <StatTile label="Freq advantage > 0" value={fmtPct(overall?.freq_advantage_positive, 1)} color={COLORS.green} />
        <StatTile label="Recognition accuracy" value={fmtPct(overall?.recognition_accuracy, 2)} />
      </div>

      <Panel title="Per-table statistics" bodyClassName="p-0">
        {summary.loading && !summary.data ? (
          <Loading />
        ) : tables.length === 0 ? (
          <Empty>No historical data yet.</Empty>
        ) : (
          <div className="overflow-auto max-h-[380px]">
            <table className="dt">
              <thead>
                <tr>
                  <SortTh label="Table" sortKey="table" current={sort.key} dir={sort.dir} onSort={onSort} />
                  <th scope="col">Provider</th>
                  <SortTh label="Shoes" sortKey="shoes" current={sort.key} dir={sort.dir} onSort={onSort} align="right" />
                  <SortTh label="Avg pen." sortKey="pen" current={sort.key} dir={sort.dir} onSort={onSort} align="right" />
                  <th scope="col">TC distribution</th>
                  <SortTh label="Freq TC>0" sortKey="tcpos" current={sort.key} dir={sort.dir} onSort={onSort} align="right" />
                  <SortTh label="Freq adv>0" sortKey="advpos" current={sort.key} dir={sort.dir} onSort={onSort} align="right" />
                  <SortTh label="Shoe dur." sortKey="dur" current={sort.key} dir={sort.dir} onSort={onSort} align="right" />
                  <SortTh label="Hands/h" sortKey="hph" current={sort.key} dir={sort.dir} onSort={onSort} align="right" />
                  <SortTh label="Shuffles/h" sortKey="sph" current={sort.key} dir={sort.dir} onSort={onSort} align="right" />
                  <SortTh label="Recog. acc." sortKey="acc" current={sort.key} dir={sort.dir} onSort={onSort} align="right" />
                  <SortTh label="Verdict" sortKey="verdict" current={sort.key} dir={sort.dir} onSort={onSort} />
                </tr>
              </thead>
              <tbody>
                {tables.map((t) => (
                  <tr key={t.table_id}>
                    <td>
                      <div className="flex items-center gap-1.5">
                        <Link className="hover:text-accent font-medium" to={`/table/${encodeURIComponent(t.table_id)}`}>
                          {t.table_name ?? t.table_id}
                        </Link>
                        {t.is_simulated ? <SimBadge compact /> : null}
                      </div>
                    </td>
                    <td className="text-fg-dim">{t.provider ?? "—"}</td>
                    <td className="r num">{t.shoes ?? "—"}</td>
                    <td className="r num">{fmtPctValue(t.avg_penetration_pct, 1)}</td>
                    <td>
                      <TcSpark dist={t.tc_distribution} />
                    </td>
                    <td className="r num">{fmtPct(t.freq_tc_positive, 1)}</td>
                    <td className="r num" style={{ color: (t.freq_advantage_positive ?? 0) > 0 ? COLORS.green : undefined }}>
                      {fmtPct(t.freq_advantage_positive, 1)}
                    </td>
                    <td className="r num">{fmtAge(t.avg_shoe_duration_s)}</td>
                    <td className="r num">{fmtNum(t.hands_per_hour, 0)}</td>
                    <td className="r num">{fmtNum(t.shuffles_per_hour, 2)}</td>
                    <td className="r num">{fmtPct(t.recognition_accuracy, 2)}</td>
                    <td style={{ color: verdictColor(t.verdict) }} className="text-[11.5px] whitespace-normal min-w-[160px]">
                      {t.verdict ?? "—"}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Panel>

      <div className="grid grid-cols-1 xl:grid-cols-2 gap-3">
        <Panel title="True count distribution (all tables, valid counts)">
          {tcDist.length ? (
            <Histogram
              data={tcDist}
              xKey="tc"
              yKey="freq"
              name="Frequency"
              height={230}
              xFormat={(v) => fmtSigned(Number(v), 0)}
              yFormat={(v) => fmtPct(v, 1)}
              colorFor={(r) => (Number(r.tc) >= 1 ? COLORS.green : Number(r.tc) <= -1 ? COLORS.red : COLORS.fgDim)}
            />
          ) : (
            <Empty>No distribution data.</Empty>
          )}
        </Panel>
        <Panel title="Average penetration by table">
          {penByTable.length ? (
            <Histogram
              data={penByTable}
              xKey="name"
              yKey="pen"
              name="Avg penetration"
              height={230}
              xFormat={(v) => String(v).replace(/^SIM /, "")}
              yFormat={(v) => `${fmtNum(v, 0)}%`}
              colorFor={(r) => (Number(r.pen) >= 70 ? COLORS.green : Number(r.pen) >= 50 ? COLORS.accent : COLORS.fgMute)}
            />
          ) : (
            <Empty>No penetration data.</Empty>
          )}
        </Panel>
      </div>

      <Panel
        title="Paper performance (hypothetical)"
        right={
          <Link className="text-accent" to="/paper">
            Paper betting →
          </Link>
        }
      >
        {p ? (
          <div className="grid grid-cols-1 xl:grid-cols-[320px_1fr] gap-4">
            <div>
              <div className="grid grid-cols-2 gap-2">
                <StatTile label="Net (hyp.)" value={fmtMoney(p.net, p.currency)} color={signedColor(p.net)} />
                <StatTile label="ROI" value={fmtPct(p.roi, 2)} color={signedColor(p.roi)} />
                <StatTile label="Max drawdown" value={fmtMoney(p.max_drawdown, p.currency)} color={COLORS.red} />
                <StatTile label="Risk of ruin" value={fmtPct(p.risk_of_ruin, 2)} />
              </div>
              <p className="text-[11px] text-fg-mute mt-2">
                {p.bets ?? 0} modelled bets{p.enabled ? "" : " · paper betting disabled"}. Not real money; no bets were placed.
              </p>
            </div>
            {equity.length > 1 ? (
              <SeriesChart
                data={equity}
                xKey="ts"
                series={[{ key: "bankroll", name: "Bankroll (hyp.)", color: COLORS.accent }]}
                xFormat={(v) => fmtDateTime(v).slice(11, 16)}
                yFormat={(v) => fmtMoney(v, p.currency)}
                zeroLine={p.starting_bankroll}
                height={200}
              />
            ) : (
              <Empty>No equity curve yet.</Empty>
            )}
          </div>
        ) : paper.error ? (
          <ErrorBanner error={paper.error} />
        ) : (
          <Loading />
        )}
      </Panel>
    </div>
  );
}
