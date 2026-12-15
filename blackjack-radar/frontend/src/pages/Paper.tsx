/** Paper betting: hypothetical ledger of modelled wagers (no real money, no bets placed). */
import { useMemo, useState } from "react";
import { Link } from "react-router-dom";
import { api, exportUrl } from "../api/client";
import type { PaperBet } from "../api/types";
import { SeriesChart } from "../components/charts";
import { Empty, ErrorBanner, Loading, Notice, Panel, SimBadge, StatTile, cx } from "../components/ui";
import { useApi } from "../hooks/useApi";
import { equityCurve, paperOutcome, type PaperOutcome } from "../lib/analytics";
import { fmtDateTime, fmtInt, fmtMoney, fmtNum, fmtPct, fmtSigned, fmtSignedMoney, fmtSignedPct, fmtTime } from "../lib/format";
import { COLORS, signedColor, tcColor } from "../lib/theme";

const OUTCOME_COLOR: Record<PaperOutcome, string> = {
  win: COLORS.green,
  loss: COLORS.red,
  push: COLORS.fgDim,
  open: COLORS.accent,
  void: COLORS.grey,
};

/** Bets fetched for the curve and table (newest first from the backend). */
const BET_LIMIT = 5000;
/** Rows rendered in the ledger table. */
const ROW_LIMIT = 500;

function voidReason(b: PaperBet): string | undefined {
  const r = b.detail?.["void_reason"];
  return typeof r === "string" ? r : undefined;
}

export function Paper() {
  const summary = useApi((s) => api.paperSummary(s), [], 4000);
  const bets = useApi((s) => api.paperBets(BET_LIMIT, s), [], 4000);
  const [busy, setBusy] = useState(false);
  const [actionError, setActionError] = useState<string | null>(null);
  const s = summary.data;

  const equity = useMemo(() => (s ? equityCurve(bets.data ?? [], s.bankroll) : []), [bets.data, s]);
  const all: PaperBet[] = useMemo(() => [...(bets.data ?? [])].sort((a, b) => b.ts - a.ts), [bets.data]);
  const list = all.slice(0, ROW_LIMIT);

  const act = async (fn: () => Promise<unknown>) => {
    setBusy(true);
    setActionError(null);
    try {
      await fn();
      await Promise.all([summary.reload(), bets.reload()]);
    } catch (e) {
      setActionError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="flex flex-col gap-3">
      <div className="flex items-center gap-3 flex-wrap">
        <h1 className="text-[15px] font-semibold">Paper betting</h1>
        <span className="chip border-cond-yellow/50 text-cond-yellow bg-cond-yellow/10">hypothetical</span>
        <div className="flex-1" />
        {s ? (
          <>
            <span className="text-[12px] text-fg-dim">
              Ledger is{" "}
              <strong style={{ color: s.enabled ? COLORS.green : COLORS.fgMute }} className="font-mono">
                {s.enabled ? "RECORDING" : "PAUSED"}
              </strong>
            </span>
            <button type="button" className={s.enabled ? "btn" : "btn btn-primary"} disabled={busy} onClick={() => void act(() => api.paperEnable(!s.enabled))}>
              {s.enabled ? "Pause paper ledger" : "Enable paper ledger"}
            </button>
            <button
              type="button"
              className="btn btn-danger"
              disabled={busy}
              onClick={() => {
                if (window.confirm("Reset the paper ledger? All hypothetical bets will be cleared.")) void act(() => api.paperReset());
              }}
            >
              Reset
            </button>
            <a className="btn" href={exportUrl("paper")} download>
              ⤓ CSV
            </a>
          </>
        ) : null}
      </div>
      <Notice tone="warn">
        <strong>Hypothetical only.</strong> The paper ledger records what the modelled wager <em>would</em> have been at each recommendable
        opportunity and settles it with a simulated hand dealt from the shoe&apos;s remaining composition (other players&apos; cards are not
        modelled). No bet is placed, no wagering control is touched, and no money moves. Results carry statistical variance and do not predict
        future returns.
      </Notice>
      {summary.error ? <ErrorBanner error={summary.error} onRetry={() => void summary.reload()} /> : null}
      {actionError ? <ErrorBanner error={actionError} /> : null}

      {!s ? (
        summary.error ? null : <Loading />
      ) : (
        <>
          <div className="grid grid-cols-2 md:grid-cols-4 xl:grid-cols-8 gap-2">
            <StatTile label="Bankroll (hyp.)" value={fmtMoney(s.bankroll)} sub={`start ${fmtMoney(s.bankroll_start)}`} />
            <StatTile label="Net (hyp.)" value={fmtSignedMoney(s.net)} color={signedColor(s.net)} sub={`session ${fmtSignedMoney(s.session_pnl)} · today ${fmtSignedMoney(s.daily_pnl)}`} />
            <StatTile label="ROI" value={fmtSignedPct(s.roi, 2)} color={signedColor(s.roi)} sub={`${fmtMoney(s.total_wagered)} wagered`} />
            <StatTile label="Model EV (sum)" value={fmtSignedMoney(s.ev_total)} color={signedColor(s.ev_total)} sub={`realised − EV ${fmtSignedMoney(s.realised_minus_ev)}`} />
            <StatTile
              label="Settled bets"
              value={fmtInt(s.bets)}
              sub={`${fmtInt(s.open_bets)} open · ${fmtInt(s.void_bets)} void`}
            />
            <StatTile
              label="Net per bet"
              value={fmtSignedMoney(s.mean_net_per_bet, "", 2)}
              sub={s.ci95_mean_net_per_bet ? `95% CI ${fmtMoney(s.ci95_mean_net_per_bet[0], "", 2)} … ${fmtMoney(s.ci95_mean_net_per_bet[1], "", 2)}` : `SD ${fmtMoney(s.sd_per_bet, "", 2)}`}
            />
            <StatTile label="Max drawdown" value={fmtMoney(s.max_drawdown)} color={s.max_drawdown > 0 ? COLORS.red : undefined} />
            <StatTile label="Risk of ruin" value={fmtPct(s.risk_of_ruin, 2)} sub={<span className="tip" data-tip={s.risk_of_ruin_basis}>basis ⓘ</span>} />
          </div>
          <p className="text-[11px] text-fg-mute -mt-1">Outcome basis: {s.outcome_basis}. Amounts are in the bankroll&apos;s unit of account.</p>
          <Panel title="Equity curve (hypothetical bankroll)">
            {equity.length > 1 ? (
              <SeriesChart
                data={equity}
                xKey="ts"
                series={[{ key: "bankroll", name: "Bankroll", color: COLORS.accent }]}
                xFormat={(v) => fmtTime(v).slice(0, 5)}
                yFormat={(v) => fmtMoney(v)}
                zeroLine={s.bankroll_start}
                height={240}
              />
            ) : (
              <Empty>No settled paper bets yet.</Empty>
            )}
          </Panel>
        </>
      )}

      <Panel title={all.length > list.length ? `Paper bets (latest ${list.length} of ${all.length})` : `Paper bets (${list.length})`} bodyClassName="p-0">
        {bets.loading && !bets.data ? (
          <Loading />
        ) : list.length === 0 ? (
          <Empty>{bets.error ? `Could not load bets: ${bets.error}` : "No paper bets recorded."}</Empty>
        ) : (
          <div className="overflow-auto max-h-[420px]">
            <table className="dt">
              <thead>
                <tr>
                  <th scope="col">Time</th>
                  <th scope="col">Table</th>
                  <th scope="col">Round</th>
                  <th scope="col" className="r">TC</th>
                  <th scope="col" className="r">Est. adv.</th>
                  <th scope="col" className="r">Modelled stake</th>
                  <th scope="col" className="r">Units</th>
                  <th scope="col" className="r">Model EV</th>
                  <th scope="col">Outcome</th>
                  <th scope="col" className="r">Net (hyp.)</th>
                </tr>
              </thead>
              <tbody>
                {list.map((b) => {
                  const o = paperOutcome(b);
                  const c = OUTCOME_COLOR[o];
                  const why = o === "void" ? voidReason(b) : undefined;
                  return (
                    <tr key={b.id}>
                      <td className="num text-fg-dim">{fmtDateTime(b.ts)}</td>
                      <td>
                        <div className="flex items-center gap-1.5">
                          <Link to={`/table/${encodeURIComponent(b.table_id)}`} className="hover:text-accent">
                            {b.table_name || b.table_id}
                          </Link>
                          {b.is_simulated ? <SimBadge compact /> : null}
                        </div>
                      </td>
                      <td className="num text-fg-mute text-[11px]">{b.round_id}</td>
                      <td className="r num" style={{ color: tcColor(b.true_count) }}>
                        {fmtSigned(b.true_count, 1)}
                      </td>
                      <td className="r num" style={{ color: signedColor(b.advantage) }}>
                        {fmtSignedPct(b.advantage, 2)}
                      </td>
                      <td className="r num">{fmtMoney(b.amount)}</td>
                      <td className="r num text-fg-dim">{fmtNum(b.units, b.units % 1 ? 1 : 0)}</td>
                      <td className="r num" style={{ color: signedColor(b.expected_value) }}>
                        {fmtSignedMoney(b.expected_value, "", 2)}
                      </td>
                      <td>
                        <span className={cx("chip", why && "tip")} data-tip={why} style={{ color: c, borderColor: `${c}66` }}>
                          {o}
                        </span>
                      </td>
                      <td className="r num" style={{ color: signedColor(b.outcome_net) }}>
                        {b.outcome_net === null ? "—" : fmtSignedMoney(b.outcome_net)}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </Panel>
    </div>
  );
}
