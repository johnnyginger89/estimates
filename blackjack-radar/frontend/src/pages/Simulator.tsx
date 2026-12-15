/** Monte-Carlo simulator: configure, run with progress polling, results, penetration comparison. */
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api } from "../api/client";
import type { PenetrationComparisonItem, SimConfig, SimResult, SimRun, SimRunListItem, TrueCountRounding } from "../api/types";
import { SeriesChart } from "../components/charts";
import { RampEditor, validateRamp } from "../components/RampEditor";
import { DEFAULT_RULES, RulesForm, rulesLabel } from "../components/RulesForm";
import { Empty, ErrorBanner, Field, Notice, NumberInput, Panel, StatTile, Toggle, cx } from "../components/ui";
import { useApi } from "../hooks/useApi";
import { usePersistentState } from "../hooks/usePersistentState";
import { fmtCompact, fmtDateTime, fmtInt, fmtNum, fmtPct, fmtSigned, fmtSignedInt } from "../lib/format";
import { COLORS, signedColor } from "../lib/theme";
import { ROUNDING_OPTIONS, SYSTEM_OPTIONS } from "../lib/options";

export const DEFAULT_SIM: SimConfig = {
  rules: { ...DEFAULT_RULES },
  penetration: 0.75,
  rounds: 2_000_000,
  seed: 42,
  system: "hilo",
  bet_ramp: { "1": 1, "2": 2, "3": 4, "4": 6, "5": 8 },
  min_units: 1,
  max_units: 8,
  wong_out_below: null,
  use_deviations: true,
  insurance_at_tc: 3,
  bankroll_units: 1000,
  other_players: 2,
  rounds_per_hour: 80,
  workers: 4,
  tc_rounding: "floor",
};

/** Client-side validation mirroring SimConfig field constraints (backend re-validates). */
/** EV/round shown in the recent-runs list: the single value, or the best of a penetration comparison. */
export function runSummaryEv(r: Pick<SimRunListItem, "summary">): { value: number | null; text: string; title?: string } {
  const sm = r.summary;
  if (!sm) return { value: null, text: "—" };
  if (Array.isArray(sm)) {
    const pts = sm.filter((x) => typeof x.ev_per_round === "number");
    if (!pts.length) return { value: null, text: "—" };
    const best = pts.reduce((a, b) => ((b.ev_per_round as number) > (a.ev_per_round as number) ? b : a));
    return {
      value: best.ev_per_round as number,
      text: `${fmtSigned(best.ev_per_round, 4)} @${fmtPct(best.penetration, 0)}`,
      title: pts.map((x) => `${fmtPct(x.penetration, 0)}: ${fmtSigned(x.ev_per_round, 4)}`).join("\n"),
    };
  }
  return typeof sm.ev_per_round === "number" ? { value: sm.ev_per_round, text: fmtSigned(sm.ev_per_round, 4) } : { value: null, text: "—" };
}

export function validateSim(c: SimConfig): string[] {
  const e: string[] = [];
  if (!(c.penetration > 0.05 && c.penetration <= 1)) e.push("penetration must be in (0.05, 1]");
  if (!(c.rounds >= 1)) e.push("rounds must be ≥ 1");
  if (!(c.min_units > 0)) e.push("min units must be > 0");
  if (!(c.max_units > 0) || c.max_units < c.min_units) e.push("max units must be ≥ min units");
  if (!(c.bankroll_units > 0)) e.push("bankroll must be > 0");
  if (c.other_players < 0 || c.other_players > 6) e.push("other players must be 0–6");
  if (c.workers < 1 || c.workers > 64) e.push("workers must be 1–64");
  if (!(c.rounds_per_hour > 0)) e.push("rounds/hour must be > 0");
  e.push(...validateRamp(c.bet_ramp, c.max_units).filter((m) => !m.includes("non-decreasing")));
  return e;
}

export function isComparison(r: SimRun["result"]): r is PenetrationComparisonItem[] {
  return Array.isArray(r);
}

/** Poll a run until it reaches a terminal state. */
function useRunPoller(runId: string | null) {
  const [run, setRun] = useState<SimRun | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    if (!runId) return;
    let cancelled = false;
    let timer: ReturnType<typeof setTimeout> | null = null;
    const ctrl = new AbortController();
    const tick = async () => {
      try {
        const r = await api.simRun(runId, ctrl.signal);
        if (cancelled) return;
        setRun(r);
        setError(null);
        if (r.status === "queued" || r.status === "running") timer = setTimeout(tick, 600);
      } catch (e) {
        if (cancelled) return;
        setError(e instanceof Error ? e.message : String(e));
        timer = setTimeout(tick, 2000);
      }
    };
    setRun(null);
    void tick();
    return () => {
      cancelled = true;
      ctrl.abort();
      if (timer) clearTimeout(timer);
    };
  }, [runId]);
  return { run, error };
}

function ProgressBar({ run }: { run: SimRun }) {
  const p = Math.max(0, Math.min(1, run.progress));
  const color = run.status === "error" ? COLORS.red : run.status === "done" ? COLORS.green : COLORS.accent;
  return (
    <div className="flex items-center gap-3">
      <span className="chip" style={{ color, borderColor: `${color}66` }}>
        {run.status}
      </span>
      <div className="flex-1 h-2 bg-ink-700 border border-line rounded-[1px] overflow-hidden" role="progressbar" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(p * 100)}>
        <div className="h-full transition-[width] duration-300" style={{ width: `${p * 100}%`, background: color }} />
      </div>
      <span className="num text-[12px] w-12 text-right">{fmtPct(p, 0)}</span>
      <span className="num text-[11px] text-fg-mute">{run.run_id}</span>
    </div>
  );
}

/**
 * The backend's `bankroll_curve` is cumulative NET units starting at 0 (not a
 * bankroll), so the break-even reference line is 0.
 */
export function netResultChart(r: Pick<SimResult, "bankroll_curve" | "bankroll_curve_rounds">): { data: { round: number; net: number }[]; zeroLine: number } {
  return { data: r.bankroll_curve.map((v, i) => ({ round: r.bankroll_curve_rounds?.[i] ?? i, net: v })), zeroLine: 0 };
}

export function SimResults({ r }: { r: SimResult }) {
  const chart = useMemo(() => netResultChart(r), [r]);
  const curve = chart.data;
  const tcRows = [...r.by_true_count].sort((a, b) => a.tc - b.tc);
  return (
    <div className="flex flex-col gap-3">
      <Notice tone="sim">
        Simulation output in betting units. {fmtInt(r.rounds)} rounds · {fmtInt(r.hands)} hands · {r.engine ?? "?"} engine · {r.workers ?? "?"} workers ·{" "}
        {fmtNum(r.elapsed_s, 1)} s ({fmtInt(r.hands_per_second)} hands/s){r.seed !== undefined && r.seed !== null ? ` · seed ${r.seed}` : ""}.
      </Notice>
      <div className="grid grid-cols-2 md:grid-cols-4 xl:grid-cols-5 gap-2">
        <StatTile label="EV / round" value={fmtSigned(r.ev_per_round, 4)} color={signedColor(r.ev_per_round)} sub={`95% CI ${fmtSigned(r.ci95_ev_per_round[0], 4)} … ${fmtSigned(r.ci95_ev_per_round[1], 4)}`} />
        <StatTile label="SD / round" value={fmtNum(r.sd_per_round, 3)} sub="units" />
        <StatTile label="ROI (per unit wagered)" value={fmtPct(r.roi, 3)} color={signedColor(r.roi)} sub={r.avg_bet_units !== undefined ? `avg bet ${fmtNum(r.avg_bet_units, 2)} u` : undefined} />
        <StatTile label="Hourly EV" value={fmtSigned(r.hourly_ev_units, 2)} color={signedColor(r.hourly_ev_units)} sub={`SD ${fmtNum(r.hourly_sd_units, 1)} u/h`} />
        <StatTile label="Net result" value={fmtSignedInt(r.net_units)} color={signedColor(r.net_units)} sub={`${fmtInt(r.total_wagered)} u wagered`} />
        <StatTile label="Risk of ruin (analytic)" value={fmtPct(r.risk_of_ruin_analytic, 2)} color={r.risk_of_ruin_analytic > 0.05 ? COLORS.yellow : COLORS.fg} sub={`bankroll ${fmtInt(r.bankroll_units)} u`} />
        <StatTile
          label="Risk of ruin (empirical)"
          value={r.risk_of_ruin_empirical === null ? "—" : fmtPct(r.risk_of_ruin_empirical, 2)}
          sub={r.ror_horizon_rounds ? `horizon ${fmtInt(r.ror_horizon_rounds)} rounds` : undefined}
        />
        <StatTile label="Max drawdown" value={fmtInt(r.max_drawdown_units)} color={COLORS.red} sub="units" />
        <StatTile label="Shoes" value={fmtInt(r.shoes)} sub={r.rounds_with_bet !== undefined ? `${fmtInt(r.rounds_with_bet)} rounds with bet` : undefined} />
        <StatTile label="Insurance taken" value={fmtInt(r.insurance_taken)} />
      </div>
      <div className="grid grid-cols-1 xl:grid-cols-[1.3fr_1fr] gap-3">
        <Panel title="Net result (units, simulated)">
          {curve.length > 1 ? (
            <SeriesChart
              data={curve}
              xKey="round"
              series={[{ key: "net", name: "Net", color: COLORS.accent }]}
              xFormat={(v) => fmtCompact(v)}
              yFormat={(v) => fmtCompact(v)}
              zeroLine={chart.zeroLine}
              height={300}
            />
          ) : (
            <Empty>No curve.</Empty>
          )}
        </Panel>
        <Panel title="Results by true count" bodyClassName="p-0">
          <div className="overflow-auto max-h-[330px]">
            <table className="dt">
              <thead>
                <tr>
                  <th scope="col" className="r">TC</th>
                  <th scope="col" className="r">Freq</th>
                  <th scope="col" className="r">Rounds</th>
                  <th scope="col" className="r">EV / unit</th>
                  <th scope="col" className="r">± SE</th>
                  <th scope="col" className="r">Avg bet</th>
                  <th scope="col" className="r">Net</th>
                </tr>
              </thead>
              <tbody>
                {tcRows.map((t) => (
                  <tr key={t.tc}>
                    <td className="r num">{fmtSigned(t.tc, 0)}</td>
                    <td className="r num">{fmtPct(t.freq, 2)}</td>
                    <td className="r num text-fg-dim">{fmtInt(t.rounds)}</td>
                    <td className="r num" style={{ color: signedColor(t.ev_per_unit) }}>
                      {fmtPct(t.ev_per_unit, 2)}
                    </td>
                    <td className="r num text-fg-mute">{fmtPct(t.se, 2)}</td>
                    <td className="r num">{t.avg_bet_units !== undefined ? fmtNum(t.avg_bet_units, 2) : "—"}</td>
                    <td className="r num" style={{ color: signedColor(t.net_units) }}>
                      {t.net_units !== undefined ? fmtSignedInt(t.net_units) : "—"}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Panel>
      </div>
    </div>
  );
}

function ComparisonResults({ items }: { items: PenetrationComparisonItem[] }) {
  const data = [...items]
    .sort((a, b) => a.penetration - b.penetration)
    .map((i) => ({
      pen: Math.round(i.penetration * 100),
      ev: i.result.ev_per_round,
      hourly: i.result.hourly_ev_units,
      roi: i.result.roi,
      lo: i.result.ci95_ev_per_round[0],
      hi: i.result.ci95_ev_per_round[1],
      ror: i.result.risk_of_ruin_analytic,
    }));
  return (
    <div className="grid grid-cols-1 xl:grid-cols-[1.3fr_1fr] gap-3">
      <SeriesChart
        data={data}
        xKey="pen"
        series={[
          { key: "ev", name: "EV / round (u)", color: COLORS.accent },
          { key: "lo", name: "95% CI low", color: COLORS.fgMute, dashed: true },
          { key: "hi", name: "95% CI high", color: COLORS.fgMute, dashed: true },
        ]}
        xFormat={(v) => `${v}%`}
        yFormat={(v) => fmtSigned(v, 3)}
        zeroLine={0}
        height={240}
      />
      <table className="dt">
        <thead>
          <tr>
            <th scope="col" className="r">Penetration</th>
            <th scope="col" className="r">EV / round</th>
            <th scope="col" className="r">ROI</th>
            <th scope="col" className="r">Hourly EV</th>
            <th scope="col" className="r">RoR</th>
          </tr>
        </thead>
        <tbody>
          {data.map((d) => (
            <tr key={d.pen}>
              <td className="r num">{d.pen}%</td>
              <td className="r num" style={{ color: signedColor(d.ev) }}>
                {fmtSigned(d.ev, 4)}
              </td>
              <td className="r num" style={{ color: signedColor(d.roi) }}>
                {fmtPct(d.roi, 2)}
              </td>
              <td className="r num">{fmtSigned(d.hourly, 2)}</td>
              <td className="r num">{fmtPct(d.ror, 1)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function parsePenetrations(text: string): number[] {
  return [
    ...new Set(
      text
        .split(/[,\s;]+/)
        .map((s) => s.trim())
        .filter(Boolean)
        .map((s) => {
          const n = Number(s.replace("%", ""));
          return n > 1 ? n / 100 : n;
        })
        .filter((n) => Number.isFinite(n) && n > 0.05 && n <= 1),
    ),
  ].sort((a, b) => a - b);
}

export function Simulator() {
  const [cfg, setCfg] = usePersistentState<SimConfig>("bjr.sim.config", DEFAULT_SIM);
  const [runId, setRunId] = useState<string | null>(null);
  const [cmpId, setCmpId] = useState<string | null>(null);
  const [penText, setPenText] = useState("0.60, 0.65, 0.70, 0.75, 0.80, 0.85");
  const [submitError, setSubmitError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const { run, error: pollError } = useRunPoller(runId);
  const { run: cmp, error: cmpError } = useRunPoller(cmpId);
  const runs = useApi((s) => api.simRuns(s), [], 5000);
  const resultsRef = useRef<HTMLDivElement>(null);

  const set = <K extends keyof SimConfig>(k: K, v: SimConfig[K]) => setCfg({ ...cfg, [k]: v });
  // rows being edited in the ramp editor that are not applied yet (duplicate true counts)
  const [rampErrors, setRampErrors] = useState<string[]>([]);
  const errors = [...validateSim(cfg), ...rampErrors];
  const pens = parsePenetrations(penText);
  const running = (r: SimRun | null) => r !== null && (r.status === "queued" || r.status === "running");

  const submit = useCallback(
    async (kind: "run" | "compare") => {
      setSubmitError(null);
      setBusy(true);
      try {
        if (kind === "run") {
          const { run_id } = await api.runSimulation(cfg);
          setRunId(run_id);
          resultsRef.current?.scrollIntoView({ behavior: "smooth", block: "start" });
        } else {
          const { run_id } = await api.comparePenetration(cfg, pens);
          setCmpId(run_id);
        }
        void runs.reload();
      } catch (e) {
        setSubmitError(e instanceof Error ? e.message : String(e));
      } finally {
        setBusy(false);
      }
    },
    [cfg, pens, runs],
  );

  const result = run?.result && !isComparison(run.result) ? run.result : null;
  const cmpItems = cmp?.result && isComparison(cmp.result) ? cmp.result : null;

  return (
    <div className="grid grid-cols-1 xl:grid-cols-[420px_1fr] gap-3 items-start">
      {/* ---------------- config */}
      <div className="flex flex-col gap-3">
        {errors.length ? <ErrorBanner error={errors.join("; ")} /> : null}
        {submitError ? <ErrorBanner error={submitError} /> : null}
        <div className="flex gap-2 panel p-2">
          <button type="button" className="btn btn-primary h-8 px-4" disabled={busy || errors.length > 0 || running(run)} onClick={() => void submit("run")}>
            ▶ Run simulation
          </button>
          <button type="button" className="btn h-8" onClick={() => setCfg(DEFAULT_SIM)}>
            Reset
          </button>
          <span className="self-center text-[11px] text-fg-mute font-mono">{rulesLabel(cfg.rules)}</span>
        </div>
        <Panel title="Rules">
          <RulesForm value={cfg.rules} onChange={(r) => set("rules", r)} idPrefix="sim-r" />
        </Panel>
        <Panel title="Simulation">
          <div className="grid grid-cols-3 gap-2">
            <Field label="Penetration" htmlFor="sim-pen" hint={fmtPct(cfg.penetration, 0)}>
              <NumberInput id="sim-pen" value={cfg.penetration} step={0.05} min={0.05} max={1} onChange={(v) => set("penetration", v ?? 0.75)} />
            </Field>
            <Field label="Rounds" htmlFor="sim-rounds" hint={fmtInt(cfg.rounds)}>
              <NumberInput id="sim-rounds" value={cfg.rounds} step={100000} min={1} onChange={(v) => set("rounds", Math.max(1, Math.round(v ?? 1)))} />
            </Field>
            <Field label="Seed" htmlFor="sim-seed" hint="empty = random">
              <NumberInput id="sim-seed" value={cfg.seed} step={1} min={0} onChange={(v) => set("seed", v === null ? null : Math.round(v))} />
            </Field>
            <Field label="Counting system" htmlFor="sim-sys">
              <select id="sim-sys" value={cfg.system} onChange={(e) => set("system", e.target.value)}>
                {SYSTEM_OPTIONS.map((s) => (
                  <option key={s.key} value={s.key}>
                    {s.name}
                  </option>
                ))}
              </select>
            </Field>
            <Field label="TC rounding" htmlFor="sim-round">
              <select id="sim-round" value={cfg.tc_rounding} onChange={(e) => set("tc_rounding", e.target.value as TrueCountRounding)}>
                {ROUNDING_OPTIONS.map((s) => (
                  <option key={s.key} value={s.key}>
                    {s.name}
                  </option>
                ))}
              </select>
            </Field>
            <Field label="Workers" htmlFor="sim-workers">
              <NumberInput id="sim-workers" value={cfg.workers} step={1} min={1} max={64} onChange={(v) => set("workers", Math.max(1, Math.round(v ?? 1)))} />
            </Field>
            <Field label="Other players" htmlFor="sim-op">
              <NumberInput id="sim-op" value={cfg.other_players} step={1} min={0} max={6} onChange={(v) => set("other_players", Math.round(v ?? 0))} />
            </Field>
            <Field label="Rounds / hour" htmlFor="sim-rph">
              <NumberInput id="sim-rph" value={cfg.rounds_per_hour} step={5} min={1} onChange={(v) => set("rounds_per_hour", v ?? 80)} />
            </Field>
            <Field label="Bankroll (units)" htmlFor="sim-bank">
              <NumberInput id="sim-bank" value={cfg.bankroll_units} step={100} min={1} onChange={(v) => set("bankroll_units", v ?? 1000)} />
            </Field>
          </div>
          <div className="flex flex-wrap gap-x-4 gap-y-1.5 mt-3">
            <Toggle id="sim-dev" checked={cfg.use_deviations} onChange={(v) => set("use_deviations", v)} label="Index plays (Illustrious 18 + Fab 4, Hi-Lo)" />
          </div>
        </Panel>
        <Panel title="Bet spread">
          <div className="grid grid-cols-4 gap-2 mb-3">
            <Field label="Min units" htmlFor="sim-minu">
              <NumberInput id="sim-minu" value={cfg.min_units} step={0.5} min={0.5} onChange={(v) => set("min_units", v ?? 1)} />
            </Field>
            <Field label="Max units" htmlFor="sim-maxu">
              <NumberInput id="sim-maxu" value={cfg.max_units} step={1} min={1} onChange={(v) => set("max_units", v ?? 8)} />
            </Field>
            <Field label="Wong out <" htmlFor="sim-wong" hint="empty = never">
              <NumberInput id="sim-wong" value={cfg.wong_out_below} step={0.5} onChange={(v) => set("wong_out_below", v)} />
            </Field>
            <Field label="Insure ≥ TC" htmlFor="sim-ins" hint="empty = never">
              <NumberInput id="sim-ins" value={cfg.insurance_at_tc} step={0.5} onChange={(v) => set("insurance_at_tc", v)} />
            </Field>
          </div>
          <RampEditor value={cfg.bet_ramp} onChange={(r) => set("bet_ramp", r)} maxUnits={cfg.max_units} idPrefix="sim-ramp" onErrorsChange={setRampErrors} />
        </Panel>
      </div>

      {/* ---------------- results */}
      <div className="flex flex-col gap-3 min-w-0" ref={resultsRef}>
        <Panel title="Simulation run">
          {run ? (
            <div className="flex flex-col gap-3">
              <ProgressBar run={run} />
              {run.error ? <ErrorBanner error={run.error} /> : null}
              {pollError ? <ErrorBanner error={`Polling: ${pollError}`} /> : null}
              {result ? <SimResults r={result} /> : null}
            </div>
          ) : runId ? (
            <span className="text-fg-mute">Submitting…</span>
          ) : (
            <Empty>Configure the simulation on the left and press Run. Results are computed by the backend Monte-Carlo engine.</Empty>
          )}
        </Panel>

        <Panel
          title="Penetration comparison"
          right={
            <>
              <input aria-label="Penetrations to compare" className="w-72 h-6" value={penText} onChange={(e) => setPenText(e.target.value)} />
              <button type="button" className="btn btn-primary h-6" disabled={busy || pens.length < 2 || errors.length > 0 || running(cmp)} onClick={() => void submit("compare")}>
                Compare {pens.length}
              </button>
            </>
          }
        >
          {cmp ? (
            <div className="flex flex-col gap-3">
              <ProgressBar run={cmp} />
              {cmp.error ? <ErrorBanner error={cmp.error} /> : null}
              {cmpError ? <ErrorBanner error={`Polling: ${cmpError}`} /> : null}
              {cmpItems ? <ComparisonResults items={cmpItems} /> : null}
            </div>
          ) : (
            <Empty>Runs the same configuration (same seed) once per penetration and compares EV / round.</Empty>
          )}
        </Panel>

        <Panel title="Recent runs" bodyClassName="p-0">
          {runs.data && runs.data.length ? (
            <div className="overflow-auto max-h-[240px]">
              <table className="dt">
                <thead>
                  <tr>
                    <th scope="col">Run</th>
                    <th scope="col">Kind</th>
                    <th scope="col">Status</th>
                    <th scope="col" className="r">Progress</th>
                    <th scope="col">Created</th>
                    <th scope="col" className="r">EV / round</th>
                    <th scope="col" />
                  </tr>
                </thead>
                <tbody>
                  {[...runs.data].sort((a, b) => (b.created_ts ?? 0) - (a.created_ts ?? 0)).map((r) => {
                    const isCmp = r.kind === "compare_penetration" || Array.isArray(r.summary);
                    const evText = runSummaryEv(r);
                    return (
                      <tr key={r.run_id} className={cx((r.run_id === runId || r.run_id === cmpId) && "bg-sky-500/5")}>
                        <td className="num text-fg-dim">{r.run_id}</td>
                        <td className="text-fg-dim">{isCmp ? "penetration compare" : "simulation"}</td>
                        <td title={r.error ?? undefined} style={{ color: r.status === "error" ? COLORS.red : r.status === "done" ? undefined : COLORS.accent }}>
                          {r.status}
                        </td>
                        <td className="r num">{fmtPct(r.progress, 0)}</td>
                        <td className="num text-fg-mute">{r.created_ts ? fmtDateTime(r.created_ts) : "—"}</td>
                        <td className="r num" style={{ color: signedColor(evText.value) }} title={evText.title}>
                          {evText.text}
                        </td>
                        <td className="r">
                          <button type="button" className="btn h-6" onClick={() => (isCmp ? setCmpId(r.run_id) : setRunId(r.run_id))}>
                            Load
                          </button>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          ) : (
            <Empty>{runs.error ? `Could not load runs: ${runs.error}` : "No runs yet."}</Empty>
          )}
        </Panel>
      </div>
    </div>
  );
}
