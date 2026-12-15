/** Settings: counting configuration, thresholds, workers and the (hypothetical) betting model. */
import { useEffect, useState, type ReactNode } from "react";
import { SETTINGS_KEYS, api } from "../api/client";
import type { AppSettings, BettingConfig, BettingModel, DeckEstimation, TrueCountRounding } from "../api/types";
import { ExtraFields } from "../components/ExtraFields";
import { RampEditor, validateRamp } from "../components/RampEditor";
import { ErrorBanner, Field, Loading, Notice, NumberInput, Panel } from "../components/ui";
import { useApi, type ApiState } from "../hooks/useApi";
import { fmtMoney, fmtPct } from "../lib/format";
import { COLORS } from "../lib/theme";
import { ROUNDING_OPTIONS, SYSTEM_OPTIONS } from "../lib/options";

const SETTINGS_KNOWN = SETTINGS_KEYS;

const BETTING_KNOWN = [
  "bankroll",
  "base_unit",
  "max_wager",
  "max_session_loss",
  "max_daily_loss",
  "min_true_count",
  "min_confidence",
  "max_risk_of_ruin",
  "spread",
  "kelly_fraction",
  "model",
  "ramp",
  "variance_per_round",
] as const;

export function validateSettings(s: AppSettings): string[] {
  const e: string[] = [];
  if (!(s.worker_limit >= 1)) e.push("worker limit must be ≥ 1");
  if (!(s.stale_after_s > 0)) e.push("stale-after must be > 0 s");
  for (const [k, v] of [
    ["min card confidence", s.min_card_confidence],
    ["flag card confidence", s.flag_card_confidence],
    ["shuffle confirm threshold", s.shuffle_confirm_threshold],
  ] as const) {
    if (!(v >= 0 && v <= 1)) e.push(`${k} must be between 0 and 1`);
  }
  if (s.flag_card_confidence < s.min_card_confidence) e.push("flag confidence should be ≥ min confidence (cards below min are treated as missed)");
  return e;
}

export function validateBetting(c: BettingConfig): string[] {
  const e: string[] = [];
  if (!(c.bankroll >= 0)) e.push("bankroll must be ≥ 0");
  if (!(c.base_unit > 0)) e.push("base unit must be > 0");
  if (!(c.max_wager > 0)) e.push("max wager must be > 0");
  if (c.max_wager < c.base_unit) e.push("max wager must be ≥ base unit");
  if (c.max_session_loss !== null && !(c.max_session_loss > 0)) e.push("max session loss must be > 0 or empty");
  if (c.max_daily_loss !== null && !(c.max_daily_loss > 0)) e.push("max daily loss must be > 0 or empty");
  if (!(c.min_confidence >= 0 && c.min_confidence <= 1)) e.push("min confidence must be 0–100%");
  if (!(c.max_risk_of_ruin > 0 && c.max_risk_of_ruin <= 1)) e.push("max risk of ruin must be in (0, 100%]");
  if (!(c.spread >= 1)) e.push("spread must be ≥ 1");
  if (!(c.kelly_fraction > 0 && c.kelly_fraction <= 1)) e.push("Kelly fraction must be in (0, 1]");
  if (c.model === "ramp") e.push(...validateRamp(c.ramp, c.spread));
  return e;
}

/** Editable copy of a server object with save / revert. `save` resolves to the stored value and an optional note. */
function useDraft<T>(state: ApiState<T>, save: (v: T) => Promise<{ value: T; note?: string }>) {
  const [draft, setDraft] = useState<T | null>(null);
  const [saving, setSaving] = useState(false);
  const [msg, setMsg] = useState<{ ok: boolean; text: string } | null>(null);
  useEffect(() => {
    if (state.data) setDraft(state.data);
  }, [state.data]);
  const dirty = draft !== null && JSON.stringify(draft) !== JSON.stringify(state.data);
  const submit = async () => {
    if (!draft) return;
    setSaving(true);
    setMsg(null);
    try {
      const saved = await save(draft);
      state.setData(saved.value);
      setMsg({ ok: true, text: saved.note ? `Saved — ${saved.note}` : "Saved" });
    } catch (e) {
      setMsg({ ok: false, text: e instanceof Error ? e.message : String(e) });
    } finally {
      setSaving(false);
    }
  };
  return { draft, setDraft, dirty, saving, msg, submit, revert: () => state.data && setDraft(state.data) };
}

function SaveBar({ dirty, saving, msg, errors, onSave, onRevert }: { dirty: boolean; saving: boolean; msg: { ok: boolean; text: string } | null; errors: string[]; onSave: () => void; onRevert: () => void }) {
  return (
    <>
      {msg ? <span style={{ color: msg.ok ? COLORS.green : COLORS.red }}>{msg.text}</span> : dirty ? <span className="text-cond-yellow">unsaved changes</span> : null}
      <button type="button" className="btn h-6" disabled={!dirty || saving} onClick={onRevert}>
        Revert
      </button>
      <button type="button" className="btn btn-primary h-6" disabled={!dirty || saving || errors.length > 0} onClick={onSave}>
        Save
      </button>
    </>
  );
}

function Section({ title, children }: { title: string; children: ReactNode }) {
  return (
    <div className="flex flex-col gap-2">
      <span className="text-[11px] font-semibold text-fg-dim border-b border-line pb-1">{title}</span>
      {children}
    </div>
  );
}

/** PUT only the editable keys; the response-only `counts_restarted` flag becomes a note, never a draft field. */
export async function saveCountingSettings(s: AppSettings): Promise<{ value: AppSettings; note?: string }> {
  const r = await api.saveSettings(s);
  return { value: r.settings, note: r.countsRestarted ? "counts restarted on every table (new count settings)" : undefined };
}

function CountingSettings() {
  const state = useApi((s) => api.settings(s), []);
  const d = useDraft(state, saveCountingSettings);
  if (!d.draft) return <Panel title="Counting & monitoring">{state.error ? <ErrorBanner error={state.error} onRetry={() => void state.reload()} /> : <Loading />}</Panel>;
  const s = d.draft;
  const set = <K extends keyof AppSettings>(k: K, v: AppSettings[K]) => d.setDraft({ ...s, [k]: v });
  const errors = validateSettings(s);
  return (
    <Panel title="Counting & monitoring" right={<SaveBar dirty={d.dirty} saving={d.saving} msg={d.msg} errors={errors} onSave={() => void d.submit()} onRevert={d.revert} />}>
      <div className="flex flex-col gap-4">
        <Section title="Counting">
          <div className="grid grid-cols-3 gap-3">
            <Field label="Counting system" htmlFor="s-sys" hint="Applies to new shoes; level-2 systems normalised per deck.">
              <select id="s-sys" value={s.counting_system} onChange={(e) => set("counting_system", e.target.value)}>
                {SYSTEM_OPTIONS.map((o) => (
                  <option key={o.key} value={o.key}>
                    {o.name}
                  </option>
                ))}
              </select>
            </Field>
            <Field label="True count rounding" htmlFor="s-round">
              <select id="s-round" value={s.tc_rounding} onChange={(e) => set("tc_rounding", e.target.value as TrueCountRounding)}>
                {ROUNDING_OPTIONS.map((o) => (
                  <option key={o.key} value={o.key}>
                    {o.name}
                  </option>
                ))}
              </select>
            </Field>
            <Field label="Deck estimation" htmlFor="s-deck">
              <select id="s-deck" value={s.deck_estimation} onChange={(e) => set("deck_estimation", e.target.value as DeckEstimation)}>
                <option value="exact">exact (cards / 52)</option>
                <option value="half_deck">nearest half deck</option>
                <option value="full_deck">nearest full deck</option>
              </select>
            </Field>
          </div>
        </Section>
        <Section title="Recognition & reliability thresholds">
          <div className="grid grid-cols-3 gap-3">
            <Field label="Min card confidence (%)" htmlFor="s-minc" hint="Below this a card is treated as missed (count invalid).">
              <NumberInput id="s-minc" value={Math.round(s.min_card_confidence * 1000) / 10} step={1} min={0} max={100} onChange={(v) => set("min_card_confidence", (v ?? 0) / 100)} />
            </Field>
            <Field label="Flag card confidence (%)" htmlFor="s-flagc" hint="Below this a card is counted but flagged.">
              <NumberInput id="s-flagc" value={Math.round(s.flag_card_confidence * 1000) / 10} step={1} min={0} max={100} onChange={(v) => set("flag_card_confidence", (v ?? 0) / 100)} />
            </Field>
            <Field label="Shuffle confirm threshold (%)" htmlFor="s-shuf" hint="Combined evidence needed to confirm a new shoe.">
              <NumberInput id="s-shuf" value={Math.round(s.shuffle_confirm_threshold * 1000) / 10} step={1} min={0} max={100} onChange={(v) => set("shuffle_confirm_threshold", (v ?? 0) / 100)} />
            </Field>
            <Field label="Stale after (s)" htmlFor="s-stale" hint="No update for this long → stale, grey, no recommendation.">
              <NumberInput id="s-stale" value={s.stale_after_s} step={1} min={1} onChange={(v) => set("stale_after_s", v ?? 10)} />
            </Field>
            <Field label="Worker limit" htmlFor="s-work" hint="Maximum concurrently monitored tables.">
              <NumberInput id="s-work" value={s.worker_limit} step={1} min={1} onChange={(v) => set("worker_limit", Math.max(1, Math.round(v ?? 1)))} />
            </Field>
          </div>
        </Section>
        <ExtraFields obj={s as unknown as Record<string, unknown>} known={SETTINGS_KNOWN} onChange={(k, v) => d.setDraft({ ...s, [k]: v })} idPrefix="s-x" />
        {errors.length ? <ErrorBanner error={errors.join("; ")} /> : null}
      </div>
    </Panel>
  );
}

function BettingSettings() {
  const state = useApi((s) => api.bettingConfig(s), []);
  const d = useDraft(state, async (c: BettingConfig) => ({ value: await api.saveBettingConfig(c) }));
  const [rampErrors, setRampErrors] = useState<string[]>([]);
  if (!d.draft) return <Panel title="Betting model (hypothetical)">{state.error ? <ErrorBanner error={state.error} onRetry={() => void state.reload()} /> : <Loading />}</Panel>;
  const c = d.draft;
  const set = <K extends keyof BettingConfig>(k: K, v: BettingConfig[K]) => d.setDraft({ ...c, [k]: v });
  // ramp rows not applied yet (duplicate true counts) must block saving
  const errors = [...validateBetting(c), ...(c.model === "ramp" ? rampErrors : [])];
  return (
    <Panel title="Betting model (hypothetical)" right={<SaveBar dirty={d.dirty} saving={d.saving} msg={d.msg} errors={errors} onSave={() => void d.submit()} onRevert={d.revert} />}>
      <div className="flex flex-col gap-4">
        <Notice tone="warn">
          These settings only shape the <strong>modelled</strong> wager shown in the UI and the paper ledger. Nothing is ever wagered. Bet size depends only on
          estimated advantage, bankroll and limits — no progression or loss-chasing systems are offered.
        </Notice>
        <Section title="Bankroll & limits">
          <div className="grid grid-cols-3 gap-3">
            <Field label="Bankroll" htmlFor="b-bank">
              <NumberInput id="b-bank" value={c.bankroll} step={100} min={0} onChange={(v) => set("bankroll", v ?? 0)} />
            </Field>
            <Field label="Base unit" htmlFor="b-unit" hint={`${c.bankroll && c.base_unit ? Math.round(c.bankroll / c.base_unit) : "—"} units bankroll`}>
              <NumberInput id="b-unit" value={c.base_unit} step={1} min={0.01} onChange={(v) => set("base_unit", v ?? 1)} />
            </Field>
            <Field label="Max wager" htmlFor="b-max">
              <NumberInput id="b-max" value={c.max_wager} step={10} min={0.01} onChange={(v) => set("max_wager", v ?? 1)} />
            </Field>
            <Field label="Max session loss" htmlFor="b-sess" hint="empty = none">
              <NumberInput id="b-sess" value={c.max_session_loss} step={50} min={0} onChange={(v) => set("max_session_loss", v)} />
            </Field>
            <Field label="Max daily loss" htmlFor="b-day" hint="empty = none">
              <NumberInput id="b-day" value={c.max_daily_loss} step={50} min={0} onChange={(v) => set("max_daily_loss", v)} />
            </Field>
            <Field label="Max risk of ruin (%)" htmlFor="b-ror">
              <NumberInput id="b-ror" value={Math.round(c.max_risk_of_ruin * 1000) / 10} step={0.5} min={0.1} max={100} onChange={(v) => set("max_risk_of_ruin", (v ?? 5) / 100)} />
            </Field>
          </div>
        </Section>
        <Section title="Recommendation thresholds">
          <div className="grid grid-cols-3 gap-3">
            <Field label="Min true count" htmlFor="b-mtc">
              <NumberInput id="b-mtc" value={c.min_true_count} step={0.5} onChange={(v) => set("min_true_count", v ?? 1)} />
            </Field>
            <Field label="Min count confidence (%)" htmlFor="b-mconf">
              <NumberInput id="b-mconf" value={Math.round(c.min_confidence * 100)} step={5} min={0} max={100} onChange={(v) => set("min_confidence", (v ?? 80) / 100)} />
            </Field>
          </div>
        </Section>
        <Section title="Sizing model">
          <div className="grid grid-cols-3 gap-3">
            <Field label="Model" htmlFor="b-model">
              <select id="b-model" value={c.model} onChange={(e) => set("model", e.target.value as BettingModel)}>
                <option value="flat">flat (1 unit when recommendable)</option>
                <option value="ramp">ramp (TC → units)</option>
                <option value="kelly">fractional Kelly</option>
              </select>
            </Field>
            <Field label="Spread (max units)" htmlFor="b-spread" hint={`max ${fmtMoney(c.spread * c.base_unit)}`}>
              <NumberInput id="b-spread" value={c.spread} step={1} min={1} onChange={(v) => set("spread", v ?? 1)} />
            </Field>
            <Field label="Kelly fraction" htmlFor="b-kelly" hint={fmtPct(c.kelly_fraction, 0) + " Kelly"}>
              <NumberInput id="b-kelly" value={c.kelly_fraction} step={0.05} min={0.05} max={1} disabled={c.model !== "kelly"} onChange={(v) => set("kelly_fraction", v ?? 0.5)} />
            </Field>
          </div>
          {c.model === "ramp" ? (
            <div className="max-w-[420px]">
              <RampEditor value={c.ramp} onChange={(r) => set("ramp", r)} maxUnits={c.spread} idPrefix="b-ramp" onErrorsChange={setRampErrors} />
            </div>
          ) : null}
        </Section>
        <ExtraFields obj={c as unknown as Record<string, unknown>} known={BETTING_KNOWN} onChange={(k, v) => d.setDraft({ ...c, [k]: v })} idPrefix="b-x" />
        {errors.length ? <ErrorBanner error={errors.join("; ")} /> : null}
      </div>
    </Panel>
  );
}

export function Settings() {
  return (
    <div className="grid grid-cols-1 xl:grid-cols-2 gap-3 items-start">
      <CountingSettings />
      <BettingSettings />
    </div>
  );
}
