/** Editor for TableRules (used by the simulator). */
import type { DoubleRule, HoleCardRule, SurrenderRule, TableRules } from "../api/types";
import { Field, NumberInput, Toggle } from "./ui";

export const DEFAULT_RULES: TableRules = {
  decks: 8,
  dealer_hits_soft17: false,
  blackjack_payout: 1.5,
  double_on: "any2",
  double_after_split: true,
  max_split_hands: 4,
  resplit_aces: false,
  hit_split_aces: false,
  surrender: "none",
  hole_card: "enhc",
  insurance_offered: true,
  penetration: null,
  shuffle_method: "shoe",
  rules_confirmed: true,
  variations: [],
  unsupported_variations: [],
};

/** Short rule label mirroring TableRules.short_label() in bjradar/core/rules.py. */
export function rulesLabel(r: TableRules): string {
  const parts = [`${r.decks}D`, r.dealer_hits_soft17 ? "H17" : "S17"];
  const bj = Math.round(r.blackjack_payout * 100) / 100;
  parts.push(bj === 1.5 ? "3:2" : bj === 1.2 ? "6:5" : bj === 1 ? "1:1" : `BJ x${r.blackjack_payout}`);
  if (r.double_after_split) parts.push("DAS");
  if (r.double_on !== "any2") parts.push(`D${r.double_on}`);
  if (r.surrender !== "none") parts.push(r.surrender === "late" ? "LS" : "ES");
  if (r.hole_card === "enhc") parts.push("ENHC");
  else if (r.hole_card === "enhc_obo") parts.push("ENHC-OBO");
  if (r.max_split_hands > 2) parts.push(`SP${r.max_split_hands}`);
  if (r.resplit_aces) parts.push("RSA");
  return parts.join(" ");
}

export function RulesForm({ value, onChange, idPrefix = "r" }: { value: TableRules; onChange: (r: TableRules) => void; idPrefix?: string }) {
  const set = <K extends keyof TableRules>(k: K, v: TableRules[K]) => onChange({ ...value, [k]: v });
  return (
    <div className="flex flex-col gap-2">
      <div className="grid grid-cols-3 gap-2">
        <Field label="Decks" htmlFor={`${idPrefix}-decks`}>
          <select id={`${idPrefix}-decks`} value={value.decks} onChange={(e) => set("decks", Number(e.target.value))}>
            {[1, 2, 4, 5, 6, 8].map((d) => (
              <option key={d} value={d}>
                {d}
              </option>
            ))}
          </select>
        </Field>
        <Field label="BJ pays" htmlFor={`${idPrefix}-bj`}>
          <select id={`${idPrefix}-bj`} value={value.blackjack_payout} onChange={(e) => set("blackjack_payout", Number(e.target.value))}>
            <option value={1.5}>3:2</option>
            <option value={1.2}>6:5</option>
            <option value={1}>1:1</option>
          </select>
        </Field>
        <Field label="Double on" htmlFor={`${idPrefix}-dbl`}>
          <select id={`${idPrefix}-dbl`} value={value.double_on} onChange={(e) => set("double_on", e.target.value as DoubleRule)}>
            <option value="any2">any two</option>
            <option value="9-11">9–11</option>
            <option value="10-11">10–11</option>
          </select>
        </Field>
        <Field label="Surrender" htmlFor={`${idPrefix}-sur`}>
          <select id={`${idPrefix}-sur`} value={value.surrender} onChange={(e) => set("surrender", e.target.value as SurrenderRule)}>
            <option value="none">none</option>
            <option value="late">late</option>
            <option value="early">early</option>
          </select>
        </Field>
        <Field label="Hole card" htmlFor={`${idPrefix}-hole`}>
          <select id={`${idPrefix}-hole`} value={value.hole_card} onChange={(e) => set("hole_card", e.target.value as HoleCardRule)}>
            <option value="peek">peek (US)</option>
            <option value="enhc">ENHC</option>
            <option value="enhc_obo">ENHC (OBO)</option>
          </select>
        </Field>
        <Field label="Max split hands" htmlFor={`${idPrefix}-msh`}>
          <NumberInput id={`${idPrefix}-msh`} value={value.max_split_hands} min={1} max={8} step={1} onChange={(v) => set("max_split_hands", v ?? 2)} />
        </Field>
      </div>
      <div className="flex flex-wrap gap-x-4 gap-y-1.5 pt-1">
        <Toggle id={`${idPrefix}-h17`} checked={value.dealer_hits_soft17} onChange={(v) => set("dealer_hits_soft17", v)} label="Dealer hits soft 17" />
        <Toggle id={`${idPrefix}-das`} checked={value.double_after_split} onChange={(v) => set("double_after_split", v)} label="DAS" />
        <Toggle id={`${idPrefix}-rsa`} checked={value.resplit_aces} onChange={(v) => set("resplit_aces", v)} label="Resplit aces" />
        <Toggle id={`${idPrefix}-hsa`} checked={value.hit_split_aces} onChange={(v) => set("hit_split_aces", v)} label="Hit split aces" />
      </div>
      <div className="font-mono text-[11px] text-fg-dim">{rulesLabel(value)}</div>
    </div>
  );
}
