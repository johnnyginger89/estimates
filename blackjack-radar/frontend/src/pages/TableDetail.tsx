/** Table detail: live count, charts, card history, composition, shoes, errors, rules, EV and strategy. */
import { useMemo, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { api } from "../api/client";
import type { CardSlot, RecognitionIssue, ShoeRecord, TableDetail as TableDetailT, TableRow, TableRules } from "../api/types";
import { CompositionChart, CountHistoryChart, EvCurveChart } from "../components/charts";
import { StrategyGrid } from "../components/StrategyGrid";
import {
  ConditionChip,
  ConnectionLabel,
  CountStatusChip,
  Empty,
  ErrorBanner,
  Flash,
  KV,
  Loading,
  Notice,
  Panel,
  PenetrationBar,
  RangeBar,
  ReplayBadge,
  SimBadge,
  UncalibratedBadge,
  VisionBadge,
  cx,
} from "../components/ui";
import { VirtualList } from "../components/VirtualList";
import { useApi } from "../hooks/useApi";
import { useLiveSelector } from "../hooks/live";
import { useNow } from "../hooks/useNow";
import { fmtAge, fmtDateTime, fmtMoney, fmtNum, fmtPct, fmtPctValue, fmtSigned, fmtSignedPct, fmtTime, payoutLabel, titleCase } from "../lib/format";
import { rowAge } from "../lib/tableQuery";
import { COLORS, CONDITION_COLOR, signedColor, tcColor } from "../lib/theme";
import { NO_REC_STALE, effectiveRow, isTransportDown, DEFAULT_STALE_AFTER_S, type EffectiveRow } from "../lib/effective";
import { isReplayRow } from "../lib/dataSource";

// ------------------------------------------------------------------ live count
function BigNumber({ label, value, color, sub, flashValue }: { label: string; value: string; color?: string; sub?: string; flashValue?: number | null }) {
  return (
    <div className="flex flex-col min-w-0">
      <span className="label">{label}</span>
      <Flash value={flashValue ?? value} className="num text-[28px] leading-8 font-semibold" style={{ color: color ?? COLORS.fg }}>
        {value}
      </Flash>
      {sub ? <span className="text-[10.5px] text-fg-mute num">{sub}</span> : null}
    </div>
  );
}

function CountPanel({ t, age }: { t: TableRow; age: number | null }) {
  const c = t.count;
  const usable = c.status !== "unsupported";
  const valid = c.status === "valid";
  const grey = t.condition === "grey";
  return (
    <Panel title="Live count" right={<CountStatusChip status={c.status} issues={c.issue_text} />}>
      <div className="grid grid-cols-3 gap-3">
        <BigNumber label="Running" value={usable ? fmtSigned(c.running_count, Number.isInteger(c.running_count) ? 0 : 1) : "—"} flashValue={c.running_count} color={valid ? COLORS.fg : COLORS.fgMute} sub={c.system.toUpperCase()} />
        <BigNumber
          label="True"
          value={usable && c.true_count !== null ? fmtSigned(c.true_count, 1) : "—"}
          flashValue={c.true_count}
          color={valid && !grey ? tcColor(c.true_count) : COLORS.fgMute}
          sub={c.true_count_std !== null ? `raw ${fmtSigned(c.true_count_raw, 2)} ± ${fmtNum(c.true_count_std, 2)}` : undefined}
        />
        <BigNumber label="Decks left" value={fmtNum(c.decks_remaining, 2)} sub={c.decks_estimate_reliable ? `${c.cards_remaining} cards` : "estimate unreliable"} />
      </div>
      <div className="mt-3 flex items-center justify-between gap-3">
        <span className="label">Penetration</span>
        <PenetrationBar pct={c.penetration_pct} cut={t.rules.penetration} width={180} />
      </div>
      <div className="mt-2 grid grid-cols-2 gap-x-6">
        <div>
          <KV k="Confidence" v={<span style={{ color: c.confidence >= 0.8 ? COLORS.green : c.confidence > 0 ? COLORS.yellow : COLORS.fgMute }}>{fmtPct(c.confidence, 1)}</span>} title="P(|TC error| < 0.5)" />
          <KV k="Cards counted" v={c.cards_counted} />
          <KV k="Unseen (face-down)" v={c.cards_unseen} />
          <KV k="Missed" v={<span style={{ color: c.cards_missed ? COLORS.red : undefined }}>{c.cards_missed}</span>} />
          <KV k="Flagged (low conf.)" v={<span style={{ color: c.flagged_cards ? COLORS.yellow : undefined }}>{c.flagged_cards}</span>} />
        </div>
        <div>
          <KV k="Shoe" v={`#${c.shoe_number} · ${c.shoe_id}`} />
          <KV k="Rounds in shoe" v={c.rounds_in_shoe} />
          <KV k="Phase" v={titleCase(String(t.phase))} />
          <KV k="Cut card seen" v={c.cut_card_seen ? <span className="text-cond-yellow">yes</span> : "no"} />
          <KV k="Last update" v={<span style={{ color: t.stale ? COLORS.yellow : undefined }}>{fmtAge(age)} ago</span>} />
        </div>
      </div>
      {c.issue_text.length ? (
        <div className="mt-3 flex flex-col gap-1">
          {c.issue_text.map((txt) => (
            <div key={txt} className="text-[11.5px] px-2 py-1 border-l-2" style={{ borderColor: c.status === "invalid" ? COLORS.red : COLORS.yellow, background: "#ffffff06" }}>
              {txt}
            </div>
          ))}
        </div>
      ) : null}
    </Panel>
  );
}

// ------------------------------------------------------------------ advantage + wager
function AdvantagePanel({ t, curve }: { t: TableRow; curve: TableDetailT["advantage_curve"] }) {
  const a = t.advantage;
  return (
    <Panel title="Estimated advantage" right={a ? <span className="num text-fg-mute">{a.method === "monte_carlo" ? "MC-calibrated" : "analytic prior"}</span> : null}>
      {a ? (
        <>
          <div className="flex items-end justify-between gap-3">
            <BigNumber label="Mean" value={fmtSignedPct(a.mean, 2)} color={t.condition === "grey" ? COLORS.fgMute : signedColor(a.mean)} flashValue={+a.mean.toFixed(4)} />
            <div className="flex flex-col items-end gap-1">
              <span className="label">95% range</span>
              <RangeBar mean={a.mean} lo={a.lo} hi={a.hi} width={200} height={10} span={Math.max(0.02, Math.abs(a.lo) * 1.2, Math.abs(a.hi) * 1.2)} muted={t.condition === "grey"} />
              <span className="num text-[11px] text-fg-dim">
                {fmtSignedPct(a.lo, 2)} … {fmtSignedPct(a.hi, 2)}
              </span>
            </div>
          </div>
          <div className="mt-2 grid grid-cols-2 gap-x-6">
            <div>
              <KV k="Base edge (TC 0)" v={fmtSignedPct(a.base_edge, 2)} />
              <KV k="Slope / TC" v={fmtSignedPct(a.slope_per_tc, 3)} />
            </div>
            <div>
              <KV k="Break-even TC" v={a.break_even_tc !== undefined && a.break_even_tc !== null ? fmtSigned(a.break_even_tc, 1) : "—"} />
              <KV k="Model SE" v={a.model_se !== undefined ? fmtPct(a.model_se, 3) : "—"} />
            </div>
          </div>
          <div className="mt-2">
            <EvCurveChart curve={curve} currentTc={t.count.status === "valid" ? (t.count.true_count_raw ?? t.count.true_count) : null} breakEvenTc={a.break_even_tc} height={170} />
          </div>
          {a.reasons.length ? (
            <ul className="mt-1 text-[11.5px] text-fg-dim list-disc pl-4">
              {a.reasons.map((r) => (
                <li key={r}>{r}</li>
              ))}
            </ul>
          ) : null}
        </>
      ) : (
        <Empty>
          {t.uncalibrated
            ? "UNCALIBRATED profile: no advantage is estimated until the card recognition for this game has been validated on real recordings (the count shown is unverified)."
            : "No advantage estimate available."}
        </Empty>
      )}
    </Panel>
  );
}

function WagerPanel({ t }: { t: EffectiveRow }) {
  const w = t.wager;
  // only a non-grey row can carry a wager; a client-blocked (stale / offline) row never shows amounts
  const rec = !!w && w.amount > 0 && t.condition !== "grey";
  return (
    <Panel title="Modelled wager" right={<span className="chip border-cond-yellow/50 text-cond-yellow bg-cond-yellow/10">hypothetical</span>}>
      {w ? (
        <div className="flex flex-col gap-2">
          <BigNumber
            label={`${w.model} model`}
            value={rec ? fmtMoney(w.amount, t.currency) : t.client_block ? NO_REC_STALE : "No recommendation"}
            color={rec ? COLORS.green : COLORS.fgMute}
            sub={rec ? `${fmtNum(w.units, 1)} units` : undefined}
            flashValue={rec ? w.amount : 0}
          />
          <KV k="Kelly-optimal" v={t.condition === "grey" ? "—" : fmtMoney(w.kelly_optimal, t.currency)} />
          <KV k="Risk of ruin" v={w.risk_of_ruin !== undefined && w.risk_of_ruin !== null ? fmtPct(w.risk_of_ruin, 2) : "—"} />
          <KV k="Table limits" v={`${fmtMoney(t.min_bet, t.currency)} – ${fmtMoney(t.max_bet, t.currency)}`} />
          {w.blocked_reasons.length ? (
            <div className="flex flex-col gap-1 mt-1">
              <span className="label">Blocked because</span>
              {w.blocked_reasons.map((r) => (
                <div key={r} className="text-[11.5px] px-2 py-1 border-l-2 border-cond-grey bg-white/[0.03] text-fg-dim">
                  {r}
                </div>
              ))}
            </div>
          ) : null}
          {w.notes.length ? (
            <ul className="text-[11px] text-fg-mute list-disc pl-4">
              {w.notes.map((n) => (
                <li key={n}>{n}</li>
              ))}
            </ul>
          ) : null}
          <p className="text-[10.5px] text-fg-mute leading-snug">
            Modelled stake only. No bet is placed. Sizing depends solely on estimated advantage, bankroll and limits (no progression).
          </p>
        </div>
      ) : (
        <Empty>No wager model.</Empty>
      )}
    </Panel>
  );
}

// ------------------------------------------------------------------ rules
export function RulesPanel({ rules, label }: { rules: TableRules; label: string }) {
  const yn = (b: boolean) => (b ? "yes" : "no");
  return (
    <Panel title="Table rules" right={rules.rules_confirmed ? <span className="chip border-cond-green/50 text-cond-green">confirmed</span> : <span className="chip border-cond-yellow/50 text-cond-yellow">unconfirmed</span>}>
      <div className="font-mono text-[12px] text-fg mb-2">{label}</div>
      <div className="grid grid-cols-2 gap-x-6">
        <div>
          <KV k="Decks" v={rules.decks} />
          <KV k="Dealer soft 17" v={rules.dealer_hits_soft17 ? "hits (H17)" : "stands (S17)"} />
          <KV k="Blackjack pays" v={payoutLabel(rules.blackjack_payout)} />
          <KV k="Double on" v={rules.double_on === "any2" ? "any two" : rules.double_on} />
          <KV k="Double after split" v={yn(rules.double_after_split)} />
          <KV k="Max split hands" v={rules.max_split_hands} />
        </div>
        <div>
          <KV k="Resplit aces" v={yn(rules.resplit_aces)} />
          <KV k="Hit split aces" v={yn(rules.hit_split_aces)} />
          <KV k="Surrender" v={rules.surrender} />
          <KV k="Hole card" v={rules.hole_card === "peek" ? "peek" : rules.hole_card === "enhc" ? "ENHC" : "ENHC (OBO)"} />
          <KV k="Penetration (cut)" v={rules.penetration !== null ? fmtPct(rules.penetration, 0) : "unknown"} />
          <KV k="Shuffle" v={rules.shuffle_method} />
        </div>
      </div>
      {rules.variations.length ? <div className="mt-2 text-[11px] text-fg-dim">Variations: {rules.variations.join(", ")}</div> : null}
      {rules.unsupported_variations.length ? (
        <div className="mt-1 text-[11px] text-cond-red">Unsupported: {rules.unsupported_variations.join(", ")}</div>
      ) : null}
      {!rules.rules_confirmed ? <div className="mt-2 text-[11px] text-cond-yellow">Rules not confirmed by an authoritative source — no recommendation will be produced.</div> : null}
    </Panel>
  );
}

// ------------------------------------------------------------------ card history
const STATE_COLOR: Record<string, string> = { counted: COLORS.fg, unseen: COLORS.fgMute, missed: COLORS.red };
const CARD_GRID = "grid grid-cols-[66px_62px_62px_40px_40px_70px_92px_1fr] gap-2 items-center px-2";

function CardHistory({ cards }: { cards: CardSlot[] }) {
  const [round, setRound] = useState("");
  const [seat, setSeat] = useState("");
  const [onlyIssues, setOnlyIssues] = useState(false);
  const rounds = useMemo(() => [...new Set(cards.map((c) => c.round_id))], [cards]);
  const seats = useMemo(() => [...new Set(cards.map((c) => c.seat))].sort((a, b) => (a === "dealer" ? -1 : b === "dealer" ? 1 : a.localeCompare(b, undefined, { numeric: true }))), [cards]);
  const filtered = useMemo(
    () =>
      cards.filter(
        (c) => (!round || c.round_id === round) && (!seat || c.seat === seat) && (!onlyIssues || c.flagged || c.state === "missed"),
      ),
    [cards, round, seat, onlyIssues],
  );
  return (
    <Panel
      title={`Observed cards (${cards.length})`}
      bodyClassName="p-0"
      right={
        <>
          <select aria-label="Filter by round" value={round} onChange={(e) => setRound(e.target.value)} className="h-6 py-0 text-[11px] max-w-[130px]">
            <option value="">all rounds</option>
            {rounds.map((r) => (
              <option key={r} value={r}>
                {r}
              </option>
            ))}
          </select>
          <select aria-label="Filter by seat" value={seat} onChange={(e) => setSeat(e.target.value)} className="h-6 py-0 text-[11px]">
            <option value="">all seats</option>
            {seats.map((s) => (
              <option key={s} value={s}>
                {s}
              </option>
            ))}
          </select>
          <label className="inline-flex items-center gap-1 text-fg-dim">
            <input type="checkbox" checked={onlyIssues} onChange={(e) => setOnlyIssues(e.target.checked)} /> issues
          </label>
        </>
      }
    >
      {filtered.length === 0 ? (
        <Empty>No cards.</Empty>
      ) : (
        <VirtualList
          ariaLabel="Observed card history"
          items={filtered}
          rowHeight={22}
          height={300}
          stickToEnd
          header={
            <div role="row" className={cx(CARD_GRID, "h-6 bg-ink-800 border-b border-line-strong text-[10px] uppercase tracking-wider text-fg-dim font-semibold")}>
              <span role="columnheader">Time</span>
              <span role="columnheader">Round</span>
              <span role="columnheader">Seat</span>
              <span role="columnheader">Card</span>
              <span role="columnheader" className="text-right">Tag</span>
              <span role="columnheader">State</span>
              <span role="columnheader">Role</span>
              <span role="columnheader" className="text-right">Conf</span>
            </div>
          }
          renderRow={(c) => (
            <div className={cx(CARD_GRID, "h-full text-[11.5px] font-mono border-b border-line/50", c.state === "missed" && "bg-red-500/10", c.flagged && "bg-yellow-500/5")}>
              <span role="cell" className="text-fg-mute">{fmtTime(c.ts)}</span>
              <span role="cell" className="text-fg-dim truncate">{c.round_id}</span>
              <span role="cell" className="text-fg-dim">
                {c.seat}
                {c.hand > 0 ? `.${c.hand}` : ""}
              </span>
              <span role="cell" className="font-semibold" style={{ color: STATE_COLOR[c.state] }}>
                {c.rank ?? (c.state === "unseen" ? "▮" : "?")}
              </span>
              <span role="cell" className="text-right" style={{ color: c.tag > 0 ? COLORS.green : c.tag < 0 ? COLORS.red : COLORS.fgMute }}>
                {c.state === "counted" ? fmtSigned(c.tag, Number.isInteger(c.tag) ? 0 : 1) : ""}
              </span>
              <span role="cell" style={{ color: STATE_COLOR[c.state] }}>{c.state}</span>
              <span role="cell" className="text-fg-mute">{c.role}</span>
              <span role="cell" className="text-right" style={{ color: c.flagged ? COLORS.yellow : COLORS.fgDim }} title={c.flagged ? "flagged: low recognition confidence" : undefined}>
                {c.flagged ? "⚑ " : ""}
                {fmtPct(c.confidence, 0)}
              </span>
            </div>
          )}
        />
      )}
    </Panel>
  );
}

// ------------------------------------------------------------------ shoes & errors
function ShoeTable({ shoes }: { shoes: ShoeRecord[] }) {
  const sorted = [...shoes].sort((a, b) => b.number - a.number);
  return (
    <Panel title={`Shoe / shuffle history (${shoes.length})`} bodyClassName="p-0">
      <div className="overflow-auto max-h-[300px]">
        <table className="dt">
          <thead>
            <tr>
              <th scope="col">#</th>
              <th scope="col">Started</th>
              <th scope="col">Start evidence</th>
              <th scope="col" className="r">Rounds</th>
              <th scope="col" className="r">Cards</th>
              <th scope="col" className="r">Pen.</th>
              <th scope="col" className="r">TC min/max</th>
              <th scope="col">Duration</th>
              <th scope="col">Final</th>
            </tr>
          </thead>
          <tbody>
            {sorted.map((s) => (
              <tr key={s.shoe_id}>
                <td className="num">{s.number}</td>
                <td className="num text-fg-dim">{fmtTime(s.started_ts)}</td>
                <td className="text-[11px]">
                  <span style={{ color: s.confirmed_start ? COLORS.green : COLORS.yellow }}>{s.confirmed_start ? "confirmed" : "unconfirmed"}</span>
                  <span className="text-fg-mute"> {s.start_evidence.join(", ")}</span>
                </td>
                <td className="r num">{s.rounds}</td>
                <td className="r num">{s.cards_removed}</td>
                <td className="r num">{fmtPctValue(s.penetration_pct, 1)}</td>
                <td className="r num">
                  <span style={{ color: tcColor(s.min_true_count) }}>{fmtSigned(s.min_true_count, 1)}</span>
                  <span className="text-fg-mute"> / </span>
                  <span style={{ color: tcColor(s.max_true_count) }}>{fmtSigned(s.max_true_count, 1)}</span>
                </td>
                <td className="num text-fg-dim">{s.started_ts && s.ended_ts ? fmtAge(s.ended_ts - s.started_ts) : s.ended_ts ? "—" : "in progress"}</td>
                <td>{s.final_status ? <CountStatusChipMaybe status={s.final_status} /> : <span className="text-fg-mute">—</span>}</td>
              </tr>
            ))}
          </tbody>
        </table>
        {shoes.length === 0 ? <Empty>No shoes recorded yet.</Empty> : null}
      </div>
    </Panel>
  );
}

function CountStatusChipMaybe({ status }: { status: string }) {
  if (status === "valid" || status === "invalid" || status === "incomplete" || status === "unsupported") return <CountStatusChip status={status} />;
  return <span className="text-fg-dim text-[11px]">{status}</span>;
}

const ERROR_COLOR: Record<string, string> = { missed: COLORS.red, conflict: COLORS.red, composition: COLORS.red, uncertain: COLORS.yellow, duplicate: COLORS.fgDim, corrected: COLORS.accent };

function ErrorList({ errors }: { errors: RecognitionIssue[] }) {
  const sorted = [...errors].sort((a, b) => b.ts - a.ts);
  return (
    <Panel title={`Recognition issues (${errors.length})`} bodyClassName="p-0">
      <div className="overflow-auto max-h-[300px]">
        {sorted.length === 0 ? (
          <Empty>No recognition issues recorded.</Empty>
        ) : (
          <table className="dt">
            <thead>
              <tr>
                <th scope="col">Time</th>
                <th scope="col">Kind</th>
                <th scope="col">Detail</th>
                <th scope="col">Round</th>
              </tr>
            </thead>
            <tbody>
              {sorted.map((e, i) => (
                <tr key={`${e.ts}-${i}`}>
                  <td className="num text-fg-dim">{fmtTime(e.ts)}</td>
                  <td>
                    <span className="chip" style={{ color: ERROR_COLOR[e.kind] ?? COLORS.fgDim, borderColor: `${ERROR_COLOR[e.kind] ?? COLORS.fgDim}66` }}>
                      {e.kind}
                    </span>
                  </td>
                  <td className="whitespace-normal text-[11.5px] text-fg-dim">{e.detail}</td>
                  <td className="num text-fg-mute">{e.round_id ?? "—"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
    </Panel>
  );
}

// ------------------------------------------------------------------ page
export function TableDetail() {
  const { id = "" } = useParams();
  const detail = useApi((s) => api.table(id, s), [id], 3000);
  const liveRow = useLiveSelector((s) => s.tables[id]);
  const receivedAt = useLiveSelector((s) => s.receivedAt[id]);
  const liveDown = useLiveSelector(isTransportDown);
  const staleAfterS = useLiveSelector((s) => s.staleAfterS) ?? DEFAULT_STALE_AFTER_S;
  const now = useNow(1000);

  // the live WS row is normally fresher than the polled detail for the TableRow fields;
  // when the live transport is down it is frozen, so only use it while it is not older
  const detailAge = detail.data ? rowAge(detail.data, detail.updatedAt ?? undefined, now) : null;
  const liveAge = liveRow ? rowAge(liveRow, receivedAt, now) : null;
  const preferLive = !!liveRow && (detailAge === null || liveAge === null || liveAge <= detailAge || !liveDown);
  const merged: TableDetailT | null = detail.data ? (preferLive ? { ...detail.data, ...liveRow } : detail.data) : null;
  const age = merged ? (preferLive ? liveAge : detailAge) : null;
  // client-side guard: offline (live transport down AND the detail refresh failing) or age > stale_after_s
  // -> grey, no wager amounts
  const t = merged ? effectiveRow(merged, age, { staleAfterS, offline: liveDown && detail.error !== null }) : null;

  if (!t) {
    return (
      <div className="flex flex-col gap-3">
        <Link to="/" className="text-accent text-[12px]">
          ← Dashboard
        </Link>
        {detail.error ? <ErrorBanner error={detail.error} onRetry={() => void detail.reload()} /> : <Loading label={`Loading table ${id}`} />}
      </div>
    );
  }

  return (
    <div className="flex flex-col gap-3">
      {/* header */}
      <div className="panel px-3 py-2 flex flex-wrap items-center gap-x-4 gap-y-2" style={{ boxShadow: `inset 3px 0 0 ${CONDITION_COLOR[t.condition]}` }}>
        <Link to="/" className="text-accent text-[12px] hover:underline">
          ← Dashboard
        </Link>
        <div className="flex items-center gap-2 min-w-0">
          <h1 className="text-[17px] font-semibold truncate">{t.table_name}</h1>
          {t.is_simulated ? <SimBadge /> : null}
          {isReplayRow(t) ? <ReplayBadge /> : null}
          {t.source === "vision" ? <VisionBadge /> : null}
          {t.uncalibrated ? <UncalibratedBadge /> : null}
        </div>
        <span className="font-mono text-[12px] text-fg-dim">{t.rules_label}</span>
        <span className="text-fg-dim text-[12px]">
          {t.provider_name}
          {t.casino ? ` · ${t.casino}` : ""}
          {t.variant ? ` · ${t.variant}` : ""}
        </span>
        <ConditionChip condition={t.condition} reason={t.condition_reason} />
        <span className="text-[12px] text-fg-dim truncate max-w-[520px]" title={t.condition_reason}>
          {t.condition_reason}
        </span>
        <div className="flex-1" />
        <ConnectionLabel state={t.connection} latencyMs={t.latency_ms} />
        <span className="num text-[11.5px] text-fg-mute">
          {t.seats_available ?? "—"}/{t.seats_total ?? "—"} seats · {fmtMoney(t.min_bet, t.currency)}–{fmtMoney(t.max_bet, t.currency)}
        </span>
        {t.url ? (
          <a href={t.url} target="_blank" rel="noopener noreferrer" className="btn">
            Open table page ↗
          </a>
        ) : null}
      </div>
      {detail.error ? <ErrorBanner error={`Detail refresh failed: ${detail.error}`} onRetry={() => void detail.reload()} /> : null}
      {t.is_simulated ? <Notice tone="sim">This is a simulated table. Cards are generated by the built-in game simulator; nothing here reflects a real casino.</Notice> : null}

      <div className="grid grid-cols-1 xl:grid-cols-[1.05fr_1.25fr_0.8fr] gap-3">
        <CountPanel t={t} age={age} />
        <AdvantagePanel t={t} curve={t.advantage_curve} />
        <WagerPanel t={t} />
      </div>

      <div className="grid grid-cols-1 xl:grid-cols-2 gap-3">
        <Panel title="True count history" right={<span className="text-fg-mute">dashed amber = new shoe · grey = TC while count not valid</span>}>
          {t.history.length ? <CountHistoryChart history={t.history} field="tc" /> : <Empty>No history yet.</Empty>}
        </Panel>
        <Panel title="Running count history">{t.history.length ? <CountHistoryChart history={t.history} field="rc" /> : <Empty>No history yet.</Empty>}</Panel>
      </div>

      <div className="grid grid-cols-1 xl:grid-cols-[1.3fr_1fr] gap-3">
        <CardHistory cards={t.cards} />
        <Panel
          title="Shoe composition remaining"
          right={
            t.count.composition_remaining ? (
              <span className="text-fg-mute">
                % of each rank left · <span className="text-cond-yellow">- - shoe {fmtPctValue(100 - t.count.penetration_pct, 0)} left</span> ·{" "}
                {t.count.composition_complete ? "exact" : "approx. (unseen cards)"}
              </span>
            ) : null
          }
        >
          {t.count.composition_remaining ? (
            <CompositionChart remaining={t.count.composition_remaining} decks={t.rules.decks} height={290} />
          ) : (
            <Empty>Composition is only shown while the count is valid ({t.count.status}).</Empty>
          )}
        </Panel>
      </div>

      <div className="grid grid-cols-1 xl:grid-cols-2 gap-3">
        <ShoeTable shoes={t.shoes} />
        <ErrorList errors={t.errors} />
      </div>

      <div className="grid grid-cols-1 xl:grid-cols-[1fr_2.5fr] gap-3 items-start">
        <RulesPanel rules={t.rules} label={t.rules_label} />
        <Panel title="Basic strategy" right={t.strategy_chart ? <span className="num text-fg-mute">{t.strategy_chart.rules}</span> : null}>
          {t.strategy_chart ? <StrategyGrid chart={t.strategy_chart} /> : <Empty>No strategy chart for these rules.</Empty>}
        </Panel>
      </div>
      <div className="text-[10.5px] text-fg-mute num">
        Last detail refresh {detail.updatedAt ? fmtDateTime(detail.updatedAt / 1000) : "—"} · table id {t.table_id} · physical key {t.physical_key}
      </div>
    </div>
  );
}
