/** Dashboard: summary tiles, filters and the live sortable table monitor. */
import { useMemo, type KeyboardEvent } from "react";
import { useNavigate } from "react-router-dom";
import type { Condition, TableRow } from "../api/types";
import { useLive } from "../hooks/live";
import { useNow } from "../hooks/useNow";
import { usePersistentState } from "../hooks/usePersistentState";
import {
  EMPTY_FILTERS,
  activeFilterCount,
  filterRows,
  rowAge,
  sortRows,
  summarize,
  type SortKey,
  type SortState,
  type TableFilters,
} from "../lib/tableQuery";
import { fmtAge, fmtMoney, fmtNum, fmtPct, fmtSigned, fmtSignedPct, titleCase } from "../lib/format";
import { CONDITION_COLOR, COLORS, signedColor, tcColor } from "../lib/theme";
import { NO_REC_STALE, effectiveRow, freshnessOf, type EffectiveRow } from "../lib/effective";
import { isReplayRow } from "../lib/dataSource";
import {
  ConditionChip,
  ConnectionLabel,
  CountStatusChip,
  Empty,
  Flash,
  Loading,
  NumberInput,
  PenetrationBar,
  RangeBar,
  ReplayBadge,
  SimBadge,
  SelfCalibrationBadge,
  UncalibratedBadge,
  VisionBadge,
  SortTh,
  StatTile,
  Toggle,
  cx,
} from "../components/ui";

// ------------------------------------------------------------------ summary tiles
function SummaryTiles({ rows }: { rows: TableRow[] }) {
  const s = summarize(rows);
  return (
    <div className="grid grid-cols-2 md:grid-cols-4 xl:grid-cols-8 gap-2">
      <StatTile label="Tables monitored" value={s.total} sub={s.simulated ? `${s.simulated} simulated` : "live sources"} />
      <StatTile label="Green" value={s.green} color={COLORS.green} sub="95% range above 0" />
      <StatTile label="Yellow" value={s.yellow} color={COLORS.yellow} sub="mean > 0, uncertain" />
      <StatTile label="Red" value={s.red} color={COLORS.red} sub="estimated edge ≤ 0" />
      <StatTile label="Grey" value={s.grey} color={COLORS.grey} sub="no valid signal" />
      <StatTile
        label="Best true count"
        value={s.bestTc ? fmtSigned(s.bestTc.value, 1) : "—"}
        color={tcColor(s.bestTc?.value)}
        sub={s.bestTc ? s.bestTc.row.table_name : "no valid count"}
      />
      <StatTile
        label="Best est. advantage"
        value={s.bestAdvantage ? fmtSignedPct(s.bestAdvantage.value, 2) : "—"}
        color={signedColor(s.bestAdvantage?.value)}
        sub={s.bestAdvantage ? s.bestAdvantage.row.table_name : "no recommendable table"}
      />
      <StatTile
        label="Open seats"
        value={rows.reduce((a, r) => a + (r.seats_available ?? 0), 0)}
        sub={`${rows.filter((r) => (r.seats_available ?? 0) > 0).length} tables with seats`}
      />
    </div>
  );
}

// ------------------------------------------------------------------ filters
const CONDITIONS: Condition[] = ["green", "yellow", "red", "grey"];

function FilterBar({
  filters,
  setFilters,
  providers,
  shown,
  total,
}: {
  filters: TableFilters;
  setFilters: (f: TableFilters) => void;
  providers: { key: string; name: string }[];
  shown: number;
  total: number;
}) {
  const set = <K extends keyof TableFilters>(k: K, v: TableFilters[K]) => setFilters({ ...filters, [k]: v });
  const n = activeFilterCount(filters);
  return (
    <div className="panel px-3 py-2 flex flex-wrap items-end gap-x-4 gap-y-2" role="search" aria-label="Table filters">
      <div className="flex flex-col gap-1">
        <label className="label" htmlFor="f-search">
          Search
        </label>
        <input
          id="f-search"
          type="search"
          placeholder="table, provider, casino, rules…"
          className="w-48"
          value={filters.search}
          onChange={(e) => set("search", e.target.value)}
        />
      </div>
      <div className="flex flex-col gap-1">
        <span className="label">Provider</span>
        <div className="flex gap-1 flex-wrap">
          {providers.map((p) => {
            const on = filters.providers.includes(p.key);
            return (
              <button
                key={p.key}
                type="button"
                aria-pressed={on}
                className={cx("btn h-6 px-2 text-[11px]", on && "btn-primary")}
                onClick={() => set("providers", on ? filters.providers.filter((x) => x !== p.key) : [...filters.providers, p.key])}
              >
                {p.name}
              </button>
            );
          })}
        </div>
      </div>
      <div className="flex flex-col gap-1">
        <span className="label">Condition</span>
        <div className="flex gap-1">
          {CONDITIONS.map((c) => {
            const on = filters.conditions.includes(c);
            return (
              <button
                key={c}
                type="button"
                aria-pressed={on}
                className="btn h-6 px-2 text-[11px] uppercase"
                style={on ? { borderColor: CONDITION_COLOR[c], color: CONDITION_COLOR[c], background: `${CONDITION_COLOR[c]}1f` } : undefined}
                onClick={() => set("conditions", on ? filters.conditions.filter((x) => x !== c) : [...filters.conditions, c])}
              >
                {c}
              </button>
            );
          })}
        </div>
      </div>
      <NumFilter id="f-tc" label="Min TC" value={filters.minTrueCount} onChange={(v) => set("minTrueCount", v)} step={0.5} />
      <NumFilter
        id="f-adv"
        label="Min adv %"
        value={filters.minAdvantage === null ? null : +(filters.minAdvantage * 100).toFixed(4)}
        onChange={(v) => set("minAdvantage", v === null ? null : v / 100)}
        step={0.1}
      />
      <NumFilter id="f-pen" label="Min pen %" value={filters.minPenetration} onChange={(v) => set("minPenetration", v)} step={5} />
      <NumFilter
        id="f-conf"
        label="Min conf %"
        value={filters.minConfidence === null ? null : Math.round(filters.minConfidence * 100)}
        onChange={(v) => set("minConfidence", v === null ? null : v / 100)}
        step={5}
      />
      <div className="flex flex-col gap-1">
        <span className="label">Min bet range</span>
        <div className="flex items-center gap-1">
          <NumberInput ariaLabel="Min bet from" value={filters.minBetFrom} onChange={(v) => set("minBetFrom", v)} className="w-[60px]" placeholder="min" />
          <span className="text-fg-mute">–</span>
          <NumberInput ariaLabel="Min bet to" value={filters.minBetTo} onChange={(v) => set("minBetTo", v)} className="w-[60px]" placeholder="max" />
        </div>
      </div>
      <div className="pb-1">
        <Toggle id="f-unsup" checked={filters.hideUnsupported} onChange={(v) => set("hideUnsupported", v)} label="Hide unsupported" />
      </div>
      <div className="flex-1" />
      <div className="flex items-center gap-3 pb-0.5">
        <span className="num text-[11.5px] text-fg-dim">
          {shown}/{total} shown
        </span>
        <button type="button" className="btn" disabled={n === 0} onClick={() => setFilters(EMPTY_FILTERS)}>
          Clear{n ? ` (${n})` : ""}
        </button>
      </div>
    </div>
  );
}

function NumFilter({ id, label, value, onChange, step }: { id: string; label: string; value: number | null; onChange: (v: number | null) => void; step: number }) {
  return (
    <div className="flex flex-col gap-1">
      <label className="label" htmlFor={id}>
        {label}
      </label>
      <NumberInput id={id} value={value} onChange={onChange} step={step} className="w-[64px]" placeholder="any" />
    </div>
  );
}

// ------------------------------------------------------------------ main table
const COLUMNS: { key: SortKey; label: string; align?: "right"; title: string }[] = [
  { key: "condition", label: "Cond", title: "Condition: green / yellow / red / grey" },
  { key: "provider", label: "Provider", title: "Provider adapter" },
  { key: "table", label: "Table", title: "Table name" },
  { key: "running_count", label: "RC", align: "right", title: "Running count" },
  { key: "true_count", label: "TC", align: "right", title: "True count (running count / decks remaining)" },
  { key: "decks_remaining", label: "Decks", align: "right", title: "Estimated decks remaining" },
  { key: "penetration", label: "Penetration", align: "right", title: "Share of the shoe dealt" },
  { key: "advantage", label: "Est. advantage (95%)", align: "right", title: "Estimated player advantage with 95% interval" },
  { key: "confidence", label: "Conf", align: "right", title: "Count confidence: P(|TC error| < 0.5)" },
  { key: "wager", label: "Model wager", align: "right", title: "Modelled (hypothetical) wager" },
  { key: "min_bet", label: "Min bet", align: "right", title: "Table minimum / maximum bet" },
  { key: "seats", label: "Seats", align: "right", title: "Seats available / total" },
  { key: "phase", label: "Phase", title: "Game phase" },
  { key: "connection", label: "Conn", title: "Source connection" },
  { key: "age", label: "Updated", align: "right", title: "Time since last update" },
];

function TableRowView({ row, age, onOpen }: { row: EffectiveRow; age: number | null; onOpen: (id: string) => void }) {
  const c = row.count;
  const countUsable = c.status !== "unsupported";
  const adv = row.advantage;
  const wager = row.wager;
  const reason = row.condition_reason || (adv?.reasons ?? []).join("; ");
  // `row` is already the effective row: stale / offline rows arrive grey with no wager
  const stale = row.stale;
  const grey = row.condition === "grey";
  const onKey = (e: KeyboardEvent<HTMLTableRowElement>) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      onOpen(row.table_id);
    }
  };
  return (
    <tr
      className={cx(`row-${row.condition}`, "cursor-pointer")}
      tabIndex={0}
      onClick={() => onOpen(row.table_id)}
      onKeyDown={onKey}
      title={`${row.condition.toUpperCase()}: ${reason}`}
      aria-label={`${row.table_name}, condition ${row.condition}`}
    >
      <td>
        <ConditionChip condition={row.condition} reason={reason} />
      </td>
      <td className="text-fg-dim">{row.provider_name || row.provider}</td>
      <td className="max-w-[240px]">
        <div className="flex items-center gap-1.5 min-w-0">
          <span className="truncate font-medium text-fg">{row.table_name}</span>
          {row.is_simulated ? <SimBadge compact /> : null}
          {isReplayRow(row) ? <ReplayBadge /> : null}
          {row.source === "vision" ? <VisionBadge /> : null}
          {row.self_calibration ? (
            <SelfCalibrationBadge sc={row.self_calibration} />
          ) : row.uncalibrated ? (
            <UncalibratedBadge />
          ) : null}
        </div>
        <div className="text-[10.5px] text-fg-mute font-mono leading-none truncate">
          {row.rules_label}
          {row.casino ? ` · ${row.casino}` : ""}
        </div>
      </td>
      <td className="r num">
        {countUsable ? (
          <Flash value={c.running_count} style={{ color: c.status === "valid" ? COLORS.fg : COLORS.fgMute }}>
            {fmtSigned(c.running_count, Number.isInteger(c.running_count) ? 0 : 1)}
          </Flash>
        ) : (
          <span className="text-fg-mute">—</span>
        )}
      </td>
      <td className="r num">
        <div className="flex items-center justify-end gap-1.5">
          <CountStatusChip status={c.status} issues={c.issue_text} />
          {countUsable && c.true_count !== null ? (
            <Flash value={c.true_count} className="font-semibold text-[13px] w-12 text-right" style={{ color: c.status === "valid" && !grey ? tcColor(c.true_count) : COLORS.fgMute }}>
              {fmtSigned(c.true_count, 1)}
            </Flash>
          ) : (
            <span className="text-fg-mute w-12 text-right">—</span>
          )}
        </div>
      </td>
      <td className="r num" title={c.decks_estimate_reliable ? undefined : "Deck estimate unreliable (joined mid-shoe)"}>
        <span className={c.decks_estimate_reliable ? "" : "text-fg-mute"}>{fmtNum(c.decks_remaining, 2)}</span>
      </td>
      <td className="r">
        <PenetrationBar pct={c.penetration_pct} cut={row.rules.penetration} width={44} />
      </td>
      <td className="r num">
        {adv ? (
          <div className="flex items-center justify-end gap-2" title={`95% range ${fmtSignedPct(adv.lo)} … ${fmtSignedPct(adv.hi)} (${adv.method})`}>
            <RangeBar mean={adv.mean} lo={adv.lo} hi={adv.hi} width={48} muted={grey} />
            <span className="flex flex-col items-end leading-[1.05]">
              <Flash value={+adv.mean.toFixed(4)} className="text-right font-semibold" style={{ color: row.condition === "grey" ? COLORS.fgMute : signedColor(adv.mean) }}>
                {fmtSignedPct(adv.mean, 2)}
              </Flash>
              <span className="text-fg-mute text-[9.5px]">
                {fmtSignedPct(adv.lo, 1)}…{fmtSignedPct(adv.hi, 1)}
              </span>
            </span>
          </div>
        ) : (
          <span className="text-fg-mute">—</span>
        )}
      </td>
      <td className="r num">
        <span style={{ color: c.confidence >= 0.8 ? COLORS.fg : c.confidence > 0 ? COLORS.yellow : COLORS.fgMute }}>{fmtPct(c.confidence, 0)}</span>
      </td>
      <td className="r num">
        {wager && wager.amount > 0 && !grey ? (
          <span
            className="tip"
            data-tip={`Hypothetical ${wager.model} wager: ${fmtNum(wager.units, 1)} units${wager.notes.length ? `\n${wager.notes.join("\n")}` : ""}`}
          >
            <Flash value={wager.amount} className="font-semibold text-cond-green">
              {fmtMoney(wager.amount, row.currency)}
            </Flash>
          </span>
        ) : (
          <span
            className="tip text-fg-mute"
            tabIndex={0}
            data-tip={wager && wager.blocked_reasons.length ? `No recommendation:\n• ${wager.blocked_reasons.join("\n• ")}` : "No recommendation"}
          >
            {row.client_block ? NO_REC_STALE : "no rec"}
          </span>
        )}
      </td>
      <td className="r num text-fg-dim">
        {fmtMoney(row.min_bet, row.currency)}
        <span className="text-fg-mute text-[10.5px]"> /{fmtMoney(row.max_bet, row.currency)}</span>
      </td>
      <td className="r num">
        <span style={{ color: (row.seats_available ?? 0) > 0 ? COLORS.fg : COLORS.fgMute }}>{row.seats_available ?? "—"}</span>
        <span className="text-fg-mute">/{row.seats_total ?? "—"}</span>
      </td>
      <td className="text-fg-dim text-[11.5px]">
        <Flash value={String(row.phase)}>{titleCase(String(row.phase))}</Flash>
      </td>
      <td>
        <ConnectionLabel state={row.connection} latencyMs={row.latency_ms} />
      </td>
      <td className="r num" style={{ color: stale ? COLORS.yellow : COLORS.fgDim }}>
        <span className={stale ? "tip" : undefined} data-tip={stale ? (row.client_block ?? "Stale: no recent update — no recommendation") : undefined}>
          {stale ? "⚠ " : ""}
          {fmtAge(age)}
        </span>
      </td>
    </tr>
  );
}

const DEFAULT_SORT: SortState = { key: "condition", dir: "desc" };

export function Dashboard() {
  const live = useLive();
  const now = useNow(1000);
  const navigate = useNavigate();
  const [filters, setFilters] = usePersistentState<TableFilters>("bjr.dashboard.filters", EMPTY_FILTERS);
  const [sort, setSort] = usePersistentState<SortState>("bjr.dashboard.sort", DEFAULT_SORT);

  const rawRows = useMemo(() => Object.values(live.tables), [live.tables]);
  const ages = useMemo(() => {
    const out: Record<string, number | null> = {};
    for (const r of rawRows) out[r.table_id] = rowAge(r, live.receivedAt[r.table_id], now);
    return out;
  }, [rawRows, live.receivedAt, now]);
  // client-side guard: stale (age > stale_after_s) or offline rows are grey with no wager,
  // in the rows, the summary tiles, the filters and the sort order
  const { staleAfterS, offline } = freshnessOf(live);
  const allRows = useMemo(
    () => rawRows.map((r) => effectiveRow(r, ages[r.table_id] ?? null, { staleAfterS, offline })),
    [rawRows, ages, staleAfterS, offline],
  );
  const providers = useMemo(() => {
    const m = new Map<string, string>();
    for (const r of rawRows) m.set(r.provider, r.provider_name || r.provider);
    return [...m.entries()].map(([key, name]) => ({ key, name })).sort((a, b) => a.name.localeCompare(b.name));
  }, [rawRows]);
  // sort by age only re-sorts on each tick when that column is active
  const rows = useMemo(
    () => sortRows(filterRows(allRows, filters), sort, sort.key === "age" ? ages : {}) as EffectiveRow[],
    [allRows, filters, sort, ages],
  );

  const onSort = (k: SortKey) =>
    setSort((s) => (s.key === k ? { key: k, dir: s.dir === "asc" ? "desc" : "asc" } : { key: k, dir: k === "provider" || k === "table" || k === "phase" || k === "age" ? "asc" : "desc" }));
  const open = (id: string) => navigate(`/table/${encodeURIComponent(id)}`);

  return (
    <div className="flex flex-col gap-3">
      <SummaryTiles rows={allRows} />
      <FilterBar filters={filters} setFilters={setFilters} providers={providers} shown={rows.length} total={allRows.length} />
      <div className="panel overflow-hidden">
        <div className="panel-head">
          <h2>Table monitor</h2>
          <div className="flex items-center gap-3 normal-case tracking-normal font-normal text-[11px] text-fg-mute">
            <span>Click a row for details · Enter to open · column headers sort</span>
            <span className="num">
              {live.loaded && offline
                ? "OFFLINE — backend unreachable, no recommendations"
                : live.transport === "websocket"
                  ? "streaming"
                  : live.transport === "polling"
                    ? "polling /api/tables"
                    : "waiting for data"}
            </span>
          </div>
        </div>
        <div className="overflow-auto max-h-[calc(100vh-330px)] min-h-[200px]">
          {!live.loaded ? (
            <Loading label="Waiting for table data" />
          ) : allRows.length === 0 ? (
            <Empty>No tables are being monitored. Enable a provider on the Providers page.</Empty>
          ) : (
            <table className="dt">
              <caption className="sr-only">Monitored blackjack tables</caption>
              <thead>
                <tr>
                  {COLUMNS.map((c) => (
                    <SortTh key={c.key} label={c.label} sortKey={c.key} current={sort.key} dir={sort.dir} onSort={onSort} align={c.align} title={c.title} />
                  ))}
                </tr>
              </thead>
              <tbody>
                {rows.map((r) => (
                  <TableRowView key={r.table_id} row={r} age={ages[r.table_id] ?? null} onOpen={open} />
                ))}
                {rows.length === 0 ? (
                  <tr>
                    <td colSpan={COLUMNS.length}>
                      <Empty>No tables match the current filters.</Empty>
                    </td>
                  </tr>
                ) : null}
              </tbody>
            </table>
          )}
        </div>
      </div>
    </div>
  );
}
