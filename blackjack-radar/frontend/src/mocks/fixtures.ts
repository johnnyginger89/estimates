/**
 * Deterministic, contract-typed fixture data for tests and visual verification
 * ONLY (vitest + scripts/screenshots.py via scripts/dump-fixtures.ts).
 *
 * Nothing in the production app imports this module, so it is not part of the
 * built bundle. Counts are produced by actually dealing a shuffled shoe and
 * applying Hi-Lo, so running count, true count, composition and penetration
 * are mutually consistent.
 */
import type {
  AdvantageCurvePoint,
  AdvantageEstimate,
  Alert,
  AlertConfig,
  AnalyticsSummary,
  AppSettings,
  BettingConfig,
  CardSlot,
  CompositionRank,
  Condition,
  CountSnapshot,
  CountStatus,
  Health,
  HistoryPoint,
  PaperBet,
  PaperSummary,
  ProviderInfo,
  RecognitionIssue,
  ShoeRecord,
  SimConfig,
  SimResult,
  SimRun,
  SimRunListItem,
  SimRunSummaryStats,
  StrategyChart,
  SystemStats,
  TableAnalytics,
  TableDetail,
  TableRow,
  TableRules,
  WagerSuggestion,
  WsMessage,
} from "../api/types";

// ------------------------------------------------------------------ rng
export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function gauss(rng: () => number): number {
  const u = Math.max(rng(), 1e-12);
  const v = rng();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

// ------------------------------------------------------------------ cards
const RANKS = ["2", "3", "4", "5", "6", "7", "8", "9", "T", "J", "Q", "K", "A"] as const;
type Rank = (typeof RANKS)[number];
const HILO: Record<Rank, number> = { "2": 1, "3": 1, "4": 1, "5": 1, "6": 1, "7": 0, "8": 0, "9": 0, T: -1, J: -1, Q: -1, K: -1, A: -1 };
const COMP_KEY: Record<Rank, CompositionRank> = { "2": "2", "3": "3", "4": "4", "5": "5", "6": "6", "7": "7", "8": "8", "9": "9", T: "T", J: "T", Q: "T", K: "T", A: "A" };

function shuffledShoe(decks: number, rng: () => number): Rank[] {
  const shoe: Rank[] = [];
  for (let d = 0; d < decks; d++) for (let s = 0; s < 4; s++) shoe.push(...RANKS);
  for (let i = shoe.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [shoe[i], shoe[j]] = [shoe[j]!, shoe[i]!];
  }
  return shoe;
}

// ------------------------------------------------------------------ rules
export function makeRules(over: Partial<TableRules> = {}): TableRules {
  return {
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
    penetration: 0.8,
    shuffle_method: "shoe",
    rules_confirmed: true,
    variations: [],
    unsupported_variations: [],
    ...over,
  };
}

function rulesLabel(r: TableRules): string {
  const p = [`${r.decks}D`, r.dealer_hits_soft17 ? "H17" : "S17", r.blackjack_payout === 1.5 ? "3:2" : r.blackjack_payout === 1.2 ? "6:5" : "1:1"];
  if (r.double_after_split) p.push("DAS");
  if (r.double_on !== "any2") p.push(`D${r.double_on}`);
  if (r.surrender !== "none") p.push(r.surrender === "late" ? "LS" : "ES");
  if (r.hole_card === "enhc") p.push("ENHC");
  if (r.hole_card === "enhc_obo") p.push("ENHC-OBO");
  if (r.max_split_hands > 2) p.push(`SP${r.max_split_hands}`);
  return p.join(" ");
}

/** Analytic-style base edge approximation used only for fixtures. */
function baseEdge(r: TableRules): number {
  let e = -0.0045;
  if (r.dealer_hits_soft17) e -= 0.0022;
  if (r.blackjack_payout < 1.45) e -= 0.0139;
  if (r.hole_card !== "peek") e -= 0.0011;
  if (!r.double_after_split) e -= 0.0014;
  if (r.surrender === "late") e += 0.0007;
  if (r.decks <= 6) e += 0.0006;
  return e;
}
const SLOPE = 0.0051;

// ------------------------------------------------------------------ shoe dealing
interface DealtShoe {
  cards: CardSlot[];
  history: HistoryPoint[];
  rc: number;
  removed: number;
  removedByComp: Record<CompositionRank, number>;
  rounds: number;
  maxTc: number;
  minTc: number;
}

function dealShoe(opts: {
  tableId: string;
  shoeId: string;
  decks: number;
  penetration: number;
  seats: number;
  rng: () => number;
  startTs: number;
  roundSeconds: number;
  roundOffset: number;
}): DealtShoe {
  const { tableId, shoeId, decks, penetration, seats, rng, startTs, roundSeconds } = opts;
  const shoe = shuffledShoe(decks, rng);
  const total = decks * 52;
  const stopAt = Math.floor(total * penetration);
  const cards: CardSlot[] = [];
  const history: HistoryPoint[] = [];
  const removedByComp: Record<CompositionRank, number> = { A: 0, "2": 0, "3": 0, "4": 0, "5": 0, "6": 0, "7": 0, "8": 0, "9": 0, T: 0 };
  let rc = 0;
  let idx = 0;
  let round = 0;
  let maxTc = -99;
  let minTc = 99;
  const take = (seat: string, hand: number, position: number, role: string, roundId: string, ts: number) => {
    const rank = shoe[idx++]!;
    rc += HILO[rank];
    removedByComp[COMP_KEY[rank]]++;
    const conf = rng() < 0.012 ? 0.82 + rng() * 0.07 : 0.95 + rng() * 0.05;
    cards.push({
      uid: `${roundId}:${seat}:${hand}:${position}`,
      shoe_id: shoeId,
      round_id: roundId,
      seat,
      hand,
      position,
      state: "counted",
      rank,
      confidence: +conf.toFixed(3),
      role,
      ts,
      flagged: conf < 0.9,
      tag: HILO[rank],
    });
  };
  history.push({
    ts: startTs,
    shoe_id: shoeId,
    round_id: null,
    kind: "new_shoe",
    running_count: 0,
    true_count: 0,
    true_count_raw: 0,
    decks_remaining: decks,
    penetration_pct: 0,
    status: "valid",
    confidence: 1,
  });
  while (idx < stopAt - 20) {
    round++;
    const roundId = `r${opts.roundOffset + round}`;
    const ts0 = startTs + round * roundSeconds;
    const active = Math.max(2, seats - Math.floor(rng() * 3));
    // two initial cards per player, dealer up card
    for (let pos = 0; pos < 2; pos++) {
      for (let s = 1; s <= active; s++) take(String(s), 0, pos, "initial", roundId, ts0 + s * 0.4);
      if (pos === 0) take("dealer", 0, 0, "initial", roundId, ts0 + 3);
    }
    // player draws
    for (let s = 1; s <= active; s++) {
      const hits = rng() < 0.45 ? 0 : rng() < 0.75 ? 1 : 2;
      for (let h = 0; h < hits; h++) take(String(s), 0, 2 + h, rng() < 0.12 && h === 0 ? "double" : "hit", roundId, ts0 + 6 + s);
    }
    // dealer draws (ENHC: second card after players)
    const dealerDraws = 1 + (rng() < 0.55 ? 1 : 0) + (rng() < 0.2 ? 1 : 0);
    for (let d = 0; d < dealerDraws; d++) take("dealer", 0, 1 + d, "dealer_draw", roundId, ts0 + 14 + d);
    const remaining = total - idx;
    const decksRem = Math.max(remaining / 52, 0.25);
    const tc = rc / decksRem;
    maxTc = Math.max(maxTc, tc);
    minTc = Math.min(minTc, tc);
    history.push({
      ts: ts0 + 18,
      shoe_id: shoeId,
      round_id: roundId,
      kind: "round_end",
      running_count: rc,
      true_count: Math.floor(tc),
      true_count_raw: +tc.toFixed(3),
      decks_remaining: +decksRem.toFixed(3),
      penetration_pct: +((100 * idx) / total).toFixed(2),
      status: "valid",
      confidence: 0.99,
    });
  }
  void tableId;
  return { cards, history, rc, removed: idx, removedByComp, rounds: round, maxTc, minTc };
}

// ------------------------------------------------------------------ table spec
interface TableSpec {
  id: string;
  name: string;
  provider: string;
  providerName: string;
  casino: string | null;
  url: string | null;
  simulated: boolean;
  rules: TableRules;
  seed: number;
  /** fraction of the shoe dealt so far */
  pen: number;
  status: CountStatus;
  connection: TableRow["connection"];
  staleness: number;
  minBet: number;
  maxBet: number;
  seatsAvail: number;
  phase: string;
  currency: string;
  latency: number;
  missed?: number;
  /** desired current true count; the shoe seed is searched deterministically to approximate it */
  targetTc?: number;
}

const SPECS: TableSpec[] = [
  { id: "sim-1", targetTc: 2.8, name: "SIM Blackjack 1", provider: "simulated", providerName: "Simulator", casino: null, url: null, simulated: true, rules: makeRules(), seed: 11, pen: 0.71, status: "valid", connection: "connected", staleness: 0.4, minBet: 5, maxBet: 2500, seatsAvail: 3, phase: "betting", currency: "EUR", latency: 11.8 },
  { id: "sim-2", targetTc: 1.2, name: "SIM Blackjack 2", provider: "simulated", providerName: "Simulator", casino: null, url: null, simulated: true, rules: makeRules({ decks: 6, surrender: "late" }), seed: 23, pen: 0.55, status: "valid", connection: "connected", staleness: 1.2, minBet: 10, maxBet: 5000, seatsAvail: 1, phase: "betting", currency: "EUR", latency: 14.2 },
  { id: "sim-3", targetTc: -1.6, name: "SIM Blackjack 3", provider: "simulated", providerName: "Simulator", casino: null, url: null, simulated: true, rules: makeRules(), seed: 37, pen: 0.48, status: "valid", connection: "connected", staleness: 0.8, minBet: 25, maxBet: 5000, seatsAvail: 0, phase: "dealing", currency: "EUR", latency: 9.6 },
  { id: "sim-4", targetTc: 0.6, name: "SIM Speed BJ 4", provider: "simulated", providerName: "Simulator", casino: null, url: null, simulated: true, rules: makeRules(), seed: 41, pen: 0.36, status: "incomplete", connection: "connected", staleness: 0.3, minBet: 5, maxBet: 1000, seatsAvail: 4, phase: "dealer_turn", currency: "EUR", latency: 12.1 },
  { id: "sim-5", targetTc: 1.9, name: "SIM Blackjack 5", provider: "simulated", providerName: "Simulator", casino: null, url: null, simulated: true, rules: makeRules(), seed: 53, pen: 0.6, status: "invalid", connection: "connected", staleness: 2.1, minBet: 10, maxBet: 2000, seatsAvail: 2, phase: "settling", currency: "EUR", latency: 15.4, missed: 2 },
  { id: "sim-6", name: "SIM CSM Blackjack", provider: "simulated", providerName: "Simulator", casino: null, url: null, simulated: true, rules: makeRules({ shuffle_method: "csm", penetration: null }), seed: 61, pen: 0.02, status: "unsupported", connection: "connected", staleness: 0.6, minBet: 1, maxBet: 500, seatsAvail: 5, phase: "betting", currency: "EUR", latency: 10.3 },
  { id: "sim-7", targetTc: 0.4, name: "SIM Blackjack 7", provider: "simulated", providerName: "Simulator", casino: null, url: null, simulated: true, rules: makeRules(), seed: 71, pen: 0.52, status: "invalid", connection: "reconnecting", staleness: 41, minBet: 5, maxBet: 2500, seatsAvail: 2, phase: "unknown", currency: "EUR", latency: 0 },
  { id: "sim-8", targetTc: 2.2, name: "SIM 6:5 Party", provider: "simulated", providerName: "Simulator", casino: null, url: null, simulated: true, rules: makeRules({ decks: 6, blackjack_payout: 1.2, dealer_hits_soft17: true }), seed: 83, pen: 0.58, status: "valid", connection: "connected", staleness: 0.9, minBet: 1, maxBet: 500, seatsAvail: 6, phase: "player_turns", currency: "EUR", latency: 13.3 },
  { id: "sim-9", targetTc: 3.1, name: "SIM Blackjack VIP", provider: "simulated", providerName: "Simulator", casino: null, url: null, simulated: true, rules: makeRules({ rules_confirmed: false }), seed: 97, pen: 0.63, status: "valid", connection: "connected", staleness: 0.5, minBet: 100, maxBet: 10000, seatsAvail: 1, phase: "dealing", currency: "EUR", latency: 12.9 },
  { id: "sim-10", targetTc: 4.1, name: "SIM Blackjack 10", provider: "simulated", providerName: "Simulator", casino: null, url: null, simulated: true, rules: makeRules({ penetration: 0.85 }), seed: 101, pen: 0.78, status: "valid", connection: "connected", staleness: 0.2, minBet: 10, maxBet: 2500, seatsAvail: 2, phase: "betting", currency: "EUR", latency: 8.7 },
  { id: "vision-1", targetTc: 1.6, name: "SIM Vision Demo", provider: "vision_demo", providerName: "Vision (synthetic)", casino: null, url: null, simulated: true, rules: makeRules({ decks: 6 }), seed: 113, pen: 0.44, status: "valid", connection: "connected", staleness: 0.7, minBet: 5, maxBet: 1000, seatsAvail: 3, phase: "player_turns", currency: "EUR", latency: 48.2 },
  { id: "sim-12", targetTc: -0.7, name: "SIM Blackjack 12", provider: "simulated", providerName: "Simulator", casino: null, url: null, simulated: true, rules: makeRules(), seed: 127, pen: 0.27, status: "valid", connection: "connected", staleness: 1.5, minBet: 5, maxBet: 2500, seatsAvail: 0, phase: "dealing", currency: "EUR", latency: 11.1 },
];

// ------------------------------------------------------------------ advantage / wager
export const FIXTURE_BETTING: BettingConfig = {
  bankroll: 10000,
  base_unit: 10,
  max_wager: 500,
  max_session_loss: 1000,
  max_daily_loss: null,
  min_true_count: 1,
  min_confidence: 0.8,
  max_risk_of_ruin: 0.05,
  spread: 12,
  kelly_fraction: 0.5,
  model: "ramp",
  ramp: { "1": 1, "2": 2, "3": 4, "4": 6, "5": 8, "6": 12 },
  variance_per_round: 1.33,
};

function estimate(spec: TableSpec, c: CountSnapshot): AdvantageEstimate {
  const be = baseEdge(spec.rules);
  const tc = c.true_count_raw ?? 0;
  const tcStd = c.true_count_std ?? 0;
  const modelSe = 0.0011 + 0.0001 * Math.abs(tc);
  const mean = be + SLOPE * tc;
  const sd = Math.sqrt((SLOPE * tcStd) ** 2 + modelSe ** 2);
  const lo = mean - 1.96 * sd;
  const hi = mean + 1.96 * sd;
  const reasons: string[] = [];
  let cls: Condition;
  if (c.status !== "valid") {
    cls = "grey";
    reasons.push(c.status === "unsupported" ? "Counting not applicable (continuous shuffle)" : `Count ${c.status}: ${c.issue_text[0] ?? ""}`.trim());
  } else if (!spec.rules.rules_confirmed) {
    cls = "grey";
    reasons.push("Table rules not confirmed");
  } else if (spec.staleness > 10 || spec.connection !== "connected") {
    cls = "grey";
    reasons.push(spec.connection !== "connected" ? `Source ${spec.connection}` : "Data stale");
  } else if (lo > 0 && c.confidence >= 0.8) {
    cls = "green";
    reasons.push(`95% interval above zero at TC ${tc.toFixed(1)}`);
  } else if (mean > 0) {
    cls = "yellow";
    reasons.push(lo > 0 ? `Count confidence ${(c.confidence * 100).toFixed(0)}% below minimum 80%` : "Mean advantage positive but 95% interval includes zero");
  } else {
    cls = "red";
    reasons.push(`Estimated edge ${(mean * 100).toFixed(2)}% at TC ${tc.toFixed(1)}`);
  }
  return {
    mean: +mean.toFixed(5),
    lo: +lo.toFixed(5),
    hi: +hi.toFixed(5),
    base_edge: +be.toFixed(5),
    slope_per_tc: SLOPE,
    method: spec.id === "sim-1" || spec.id === "sim-10" ? "monte_carlo" : "analytic",
    classification: cls,
    reasons,
    recommendable: cls === "green" || cls === "yellow",
    blockers: cls === "grey" ? reasons : [],
    true_count: c.true_count,
    true_count_std: c.true_count_std,
    model_se: +modelSe.toFixed(5),
    confidence: c.confidence,
    break_even_tc: +(-be / SLOPE).toFixed(2),
    system: "hilo",
    rules_label: rulesLabel(spec.rules),
  };
}

function wager(spec: TableSpec, a: AdvantageEstimate, tc: number | null): WagerSuggestion {
  const blocked: string[] = [];
  if (a.classification === "grey") blocked.push(...a.reasons);
  else if (a.mean <= 0) blocked.push("Estimated advantage ≤ 0");
  if (tc !== null && tc < FIXTURE_BETTING.min_true_count && a.classification !== "grey") blocked.push(`True count ${tc.toFixed(1)} below minimum ${FIXTURE_BETTING.min_true_count}`);
  if (blocked.length) return { amount: 0, units: 0, model: "ramp", blocked_reasons: blocked, kelly_optimal: 0, notes: [], risk_of_ruin: null, is_hypothetical: true };
  const floor = Math.floor(tc ?? 0);
  let units = 1;
  for (const [k, u] of Object.entries(FIXTURE_BETTING.ramp)) if (floor >= Number(k)) units = Math.max(units, u);
  let amount = units * FIXTURE_BETTING.base_unit;
  const notes = [`Ramp at TC floor ${floor}: ${units} units`];
  if (amount < spec.minBet) {
    amount = spec.minBet;
    notes.push("Raised to table minimum");
  }
  const kelly = Math.max(0, (FIXTURE_BETTING.bankroll * a.mean) / 1.33) * FIXTURE_BETTING.kelly_fraction;
  return { amount, units: amount / FIXTURE_BETTING.base_unit, model: "ramp", blocked_reasons: [], kelly_optimal: +kelly.toFixed(2), notes, risk_of_ruin: 0.018, is_hypothetical: true };
}

const ISSUE_TEXT: Record<string, string> = {
  mid_shoe_start: "Monitoring started mid-shoe; waiting for a confirmed shuffle",
  missed_cards: "One or more exposed cards were not recognised",
  disconnect: "Connection lost; cards may have been missed",
  unsupported_shuffle: "Continuous shuffling / reshuffle every round: counting not applicable",
};

// ------------------------------------------------------------------ build
export interface FixtureSet {
  now: number;
  tables: TableRow[];
  details: Record<string, TableDetail>;
  health: Health;
  system: SystemStats;
  providers: ProviderInfo[];
  settings: AppSettings;
  betting: BettingConfig;
  alerts: Alert[];
  alertConfig: AlertConfig;
  analytics: AnalyticsSummary;
  paperSummary: PaperSummary;
  paperBets: PaperBet[];
  /** full run records (GET /api/sim/runs/{id}) */
  simRuns: SimRun[];
  /** list entries (GET /api/sim/runs) */
  simRunList: SimRunListItem[];
  wsFrames: WsMessage[];
}

function strategyChart(r: TableRules): StrategyChart {
  const ups = ["2", "3", "4", "5", "6", "7", "8", "9", "T", "A"];
  const row = (s: string) => s.split(" ");
  const hard: Record<string, string[]> = {};
  for (let t = 5; t <= 8; t++) hard[String(t)] = row("H H H H H H H H H H");
  hard["9"] = row("H Dh Dh Dh Dh H H H H H");
  hard["10"] = row("Dh Dh Dh Dh Dh Dh Dh Dh H H");
  hard["11"] = row("Dh Dh Dh Dh Dh Dh Dh Dh H H");
  hard["12"] = row("H H S S S H H H H H");
  for (let t = 13; t <= 16; t++) hard[String(t)] = row("S S S S S H H H H H");
  for (let t = 17; t <= 21; t++) hard[String(t)] = row("S S S S S S S S S S");
  const soft: Record<string, string[]> = {
    "A,2": row("H H H Dh Dh H H H H H"),
    "A,3": row("H H H Dh Dh H H H H H"),
    "A,4": row("H H Dh Dh Dh H H H H H"),
    "A,5": row("H H Dh Dh Dh H H H H H"),
    "A,6": row("H Dh Dh Dh Dh H H H H H"),
    "A,7": row("S Ds Ds Ds Ds S S H H H"),
    "A,8": row("S S S S S S S S S S"),
    "A,9": row("S S S S S S S S S S"),
  };
  const pairs: Record<string, string[]> = {
    "2,2": row("P P P P P P H H H H"),
    "3,3": row("P P P P P P H H H H"),
    "4,4": row("H H H P P H H H H H"),
    "5,5": row("Dh Dh Dh Dh Dh Dh Dh Dh H H"),
    "6,6": row("P P P P P H H H H H"),
    "7,7": row("P P P P P P H H H H"),
    "8,8": row("P P P P P P P P H H"),
    "9,9": row("P P P P P S P P S S"),
    "T,T": row("S S S S S S S S S S"),
    "A,A": row("P P P P P P P P P H"),
  };
  return {
    rules: rulesLabel(r),
    strategy_key: "f3c9a1d2e4b5a6c7",
    upcards: ups,
    hard,
    soft,
    pairs,
    expected_return: baseEdge(r),
    legend: {
      H: "Hit",
      S: "Stand",
      P: "Split",
      Dh: "Double if allowed, otherwise hit",
      Ds: "Double if allowed, otherwise stand",
      Rh: "Surrender if allowed, otherwise hit",
      Rs: "Surrender if allowed, otherwise stand",
      Rp: "Surrender if allowed, otherwise split",
    },
    basis: "infinite-deck expected values for the exact rule set",
  };
}

function curve(r: TableRules): AdvantageCurvePoint[] {
  const be = baseEdge(r);
  const out: AdvantageCurvePoint[] = [];
  for (let t = -5; t <= 10; t++) out.push({ tc: t, ev: +(be + SLOPE * t).toFixed(5), se: +(0.0006 + 0.00018 * Math.abs(t)).toFixed(5) });
  return out;
}

function buildTable(spec: TableSpec, now: number): { row: TableRow; detail: TableDetail } {
  const rng = mulberry32(spec.seed * 7919);
  const decks = spec.rules.decks;
  const seats = 7;
  const roundSeconds = 38;
  // two completed earlier shoes, then the current one
  const shoes: ShoeRecord[] = [];
  const history: HistoryPoint[] = [];
  let t0 = now - 3 * 3600;
  let roundOffset = 0;
  for (let n = 1; n <= 2; n++) {
    const s = dealShoe({ tableId: spec.id, shoeId: `${spec.id}-shoe-${n}`, decks, penetration: spec.rules.penetration ?? 0.75, seats, rng, startTs: t0, roundSeconds, roundOffset });
    history.push(...s.history);
    const end = t0 + (s.rounds + 1) * roundSeconds;
    shoes.push({
      shoe_id: `${spec.id}-shoe-${n}`,
      number: n,
      started_ts: t0,
      confirmed_start: n > 1 || spec.status !== "incomplete",
      start_evidence: n === 1 ? ["new_shoe_indicator"] : ["announcement", "new_shoe_indicator"],
      ended_ts: end,
      rounds: s.rounds,
      cards_removed: s.removed,
      cards_counted: s.removed,
      penetration_pct: +((100 * s.removed) / (decks * 52)).toFixed(2),
      max_true_count: +s.maxTc.toFixed(2),
      min_true_count: +s.minTc.toFixed(2),
      final_status: "valid",
    });
    t0 = end + 90;
    roundOffset += s.rounds;
  }
  // current shoe: search for a seed whose state at `pen` gives an interesting TC for the scenario
  const cur = dealShoe({ tableId: spec.id, shoeId: `${spec.id}-shoe-3`, decks, penetration: Math.max(spec.pen, 0.06) + 20 / (decks * 52), seats, rng, startTs: now - 60 - Math.max(1, Math.round((spec.pen * decks * 52) / 13)) * roundSeconds, roundSeconds, roundOffset });
  let status = spec.status;
  const issues: string[] = [];
  if (status === "incomplete") issues.push("mid_shoe_start");
  if (status === "invalid") issues.push(spec.connection === "connected" ? "missed_cards" : "disconnect");
  if (status === "unsupported") issues.push("unsupported_shuffle");
  // mark statuses in history for the current shoe
  const curHistory = cur.history.map((h, i) => ({
    ...h,
    status: status === "incomplete" ? ("incomplete" as const) : status === "invalid" && i > cur.history.length - 4 ? ("invalid" as const) : status === "unsupported" ? ("unsupported" as const) : h.status,
  }));
  history.push(...curHistory);
  const cards = cur.cards.slice();
  if (spec.missed) {
    for (let k = 0; k < spec.missed; k++) {
      const c = cards[cards.length - 3 - k * 4];
      if (c) {
        c.state = "missed";
        c.rank = null;
        c.tag = 0;
        c.confidence = 0.41;
        c.flagged = true;
      }
    }
  }
  // the dealer hole card of the round in progress is unseen
  const last = cards[cards.length - 1];
  if (last && status === "valid" && spec.phase === "player_turns") {
    cards.push({ ...last, uid: `${last.round_id}:dealer:0:1h`, seat: "dealer", position: 1, state: "unseen", rank: null, tag: 0, role: "hole", confidence: 1, flagged: false });
  }
  const total = decks * 52;
  const removed = cur.removed;
  const remaining = total - removed;
  const decksRem = Math.max(remaining / 52, 0.25);
  const unseen = cards.filter((c) => c.state === "unseen").length;
  const missed = cards.filter((c) => c.state === "missed").length;
  const flagged = cards.filter((c) => c.flagged && c.state === "counted").length;
  const rc = cards.reduce((a, c) => a + (c.state === "counted" ? c.tag : 0), 0);
  const tcRaw = rc / decksRem;
  const tcStd = Math.sqrt((unseen + missed) * 0.77 + flagged * 0.02) / decksRem;
  const conf = status === "valid" ? (tcStd < 1e-9 ? 1 : erf(0.5 / (tcStd * Math.SQRT2))) : 0;
  const comp: Record<CompositionRank, number> | null =
    status === "valid"
      ? (Object.fromEntries(
          (["A", "2", "3", "4", "5", "6", "7", "8", "9", "T"] as CompositionRank[]).map((r) => [r, (r === "T" ? 16 : 4) * decks - cur.removedByComp[r]]),
        ) as Record<CompositionRank, number>)
      : null;
  if (status === "unsupported") status = "unsupported";
  const count: CountSnapshot = {
    table_id: spec.id,
    shoe_id: `${spec.id}-shoe-3`,
    shoe_number: 3,
    system: "hilo",
    status,
    issues,
    issue_text: issues.map((i) => ISSUE_TEXT[i] ?? i),
    running_count: status === "unsupported" ? 0 : rc,
    true_count: status === "unsupported" ? null : Math.floor(tcRaw * 10) / 10,
    true_count_raw: status === "unsupported" ? null : +tcRaw.toFixed(3),
    true_count_std: status === "unsupported" ? null : +tcStd.toFixed(3),
    cards_counted: cards.filter((c) => c.state === "counted").length,
    cards_unseen: unseen,
    cards_missed: missed,
    cards_removed: removed,
    cards_remaining: remaining,
    decks_remaining: +decksRem.toFixed(3),
    decks_estimate_reliable: status !== "incomplete",
    penetration_pct: status === "unsupported" ? 0 : +((100 * removed) / total).toFixed(2),
    composition_remaining: comp,
    composition_complete: comp !== null && unseen === 0 && missed === 0,
    confidence: +conf.toFixed(4),
    flagged_cards: flagged,
    duplicates_suppressed: Math.floor(rng() * 3),
    rounds_in_shoe: cur.rounds,
    current_round: cards[cards.length - 1]?.round_id ?? null,
    phase: spec.phase,
    connected: spec.connection === "connected",
    cut_card_seen: removed / total > (spec.rules.penetration ?? 1),
    last_event_ts: now - spec.staleness,
    last_received_ts: now - spec.staleness,
    initial_cards: total,
  };
  const adv = estimate(spec, count);
  const w = wager(spec, adv, count.true_count);
  shoes.push({
    shoe_id: `${spec.id}-shoe-3`,
    number: 3,
    started_ts: cur.history[0]?.ts ?? now,
    confirmed_start: status !== "incomplete",
    start_evidence: status === "incomplete" ? [] : ["announcement", "new_shoe_indicator"],
    ended_ts: null,
    rounds: cur.rounds,
    cards_removed: removed,
    cards_counted: count.cards_counted,
    penetration_pct: count.penetration_pct,
    max_true_count: +cur.maxTc.toFixed(2),
    min_true_count: +cur.minTc.toFixed(2),
    final_status: null,
  });
  const errors: RecognitionIssue[] = [];
  for (const c of cards.filter((x) => x.flagged)) {
    errors.push({
      ts: c.ts,
      kind: c.state === "missed" ? "missed" : "uncertain",
      detail: c.state === "missed" ? `Card ${c.uid} exposed but not recognised (confidence ${c.confidence.toFixed(2)})` : `Card ${c.uid} recognised as ${c.rank} with low confidence ${c.confidence.toFixed(2)}`,
      uid: c.uid,
      round_id: c.round_id,
    });
  }
  if (count.duplicates_suppressed) errors.push({ ts: now - 400, kind: "duplicate", detail: "Duplicate observation of the same physical card suppressed", uid: null, round_id: null });

  const condition = adv.classification;
  const reason = adv.reasons.join("; ");
  const row: TableRow = {
    table_id: spec.id,
    physical_key: `${spec.provider}:${spec.id}`,
    provider: spec.provider,
    provider_name: spec.providerName,
    table_name: spec.name,
    casino: spec.casino,
    url: spec.url,
    is_simulated: spec.simulated,
    min_bet: spec.minBet,
    max_bet: spec.maxBet,
    currency: spec.currency,
    players: 7 - spec.seatsAvail,
    seats_total: 7,
    seats_available: spec.seatsAvail,
    variant: spec.rules.shuffle_method === "csm" ? "CSM" : "Classic",
    rules: spec.rules,
    rules_label: rulesLabel(spec.rules),
    phase: spec.phase,
    shuffle_method: spec.rules.shuffle_method,
    shoe_status: status === "unsupported" ? "unsupported" : "in_progress",
    connection: spec.connection,
    last_update_ts: now - spec.staleness,
    staleness_s: spec.staleness,
    stale: spec.staleness > 10,
    latency_ms: spec.connection === "connected" ? spec.latency : null,
    count,
    advantage: adv,
    wager: w,
    condition,
    condition_reason: reason,
    sources: [{ casino: spec.casino, url: spec.url }],
  };
  const detail: TableDetail = {
    ...row,
    history,
    cards: cards.slice(-600),
    shoes,
    errors,
    advantage_curve: curve(spec.rules),
    strategy_chart: status === "unsupported" ? null : strategyChart(spec.rules),
  };
  return { row, detail };
}

/** Abramowitz-Stegun erf approximation (max error 1.5e-7). */
export function erf(x: number): number {
  const s = Math.sign(x);
  const a = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * a);
  const y = 1 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-a * a);
  return s * y;
}

function simResult(rng: () => number, cfg: Pick<SimConfig, "rounds" | "bankroll_units" | "penetration">, evPerRound = 0.0242): SimResult {
  const rounds = cfg.rounds;
  const sd = 3.41;
  const pts = 400;
  const curveVals: number[] = [];
  const curveRounds: number[] = [];
  let b = cfg.bankroll_units;
  let peak = b;
  let maxDd = 0;
  const step = rounds / pts;
  for (let i = 0; i <= pts; i++) {
    curveVals.push(+b.toFixed(2));
    curveRounds.push(Math.round(i * step));
    b += evPerRound * step + gauss(rng) * sd * Math.sqrt(step);
    peak = Math.max(peak, b);
    maxDd = Math.max(maxDd, peak - b);
  }
  const se = sd / Math.sqrt(rounds);
  const byTc = [];
  for (let tc = -6; tc <= 8; tc++) {
    const freq = Math.exp(-(tc * tc) / (2 * 1.9 * 1.9)) / (1.9 * Math.sqrt(2 * Math.PI));
    const ev = -0.0055 + 0.0051 * tc;
    const n = Math.round(rounds * freq);
    const bet = tc < 1 ? 1 : tc < 2 ? 1 : tc < 3 ? 2 : tc < 4 ? 4 : tc < 5 ? 6 : 8;
    byTc.push({ tc, mean_tc: tc + 0.42, rounds: n, freq: +freq.toFixed(5), ev_per_unit: +ev.toFixed(5), se: +(1.15 / Math.sqrt(Math.max(n, 1))).toFixed(5), avg_bet_units: bet, net_units: +(n * ev * bet).toFixed(1) });
  }
  const avgBet = 1.74;
  return {
    rounds,
    hands: Math.round(rounds * 1.026),
    rounds_with_bet: rounds,
    shoes: Math.round(rounds / 48),
    total_wagered: +(rounds * avgBet).toFixed(0),
    total_action: +(rounds * avgBet * 1.12).toFixed(0),
    net_units: +(curveVals[curveVals.length - 1]! - cfg.bankroll_units).toFixed(1),
    roi: +(evPerRound / avgBet).toFixed(5),
    ev_per_round: evPerRound,
    sd_per_round: sd,
    ci95_ev_per_round: [+(evPerRound - 1.96 * se).toFixed(5), +(evPerRound + 1.96 * se).toFixed(5)],
    avg_bet_units: avgBet,
    max_drawdown_units: +maxDd.toFixed(1),
    risk_of_ruin_analytic: +Math.min(1, Math.exp((-2 * evPerRound * cfg.bankroll_units) / (sd * sd))).toFixed(5),
    risk_of_ruin_empirical: 0.0135,
    ror_horizon_rounds: 500000,
    bankroll_units: cfg.bankroll_units,
    hourly_ev_units: +(evPerRound * 80).toFixed(3),
    hourly_sd_units: +(sd * Math.sqrt(80)).toFixed(2),
    by_true_count: byTc,
    bankroll_curve: curveVals,
    bankroll_curve_rounds: curveRounds,
    insurance_taken: Math.round(rounds * 0.0061),
    elapsed_s: 14.8,
    hands_per_second: Math.round((rounds * 1.026) / 14.8),
    workers: 4,
    engine: "numba",
    seed: 42,
    is_simulated: true,
  };
}

export function buildFixtures(nowSec: number = Date.now() / 1000): FixtureSet {
  const now = Math.floor(nowSec * 10) / 10;
  const built = SPECS.map((s) => {
    let best = buildTable(s, now);
    if (s.targetTc === undefined) return best;
    let bestErr = Math.abs((best.row.count.true_count_raw ?? 0) - s.targetTc);
    for (let k = 1; k < 400 && bestErr > 0.25; k++) {
      const cand = buildTable({ ...s, seed: s.seed + k * 1009 }, now);
      const err = Math.abs((cand.row.count.true_count_raw ?? 0) - s.targetTc);
      if (err < bestErr) {
        best = cand;
        bestErr = err;
      }
    }
    return best;
  });
  const tables = built.map((b) => b.row);
  const details: Record<string, TableDetail> = {};
  for (const b of built) details[b.row.table_id] = b.detail;
  const rng = mulberry32(2026);

  const health: Health = { status: "ok", version: "0.1.0", data_mode: "simulated", uptime_s: 3 * 3600 + 742 };
  const system: SystemStats = {
    cpu_pct: 23.4,
    ram_pct: 41.2,
    process_rss_mb: 312.6,
    workers_active: tables.length,
    worker_limit: 16,
    tables_monitored: tables.length,
    events_per_s: 46.3,
    latency_ms_avg: 14.1,
    latency_ms_p95: 41.7,
    ws_clients: 1,
    db_url_kind: "sqlite",
  };
  const providers: ProviderInfo[] = [
    { key: "simulated", name: "Simulator", enabled: true, simulated: true, status: "active", blocker: null, tables: 10, description: "Built-in blackjack game simulator producing a real shuffled shoe per table. All data is synthetic and labelled SIMULATED." },
    { key: "vision_demo", name: "Vision (synthetic)", enabled: true, simulated: true, status: "active", blocker: null, tables: 1, description: "Computer-vision pipeline running on synthetically rendered table frames to exercise recognition end-to-end." },
    { key: "replay", name: "Replay", enabled: true, simulated: false, status: "active", blocker: null, tables: 0, description: "Replays recorded JSONL event sessions for offline analysis." },
    { key: "structured_feed", name: "Structured feed", enabled: false, simulated: false, status: "disabled", blocker: "No authorised feed configured. Set BJR_FEED_URL and a field mapping to enable.", tables: 0, description: "Generic adapter for an authorised JSON WebSocket/HTTP table feed." },
    { key: "screen", name: "Screen / vision", enabled: false, simulated: false, status: "disabled", blocker: "Disabled until a permitted page URL is configured and the authorisation acknowledgement is set. Never logs in or clicks wagering controls.", tables: 0, description: "Computer vision on a page the user is authorised to view." },
    { key: "pragmatic", name: "Pragmatic Play Live", enabled: false, simulated: false, status: "disabled", blocker: "No authorised data feed available. Pragmatic Play does not offer a public table-state API; scraping would require circumventing operator authentication and anti-bot protections, which this software refuses to do.", tables: 0, description: "Pragmatic Play live dealer blackjack." },
    { key: "evolution", name: "Evolution", enabled: false, simulated: false, status: "disabled", blocker: "No authorised data feed available. Evolution game state is only exposed to logged-in casino sessions; access requires a licensed partner agreement.", tables: 0, description: "Evolution live dealer blackjack." },
    { key: "playtech", name: "Playtech Live", enabled: false, simulated: false, status: "disabled", blocker: "No authorised data feed available. No public API; integration requires an operator/partner agreement.", tables: 0, description: "Playtech live dealer blackjack." },
  ];
  const settings: AppSettings = {
    counting_system: "hilo",
    tc_rounding: "exact",
    deck_estimation: "exact",
    worker_limit: 16,
    stale_after_s: 10,
    min_card_confidence: 0.6,
    flag_card_confidence: 0.9,
    shuffle_confirm_threshold: 0.95,
  };
  const alertConfig: AlertConfig = {
    enabled: true,
    true_count_threshold: 2,
    true_count_rearm: 0.5,
    advantage_threshold: 0.005,
    require_green: true,
    cooldown_s: 300,
    include_simulated: true,
    kinds: { true_count: true, advantage: true, new_shoe: true, count_invalid: true, disconnect: true },
    channels: { browser: true, desktop: false, telegram: false },
    channel_status: {
      browser: "ready",
      desktop: "unavailable: notify-send not found on the server host",
      telegram: "not configured (bot token / chat id not set on the server)",
    },
  };
  const alertSpecs: [string, Alert["kind"], Alert["severity"], string][] = [
    ["sim-10", "advantage", "opportunity", "Estimated advantage +1.6% (95% +0.9…+2.3%) at TC +4.1"],
    ["sim-1", "true_count", "opportunity", "True count reached +2.0"],
    ["sim-7", "disconnect", "warning", "Source disconnected; count invalidated"],
    ["sim-5", "count_invalid", "warning", "Count invalidated: one or more exposed cards were not recognised"],
    ["sim-2", "new_shoe", "info", "New shoe confirmed (announcement + shoe id change)"],
    ["sim-3", "new_shoe", "info", "New shoe confirmed"],
    ["sim-1", "advantage", "opportunity", "Estimated advantage +0.7% at TC +2.6"],
    ["sim-12", "new_shoe", "info", "New shoe confirmed"],
    [" ", "test", "info", "Test alert"],
  ];
  const alerts: Alert[] = alertSpecs.map(([tid, kind, severity, message], i) => {
    const t = tables.find((x) => x.table_id === tid);
    return {
      id: `al-${1000 + i}`,
      ts: now - 25 - i * 173,
      kind,
      table_id: t ? t.table_id : null,
      table_name: t ? t.table_name : null,
      severity,
      message,
      url: null,
      is_simulated: t ? t.is_simulated : false,
      channels: ["browser"],
      delivery: { browser: true },
    };
  });

  const analyticsTables: TableAnalytics[] = tables.map((t, i) => {
    const r = mulberry32(i + 5);
    const unsupported = t.count.status === "unsupported";
    const validRounds = unsupported ? 0 : 180 + Math.floor(r() * 420);
    const roundsObserved = validRounds + 10 + Math.floor(r() * 40);
    const sigma = 1.7 + r() * 0.5;
    const hist: { tc: number; count: number; freq: number }[] = [];
    if (!unsupported) {
      const w: number[] = [];
      for (let tc = -6; tc <= 6; tc++) w.push(Math.exp(-(tc * tc) / (2 * sigma ** 2)));
      const sw = w.reduce((a, b) => a + b, 0);
      for (let k = 0; k < w.length; k++) {
        const count = Math.round((w[k]! / sw) * validRounds);
        hist.push({ tc: k - 6, count, freq: 0 });
      }
      const tot = hist.reduce((a, h) => a + h.count, 0) || 1;
      for (const h of hist) h.freq = +(h.count / tot).toFixed(4);
    }
    const pen = unsupported ? null : 100 * (t.rules.penetration ?? 0.75) - 3 + r() * 4;
    const baseEdge = t.advantage?.base_edge ?? -0.005;
    const fpa = unsupported ? null : Math.max(0, 0.22 + baseEdge * 20 + r() * 0.05);
    const hours = unsupported ? 0.4 : 2.5 + r() * 3;
    const counted = unsupported ? 0 : Math.round(validRounds * 5.4);
    const flagged = t.provider === "vision_demo" ? Math.round(counted * 0.004) : 0;
    const missed = t.provider === "vision_demo" ? Math.round(counted * 0.002) : 0;
    const reasons: string[] = [];
    let verdict: TableAnalytics["verdict"];
    if (unsupported) {
      verdict = "unfavourable";
      reasons.push("Continuous shuffling machine: counting has no effect");
    } else if (t.rules.blackjack_payout < 1.45) {
      verdict = "unfavourable";
      reasons.push("6:5 blackjack payout: base edge too negative for the observed penetration");
    } else if (validRounds < 300) {
      verdict = "insufficient_data";
      reasons.push(`Need >= 300 valid rounds and >= 3 complete shoes (have ${validRounds})`);
    } else if (pen !== null && pen >= 76 && fpa !== null && fpa > 0.12) {
      verdict = "worth_studying";
      reasons.push(`Deep penetration (${pen.toFixed(0)}%) and ${(fpa * 100).toFixed(0)}% of rounds with positive estimated advantage`);
    } else {
      verdict = "unfavourable";
      reasons.push("Positive-advantage rounds too rare at this penetration");
    }
    const bets = unsupported ? 0 : Math.floor(r() * 20);
    return {
      table_id: t.table_id,
      table_name: t.table_name,
      provider: t.provider,
      casino: t.casino,
      is_simulated: t.is_simulated,
      rules_label: t.rules_label,
      shuffle_method: t.shuffle_method,
      shoes_observed: unsupported ? 0 : 3 + Math.floor(r() * 6),
      shoes_complete: unsupported ? 0 : 2 + Math.floor(r() * 4),
      avg_penetration_pct: pen === null ? null : +pen.toFixed(1),
      avg_shoe_duration_s: unsupported ? null : 2400 + r() * 900,
      rounds_observed: roundsObserved,
      valid_rounds: validRounds,
      tc_histogram: hist,
      freq_tc_positive: unsupported ? null : +(0.38 + r() * 0.06).toFixed(3),
      freq_positive_advantage: fpa === null ? null : +fpa.toFixed(3),
      break_even_tc: t.advantage?.break_even_tc ?? null,
      observed_hours: +hours.toFixed(2),
      hands_per_hour: unsupported ? null : +(roundsObserved / hours).toFixed(1),
      shuffles_per_hour: unsupported ? null : +(1.2 + r() * 0.4).toFixed(2),
      cards_counted: counted,
      cards_missed: missed,
      cards_flagged: flagged,
      recognition_accuracy_proxy: counted + missed ? +((counted - flagged) / (counted + missed)).toFixed(4) : null,
      paper: { bets, wagered: bets * 30, ev_total: +(bets * 0.4).toFixed(2), realised: +(bets * (r() - 0.4) * 12).toFixed(2), outcome_basis: "simulated outcome", roi: null, estimated_roi: null },
      verdict,
      verdict_reasons: reasons,
    };
  });
  const verdicts: Record<string, number> = {};
  for (const a of analyticsTables) verdicts[a.verdict] = (verdicts[a.verdict] ?? 0) + 1;
  const sumOf = (f: (a: TableAnalytics) => number) => analyticsTables.reduce((acc, a) => acc + f(a), 0);
  const validTotal = sumOf((a) => a.valid_rounds);
  const counted = sumOf((a) => a.cards_counted);
  const missedTotal = sumOf((a) => a.cards_missed);
  const analytics: AnalyticsSummary = {
    tables: analyticsTables,
    overall: {
      tables: analyticsTables.length,
      verdicts,
      rounds_observed: sumOf((a) => a.rounds_observed),
      valid_rounds: validTotal,
      freq_positive_advantage: validTotal ? +(sumOf((a) => (a.freq_positive_advantage ?? 0) * a.valid_rounds) / validTotal).toFixed(4) : null,
      observed_hours: +sumOf((a) => a.observed_hours).toFixed(2),
      cards_counted: counted,
      cards_missed: missedTotal,
      recognition_accuracy_proxy: counted + missedTotal ? +((counted - sumOf((a) => a.cards_flagged)) / (counted + missedTotal)).toFixed(4) : null,
      paper_ev_total: +sumOf((a) => a.paper?.ev_total ?? 0).toFixed(2),
      paper_realised: +sumOf((a) => a.paper?.realised ?? 0).toFixed(2),
    },
    source: "database",
  };

  // paper ledger (newest first, like GET /api/paper/bets); outcomes simulated like the backend's
  const paperBets: PaperBet[] = [];
  const bankStart = 10000;
  let bank = bankStart;
  let peak = 0;
  let cum = 0;
  let maxDd = 0;
  let wagered = 0;
  let evSum = 0;
  const nets: number[] = [];
  for (let i = 0; i < 64; i++) {
    const t = tables[[0, 9, 1, 10, 0, 9][i % 6]!]!;
    const tc = 1 + Math.floor(rng() * 5) + rng();
    const adv = -0.005 + 0.0051 * tc;
    const units = tc < 2 ? 1 : tc < 3 ? 2 : tc < 4 ? 4 : tc < 5 ? 6 : 8;
    const amount = units * 10;
    const ts = now - 3 * 3600 + (i + 1) * 160;
    const open = i === 63;
    const isVoid = i === 40;
    const u = rng();
    const net = u < 0.045 ? amount * 1.5 : u < 0.47 ? amount * (rng() < 0.1 ? 2 : 1) : u < 0.555 ? 0 : -amount * (rng() < 0.08 ? 2 : 1);
    const ev = +(amount * adv).toFixed(4);
    if (!open && !isVoid) {
      bank += net;
      cum += net;
      wagered += amount;
      evSum += ev;
      nets.push(net);
      peak = Math.max(peak, cum);
      maxDd = Math.max(maxDd, peak - cum);
    }
    paperBets.unshift({
      id: `pb-${(i + 1).toString().padStart(4, "0")}`,
      ts,
      table_id: t.table_id,
      table_name: t.table_name,
      round_id: `${t.table_id}-R${120 + i}`,
      amount,
      units,
      true_count: +tc.toFixed(1),
      advantage: +adv.toFixed(4),
      expected_value: ev,
      status: open ? "open" : isVoid ? "void" : "settled",
      outcome_net: open || isVoid ? null : net,
      settled_ts: open || isVoid ? null : ts + 20,
      outcome_basis: "simulated outcome",
      is_simulated: t.is_simulated,
      is_hypothetical: true,
      detail: isVoid ? { void_reason: "monitor restarted before settlement" } : {},
    });
  }
  const n = nets.length;
  const mean = n ? (bank - bankStart) / n : 0;
  const sd = n > 1 ? Math.sqrt(nets.reduce((a, x) => a + (x - mean) ** 2, 0) / (n - 1)) : 0;
  const half = n > 1 ? (1.96 * sd) / Math.sqrt(n) : null;
  const paperSummary: PaperSummary = {
    is_hypothetical: true,
    outcome_basis: "simulated outcome",
    enabled: true,
    bankroll_start: bankStart,
    bankroll: bank,
    bets: n,
    open_bets: 1,
    void_bets: 1,
    total_wagered: wagered,
    net: bank - bankStart,
    roi: wagered ? (bank - bankStart) / wagered : 0,
    ev_total: +evSum.toFixed(2),
    realised_minus_ev: +(bank - bankStart - evSum).toFixed(2),
    mean_net_per_bet: +mean.toFixed(4),
    sd_per_bet: +sd.toFixed(4),
    sd_total: +(sd * Math.sqrt(n)).toFixed(2),
    ci95_mean_net_per_bet: half === null ? null : [+(mean - half).toFixed(4), +(mean + half).toFixed(4)],
    ci95_net_total: half === null ? null : [+(n * (mean - half)).toFixed(2), +(n * (mean + half)).toFixed(2)],
    max_drawdown: maxDd,
    risk_of_ruin: 0.021,
    risk_of_ruin_basis: "diffusion approximation: model EV per bet, observed SD",
    session_pnl: bank - bankStart,
    daily_pnl: bank - bankStart,
  };

  const simCfg: SimConfig = {
    rules: makeRules({ penetration: null }),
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
  const cmpPens = [0.6, 0.65, 0.7, 0.75, 0.8, 0.85];
  const simRuns: SimRun[] = [
    {
      run_id: "run-0002",
      status: "done",
      progress: 1,
      kind: "compare_penetration",
      config: simCfg,
      result: cmpPens.map((p) => ({ penetration: p, result: simResult(rng, { ...simCfg, rounds: 1_000_000, penetration: p }, -0.002 + 0.06 * (p - 0.55) ** 1.6) })),
      error: null,
      created_ts: now - 900,
      finished_ts: now - 840,
    },
    { run_id: "run-0001", status: "done", progress: 1, kind: "simulation", config: simCfg, result: simResult(rng, simCfg), error: null, created_ts: now - 1800, finished_ts: now - 1760 },
  ];
  const summarise = (r: SimResult): SimRunSummaryStats => ({
    rounds: r.rounds,
    ev_per_round: r.ev_per_round,
    sd_per_round: r.sd_per_round,
    roi: r.roi,
    hourly_ev_units: r.hourly_ev_units,
    risk_of_ruin_analytic: r.risk_of_ruin_analytic,
    elapsed_s: r.elapsed_s,
    hands_per_second: r.hands_per_second,
  });
  const simRunList: SimRunListItem[] = simRuns.map(({ result, ...rest }) => ({
    ...rest,
    error: rest.error,
    summary: Array.isArray(result) ? result.map((x) => ({ penetration: x.penetration, ...summarise(x.result) })) : result ? summarise(result) : null,
  }));

  // a short stream of websocket frames replayed by the screenshot harness
  const wsFrames: WsMessage[] = [{ type: "snapshot", tables }];
  const live = tables.map((t) => structuredClone(t));
  for (let k = 0; k < 40; k++) {
    const connected = live.filter((x) => x.connection === "connected");
    const t = connected[Math.floor(rng() * connected.length)]!;
    if (t.count.status === "valid") {
      const delta = [1, 0, -1, 1, -1, 0, 1][Math.floor(rng() * 7)]!;
      t.count.running_count += delta;
      t.count.cards_removed += 1;
      t.count.cards_remaining -= 1;
      t.count.cards_counted += 1;
      t.count.decks_remaining = +(t.count.cards_remaining / 52).toFixed(3);
      t.count.penetration_pct = +((100 * t.count.cards_removed) / t.count.initial_cards).toFixed(2);
      const raw = t.count.running_count / t.count.decks_remaining;
      t.count.true_count_raw = +raw.toFixed(3);
      t.count.true_count = Math.floor(raw * 10) / 10;
    }
    t.staleness_s = 0.1;
    t.last_update_ts = now + k;
    wsFrames.push({ type: "table_update", table: structuredClone(t) });
    if (k % 3 === 0) wsFrames.push({ type: "system", system: { ...system, cpu_pct: +(20 + rng() * 10).toFixed(1), events_per_s: +(40 + rng() * 12).toFixed(1) } });
  }

  return {
    now,
    tables,
    details,
    health,
    system,
    providers,
    settings,
    betting: FIXTURE_BETTING,
    alerts,
    alertConfig,
    analytics,
    paperSummary,
    paperBets,
    simRuns,
    simRunList,
    wsFrames,
  };
}
