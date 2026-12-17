/**
 * Typed mirror of the Blackjack Radar REST / WebSocket contract (ARCHITECTURE.md).
 *
 * Field names match the backend exactly (snake_case). Fields that the contract
 * lists explicitly are required; fields that only exist in a specific backend
 * implementation detail (or that the contract does not pin down) are optional
 * and the UI renders "—" when they are missing rather than inventing values.
 */

// ---------------------------------------------------------------- enums / unions

export type Condition = "green" | "yellow" | "red" | "grey";
export type CountStatus = "valid" | "incomplete" | "invalid" | "unsupported";
export type ConnectionState = "connected" | "reconnecting" | "disconnected";
export type DataMode = "simulated" | "live" | "mixed" | "replay" | "none";

/** bjradar.core.rules.ShuffleMethod */
export type ShuffleMethod = "shoe" | "csm" | "every_round" | "unknown";
/** bjradar.core.rules.HoleCardRule */
export type HoleCardRule = "peek" | "enhc" | "enhc_obo";
/** bjradar.core.rules.SurrenderRule */
export type SurrenderRule = "none" | "late" | "early";
/** bjradar.core.rules.DoubleRule */
export type DoubleRule = "any2" | "9-11" | "10-11";

/** bjradar.core.events.GamePhase */
export type GamePhase =
  | "unknown"
  | "betting"
  | "dealing"
  | "player_turns"
  | "dealer_turn"
  | "settling"
  | "shuffling"
  | "paused"
  | "closed";

/** bjradar.core.events.CardRole */
export type CardRole = "initial" | "hit" | "double" | "split_draw" | "hole" | "dealer_draw" | "burn";

/** bjradar.core.events.EventSource */
export type EventSource = "structured" | "vision" | "simulated" | "replay" | "manual";

/** bjradar.core.counting SYSTEMS keys */
export type CountingSystemKey = "hilo" | "ko" | "hiopt1" | "hiopt2" | "omega2" | "zen" | "halves";
/** bjradar.core.counting.TrueCountRounding */
export type TrueCountRounding = "exact" | "truncate" | "floor" | "nearest" | "half";
/** bjradar.core.counting.DeckEstimation */
export type DeckEstimation = "exact" | "half_deck" | "full_deck";

/** bjradar.core.shoe.Issue */
export type CountIssue =
  | "mid_shoe_start"
  | "missed_cards"
  | "disconnect"
  | "sequence_gap"
  | "conflict"
  | "overflow"
  | "composition_impossible"
  | "unconfirmed_shuffle"
  | "unsupported_shuffle";

/** Rank keys of CountSnapshot.composition_remaining (bjradar.core.cards.INDEX_TO_RANK). */
export type CompositionRank = "A" | "2" | "3" | "4" | "5" | "6" | "7" | "8" | "9" | "T";

// ---------------------------------------------------------------- core models

/** bjradar.core.rules.TableRules */
export interface TableRules {
  decks: number;
  dealer_hits_soft17: boolean;
  /** 1.5 for 3:2, 1.2 for 6:5, 1.0 for 1:1 */
  blackjack_payout: number;
  double_on: DoubleRule;
  double_after_split: boolean;
  max_split_hands: number;
  resplit_aces: boolean;
  hit_split_aces: boolean;
  surrender: SurrenderRule;
  hole_card: HoleCardRule;
  insurance_offered: boolean;
  /** fraction (0..1) of the shoe dealt before the cut card, if known */
  penetration: number | null;
  shuffle_method: ShuffleMethod;
  rules_confirmed: boolean;
  variations: string[];
  unsupported_variations: string[];
}

/** bjradar.core.shoe.CountSnapshot.to_dict() */
export interface CountSnapshot {
  table_id: string;
  shoe_id: string;
  shoe_number: number;
  system: string;
  status: CountStatus;
  issues: string[];
  issue_text: string[];
  running_count: number;
  true_count: number | null;
  true_count_raw: number | null;
  true_count_std: number | null;
  cards_counted: number;
  cards_unseen: number;
  cards_missed: number;
  cards_removed: number;
  cards_remaining: number;
  decks_remaining: number;
  decks_estimate_reliable: boolean;
  penetration_pct: number;
  composition_remaining: Partial<Record<CompositionRank, number>> | null;
  composition_complete: boolean;
  /** probability (0..1) that the true count is within +/-0.5 of the actual value */
  confidence: number;
  flagged_cards: number;
  duplicates_suppressed: number;
  rounds_in_shoe: number;
  current_round: string | null;
  phase: string;
  connected: boolean;
  cut_card_seen: boolean;
  last_event_ts: number | null;
  last_received_ts: number | null;
  initial_cards: number;
}

/** bjradar.ev.advantage.AdvantageEstimate (fractions: 0.012 = +1.2%) */
export interface AdvantageEstimate {
  mean: number;
  lo: number;
  hi: number;
  base_edge: number;
  slope_per_tc: number;
  method: "analytic" | "monte_carlo";
  classification: Condition;
  reasons: string[];
  recommendable: boolean;
  blockers?: string[];
  true_count?: number | null;
  true_count_std?: number | null;
  model_se?: number;
  confidence?: number;
  break_even_tc?: number | null;
  system?: string;
  rules_label?: string;
}

export type BettingModel = "flat" | "ramp" | "kelly";

/** bjradar.betting.strategy.WagerSuggestion — always hypothetical. */
export interface WagerSuggestion {
  amount: number;
  units: number;
  model: BettingModel;
  blocked_reasons: string[];
  kelly_optimal: number;
  notes: string[];
  risk_of_ruin?: number | null;
  is_hypothetical?: boolean;
}

/** bjradar.betting.strategy.BettingConfig */
export interface BettingConfig {
  bankroll: number;
  base_unit: number;
  max_wager: number;
  max_session_loss: number | null;
  max_daily_loss: number | null;
  min_true_count: number;
  min_confidence: number;
  max_risk_of_ruin: number;
  spread: number;
  kelly_fraction: number;
  model: BettingModel;
  /** true count (as string key) -> units */
  ramp: Record<string, number>;
  variance_per_round?: number;
}

// ---------------------------------------------------------------- table rows

export interface TableSource {
  casino: string | null;
  url: string | null;
}

/** Row of GET /api/tables and payload of the `table_update` WebSocket message. */
export interface TableRow {
  table_id: string;
  physical_key: string;
  provider: string;
  provider_name: string;
  table_name: string;
  casino: string | null;
  url: string | null;
  is_simulated: boolean;
  min_bet: number | null;
  max_bet: number | null;
  currency: string;
  players: number | null;
  seats_total: number | null;
  seats_available: number | null;
  variant: string | null;
  rules: TableRules;
  rules_label: string;
  phase: GamePhase | string;
  shuffle_method: ShuffleMethod;
  shoe_status: string;
  connection: ConnectionState;
  /** epoch seconds (server clock) */
  last_update_ts: number | null;
  /** seconds since last update, as computed by the server when the row was produced */
  staleness_s: number | null;
  stale: boolean;
  latency_ms: number | null;
  count: CountSnapshot;
  advantage: AdvantageEstimate | null;
  wager: WagerSuggestion | null;
  condition: Condition;
  condition_reason: string;
  sources: TableSource[];
  /** additive: event source of the table ("structured" | "vision" | "simulated" | "replay" | "manual") */
  source?: string;
  /** additive: true when the row replays a recorded session (never live data) */
  is_replay?: boolean;
  /** additive (desktop watcher): recognition profile of a screen-region table */
  profile?: string | null;
  /** additive (desktop watcher): read with an uncalibrated profile -> grey, no recommendation, no alerts */
  uncalibrated?: boolean;
  /** additive (desktop watcher, digital-UI profiles): per-table self-calibration gate */
  self_calibration?: SelfCalibration | null;
}

/** Per table + profile self-calibration gate (bjradar.recognition.self_calibration.SelfCalibrationGate).
 *  "learning" behaves exactly like an uncalibrated table; nothing was tested on a real Pragmatic Play stream. */
export interface SelfCalibration {
  status: "learning" | "calibrated" | string;
  /** consecutive reconciled hands needed to unlock (BJR_SELF_CALIBRATION_HANDS, default 300) */
  required: number;
  /** current run of consecutive reconciled hands (reset by any mismatch) */
  streak: number;
  verified: number;
  mismatches: number;
  unverified: number;
  rounds: number;
  /** verified / (verified + mismatches); null before the first checked hand */
  accuracy: number | null;
  calibrated_since: number | null;
  last_result?: string | null;
  history?: { ts: number; kind: string; detail: string }[];
  tested_on_real_stream: false | boolean;
}

/** One point of ShoeTracker.history */
export interface HistoryPoint {
  ts: number;
  shoe_id: string;
  round_id: string | null;
  kind: "round_end" | "reconciled" | "new_shoe" | string;
  running_count: number;
  true_count: number | null;
  true_count_raw: number | null;
  decks_remaining: number;
  penetration_pct: number;
  status: CountStatus;
  confidence: number;
}

export type SlotState = "counted" | "unseen" | "missed";

/** bjradar.core.shoe.CardSlot.to_dict() */
export interface CardSlot {
  uid: string;
  shoe_id: string;
  round_id: string;
  seat: string;
  hand: number;
  position: number;
  state: SlotState;
  rank: string | null;
  confidence: number;
  role: CardRole | string;
  ts: number;
  flagged: boolean;
  tag: number;
}

/** bjradar.core.shoe.ShoeRecord.to_dict() */
export interface ShoeRecord {
  shoe_id: string;
  number: number;
  started_ts: number | null;
  confirmed_start: boolean;
  start_evidence: string[];
  ended_ts: number | null;
  rounds: number;
  cards_removed: number;
  cards_counted: number;
  penetration_pct: number;
  max_true_count: number | null;
  min_true_count: number | null;
  final_status: string | null;
}

/** bjradar.core.shoe.RecognitionIssue.to_dict() */
export interface RecognitionIssue {
  ts: number;
  kind: "missed" | "uncertain" | "conflict" | "duplicate" | "corrected" | "composition" | string;
  detail: string;
  uid: string | null;
  round_id: string | null;
}

export interface AdvantageCurvePoint {
  tc: number;
  ev: number;
  se: number;
}

/** Strategy chart codes (bjradar.sim.strategy.BasicStrategy.chart). */
export type StrategyCode = "H" | "S" | "P" | "Dh" | "Ds" | "Rh" | "Rs" | "Rp" | string;

export interface StrategyChart {
  rules: string;
  strategy_key: string;
  upcards: string[];
  hard: Record<string, StrategyCode[]>;
  soft: Record<string, StrategyCode[]>;
  pairs: Record<string, StrategyCode[]>;
  expected_return: number;
  legend: Record<string, string>;
  basis: string;
}

/** GET /api/tables/{id} */
export interface TableDetail extends TableRow {
  history: HistoryPoint[];
  cards: CardSlot[];
  shoes: ShoeRecord[];
  errors: RecognitionIssue[];
  advantage_curve: AdvantageCurvePoint[];
  strategy_chart: StrategyChart | null;
}

// ---------------------------------------------------------------- system

export interface Health {
  status: string;
  version: string;
  /** a value outside DataMode (newer backend) is treated as non-live */
  data_mode: DataMode | string;
  uptime_s: number;
}

export interface SystemStats {
  cpu_pct: number;
  ram_pct: number;
  process_rss_mb: number;
  process_cpu_pct?: number;
  cpu_count?: number;
  workers_active: number;
  worker_limit: number;
  tables_monitored: number;
  tables_queued?: number;
  tables_connected?: number;
  tables_merged?: number;
  events_per_s: number;
  events_total?: number;
  latency_ms_avg: number | null;
  latency_ms_p50?: number | null;
  latency_ms_p95: number | null;
  ws_clients: number;
  db_url_kind: string;
  persist_errors?: number;
  uptime_s?: number;
}

export type ProviderStatus = "active" | "disabled" | "error";

export interface ProviderInfo {
  key: string;
  name: string;
  enabled: boolean;
  simulated: boolean;
  status: ProviderStatus;
  blocker: string | null;
  tables: number;
  description: string;
  last_error?: string | null;
}

/** GET|PUT /api/settings */
export interface AppSettings {
  counting_system: CountingSystemKey | string;
  tc_rounding: TrueCountRounding;
  deck_estimation: DeckEstimation;
  worker_limit: number;
  stale_after_s: number;
  min_card_confidence: number;
  flag_card_confidence: number;
  shuffle_confirm_threshold: number;
}

// ---------------------------------------------------------------- alerts

export type AlertKind = "true_count" | "advantage" | "new_shoe" | "count_invalid" | "disconnect" | "test";
export type AlertSeverity = "info" | "warning" | "opportunity";

export interface Alert {
  id: string;
  ts: number;
  kind: AlertKind;
  table_id: string | null;
  table_name: string | null;
  severity: AlertSeverity;
  message: string;
  url: string | null;
  is_simulated: boolean;
  channels: string[];
  /** per-channel delivery result (present once dispatched) */
  delivery?: Record<string, boolean>;
}

/** Value types allowed in a schema-tolerant config object. */
export type ConfigPrimitive = string | number | boolean | null;

/** Alert kinds that can be switched on/off (``AlertConfig.kinds`` keys). */
export type ConfigurableAlertKind = Exclude<AlertKind, "test">;
export type AlertChannelKey = "browser" | "desktop" | "telegram";

/**
 * GET|PUT /api/alerts/config (bjradar.alerts.engine.AlertConfig plus the
 * read-only ``channel_status`` the backend adds). PUT merges the body into the
 * current config, so sending the full object back is safe; ``channel_status``
 * is ignored on PUT.
 */
export interface AlertConfig {
  enabled: boolean;
  /** fire a true_count alert when TC rises to >= this */
  true_count_threshold: number;
  /** hysteresis: re-arm once TC falls below threshold - rearm */
  true_count_rearm: number;
  /** fraction (0.005 = +0.5 %) */
  advantage_threshold: number;
  /** advantage alerts only for green (statistically significant) tables */
  require_green: boolean;
  cooldown_s: number;
  include_simulated: boolean;
  kinds: Partial<Record<ConfigurableAlertKind, boolean>> & Record<string, boolean>;
  channels: Partial<Record<AlertChannelKey, boolean>> & Record<string, boolean>;
  /** per channel: "ready" or a human-readable reason it cannot deliver (read-only) */
  channel_status?: Record<string, string>;
  /** any field a newer backend adds (rendered generically, sent back unchanged) */
  [extra: string]: unknown;
}

/** POST /api/alerts/test returns the dispatched test alert (with ``delivery``). */
export type AlertTestResult = Alert;

// ---------------------------------------------------------------- simulator

/** bjradar.sim.engine.SimConfig (request body subset). */
export interface SimConfig {
  rules: TableRules;
  penetration: number;
  rounds: number;
  seed: number | null;
  system: CountingSystemKey | string;
  /** TC floor (as JSON string key) -> units */
  bet_ramp: Record<string, number>;
  min_units: number;
  max_units: number;
  wong_out_below: number | null;
  use_deviations: boolean;
  insurance_at_tc: number | null;
  bankroll_units: number;
  other_players: number;
  rounds_per_hour: number;
  workers: number;
  tc_rounding: TrueCountRounding;
}

export interface TrueCountRow {
  tc: number;
  mean_tc?: number;
  rounds: number;
  freq: number;
  ev_per_unit: number;
  se: number;
  avg_bet_units?: number;
  net_units?: number;
}

/** bjradar.sim.engine.SimResult */
export interface SimResult {
  rounds: number;
  hands: number;
  rounds_with_bet?: number;
  shoes?: number;
  total_wagered: number;
  total_action?: number;
  net_units: number;
  roi: number;
  ev_per_round: number;
  sd_per_round: number;
  ci95_ev_per_round: [number, number];
  avg_bet_units?: number;
  max_drawdown_units: number;
  risk_of_ruin_analytic: number;
  risk_of_ruin_empirical: number | null;
  ror_horizon_rounds?: number;
  bankroll_units?: number;
  hourly_ev_units: number;
  hourly_sd_units: number;
  by_true_count: TrueCountRow[];
  bankroll_curve: number[];
  bankroll_curve_rounds?: number[];
  insurance_taken?: number;
  elapsed_s: number;
  hands_per_second: number;
  workers?: number;
  engine?: "numba" | "python";
  seed?: number | null;
  is_simulated?: boolean;
}

export interface PenetrationComparisonItem {
  penetration: number;
  result: SimResult;
}

export type SimRunStatus = "queued" | "running" | "done" | "error";

export type SimRunKind = "simulation" | "compare_penetration";

/** GET /api/sim/runs/{id} */
export interface SimRun {
  run_id: string;
  kind?: SimRunKind | string;
  status: SimRunStatus;
  /** 0..1 */
  progress: number;
  config: Partial<SimConfig> | null;
  result: SimResult | PenetrationComparisonItem[] | null;
  error: string | null;
  created_ts?: number;
  finished_ts?: number | null;
}

/** Headline numbers of a finished run (GET /api/sim/runs list entries). */
export interface SimRunSummaryStats {
  rounds?: number;
  ev_per_round?: number;
  sd_per_round?: number;
  roi?: number;
  hourly_ev_units?: number;
  risk_of_ruin_analytic?: number;
  elapsed_s?: number;
  hands_per_second?: number;
}

/** GET /api/sim/runs entry: like SimRun but with a compact ``summary`` instead of the full result. */
export interface SimRunListItem {
  run_id: string;
  kind?: SimRunKind | string;
  status: SimRunStatus;
  progress: number;
  config: Partial<SimConfig> | null;
  error: string | null;
  created_ts?: number;
  finished_ts?: number | null;
  summary: SimRunSummaryStats | (SimRunSummaryStats & { penetration: number })[] | null;
}

export interface SimRunAccepted {
  run_id: string;
}

// ---------------------------------------------------------------- paper betting

/** GET /api/paper/summary (bjradar.paper.ledger.PaperLedger.summary; hypothetical ledger). */
export interface PaperSummary {
  is_hypothetical: boolean;
  /** how outcomes are produced, e.g. "simulated outcome" */
  outcome_basis: string;
  enabled: boolean;
  bankroll_start: number;
  bankroll: number;
  /** settled bets */
  bets: number;
  open_bets: number;
  void_bets: number;
  total_wagered: number;
  net: number;
  roi: number;
  /** sum of the model's expected value of each settled bet */
  ev_total: number;
  realised_minus_ev: number;
  mean_net_per_bet: number;
  sd_per_bet: number;
  sd_total: number;
  ci95_mean_net_per_bet: [number, number] | null;
  ci95_net_total: [number, number] | null;
  max_drawdown: number;
  risk_of_ruin: number | null;
  risk_of_ruin_basis: string;
  session_pnl: number;
  daily_pnl: number;
}

export type PaperBetStatus = "open" | "settled" | "void";

/** GET /api/paper/bets entry (bjradar.paper.ledger.PaperBet), newest first. */
export interface PaperBet {
  id: string;
  ts: number;
  table_id: string;
  table_name: string;
  round_id: string;
  amount: number;
  units: number;
  true_count: number | null;
  advantage: number;
  expected_value: number;
  status: PaperBetStatus;
  outcome_net: number | null;
  settled_ts: number | null;
  outcome_basis: string;
  is_simulated: boolean;
  is_hypothetical?: boolean;
  /** free-form detail (void_reason, simulated hand summary, rules, ...) */
  detail?: Record<string, unknown>;
}

// ---------------------------------------------------------------- analytics

export interface TcBucket {
  tc: number;
  count?: number;
  freq: number;
}

export type AnalyticsVerdict = "worth_studying" | "unfavourable" | "insufficient_data";

export interface TablePaperStats {
  bets: number;
  wagered: number;
  ev_total: number;
  realised: number;
  outcome_basis: string;
  roi: number | null;
  estimated_roi: number | null;
}

/** GET /api/analytics/summary ``tables[]`` (bjradar.analytics.aggregates). */
export interface TableAnalytics {
  table_id: string;
  table_name: string | null;
  provider: string | null;
  casino?: string | null;
  is_simulated: boolean;
  rules_label: string;
  shuffle_method: string;
  shoes_observed: number;
  shoes_complete: number;
  avg_penetration_pct: number | null;
  avg_shoe_duration_s: number | null;
  rounds_observed: number;
  valid_rounds: number;
  tc_histogram: TcBucket[];
  /** fraction 0..1 of valid rounds with TC > 0 */
  freq_tc_positive: number | null;
  freq_positive_advantage: number | null;
  break_even_tc: number | null;
  observed_hours: number;
  hands_per_hour: number | null;
  shuffles_per_hour: number | null;
  cards_counted: number;
  cards_missed: number;
  cards_flagged: number;
  recognition_accuracy_proxy: number | null;
  paper?: TablePaperStats;
  verdict: AnalyticsVerdict | string;
  verdict_reasons: string[];
}

export interface AnalyticsOverall {
  tables: number;
  verdicts: Record<string, number>;
  rounds_observed: number;
  valid_rounds: number;
  freq_positive_advantage: number | null;
  observed_hours: number;
  cards_counted: number;
  cards_missed: number;
  recognition_accuracy_proxy: number | null;
  paper_ev_total: number;
  paper_realised: number;
}

export interface AnalyticsSummary {
  tables: TableAnalytics[];
  overall: AnalyticsOverall;
  /** "memory" or "database" */
  source?: string;
}

export type ExportKind = "shoes" | "cards" | "history" | "paper" | "alerts" | "tables";

/** GET /api/ev/models entry (bjradar.ev.advantage.AdvantageModel.calibration_status). */
export interface EvModelStatus {
  rules_key: string;
  rules_label: string;
  system: string;
  calibrated: boolean;
  rounds: number | null;
  base_edge: number;
  slope: number;
  penetration: number | null;
  created_ts: number | null;
  break_even_tc: number | null;
}

// ---------------------------------------------------------------- websocket

export type WsMessage =
  | { type: "snapshot"; tables: TableRow[] }
  | { type: "table_update"; table: TableRow }
  | { type: "alert"; alert: Alert }
  | { type: "system"; system: SystemStats };

// ------------------------------------------------------------------ desktop watcher (/api/desktop/*)

/** One monitor; regions are in its screen coordinates (physical px on Windows/Linux, points on macOS). */
export interface DesktopMonitor {
  index: number;
  left: number;
  top: number;
  width: number;
  height: number;
  primary: boolean;
  /** captured pixels per screen coordinate (2 on a Retina display); null until measured */
  pixel_scale: number | null;
}

/** FAKE screen windows (only with BJR_DESKTOP_FAKE=synthetic): where the synthetic tables are */
export interface DesktopFakeWindow {
  name: string;
  monitor: number;
  region: [number, number, number, number];
  fake: true;
  /** profile key the fake window is drawn for (e.g. "synthetic-demo", "pragmatic-blackjack-x") */
  profile_hint?: string;
}

export interface DesktopStatus {
  provider_enabled: boolean;
  /** capture possible now (enabled and monitors readable) */
  available: boolean;
  blocker: string | null;
  authorized: boolean;
  mss_installed: boolean;
  mss_version: string | null;
  /** "synthetic" when the dev/test fake screen is used (rows are SIMULATED) */
  fake: "synthetic" | null;
  simulated: boolean;
  capture_backend: string | null;
  monitors: DesktopMonitor[];
  monitor_error: string | null;
  fps: number;
  max_tables: number;
  recommended_max_tables: number;
  config_path: string;
  config_error: string | null;
  platform: string;
  coordinates: string;
  fake_windows?: DesktopFakeWindow[];
  tables_configured: number;
  tables_monitored: number;
  worker_limit: number;
}

export interface DesktopProfile {
  key: string;
  name: string;
  calibrated: boolean;
  notes?: string;
  builtin: boolean;
  has_templates?: boolean;
  rules_confirmed?: boolean;
  rules_label?: string;
  recommended_min_width?: number | null;
  path?: string;
  /** "manual" (calibrated flag in profile.json) | "earned_per_table" (self-calibrating digital UI reader) */
  calibration_mode?: string;
  /** the profile reads the game's digital UI (total badges / card icons) */
  digital_ui?: boolean;
  /** always false so far: no profile was tested on a real casino stream */
  tested_on_real_stream?: boolean;
  /** present when the profile directory could not be loaded */
  error?: string;
}

/** POST /api/desktop/snapshot */
export interface DesktopSnapshotRequest {
  monitor: number;
  /** 160..3840, default 1600 */
  max_width?: number;
  format?: "jpeg" | "png";
}

export interface DesktopSnapshot {
  monitor: number;
  monitor_width: number;
  monitor_height: number;
  image_width: number;
  image_height: number;
  /** screen coordinates per snapshot image pixel: screen = round(image_px * scale) */
  scale: number;
  /** captured pixels per screen coordinate (HiDPI) */
  pixel_scale: number;
  format: "jpeg" | "png";
  /** data URL */
  image: string;
  ts: number;
  simulated: boolean;
  fake_windows: DesktopFakeWindow[] | null;
}

/** One configured screen region (the PUT body items). */
export interface DesktopTableConfig {
  /** [A-Za-z0-9][A-Za-z0-9_-]{0,39} */
  id: string;
  name: string;
  monitor: number;
  /** x, y, w, h in the monitor's screen coordinates; at least 160x90 */
  region: [number, number, number, number];
  profile: string;
  enabled: boolean;
}

export interface DesktopTableRuntime {
  state: "idle" | "starting" | "running" | "stopped" | "disabled" | "error" | string;
  frames: number;
  blank_frames: number;
  /** captures identical to the previous one (a frozen picture: connection lost after a few seconds) */
  frozen_frames?: number;
  capture_errors: number;
  last_frame_ts: number | null;
  last_error: string | null;
  grab_ms: number | null;
  pipeline_ms: number | null;
  /** estimate from wall time: (grab + recognition) x fps, % of one core */
  cpu_pct_of_core: number | null;
  frame_size: [number, number] | null;
  profile_error: string | null;
}

export interface DesktopTableView extends DesktopTableConfig {
  /** id of the monitored table (TableRow.table_id), "desktop-<id>" */
  table_id: string;
  calibrated: boolean;
  profile_name: string;
  profile_error: string | null;
  rules_confirmed: boolean;
  monitoring: boolean;
  monitor_state: string | null;
  connection: ConnectionState | null;
  count_status: CountStatus | null;
  condition: Condition | null;
  is_simulated: boolean;
  runtime: DesktopTableRuntime;
  /** "manual" (profile.json calibrated flag) | "earned_per_table" (self-calibrating digital reader) */
  calibration_mode?: string;
  /** digital-UI profiles: the table's self-calibration gate (null for other profiles) */
  self_calibration?: SelfCalibration | null;
}

export interface DesktopTablesResponse {
  tables: DesktopTableView[];
  config_path: string;
  config_error?: string | null;
}

export interface DesktopTablesSaveResponse {
  tables: DesktopTableView[];
  warnings: string[];
  applied: { added: string[]; removed: string[]; restarted: string[]; renamed: string[] };
  config_path: string;
}

/** POST /api/desktop/tables/{id}/preview body: all optional; fields override the saved table (unsaved rectangle) */
export interface DesktopPreviewRequest {
  monitor?: number;
  region?: [number, number, number, number];
  profile?: string;
  name?: string;
  max_width?: number;
}

export interface DesktopDetection {
  /** x, y, w, h in frame pixels */
  bbox: [number, number, number, number];
  rank: string | null;
  confidence: number;
  face_up: boolean;
}

export interface DesktopPreview {
  table_id: string;
  name: string;
  profile: string;
  calibrated: boolean;
  monitor: number;
  region: [number, number, number, number];
  /** data URL with the profile regions and detections drawn */
  image: string;
  image_width: number;
  image_height: number;
  frame_width: number;
  frame_height: number;
  /** frame pixels per image pixel */
  image_scale: number;
  /** frame pixels per screen coordinate */
  pixel_scale: number;
  blank: boolean;
  detections: DesktopDetection[];
  cards_detected: number;
  grabbed_ts: number;
  simulated: boolean;
}
