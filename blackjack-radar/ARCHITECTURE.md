# Blackjack Radar — Architecture & Interface Contract

This document is the contract between modules. Code in one package may only
depend on the public names listed here for other packages.

```
blackjack-radar/
  backend/                 Python 3.11+ package `bjradar`
    bjradar/core/          cards, counting systems, rules, events, ShoeTracker   (DONE, tested)
    bjradar/sim/           infinite-deck strategy/EV calculator, finite-shoe Monte Carlo simulator
    bjradar/ev/            advantage model (analytic prior + MC calibration), uncertainty, classification
    bjradar/betting/       bet sizing (flat / ramp / fractional Kelly), limits, risk of ruin
    bjradar/recognition/   OpenCV card recognition, frame tracker (dedup), shuffle-banner OCR, Playwright frame source
    bjradar/providers/     provider adapters (simulated, replay, structured feed, screen/vision, disabled real providers)
    bjradar/monitor/       TableManager: asyncio workers, health, reconnection, latency, resource monitoring
    bjradar/storage/       SQLAlchemy async persistence (SQLite default, PostgreSQL via DATABASE_URL)
    bjradar/alerts/        alert rules, dedup, staleness guard, channels (browser WS, desktop, Telegram)
    bjradar/analytics/     historical aggregates, CSV export
    bjradar/paper/         paper-betting ledger (hypothetical wagers only)
    bjradar/api/           FastAPI REST + WebSocket
    bjradar/config.py      Settings (pydantic-settings, env prefix BJR_)
    bjradar/cli.py         `bjradar serve|simulate|benchmark|replay|calibrate`
    tests/
  frontend/                React + TypeScript + Vite + Tailwind + Recharts
```

## Non-negotiable product rules

1. Never place bets, deposit, or touch payment data. Wagers are *modelled / hypothetical* only.
2. Never bypass authentication, anti-bot protection or access restrictions. Real casino
   providers (Pragmatic Play, Evolution, Playtech) stay **disabled** with a documented
   blocker unless an authorised feed is configured. Never fabricate provider APIs.
3. Simulated data is always labelled `is_simulated: true` and shown with a SIMULATED badge. Replayed
   recordings are labelled `is_replay: true` (REPLAY badge), make `data_mode` `mixed`, and never raise alerts.
4. Never assume the identity of an unobserved card. Accuracy > table count.
5. No recommendation (`wager.amount == 0`, condition `grey`) when: count status != `valid`,
   rules unconfirmed/unsupported, data stale, disconnected, or estimated advantage <= 0.
6. No Martingale / loss-chasing. Bet size depends only on estimated advantage, bankroll and limits.

## core (implemented)

* `bjradar.core.cards`: `Card`, `parse_card`, `normalize_rank`, `rank_index` (ace=1, ten-valued=10), `RANKS`.
* `bjradar.core.counting`: `CountingSystem`, `SYSTEMS` (`hilo`, `ko`, `hiopt1`, `hiopt2`, `omega2`, `zen`, `halves`),
  `get_system`, `TrueCountRounding`, `DeckEstimation`, `true_count`, `estimate_decks_remaining`, `CountConfig`.
* `bjradar.core.rules`: `TableRules` (pydantic), `ShuffleMethod`, `HoleCardRule`, `SurrenderRule`, `DoubleRule`.
  `rules.strategy_key()` is the cache key for anything derived from the rules.
* `bjradar.core.events`: pydantic event models (`ShoeStarted`, `ShuffleEvidence`, `RoundStarted`, `CardObserved`,
  `CardMissed`, `HandSplit`, `RoundEnded`, `RoundReconciled`, `PhaseChanged`, `ConnectionLost`,
  `ConnectionRestored`, `ShoeProgress`), `parse_event`, `dump_event`, `EventSource`, `GamePhase`, `CardRole`.
* `bjradar.core.shoe`: `ShoeTracker(table_id, rules, config, joined_at_shoe_start=False)`;
  `tracker.apply(event) -> list[Notice]`; `tracker.snapshot() -> CountSnapshot` (`.to_dict()`);
  `tracker.history` (list of points), `card_history()`, `shoe_history()`, `error_log()`;
  `CountStatus` (`valid|incomplete|invalid|unsupported`). Notice kinds: `new_shoe`, `count_invalidated`,
  `count_restored`, `unsupported_detected`, `recognition_issue`, `cut_card`.

## sim

* `bjradar.sim.strategy`
  * `Action` enum: `H`, `S`, `D`, `P`, `R` (hit, stand, double, split, surrender).
  * `BasicStrategy` — `decide(cards: list[int], dealer_up: int, *, can_double: bool, can_split: bool,
    can_surrender: bool, split_hands: int = 1) -> Action` (cards are value indices 1..10, ace=1);
    `chart() -> dict` with `hard`, `soft`, `pairs` grids for display.
  * `compute_basic_strategy(rules) -> BasicStrategy` (cached by `strategy_key`), derived from an
    infinite-deck expected-value calculation for the exact rule set (S17/H17, DAS, double restrictions,
    surrender, peek vs ENHC vs ENHC-OBO, split limits, RSA, hit split aces, BJ payout).
  * `infinite_deck_expected_return(rules) -> float` — player expectation per initial unit with optimal
    basic strategy (negative = house edge).
* `bjradar.sim.engine`
  * `SimConfig` (pydantic): `rules: TableRules`, `penetration: float`, `rounds: int`, `seed: int|None`,
    `system: str='hilo'`, `bet_ramp: dict[int,float]` (TC floor -> units), `min_units`, `max_units`,
    `wong_out_below: float|None`, `use_deviations: bool` (Illustrious 18 + Fab 4 for Hi-Lo),
    `insurance_at_tc: float|None`, `bankroll_units: float`, `other_players: int`, `rounds_per_hour: float`,
    `workers: int`, `tc_rounding`.
  * `run_simulation(cfg, progress_cb=None) -> SimResult` (pydantic). `SimResult` includes `rounds`, `hands`,
    `total_wagered`, `net_units`, `roi`, `ev_per_round`, `sd_per_round`, `ci95_ev_per_round: (lo,hi)`,
    `max_drawdown_units`, `risk_of_ruin_analytic`, `risk_of_ruin_empirical`, `hourly_ev_units`,
    `hourly_sd_units`, `by_true_count: list[{tc, rounds, freq, ev_per_unit, se}]`, `bankroll_curve: list[float]`
    (downsampled), `elapsed_s`, `hands_per_second`.
  * `compare_penetrations(cfg, penetrations: list[float]) -> list[{penetration, result}]`.
  * Numba-accelerated when available, identical pure-Python fallback otherwise.

## ev

* `bjradar.ev.advantage`
  * `AdvantageEstimate` (pydantic): `mean`, `lo`, `hi` (95% interval, fractions e.g. 0.012 = +1.2%),
    `base_edge`, `slope_per_tc`, `method` (`analytic`|`monte_carlo`), `classification`
    (`green|yellow|red|grey`), `reasons: list[str]`, `recommendable: bool`.
  * `AdvantageModel.get(rules, system) -> AdvantageModel` (cached) with `base_edge`, `slope`, per-TC table,
    `calibrated: bool`; `AdvantageModel.calibrate(rules, system, rounds)` runs Monte Carlo (cached to disk under
    the data dir).
  * `estimate_advantage(snapshot: dict|CountSnapshot, rules: TableRules, *, stale: bool, connected: bool,
    min_confidence: float, model: AdvantageModel|None=None) -> AdvantageEstimate`.
    Integrates the advantage curve over the true-count uncertainty (`true_count_std`) and adds model SE.
    Classification: `grey` if status != valid / rules unconfirmed / unsupported / stale / disconnected;
    `green` if `lo > 0` and confidence >= min_confidence; `yellow` if `mean > 0` but not green;
    `red` if `mean <= 0`.

## betting

* `bjradar.betting.strategy`
  * `BettingConfig` (pydantic): `bankroll`, `base_unit`, `max_wager`, `max_session_loss`, `max_daily_loss`,
    `min_true_count`, `min_confidence`, `max_risk_of_ruin`, `spread` (max units), `kelly_fraction`,
    `model` (`flat|ramp|kelly`), `ramp: dict[str,float]` (TC -> units).
  * `WagerSuggestion` (pydantic): `amount`, `units`, `model`, `blocked_reasons: list[str]`, `kelly_optimal`, `notes`.
  * `suggest_wager(cfg, estimate, *, true_count, confidence, table_min, table_max, session_pnl, daily_pnl)
    -> WagerSuggestion`.
  * `risk_of_ruin(ev_per_round, sd_per_round, bankroll) -> float` (diffusion approximation, units consistent).

## recognition

* `bjradar.recognition.synth` — deterministic synthetic card/table frame renderer (OpenCV) used for tests,
  benchmarking and the demo vision table.
* `bjradar.recognition.classifier.RankClassifier` — template-matching rank classifier on the card corner index;
  default templates rendered from built-in fonts; `RankClassifier.from_labeled_samples(...)` to calibrate on a
  user's own permitted screenshots.
* `bjradar.recognition.detector.CardDetector.detect(frame) -> list[Detection]`
  (`bbox`, `rank|None`, `confidence`, `face_up`).
* `bjradar.recognition.layout.TableLayout` — ROIs mapping detections to `dealer` / seat N / hand / position.
* `bjradar.recognition.tracker.FrameTracker(table_id, layout, ...)` — `process(detections, ts) -> list[TableEvent]`;
  emits each physical card once after it is stable for N frames; emits `CardMissed` when a card is present but
  unrecognisable for too long; `HandSplit` on split layout; round boundaries from table clears.
* `bjradar.recognition.ocr.BannerDetector` — shuffle / new-shoe banner detection -> `ShuffleEvidence`.
* `bjradar.recognition.pipeline.VisionPipeline(table_id, layout, ...)` — `process_frame(frame, ts) -> list[TableEvent]`.
* `bjradar.recognition.screen_source.PlaywrightFrameSource(url, selector, fps)` — async iterator of frames from a
  page the user is authorised to view. Never logs in, never automates clicks on wagering controls.

## providers

* `bjradar.providers.base`
  * `TableDescriptor` (pydantic): `table_id` (unique, ours), `provider`, `provider_table_id`, `physical_key`
    (dedupe key across casinos), `table_name`, `casino`, `url`, `min_bet`, `max_bet`, `currency`, `players`,
    `seats_total`, `seats_available`, `variant`, `rules: TableRules`, `phase`, `shoe_status`, `is_simulated`,
    `source: EventSource`.
  * `ProviderAdapter` ABC: `key`, `name`, `simulated: bool`, `enabled: bool`, `blocker: str|None`,
    `async discover() -> list[TableDescriptor]`, `async stream(table) -> AsyncIterator[TableEvent | TableDescriptor]`
    (descriptor items are metadata updates), `async close()`.
  * `ProviderRegistry` — register/get adapters; disabled adapters are listed with their blocker text.
* Adapters: `simulated` (enabled by default; real game simulation, labelled), `replay` (JSONL files),
  `structured_feed` (generic authorised JSON WebSocket/HTTP feed with a field-mapping config), `screen`
  (vision on a permitted page; disabled until configured + authorisation acknowledged), `pragmatic`,
  `evolution`, `playtech` (disabled; blocker documented).

## API (FastAPI, prefix `/api`; WebSocket `/ws`)

All money values are in the table currency; fractions (advantage) are decimals (0.01 = 1%).

Request guard: every unsafe request (POST/PUT/PATCH/DELETE under `/api`) must come from the server's own
origin or one in `BJR_CORS_ORIGINS` (else 403) and carry `Content-Type: application/json` (else 415), body-less
actions included (send `{}`). `/ws` handshakes from foreign origins are closed with 1008. Non-finite numbers
(NaN/inf) in request bodies are rejected with 422.

* `GET /api/health` -> `{status, version, data_mode: "simulated"|"live"|"mixed"|"none", uptime_s}`
* `GET /api/system` -> `{cpu_pct, ram_pct, process_rss_mb, workers_active, worker_limit, tables_monitored,
   events_per_s, latency_ms_avg, latency_ms_p95, ws_clients, db_url_kind}`
* `GET /api/providers` -> `[{key, name, enabled, simulated, status: "active"|"disabled"|"error", blocker, tables, description}]`
* `GET /api/tables` -> `TableRow[]`
* `GET /api/tables/{table_id}` -> `TableDetail` (= TableRow + `history`, `cards`, `shoes`, `errors`,
  `advantage_curve: [{tc, ev, se}]`, `strategy_chart`)
* `GET|PUT /api/settings` -> `{counting_system, tc_rounding, deck_estimation, worker_limit, stale_after_s,
   min_card_confidence, flag_card_confidence, shuffle_confirm_threshold}`; the PUT response adds
   `counts_restarted: bool` (true when a counting change restarted every table's count as incomplete)
* `GET|PUT /api/betting/config` -> `BettingConfig`
* `GET /api/alerts?limit=200` -> `Alert[]` ; `GET|PUT /api/alerts/config` -> `AlertConfig`; `POST /api/alerts/test`
* `POST /api/sim/run` (body `SimConfig` subset) -> `{run_id}`; `GET /api/sim/runs`; `GET /api/sim/runs/{id}` ->
  `{run_id, status: "queued"|"running"|"done"|"error", progress, config, result|null, error|null}`;
  `POST /api/sim/compare-penetration` (body `{config, penetrations}`) -> `{run_id}`
* `GET /api/paper/summary`, `GET /api/paper/bets?limit=`, `POST /api/paper/enable {enabled}`, `POST /api/paper/reset`
* `GET /api/analytics/summary` -> `{tables: TableAnalytics[], overall}`;
  `GET /api/analytics/export.csv?kind=shoes|cards|history|paper|alerts|tables`
* `GET /api/ev/models` -> calibration status per rule set.

`TableRow`:
```json
{
  "table_id": "sim-1", "physical_key": "simulated:sim-1", "provider": "simulated", "provider_name": "Simulator",
  "table_name": "SIM Blackjack 1", "casino": null, "url": null, "is_simulated": true,
  "min_bet": 5, "max_bet": 2500, "currency": "EUR", "players": 4, "seats_total": 7, "seats_available": 3,
  "variant": "Classic", "rules": { /* TableRules */ }, "rules_label": "8D S17 3:2 DAS",
  "phase": "dealing", "shuffle_method": "shoe", "shoe_status": "in_progress",
  "connection": "connected" | "reconnecting" | "disconnected",
  "last_update_ts": 1700000000.0, "staleness_s": 0.4, "stale": false, "latency_ms": 12.5,
  "count": { /* CountSnapshot.to_dict() */ },
  "advantage": { /* AdvantageEstimate */ },
  "wager": { /* WagerSuggestion */ },
  "condition": "green" | "yellow" | "red" | "grey", "condition_reason": "…",
  "sources": [{"casino": "…", "url": "…"}],
  "source": "structured" | "vision" | "simulated" | "replay" | "manual", "is_replay": false,
  "source_lag_s": 0.2,   /* how far the source's own event timestamps trail wall clock; large lag => stale */
  "monitor_state": "…", "recovered": false, "events_per_s": 3.1, "events_total": 812,
  "reconnect_attempts": 0, "last_error": null
}
```

WebSocket `/ws` messages (JSON): `{"type":"snapshot","tables":[TableRow]}` on connect;
`{"type":"table_update","table":TableRow}` (throttled per table, <= 4/s);
`{"type":"alert","alert":Alert}`; `{"type":"system","system":{…}}` every 2 s.

`Alert`: `{id, ts, kind: "true_count"|"advantage"|"new_shoe"|"count_invalid"|"disconnect"|"test",
  table_id, table_name, severity: "info"|"warning"|"opportunity", message, url, is_simulated, channels: [..]}`.
