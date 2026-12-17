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
    bjradar/providers/     provider adapters (simulated, replay, structured feed, screen/vision, desktop/vision, disabled real providers)
    bjradar/profiles/      built-in desktop table profiles (synthetic-demo, pragmatic-blackjack-x, pragmatic-one-blackjack,
                           legacy pragmatic-UNCALIBRATED)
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
* **Value-only cards.** `CardObserved.value` (1..10, ace = 1, 10 = any ten-valued rank) carries an observed card
  VALUE without a rank: `rank=None, value=v` is a face-up card whose value was observed (e.g. derived from an
  observed change of a total shown by the game's digital UI) but whose rank was not. It is never turned into a rank.
  `rank` + `value` must agree (else `ValueError`); `face_up` is false only when both are `None` (hidden card).
  `CardObserved.value_index` = index of the rank, else `value`; `value_only` = no rank but a value.
  `ShoeTracker` counts by `value_index` (Hi-Lo and every supported system tag by value 1..10;
  `removed_by_index` / composition is by value, the ten-valued ranks share index 10). `CardSlot.value` holds the
  slot's value; a later reading of the same slot with a rank of the SAME value refines it (counted once); a
  different value is a `CONFLICT` (count INVALID). Snapshots / histories label value-only cards `value N`.
  Persisted `card_events` rows have no value column: a value-only card is stored with `rank` NULL and its `tag`.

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

* `bjradar.recognition.desktop_source` — read-only capture of a rectangle of the user's own screen with `mss`
  (one `mss` instance per thread). `MssGrabber.monitors() -> [MonitorInfo]`, `grab(monitor, Region) -> BGR frame`
  (the region is relative to the monitor and must lie inside it, else `DesktopCaptureError`; HiDPI: captured
  pixels / region width is recorded as `pixel_scale`). `DesktopFrameSource(grabber, monitor, region, fps)`
  yields `(ts, frame, blank)`; consecutive grab failures or a region blank (uniform / black) for longer than
  `max_blank_s`, or a frozen picture (consecutive captures identical within a mean grey difference of 0.05 on a
  sub-sampled signature, for `max_frozen_s` = max(5 s, 10 / fps) and at least `max_frozen_frames` captures:
  stalled stream, paused / throttled tab, stuck capture) raise `DesktopCaptureError` (a `ConnectionError`), so
  the manager sends `ConnectionLost` (count invalid) and reconnects. Blank frames are passed to the pipeline as
  view gaps and are never counted. No input, window-management or browser module is
  imported (a test checks the imports).
* `bjradar.recognition.desktop_fake` — `SyntheticScreen` fake grabber (monitors + `FakeWindow`s of synthetic
  tables and `PragmaticStyleWindow`s of SIMULATED Pragmatic-style tables, `lockstep` or `realtime`),
  `default_fake_screen()` (`describe()` adds a `profile_hint` per window); used by tests and `BJR_DESKTOP_FAKE=synthetic`.
* `bjradar.recognition.profiles` — table profiles: a directory with `profile.json` (`{name, calibrated, notes,
  recommended_min_width?}`), `layout.json` (`TableLayout`, normalised ROIs), `rules.json` (`TableRules`) and
  optional `templates.npz` (rank templates); `profile.json` may say `calibration_mode: "earned_per_table"` (then
  `calibrated` must be false: trust is earned per table at run time, never claimed by the file). `resolve_profile(ref, user_dir)` looks in `BJR_DESKTOP_PROFILES_DIR`
  first, then the built-in `bjradar/profiles/`. `calibrated: false` profiles produce rows flagged `uncalibrated`.
* `bjradar.recognition.digital_layout.DigitalLayout` — regions of a game's DIGITAL UI over the video (total badges per
  seat / dealer, card-icon rows), normalised to the marked table region, stored in a profile's `layout.json` under
  `extra.digital` (`variant` `x` | `one`, `dealer_badge`, `seat_badges{1..7}`, `dealer_icons`, `player_icons`,
  `player_badges`, `badge_text {soft, blackjack, bust: number|BUST}`, `measured`). `DigitalLayout.from_layout(layout)`
  (`None` when absent), `regions()`, `regions_px(w, h)`; `TableProfile.digital()`. Invalid -> `ProfileError`.
* `bjradar.recognition.pragmatic_synth` — SIMULATED Pragmatic-STYLE frames (generic look-alike, never a real stream):
  rounds dealt by `providers.game.BlackjackGame` (8 decks, S17, 3:2, burn card, cut card 1.0-1.5 decks from the end,
  basic-strategy players, splits / doubles; ONE: one seat, six card charlie). `generate_pp_session(variant, seed,
  n_rounds, script=PPScript(...)) -> PPSession(frames, rounds: [RoundTruth], shoes)`, `iter_pp_frames` /
  `PPFrameStream` (endless), `render_pp_frame(frame, PPRender(width, noise, ...), with_truth=True) -> (img, truth)`,
  `frame_truth(frame)`, `render_pp_recording(dir, ...)` (frame dir + `truth.jsonl` + `pp_rounds.jsonl` +
  `pp_frames.jsonl` + `pp_shoes.json`), `pp_layout(variant)` / `pp_rules(variant)` (= the shipped profiles; a test
  keeps them equal), `badge_label(values)`. Badge text: total of FACE-UP cards; soft `hard/soft` unless 21; `BJ` for
  a non-split two-card 21; bust = number (`x`) or `BUST` (`one`).
* **Digital UI reader (stage 2; SIMULATED only, never tested on a real Pragmatic Play stream):**
  * `bjradar.recognition.digital_reader` — `DigitalReader(layout: DigitalLayout, learned=LearnedTemplates|None)`;
    `read(frame) -> FrameRead(blank, badges{owner: BadgeRegionRead}, icons{owner: IconRowRead})`. Badges: closed
    pill shapes inside each badge region (Canny + border flood fill; anything else that touches the region makes it
    `unreadable`), text binarised against the pill fill, glyphs classified by normalised correlation against font
    templates (OpenCV Hershey + system TTF fonts) and, once every candidate label has >= 3 samples, templates learnt
    on this table (both banks must agree when both are confident). A badge is read once with digits + `/` and once
    with the letters of `BJ` / `BUST`; only texts that `parse_badge` accepts count. Icons (ONE): white rounded
    cards in the icon rows, grouped by gaps (overlap / hidden icon / cut icon -> `unreadable`), rank from the top
    half (`A 2..10 J Q K`). `Stabilizer(k)`: a region's reading is accepted after `k` identical frames.
    `read_banner_word(frame, rect)` reads `SHUFFLING` / `NEW SHOE` by word templates. `LearnedTemplates(path)`
    stores at most 12 samples per label in an `.npz`.
  * `bjradar.recognition.digital_events` — `DigitalTableTracker(table_id, layout, rules, TrackerSettings)`;
    `process(FrameRead, ts) -> [TableEvent]` and a `RoundReport` per round (`reports`, `last_report`).
    Rules (see the module docstring for the full list):
    * ONE: each new icon is `CardObserved(rank=...)`; badges are only a cross-check.
    * X: a badge change gives card VALUES (`CardObserved(value=...)`, never a rank) only if (a) exactly one multiset of
      1..`max_cards` values explains it AND no longer explanation can exist (the hard total rose by at most
      `max_cards`, or `BJ`), or (b) the change was seen ARRIVING within `single_card_window_s` (old reading confirmed shortly before: no blank frame and at most `max_transient_unreadable` non-confirming frames besides the new reading's stable run) (ASSUMPTION, unconfirmed for
      the real game: two cards never reach one hand that fast) and exactly one single card explains it. Legal play
      is required (no card after 21, dealer stops on 17 with S17). Everything else (several explanations, a
      decrease, a total that vanished and came back different after a gap, a split that does not show the pair,
      an unexpected number of badges, a hand whose history is unknown) -> `CardMissed` (count INVALID), never a
      guess. A clean split (`a+a` -> two badges `a`, `a`, seen in time) emits `HandSplit`.
    * Round boundaries: first stable non-empty reading -> `RoundStarted`; every region stably empty -> self-check,
      `CardMissed` for anything it cannot vouch for, `RoundEnded`.
      ONE: a stable icon row that shrinks to something that is not its beginning, or two rows rewritten in the
      same frame, is a new deal whose clearing was not seen: the old round closes `unverified` with a `CardMissed`
      ("round end not seen") and a new round opens. A blank frame is unreadable for every region (it breaks
      stability runs).
    * Self-check (`reconcile`): result `reconciled` | `mismatch` | `unverified` | `empty`. Mismatch = a
      contradiction between two readings (ONE badge vs icon total while both were current, an icon that changed,
      a card after 21, a dealer that drew on 17 or stood below 17 with a live player hand). Order-dependent checks stop
      before cards established as a set (`multiset` / `filmed`, recorded in sorted order; a legal order was required
      when they were derived). Unverified = a card
      missed, a badge unreadable for more than `max_transient_unreadable` frames until the round ended, icons
      hidden at the end without a current badge that vouches for them, a player hand with one card. Mismatch and
      unverified rounds emit `CardMissed` when the count may be affected (count INVALID).
  * `bjradar.recognition.self_calibration` — `SelfCalibrationGate(path, required=300, table_key, profile_key,
    region_size)`; `record(result) -> status changed`; `learning` until `required` consecutive `reconciled` rounds,
    then `calibrated`; any `mismatch` relocks (streak 0, history kept); `unverified` leaves the streak unchanged,
    `empty` is ignored; a marked region of another size relocks. JSON state (atomic replace) per table + profile:
    `state_paths(dir, table, profile)` -> `<table>__<profile>.json` and `.templates.npz` under
    `<data dir>/self_calibration/`. `to_dict()`: status, required, streak, verified, mismatches, unverified,
    rounds, accuracy (= verified / (verified + mismatches)), history, `tested_on_real_stream: false`.
  * `bjradar.recognition.digital_pipeline` — `uses_digital_reader(profile)` (`profile.json` `reader: "digital_ui"`
    and an `extra.digital` layout); `DigitalPipeline(table_id, profile, state_dir, table_key, required,
    region_size)`: banner -> `ShuffleEvidence` (ANNOUNCEMENT 0.85 / NEW_SHOE_INDICATOR 0.90), reader, tracker;
    each report goes to the gate, glyph / icon crops of RECONCILED rounds go to the learnt templates.
    `evaluate_digital_recording(dir, profile)` / `format_digital_report` (used by `evaluate-recording` for digital
    profiles): self-check agreement, results, missed reasons, gate, and VALID-and-wrong vs `pp_rounds.jsonl` if
    present. Settings from `profile.json` `digital_reader {stable_frames, single_card_window_s, max_cards,
    clear_window_s}`.
  * Filmed-card cross-check (optional, `digital_reader.cross_check_filmed`, default false;
    `DigitalPipeline(..., filmed=obj)` takes any object with `process_frame(frame, ts)`): the existing
    `VisionPipeline` runs on the same frames; its `CardObserved` with a rank and confidence >=
    `filmed_min_confidence` (0.97) go to `DigitalTableTracker.add_filmed` (never to the core). They (a) resolve a
    badge change that the unique / cadence rules leave ambiguous, only when the hand's filmed values not yet
    accounted for are on their own a legal explanation of the new text (a strict subset of the new cards has a
    smaller hard total, so a partial filmed view never qualifies), and (b) at the round end must be contained in
    each hand's digital values, else `mismatch` (`filmed-card cross-check`, relocks the gate). Off by default:
    measured on the look-alike the filmed classifier (made for the synthetic demo table) gave 5 reads in 3 rounds,
    all at confidence <= 0.67 and mostly in the wrong slot, at about 90 ms per frame.
* `bjradar.recognition.overlay` — draws profile ROIs (and `extra.digital` regions) and detections on a frame (preview, evaluator overlays).
* `bjradar.recognition.recording` — frame-directory recordings (`meta.json`, `frames.jsonl`, `frames/NNNNNN.png|jpg`):
  `record_screen`, `convert_video` (phone / OBS video -> frame dir), `render_synthetic_recording` (with
  `truth.jsonl`), `evaluate_recording(dir, profile, truth=...)` -> per-round cards, status timeline, events,
  overlays and accuracy metrics (cards correct / missed / wrong, rounds exact, VALID-and-wrong rounds). Truth
  rounds are aligned to detected rounds by content (monotone DP on correctly read cards), reported in
  `round_alignment`; truth rounds with no detected round are `rounds_not_detected` (their cards counted as
  missed), detected rounds with no truth round count as wrong. `record_screen` labels a fake-grabber recording
  `source: "fake-screen", simulated: true`; `convert_video` refuses a crop not completely inside the video.

## providers

* `bjradar.providers.base`
  * `TableDescriptor` (pydantic): `table_id` (unique, ours), `provider`, `provider_table_id`, `physical_key`
    (dedupe key across casinos), `table_name`, `casino`, `url`, `min_bet`, `max_bet`, `currency`, `players`,
    `seats_total`, `seats_available`, `variant`, `rules: TableRules`, `phase`, `shoe_status`, `is_simulated`,
    `source: EventSource`, `profile: str|None`, `uncalibrated: bool` (desktop tables on an uncalibrated profile:
    `evaluate_table` adds `UNCALIBRATED_BLOCKER`, the row is grey with wager 0 and the alert engine emits nothing),
    `self_calibration: dict|None` (digital-UI tables: the gate's `to_dict()`; `uncalibrated` is true while the
    gate is `learning`, so learning behaves exactly like an uncalibrated table).
  * `ProviderAdapter` ABC: `key`, `name`, `simulated: bool`, `enabled: bool`, `blocker: str|None`,
    `async discover() -> list[TableDescriptor]`, `async stream(table) -> AsyncIterator[TableEvent | TableDescriptor]`
    (descriptor items are metadata updates), `async close()`.
  * `ProviderRegistry` — register/get adapters; disabled adapters are listed with their blocker text.
* Adapters: `simulated` (enabled by default; real game simulation, labelled), `replay` (JSONL files),
  `structured_feed` (generic authorised JSON WebSocket/HTTP feed with a field-mapping config), `screen`
  (vision on a permitted page; disabled until configured + authorisation acknowledged), `desktop` (vision on
  regions of the user's own screen where the user opened the tables; off unless `BJR_DESKTOP_AUTHORIZED=true`
  and listed in `BJR_PROVIDERS_ENABLED`; table list in `BJR_DESKTOP_CONFIG`, default
  `<data dir>/desktop_tables.json` = `{"version": 1, "tables": [{id, name, monitor, region: [x,y,w,h], profile,
  enabled}]}`; one `VisionPipeline` per table (a `DigitalPipeline` for digital-UI profiles; it yields an updated
  `TableDescriptor` after every self-checked round of an `earned_per_table` profile, so the row locks / unlocks
  live; gate state in `<data dir>/self_calibration/`, `BJR_SELF_CALIBRATION_HANDS` default 300; `tables_view()`
  adds `calibration_mode` and `self_calibration`; `preview()` adds `digital_reading`) run in a worker thread under `BJR_WORKER_LIMIT`; table ids
  `desktop-<id>`, physical key `desktop:<id>`, source `vision`, `is_simulated` only with the fake screen;
  `DesktopAdapter.apply_tables()` adds / removes / restarts only the changed tables via
  `TableManager.remove_table()` / `replace_descriptor()`), `pragmatic`,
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
* Desktop watcher (`desktop` provider). Snapshot and preview images are served to, and `PUT /api/desktop/tables`
  is accepted from, loopback clients only unless `BJR_DESKTOP_ALLOW_REMOTE=true` (else 403); capture endpoints
  return 403 while the provider is not enabled / authorised. Every `/api/desktop/*` request whose `Host` header is
  not `localhost` / `*.localhost`, an IP literal, `BJR_HOST` or a name in `BJR_ALLOWED_HOSTS` gets 403 (DNS-
  rebinding guard: a rebinding page is same-origin and loopback, but its `Host` is its own domain name). Over the
  API, profiles are referenced by name only (no directory paths; 422).
  * `GET /api/desktop/status` -> `{provider_enabled, available, blocker, authorized, mss_installed, mss_version,
    fake, simulated, capture_backend, monitors: [{index, left, top, width, height, primary, pixel_scale}],
    monitor_error, fps, ..., tables_configured, tables_monitored, worker_limit}`
  * `GET /api/desktop/profiles` -> `[{key, name, calibrated, notes, builtin, rules_confirmed, rules_label,
    recommended_min_width, error?}]`
  * `POST /api/desktop/snapshot {monitor, max_width?=1600, format?="jpeg"|"png"}` -> `{monitor, monitor_width,
    monitor_height, image_width, image_height, scale, pixel_scale, format, image: data URL, ts, simulated}`
    (screen coordinate = image px x `scale`); 404 unknown monitor, 503 capture failure
  * `GET /api/desktop/tables` -> `{tables: DesktopTableView[], config_path, config_error?}` (config + profile
    status + row state + runtime `{state, frames, blank_frames, frozen_frames, capture_errors, grab_ms, pipeline_ms,
    cpu_pct_of_core, frame_size, last_error}`; digital-UI profiles add `calibration_mode` and `self_calibration`
    (gate `to_dict()`), and `calibrated` is true once the table's gate has unlocked)
  * `PUT /api/desktop/tables {tables: DesktopTableConfig[]}` -> `{tables, warnings, applied: {added, removed,
    restarted, renamed}, config_path}`; 422 `[{loc, msg, type}]` on invalid input (duplicate ids, unknown
    profile or a profile path, region too small or outside its monitor, too many tables, two enabled regions on
    one monitor overlapping by more than 50 % of the smaller one - the same window marked twice; a smaller
    overlap is a warning); saved atomically and applied without restarting other tables
  * `POST /api/desktop/tables/{id}/preview {monitor?, region?, profile?, name?, max_width?}` -> one fresh capture
    through a throw-away pipeline: `{table_id, name, profile, calibrated, monitor, region, image (ROIs and
    detections drawn), detections, ...}`; body fields override the saved table (unsaved rectangle); digital-UI profiles add
    `digital_reading` (per region: kind, owner, state, texts / icons, boxes, reason)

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
  "advantage": { /* AdvantageEstimate */ } | null,   /* null for uncalibrated desktop tables */
  "wager": { /* WagerSuggestion */ },
  "condition": "green" | "yellow" | "red" | "grey", "condition_reason": "…",
  "sources": [{"casino": "…", "url": "…"}],
  "source": "structured" | "vision" | "simulated" | "replay" | "manual", "is_replay": false,
  "source_lag_s": 0.2,   /* how far the source's own event timestamps trail wall clock; large lag => stale */
  "monitor_state": "…", "recovered": false, "events_per_s": 3.1, "events_total": 812,
  "reconnect_attempts": 0, "last_error": null,
  "profile": null, "uncalibrated": false,   /* desktop tables: profile key; true => grey, no recommendation, no alerts */
  "self_calibration": null   /* digital-UI desktop tables: SelfCalibrationGate.to_dict() (status learning / calibrated, streak, required, verified, mismatches, accuracy) */
}
```

WebSocket `/ws` messages (JSON): `{"type":"snapshot","tables":[TableRow]}` on connect;
`{"type":"table_update","table":TableRow}` (throttled per table, <= 4/s);
`{"type":"alert","alert":Alert}`; `{"type":"system","system":{…}}` every 2 s.

`Alert`: `{id, ts, kind: "true_count"|"advantage"|"new_shoe"|"count_invalid"|"disconnect"|"test",
  table_id, table_name, severity: "info"|"warning"|"opportunity", message, url, is_simulated, channels: [..]}`.

## frontend: Screen tables page (`/screen`)

`frontend/src/pages/ScreenTables.tsx` drives the desktop endpoints above; it never talks to a casino site.
* Status panel from `GET /api/desktop/status` (polled every 5 s); when the provider is not enabled / authorised
  only the blocker and the start scripts are shown and no snapshot is requested.
* Region editor: a snapshot of the chosen monitor (`POST /api/desktop/snapshot`, max_width 1600) with the
  configured regions (and, on the fake screen, the FAKE windows) drawn on it. Dragging on it creates a table,
  dragging a box moves it, arrow keys nudge it. The maths is in `frontend/src/lib/regionMath.ts`:
  `screen = css_px * (image_width / displayed_width) * snapshot.scale`, rounded and clamped into the monitor
  (the backend rejects, never crops, a region outside the monitor); client-side checks mirror the backend
  (id pattern, unique ids, >= 160x90, inside the monitor, known profile, no two enabled regions over the same
  window). Pointer positions are measured against the snapshot `<img>` (the padding box), not the bordered
  canvas div. When capture is unavailable the region panel shows `monitor_error` with platform hints.
* Edits stay a draft until **Save & apply** (`PUT /api/desktop/tables`, whole list); Start / Stop toggle
  `enabled` on the saved list. `GET /api/desktop/tables` is polled every 2 s for state, count status,
  condition, frames, last frame time and the CPU estimate per table. `useApi().setData` (used with the save
  response) aborts a poll still in flight, so a stale poll can never overwrite just-saved values.
* **Preview** posts the draft geometry (`monitor, region, profile, name`) to
  `POST /api/desktop/tables/{id}/preview` and shows the overlay image and detected ranks.
* Dashboard and table detail label rows with `source == "vision"` as `VISION` and rows with
  `uncalibrated: true` as `UNCALIBRATED` (plus `SIM` when the fake screen is used).
