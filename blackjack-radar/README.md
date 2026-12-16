# Blackjack Radar

Blackjack Radar monitors many blackjack tables at once. For each table it tracks the shoe, keeps a running count and true count, estimates the player's advantage with its uncertainty, and highlights tables where conditions may be favourable. A dark, terminal-style dashboard shows it all live.

> **Analytics only.** Blackjack Radar never places bets, never logs in to casino accounts, never touches deposits or payment details, and never bypasses authentication or anti-bot measures. Every wager it shows is a hypothetical model output. Check the casino's terms of service and your local law before acting on anything it shows.

## Status: what works and what does not

| Area | Status |
|---|---|
| Counting engine (Hi-Lo, KO, Hi-Opt I/II, Omega II, Zen, Wong Halves), shoe tracker, reliability state machine | Working and tested |
| Basic strategy / EV calculator, Monte Carlo simulator, advantage model, bet sizing (flat, ramp, fractional Kelly) | Working; validated against each other and against published figures |
| Card recognition (OpenCV), multi-frame tracking, shuffle-banner OCR | Working on **synthetic** frames only; never tested on real casino video |
| API, WebSocket, multi-table manager, SQLite / PostgreSQL storage, alerts, paper betting, analytics and CSV export | Working and tested |
| Dashboard (React, TypeScript, Tailwind) | Working; tested against the live backend |
| **Pragmatic Play, Evolution, Playtech** | **Disabled.** No authorised data access exists (see [Providers](#providers-and-their-blockers)) |
| Authorised structured feed (JSON over WebSocket or HTTP) | Implemented and tested against a local test server; no real operator feed has been connected |
| Screen observation (Playwright, read-only) | Implemented; off unless you explicitly authorise it for a page; tested only on a locally served synthetic page |

Out of the box the app runs on **simulated tables**. They are labelled `SIMULATED` everywhere: a banner, a badge on every row, `is_simulated` in the API and `data_mode` in `/api/health`. Replayed recordings are labelled `REPLAY` (`is_replay`, and `data_mode` becomes `mixed`), and they never raise alerts.

## Quick start

### Docker

```bash
cd blackjack-radar
docker compose up --build
# open http://localhost:8000
```

Data (SQLite, calibrations, recordings) is kept in the `bjr-data` volume. To use PostgreSQL, uncomment `BJR_DATABASE_URL` in `docker-compose.yml` and run `docker compose --profile postgres up --build`.

### Local install

Requirements: Python ≥ 3.11 and Node ≥ 20. Tesseract is optional (it improves banner OCR).

```bash
cd blackjack-radar

# backend
cd backend
python3 -m venv .venv && . .venv/bin/activate
pip install -e ".[fast,dev]"          # fast = numba (about 30x faster simulator); add ,postgres ,ocr ,browser as needed
cd ..

# dashboard
cd frontend && npm ci && npm run build && cd ..

# run: serves the API and the built dashboard
cd backend && python -m bjradar serve --port 8000
# open http://127.0.0.1:8000
```

For frontend development, `npm run dev` in `frontend/` starts Vite on :5173 and proxies `/api` and `/ws` to `http://127.0.0.1:8000`.

Useful `serve` options:
- `--speed 20` runs the simulated tables 20× faster, so shuffles, and therefore valid counts, arrive sooner.
- `--sim-tables 50` sets the number of simulated tables.
- `--db none` runs without persistence.
- `--providers simulated` runs simulated tables only.

When the app starts, every table is **incomplete**: monitoring joined mid-shoe, so no count can be trusted yet. A table becomes **valid** only after a confirmed shuffle. Until then the dashboard is grey with no recommendations. This is by design.

## Command line

All commands run from `backend/` as `python -m bjradar <command>`.

| Command | What it does |
|---|---|
| `serve` | API, WebSocket and dashboard |
| `simulate` | Offline simulation. Example: `simulate --decks 6 --surrender late --rounds 10000000 --ramp 1:1,2:2,3:4,4:6,5:8 --deviations --workers 4`, with `--compare 0.65,0.75,0.85` for a penetration comparison |
| `calibrate` | Monte Carlo calibration of the advantage model for a rule set. Results are stored in the data dir and used by the dashboard |
| `benchmark` | Multi-table capacity benchmark. Example: `benchmark --tables 10 50 100 --duration 10 [--db]` |
| `record` / `replay FILE` | Record event streams to JSONL and replay them (`replay --serve` shows a replay in the dashboard) |

## How it works

```
providers ──events──▶ TableManager ──▶ ShoeTracker (per table) ──▶ advantage model ──▶ bet sizing (hypothetical)
 simulated              workers,          count, reliability,          EV vs TC,           gates + limits
 vision_sim             reconnects,       composition                  uncertainty
 replay                 staleness,                                     ─▶ alerts, paper ledger, storage
 structured_feed        dedupe                                         ─▶ REST + WebSocket ─▶ dashboard
 screen (opt-in)
```

The full interface contract is in [ARCHITECTURE.md](ARCHITECTURE.md).

### Count reliability

The core rule is that the count is only trusted when every exposed card since a confirmed shuffle was actually seen. Each table's count has one of four statuses:

- **valid**: every exposed card since a confirmed shuffle has been observed.
- **incomplete**: monitoring joined mid-shoe. The table waits for the next confirmed shuffle.
- **invalid**: something may have been missed. Causes:
  - a card that was missed or read below the confidence floor;
  - a disconnect, or a gap in the event sequence;
  - conflicting reads of the same card;
  - more cards than the shoe holds, or an impossible composition;
  - a suspected but unconfirmed shuffle;
  - cards the provider reports as dealt that were never seen.

  The count recovers only from authoritative reconstruction (round history) or the next confirmed shoe.
- **unsupported**: a continuous shuffler, or reshuffling every round (detected automatically after 3 one-round shoes). This is permanent for that table.

Other safeguards:
- **Card identities.** A face-down or unreadable card is never assigned a value. Its uncertainty is carried into the true-count standard deviation instead.
- **No double counting.** Each card has a unique slot (`table:shoe:round:seat:hand:position`), so repeated frames, redelivered events, split hands and duplicate tables cannot count a card twice.
- **Shuffle confirmation.** Evidence such as banners, phase changes and the provider's card counter is combined, and a shoe is confirmed only at ≥ 0.95. The cut card supports a shuffle but never confirms one by itself. A shoe never changes mid-round.

### When a table is green

Each table is shown in one of four colours:
- **Green**: the 95% interval of the estimated advantage is above 0 *and* the count confidence (the probability that the true count is within ±0.5 of the shown value, given the uncertainty from unseen and low-confidence cards) is at least the betting minimum, 0.80 by default. Only green rows can carry a modelled wager.
- **Yellow**: the mean advantage is above 0 but uncertain, or the interval is above 0 but count confidence is below that minimum.
- **Red**: the estimated advantage is ≤ 0.
- **Grey**: no trustworthy signal.

The advantage is a function of true count and rules: payout, S17/H17, doubling, DAS, splits, surrender, peek/ENHC, decks and penetration. It is integrated over the true-count uncertainty, so a positive true count alone is never treated as profitable. For example, at 6:5 break-even is near TC +3.7.

Grey covers any of:
- the count is not valid;
- the rules or shuffle method are not confirmed;
- the data is stale or the table is disconnected. Staleness is judged both by how long ago data arrived and by how far the source's own timestamps lag behind, so a backlog of old events is also grey. The dashboard greys rows itself too when its connection to the server drops;
- the uncertainty is invalid.

Bet sizing is hypothetical, and is blocked when any of these holds:
- the advantage is ≤ 0, or not positive with 95% confidence;
- the true count or confidence is below your minimums;
- a session or daily loss stop is hit;
- the risk of ruin is too high;
- the bankroll is exhausted;
- the limits are inconsistent.

Bets are only ever *reduced* by limits. Nothing raises a bet after losses.

## Providers and their blockers

| Provider | State | Why |
|---|---|---|
| `simulated` | Enabled | Built-in game simulator with real shuffled shoes, cut card, burn and hole cards, ENHC, splits and doubles. Includes deliberately unsupported tables (CSM, reshuffle every round), an unconfirmed-rules table and a duplicate "same physical table" pair for the dedupe logic |
| `vision_sim` | Enabled | Renders synthetic table video and runs the **real** recognition pipeline on it |
| `replay` | Off until files are given | `BJR_REPLAY_FILES` or `bjradar replay FILE` |
| `structured_feed` | Off until configured | An operator-authorised JSON feed (WebSocket or HTTP polling) with a field mapping. Set `BJR_FEEDS_CONFIG=feeds.json`; see `bjradar/providers/structured_feed.py` for the format. This is the supported route for real tables you are authorised to receive data for |
| `screen` | Off | Read-only screenshots of one page you are authorised to observe. Needs `BJR_SCREEN_URL`, `BJR_SCREEN_AUTHORIZED=true`, a measured layout, rank templates from your own labelled screenshots, and confirmed rules (`BJR_SCREEN_RULES`). It never logs in, clicks or types |
| **Pragmatic Play** | **Disabled** | No public or authorised observation API exists for this project. Its tables are only reachable inside logged-in operator sessions whose terms typically forbid automated observation and advantage tools. We do not scrape lobbies, log in or bypass protections, and no endpoint has been invented |
| **Evolution** | **Disabled** | Same blocker |
| **Playtech** | **Disabled** | Same blocker |

The provider adapters are modular: a new authorised source implements `ProviderAdapter.discover()` and `.stream()` and emits the core events. The same physical table offered by several casinos is merged using its physical key plus a card-sequence fingerprint.

## Configuration

Every setting can be set by environment variable (prefix `BJR_`, see `backend/bjradar/config.py`). Counting and betting settings can also be changed in the dashboard.

| Variable | Default | Meaning |
|---|---|---|
| `BJR_DATA_DIR` | `backend/data` | SQLite DB, calibrations, recordings |
| `BJR_DATABASE_URL` | SQLite in the data dir | e.g. `postgresql+asyncpg://user:pw@host/db`; `none` disables persistence |
| `BJR_PROVIDERS_ENABLED` | `simulated,vision_sim` | comma-separated |
| `BJR_SIM_TABLES` / `BJR_SIM_SPEED` | `12` / `1.0` | simulated tables and speed |
| `BJR_WORKER_LIMIT` | `64` | tables monitored concurrently (the rest queue) |
| `BJR_STALE_AFTER_S` | `30` | data older than this is stale, so grey and no alerts |
| `BJR_CORS_ORIGINS` | the Vite dev/preview origins | comma-separated extra browser origins allowed to call the API (besides the server's own) |
| `BJR_COUNTING_SYSTEM` | `hilo` | `hilo`, `ko`, `hiopt1`, `hiopt2`, `omega2`, `zen`, `halves` |
| `BJR_TC_ROUNDING` / `BJR_DECK_ESTIMATION` | `exact` / `exact` | true-count rounding and deck estimation |
| `BJR_TELEGRAM_BOT_TOKEN`, `BJR_TELEGRAM_CHAT_ID` | unset | optional Telegram alerts. The token is never returned by the API and is redacted from logs |

## Tests

```bash
cd backend
python -m pytest -q -m "not slow"      # 836 tests, about 6 min on 4 cores
python -m pytest -q -m slow            # long statistical / vision sweeps
BJR_TEST_POSTGRES_URL=postgresql+asyncpg://... python -m pytest -q tests/test_storage.py

cd ../frontend
npm run typecheck && npm test && npm run build
npm run e2e                            # real backend + Playwright end-to-end
```

What the tests cover:
- **Counting:** tag values and balance of every system; true-count maths, rounding and deck estimation.
- **Shoe tracking:**
  - duplicate frames and redelivered events;
  - hole, burn and split cards;
  - missed and low-confidence cards;
  - mid-shoe joins, disconnects and sequence gaps;
  - CSM and reshuffle-every-round detection;
  - late and duplicate shoe announcements;
  - independent state per table.
- **Strategy and EV:** basic strategy against the published charts; calculator vs simulator for 14 rule sets.
- **Advantage and betting:** the advantage model and its classification; bet sizing gates and limits, including a 3,000-case randomised check and non-finite inputs.
- **Vision:** recognition accuracy at three noise levels, end-to-end vision → count sessions, and a real-Chromium capture test.
- **Platform:**
  - providers, including structured-feed sequencing and dedupe;
  - monitor reconnects, staleness and recovery;
  - storage on SQLite and PostgreSQL;
  - alerts dedupe and re-arm;
  - paper ledger statistics, analytics and CSV export;
  - every API endpoint and the WebSocket.
- **Dashboard:** frontend unit tests (109) and a live end-to-end run.
- **Regressions:** each defect found in review has its own test (`tests/test_review_regressions.py`).

## Measured performance

Measured on a 4-core cloud VM; numbers vary with hardware.

- **Monitoring capacity** (`bjradar benchmark`, all tables on one event loop, one core):

  | Tables | Events/s at max speed | p95 latency | With SQLite: events/s, p95 |
  |---|---|---|---|
  | 10 | 38,600 | 1.1 ms | 24,400, 2.4 ms |
  | 50 | 35,300 | 6.2 ms | 22,700, 27 ms |
  | 100 | 33,000 | 22.8 ms | 18,600, 275 ms |

  A real-time table produces about 0.5 events/s. At real time, 500 tables used 7.5% of one core (p95 2.1 ms, 110 MB RSS).
- **Vision pipeline:** about 25–30 fps per table on 1600×900 frames (34–40 ms/frame). Each vision table therefore costs much more than a structured-feed table.
- **Simulator** (numba): 1.9M rounds/s on 1 core and 4.6M rounds/s on 4 workers, flat bet. With ramp, index plays and other players: 0.9M/s on 1 core and 2.7M/s on 4 workers.
- **Rule effects** (infinite-deck calculator, matching published values):

  | Rules | Expected return |
  |---|---|
  | S17 DAS 3:2 peek | −0.570% |
  | H17 | −0.219% vs S17 |
  | 6:5 | −1.353% vs 3:2 |
  | Late surrender | +0.086% |
  | ENHC | −0.682% |

  Hi-Lo gains about 0.45% per true count (Monte Carlo).

## Known limitations

- **Vision:**
  - Validated on synthetic frames only.
  - When it is unsure of a card's identity or of the view (pan, zoom, occlusion, a card moved, a frame-size change), the tracker invalidates the count rather than guessing. The aim is "never VALID and wrong", and it is met in most cases but not all. Measured on synthetic sessions:
    - **Stress oracle**, 7,168 sessions with perfect, dropped and unread detections: 15 VALID-and-wrong. The tracker before this rework had 330.
    - **Adversarial scenarios** (568 runs of ghosts, pans, zooms, nudges, slides, occluders and tight fans): 4 VALID-and-wrong. All 4 are tight fans (cards overlapping to 0.20–0.28 card widths) under heavy noise. The checks had no other failures.
    - **Checker sweep** (12 seeds × 3 noise levels): 33/36 VALID and exact. The other 3 are INVALID, never wrong; in that seed the synthetic renderer draws a split hand inside the neighbouring seat.
  - Remaining silent-miss cases:
    - A card that is never detected in any frame (fully covered, off-screen, or dealt during a stream stall) cannot be counted. Most of the remaining errors are this case.
    - Fans tighter than about 0.3 card widths under noise can undercount (about 2 in 13 sessions at 0.33 with medium noise).
  - The price is more invalidated counts. Heavy placement jitter, cards that occlude each other's index, low frame rates, and a hole card put down away from its spot all invalidate often. In a worst-case occlusion stress test, about 46% of sessions were invalidated. An identical round re-dealt on exactly the same spots is invalidated by design.
  - The checks assume hands fan to the right, as on the tested layouts.
  - Rule-dependent checks, such as whether the dealer may stand, need the table rules, and providers do not pass them yet.
  - Real use needs a measured layout and rank templates from your own labelled screenshots.
- **Advantage model:**
  - It is linear in true count (clipped at ±10) and does not model the extra advantage of deep counts.
  - Without `calibrate`, it uses an analytic prior fitted to our own simulations.
  - Index plays are Hi-Lo only (Illustrious 18 + Fab 4).
- **Risk of ruin** uses the diffusion approximation.
- **Paper betting** settles each hypothetical bet with a simulated hand dealt from the remaining shoe composition. It is not the observed round and is labelled as such.
- **Restarts:** after a restart, counts are never resumed. Tables come back incomplete until the next confirmed shoe.
- **No authentication:** the API has none. Run it on localhost or behind your own access control (docker-compose binds to 127.0.0.1). As a guard against other web pages driving it from your browser, every state-changing request must come from the dashboard's own origin (or one listed in `BJR_CORS_ORIGINS`) and carry `Content-Type: application/json`, and WebSocket connections from foreign origins are refused. Scripts should send `-H 'Content-Type: application/json' -d '{}'` on body-less POSTs.
- **Desktop notifications** need `notify-send` on the server. Browser notifications work regardless.

## Repository layout

```
blackjack-radar/
  ARCHITECTURE.md       interface contract between all modules
  Dockerfile, docker-compose.yml
  backend/bjradar/
    core/        cards, counting systems, rules, events, ShoeTracker
    sim/         basic strategy / EV calculator, numba simulator
    ev/          advantage model
    betting/     hypothetical bet sizing
    recognition/ OpenCV card recognition, frame tracker, banner OCR, Playwright source
    providers/   simulated, vision_sim, replay, structured_feed, screen, disabled real providers
    monitor/     TableManager (workers, reconnects, staleness, dedupe)
    storage/ alerts/ paper/ analytics/ api/ cli.py
  backend/tests/
  frontend/      React + TypeScript + Tailwind dashboard (src/, scripts/, screenshots/)
```
