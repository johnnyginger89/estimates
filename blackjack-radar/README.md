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
| Desktop watcher (read-only screenshots of regions of your own screen) | Implemented and tested with fake screens of synthetic tables. **No casino profile is calibrated.** The Pragmatic Play profiles (`pragmatic-blackjack-x`, `pragmatic-one-blackjack`) read the game's digital total badges and card icons, check themselves every hand, and unlock per table only after 300 hands in a row pass the self-check. Until then they give no recommendations. Their regions and the reader come from a SIMULATED look-alike and have **never been tested on a real Pragmatic Play stream**. The legacy `pragmatic-UNCALIBRATED` profile never unlocks |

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
| `record-screen` | Record a screen region to a frame directory (read-only), or `--from-video FILE` to convert a phone / OBS screen recording; `--list-monitors` |
| `evaluate-recording DIR --profile P` | Run the vision pipeline over a frame directory: rounds, cards, count timeline, events, `--overlays N`, accuracy against `--truth` |
| `render-synthetic-recording` | Write a synthetic frame directory with `truth.jsonl` (test data for `evaluate-recording`) |
| `benchmark-desktop` | CPU cost of one desktop table (grab + recognition) on your machine |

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
| `desktop` | Off | Read-only screenshots of regions of **your own screen** where you opened the tables yourself. Needs `BJR_DESKTOP_AUTHORIZED=true` and `desktop` in `BJR_PROVIDERS_ENABLED`. See [Watching your own casino windows](#watching-your-own-casino-windows-desktop) |
| `screen` | Off | Read-only screenshots of one page you are authorised to observe. Needs `BJR_SCREEN_URL`, `BJR_SCREEN_AUTHORIZED=true`, a measured layout, rank templates from your own labelled screenshots, and confirmed rules (`BJR_SCREEN_RULES`). It never logs in, clicks or types |
| **Pragmatic Play** | **Disabled** | No public or authorised observation API exists for this project. Its tables are only reachable inside logged-in operator sessions whose terms typically forbid automated observation and advantage tools. We do not scrape lobbies, log in or bypass protections, and no endpoint has been invented |
| **Evolution** | **Disabled** | Same blocker |
| **Playtech** | **Disabled** | Same blocker |

The provider adapters are modular: a new authorised source implements `ProviderAdapter.discover()` and `.stream()` and emits the core events. The same physical table offered by several casinos is merged using its physical key plus a card-sequence fingerprint.

## Watching your own casino windows (desktop)

This is the route for watching several live tables you play at, for example Pragmatic Play live blackjack at your casino:

- **You** log in to the casino in your own browser, as usual, and open the tables yourself, each in its own window or tab placed side by side.
- Blackjack Radar runs on the **same computer** and takes read-only screenshots of the screen rectangles you mark.
- It never logs in, clicks, types, moves the mouse, opens or navigates pages, automates a browser or works around anti-bot measures. It does not use or invent any casino API, and it never places bets.

> **Status: no casino profile is calibrated yet.** The recognition has only been validated on synthetic tables. The Pragmatic profiles `pragmatic-blackjack-x` and `pragmatic-one-blackjack` (see [Pragmatic Play profiles](#pragmatic-play-profiles-digital-badges-and-card-icons)) have not been tested on a real stream. The older `pragmatic-UNCALIBRATED` profile is a placeholder: its tables run (so you can check the alignment), but they are marked **UNCALIBRATED** and get no advantage, no bet recommendation and no alerts. Calibration needs a real recording from you (see [step 6](#6-make-a-calibration-recording-and-send-it)).

### 1. Install and start

Docker cannot see your screen, so this runs directly on your computer. You need Python 3.11+ and, for the dashboard, Node.js 20+.

- **macOS / Linux:** `scripts/start-desktop.sh`
- **Windows:** double-click `scripts\start-desktop.bat` (or run `powershell -ExecutionPolicy Bypass -File scripts\start-desktop.ps1`)

The script:
1. creates a virtual environment (`.venv-desktop`);
2. runs `pip install -e "backend[desktop,fast]"` (`desktop` installs `mss`, the screen-capture library);
3. builds the dashboard if Node.js is installed; otherwise it explains what is missing;
4. asks you to type `YES` to confirm that you are allowed to observe these windows;
5. starts the server with `BJR_PROVIDERS_ENABLED=desktop` and `BJR_DESKTOP_AUTHORIZED=true` on `http://127.0.0.1:8000`.

To do it by hand: `pip install -e "backend[desktop]"`, then `BJR_PROVIDERS_ENABLED=desktop BJR_DESKTOP_AUTHORIZED=true python -m bjradar serve`.

The server listens on 127.0.0.1 only, so only this computer can reach it. Screen snapshots and previews, and changes to the table list, are additionally refused to any client that is not on this computer, unless you set `BJR_DESKTOP_ALLOW_REMOTE=true`. Every `/api/desktop/*` request must also name this computer in its `Host` header (`localhost`, an IP address, or a name you list in `BJR_ALLOWED_HOSTS`): that stops a web page whose own domain resolves to 127.0.0.1 (DNS rebinding) from reading your screen through your browser. Do not expose this port: the API has no login.

Platform notes:
- **macOS:** screen capture needs permission. Go to System Settings > Privacy & Security > Screen & System Audio Recording (older versions: Screen Recording), enable the terminal app you started the script from, then quit and reopen it. Without the permission, captures show only the wallpaper or fail. On Retina displays, regions are in points and the capture is at full pixel resolution (the status shows `pixel_scale` 2).
- **Windows:** regions are in physical pixels, also at 125 % or 150 % display scaling, because the capture is DPI-aware. Mark the regions on the snapshot in the dashboard, which is already in physical pixels. If you change scaling, resolution or the monitor arrangement afterwards, mark the regions again. A region that no longer fits its monitor is reported as a capture error, never cropped.
- **Linux:** use an X11 session. Under Wayland, `mss` returns black frames or fails.
- **Black windows:** some browsers draw protected video black in screenshots when hardware acceleration is on. If the preview is black, turn off hardware acceleration in the browser that shows the tables. A region that stays black or uniform is treated as a lost connection and is never counted.
- **Frozen pictures:** live dealer video is never a still picture. If a region shows exactly the same picture for 5 seconds (or 10 captures at low frame rates), for example because the stream stalled or the browser paused a background tab, the table is treated as a lost connection and its count becomes invalid until the next shuffle. Keep the table windows visible and not minimised; some browsers throttle hidden tabs. A frozen video with a moving overlay (a countdown drawn over it inside the region) is not detected.

### 2. Open the tables yourself

Open each table in its own browser window and arrange the windows so that none overlaps another. Two enabled regions that cover mostly the same area are refused (one table marked twice would be counted as two tables). Size matters more than the number of tables: the synthetic profile is reliable from about **1200 px** table width, and at 960 px it already invalidates counts rather than reading them. Two large windows give better counts than six small ones. Do not move, resize, zoom or cover a window after you have marked it.

### 3. Mark the regions

Open the **Screen tables** page in the dashboard. Its API is `GET /api/desktop/status`, `POST /api/desktop/snapshot`, `GET`/`PUT /api/desktop/tables` and `POST /api/desktop/tables/{id}/preview`; you can also edit `desktop_tables.json` by hand: `{"version": 1, "tables": [{"id": "t1", "name": "Blackjack 3", "monitor": 1, "region": [x, y, w, h], "profile": "pragmatic-UNCALIBRATED", "enabled": true}]}` with the region relative to the monitor. On the page:
1. Pick a monitor; a snapshot of it is shown.
2. Drag a rectangle around the table area of each window: the felt with the dealer's and players' cards and the shoe / banner area, without browser bars.
3. Give each table a name and choose a profile.
4. Use **Preview** to check the alignment. It draws the profile's regions (dealer, seats, burn, banner) and the detected cards on a fresh capture. The dealer and seat boxes must sit on the card positions.
5. Save. Tables start immediately; adding, removing or editing one does not restart the others.

![Screen tables page on the FAKE synthetic screen: three marked regions, two on the calibrated synthetic profile, one on the uncalibrated placeholder](docs/screenshots/screen-tables.png)

The screenshot shows the page against the development fake screen (`BJR_DESKTOP_FAKE=synthetic`), so everything in it is labelled SIMULATED. Boxes can be moved by dragging and nudged with the arrow keys; the x / y / w / h fields take exact values. **Start** / **Stop** switch one saved table on or off without touching the others.

The tables then appear on the Dashboard with a `VISION` source label, plus `UNCALIBRATED` where that applies. Each table's count starts **incomplete** and becomes valid only after a shuffle has been seen, which is the same rule as for every other source.

### 4. What "uncalibrated" means

A profile describes how one game looks on screen: where the dealer's and players' cards are (`layout.json`), what the rank symbols look like (`templates.npz`), and the game rules (`rules.json`). A profile is *calibrated* only when its layout and templates were measured on real recordings of that game and `evaluate-recording` showed that the cards are read correctly.

An uncalibrated profile may misread or miss cards, so its tables:
- are always grey;
- show no advantage figure at all (the API returns `advantage: null`), no hypothetical wager and no paper bets; their count is shown but is unverified;
- send no alerts of any kind.

Rules are a separate gate: they are unconfirmed (no recommendation) until `rules.json` says `"rules_confirmed": true`, which should only be set after you have read the game's rules panel.

### 5. Honest notes before you rely on it

- **The edge is small.** Online live blackjack typically uses 8 decks cut at about 50 % penetration. A positive count is rare and short-lived, and the advantage at a high count is a fraction of a percent. Most of the time every table is red or grey. Watching more tables only helps when each one is read correctly.
- **Casino terms commonly prohibit software aids** such as counting tools, and the casino may close accounts or withhold winnings. Whether to use it is your decision and your responsibility.
- **Read-only by design.** No code path in Blackjack Radar can click, type or bet; you place every bet yourself.
- **Never VALID-and-wrong is the goal, but not guaranteed.** See [Known limitations](#known-limitations). On a real game, the accuracy is unknown until it has been measured on a recording.

### 6. Make a calibration recording and send it

What to capture, about 10 to 15 minutes of one table:
- the table at the size you will use for watching it;
- at least one **shuffle / new shoe**, including the screen or message the game shows during it;
- several complete rounds, including splits or doubles if they happen;
- the game's **rules panel** (open it once, or take a screenshot of it): decks, dealer stands or hits on soft 17, blackjack payout, doubling, splitting, surrender, and when the shoe is shuffled.

Either record the region directly:

```bash
cd backend
python -m bjradar record-screen --list-monitors
python -m bjradar record-screen --monitor 1 --region 100,120,1280,720 --minutes 15 --fps 2 --out ~/bjr-recording
# or the region of a table you already marked: --table <id>
```

It prints the frame size, an estimate of the disk use (`--format jpg` is much smaller than PNG) and its progress.

Or record with your phone or OBS and convert the video:

```bash
python -m bjradar record-screen --from-video screen.mp4 --fps 2 --out ~/bjr-recording [--crop x,y,w,h] [--start-s 30]
```

A `--crop` must lie completely inside the video picture; it is refused, never clipped. Recordings of the development fake screen (`record-screen --fake`) are labelled `"source": "fake-screen", "simulated": true` and shown as SYNTHETIC by `evaluate-recording`: never send one as a calibration recording.

The output is a frame directory: `meta.json`, `frames.jsonl` and `frames/000000.png`, and so on. Compress it and send it together with the rules panel screenshot. With it we can measure a layout, build rank templates from labelled frames and check the result:

```bash
python -m bjradar evaluate-recording ~/bjr-recording --profile pragmatic-UNCALIBRATED --overlays 20
python -m bjradar evaluate-recording ~/bjr-recording --profile <calibrated profile> --truth truth.jsonl
```

`evaluate-recording` prints:
- the cards recognised in each round;
- the count status timeline and the events (shuffle evidence, view gaps, missed cards);
- with `--overlays N`, N detection overlay images;
- with a truth file, exact metrics: cards correct, missed and wrong, rounds exact, and **VALID-and-wrong rounds**. Truth rounds are matched to detected rounds by their cards, so a round the pipeline never saw (a freeze or capture gap) is reported as *not detected* rather than as misreads of every later round.

The truth file format is documented in `bjradar/recognition/recording.py`. Each line is one round, `{"round": 0, "cards": ["K", "7", "10h", ...]}`, or slot objects `{"seat": 1, "hand": 0, "position": 0, "rank": "T"}`.

To try the evaluator without a recording: `python -m bjradar render-synthetic-recording --out /tmp/syn`, then `python -m bjradar evaluate-recording /tmp/syn --profile synthetic-demo`. Synthetic data is labelled as such.

### Pragmatic Play profiles (digital badges and card icons)

**Nothing in this section has been tested on a real Pragmatic Play stream.** It was built and tested only against a SIMULATED look-alike renderer.

Pragmatic Play's live blackjack draws crisp digital UI over the video. Text and icons drawn by the game are much easier to read reliably than filmed cards:
- **Blackjack X style** (`pragmatic-blackjack-x`): a rounded total badge under every seat hand and above the dealer's hand. Soft totals look like `7/17`, a natural is `BJ`, and a split seat shows two badges.
- **ONE Blackjack style** (`pragmatic-one-blackjack`): rows of small digital card icons for the dealer and for "your hand", each with a total.

Each profile's `layout.json` describes these regions under `extra.digital`, as fractions of the table region you mark. They therefore scale with the window size, as long as you mark exactly the game's 16:9 video/table area. The regions come from the look-alike renderer and were **not measured on the real game**.

Both profiles say `calibrated: false` and `calibration_mode: "earned_per_table"`. A table earns trust automatically, by checking its own readings every hand, before it gets any advice (see [Pragmatic tables (self-calibrating, untested on real streams)](#pragmatic-tables-self-calibrating-untested-on-real-streams)). Until then it is UNCALIBRATED: no advantage, no recommendation and no alerts.

Rules (`rules.json`, `rules_confirmed: false`) and their public sources:
- From Pragmatic Play's public Blackjack X page: 8 decks, a cutting card and a shoe reshuffle.
- From the felt text in Pragmatic's public marketing images: dealer stands on all 17s, and blackjack pays 3:2.
- From the public ONE Blackjack page: Six Card Charlie. For ONE Blackjack, 8 decks and the cut-card shoe are not stated publicly, so its shuffle method is `unknown`.
- Everything else is marked **UNCONFIRMED**: doubling, splitting, surrender, the hole-card rule (assumed: no hole card) and where the cut card is placed.

**How you check it on your own computer** (nothing leaves your machine; no recording has to be sent):
1. Open a Pragmatic table in your own browser, logged in as usual, and size the window so that the table area is at least 1200 px wide.
2. On **Screen tables**, mark exactly the game's video/table area. Choose `pragmatic-blackjack-x` (or `pragmatic-one-blackjack`) and click **Preview**.
3. In the preview, the magenta boxes `BD`, `B1` to `B7` are the badge regions, the cyan boxes `Idealer` / `Iplayer` are the icon rows and `Bplayer` is the player total. Check that every badge or icon row you see falls inside its box at the window size you use. If it does not, these regions do not fit your casino's version of the game: do not use the profile.
4. Read the game's rules panel and compare it with `rules.json`.

To get SIMULATED test data with full ground truth (per frame: badge texts, totals, boxes and occlusions; per round: every card with its value and Hi-Lo tag), run:

```bash
python -m bjradar render-synthetic-recording --style pragmatic-x --out /tmp/ppx
```

Use `--style pragmatic-one` for the ONE look-alike. The development fake screen (below) also shows one window of each style. The look-alike is generic: no logo or artwork from the real game is used.

### Pragmatic tables (self-calibrating, untested on real streams)

**Nothing here has been tested on a real Pragmatic Play stream.** All of it was built and measured on the SIMULATED look-alike renderer. Whether it works on the real game is unknown until you check it on your own computer (steps below). Until a table has proven itself, it gives no advantage, no recommendation and no alerts, exactly like an uncalibrated table.

**What it reads.** Only the game's crisp digital UI, inside the region you marked:
- **Blackjack X** (`pragmatic-blackjack-x`): the total badge of every seat hand and of the dealer (`9`, `7/17`, `BJ`, `24`).
- **ONE Blackjack** (`pragmatic-one-blackjack`): the dealer's and "your hand" rows of card icons (`A`, `2`-`10`, `J`, `Q`, `K`), plus the total badges as a cross-check.

Each badge is found as a closed rounded pill. Its glyphs are matched against font templates and, later, against templates learnt on that table. A reading counts only after it is identical for 3 frames in a row. A badge with anything foreign on it (a chat pop-up, a cut-off pill) is unreadable, never guessed.

**How cards are counted (and when the count is invalidated instead).** Hi-Lo needs only each card's value (2-6 = +1, 7-9 = 0, ten-valued and ace = -1):
- ONE: every new icon is a card with its rank.
- X: a badge change becomes card VALUES (`CardObserved` with `value`, never a rank) only when it is unambiguous:
  - exactly one set of cards explains the change, and no longer explanation can exist (e.g. `10` -> `BJ` is one ace);
  - or the change was SEEN ARRIVING within 1.25 s (the old total was read shortly before the new one, with no lost/black frame and at most 2 unreadable frames in between), which is taken as one card. This is an **unconfirmed assumption** about the real game: that two cards never reach one hand that fast. Set `single_card_window_s` to `0` in the profile to switch it off.
  - The first cards of a hand are counted the same way: the look-alike shows a total after every card, so the first badge (`7`) is one card seen arriving. A badge that first appears already holding two cards counts only if one set of values explains it (`2/12` = two aces, `BJ` = an ace and a ten-valued card); otherwise (`12` could be 2+10, 3+9, ...) both cards are missed. The split of a two-card total is never guessed.
- Everything else produces `CardMissed` and the count becomes INVALID, never a guess. That includes:
  - several possible explanations (e.g. `10` -> `20` seen only after a gap);
  - a total that went down;
  - a badge that vanished and came back different;
  - a split that does not show the pair, or an unexpected number of badges;
  - a hand whose history is unknown;
  - a badge still unreadable when the round ends;
  - a player hand that ended with one card.
  - a change across lost (black) frames, even a quick one: two cards may have landed meanwhile (found on the look-alike: a hole-card reveal and a dealer draw hidden by one dropout);
  - ONE: a new deal that appears without the table being seen clearing (e.g. under a pop-up): the old round is closed as unverified and its count invalidated, not reported as a mismatch.
- A clean split (`8+8` -> two `8` badges) is followed as a split.
- **ONE Blackjack: cards drawn for other players.** Everyone shares one hand. Cards drawn for players who keep hitting after you stood are most likely not shown to you; this is unconfirmed either way. By default a ONE round therefore keeps the count only when nobody could have drawn more than you saw: your hand was a natural, busted, or reached six cards. Otherwise it is invalidated. In practice the ONE count is INVALID most of the time. Set `one_all_cards_visible: true` in the profile only if you verified on the real game that every card drawn appears in your view. On the look-alike, switching it on when it is not true gives VALID-and-wrong counts.

**The self-check, every round.** When the table clears, the round is checked:
- the card values must explain the totals: in ONE, the final badge must equal the icons' total;
- no card may follow 21 or a bust;
- the dealer must stand on 17 and must draw below 17 while a player hand is live (S17).

Each round gets one of these results:
- **reconciled**: everything agrees;
- **mismatch**: two readings contradict each other (the count is invalidated and the mismatch recorded);
- **unverified**: something could not be checked, e.g. a badge was unreadable at the end;
- **empty**.

Glyphs and icons from fully reconciled rounds are learnt as per-table templates. Learnt templates are only used once every candidate character has 3 samples. When font and learnt templates disagree, the glyph is unreadable. Crops of the filmed cards are not learnt: on X a badge change establishes only a card's value (a ten could be T, J, Q or K), which cannot label a rank template, and the filmed-card recogniser is not used on these tables by default (see Known limitations).

**The per-table gate.** Each table + profile has its own state in `<data dir>/self_calibration/<table>__<profile>.json`, plus a `.templates.npz` file:
- It starts as **LEARNING n/300**.
- After `BJR_SELF_CALIBRATION_HANDS` (default 300) **consecutive reconciled rounds** with no mismatch, it becomes **SELF-CALIBRATED** and the row is treated as calibrated.
- Any mismatch relocks the table and restarts the streak. The history is kept.
- Marking a region of another size also relocks.
- Unverified rounds neither advance nor reset the streak.
- The state survives restarts.
- The Screen tables page and the Dashboard row show the status, hands verified, mismatches and an accuracy meter.

Even a self-calibrated table still needs `rules_confirmed` (and for ONE a known shuffle method) before it can show advice. `synthetic-demo` stays calibrated as before.

**Check it on your own computer** (nothing leaves your machine):
1. Open the table yourself in your browser and mark exactly the game's video/table area on **Screen tables**. Use at least 1200 px width.
2. Choose `pragmatic-blackjack-x` or `pragmatic-one-blackjack` and click **Preview**. The preview lists what the reader sees in each region (`digital_reading` in the API) and draws the regions.
3. Start the table and leave it in LEARNING. Watch the mismatch count. If mismatches keep appearing, or LEARNING stays near 0 because most rounds are unverified, the reader does not fit your version of the game: do not trust it.
4. Record a session and check it offline:
   ```bash
   python -m bjradar record-screen --table <id> --minutes 20 --out ~/pp_rec
   python -m bjradar evaluate-recording ~/pp_rec --profile pragmatic-blackjack-x
   ```
   This prints the self-check agreement (reconciled / (reconciled + mismatch)), the rounds by result, why cards were missed, and what the gate would have done. It writes nothing to the data dir. With a simulated recording (`render-synthetic-recording --style pragmatic-x`) it also compares every VALID count with the truth.

**Measured on the SIMULATED look-alike** (3 seeds x 20 rounds per row, 1200 px unless stated; `tests/test_digital_reader.py` runs the same harness). Rounds are self-check results. "Round ends VALID and right" is low wherever one missed card invalidates the rest of the shoe (by design), and on a mid-shoe join (INCOMPLETE until the next shoe). ONE stays INVALID because of the hidden draws of other players (see above). Across every row: **0 VALID-and-wrong** round ends and, after the fixes below, 0 mismatches.

| Table | Condition | Rounds | Reconciled | Mismatch | Unverified | Round ends VALID and right | VALID and wrong | Most common reasons a card was missed |
|---|---|---|---|---|---|---|---|---|
| X | clean frames | 57 | 57 | 0 | 0 | 57/57 | **0** | none |
| X | 2-frame badge cross-fades | 57 | 57 | 0 | 0 | 57/57 | **0** | none |
| X | heavy video noise | 57 | 57 | 0 | 0 | 57/57 | **0** | none |
| X | hidden hole card, revealed later | 57 | 57 | 0 | 0 | 57/57 | **0** | none |
| X | joined mid-shoe | 57 | 57 | 0 | 0 | 2/57 | **0** | none |
| X | chat pop-ups over badges (15%) | 57 | 18 | 0 | 39 | 1/57 | **0** | ambiguous 51, hand history unknown 36, total badge unreadable at the end of the round 8 |
| X | black dropouts (10%) | 49 | 1 | 0 | 48 | 0/49 | **0** | hand history unknown 197, ambiguous 129, total badge unreadable at the end of the round 30 |
| X | 960 px, blurred/compressed UI | 57 | 1 | 0 | 56 | 0/57 | **0** | ambiguous 81, hand history unknown 52, total badge unreadable at the end of the round 48 |
| X | pop-ups + dropouts + fades + hole card at 960 px, heavy noise, degraded UI | 52 | 0 | 0 | 52 | 0/52 | **0** | ambiguous 152, hand history unknown 122, total badge unreadable at the end of the round 33 |
| ONE | clean frames | 57 | 55 | 0 | 2 | 1/57 | **0** | ONE: hidden draws of other players 41 |
| ONE | 2-frame badge cross-fades | 57 | 55 | 0 | 2 | 1/57 | **0** | ONE: hidden draws of other players 41 |
| ONE | heavy video noise | 57 | 55 | 0 | 2 | 1/57 | **0** | ONE: hidden draws of other players 41 |
| ONE | hidden hole card, revealed later | 57 | 57 | 0 | 0 | 0/57 | **0** | ONE: hidden draws of other players 49 |
| ONE | joined mid-shoe | 57 | 57 | 0 | 0 | 0/57 | **0** | ONE: hidden draws of other players 44 |
| ONE | chat pop-ups over badges (15%) | 57 | 43 | 0 | 14 | 1/57 | **0** | ONE: hidden draws of other players 42, icons not fully seen 13, round end not seen 1 |
| ONE | black dropouts (10%) | 57 | 32 | 0 | 25 | 1/57 | **0** | icons not fully seen 46, ONE: hidden draws of other players 42, round end not seen 7 |
| ONE | 960 px, blurred/compressed UI | 57 | 6 | 0 | 51 | 1/57 | **0** | ONE: hidden draws of other players 41, icons not fully seen 2 |
| ONE | pop-ups + dropouts + fades + hole card at 960 px, heavy noise, degraded UI | 57 | 5 | 0 | 52 | 0/57 | **0** | ONE: hidden draws of other players 49, icons not fully seen 31, round end not seen 4 |
| ONE | ONE: your row stops after 2 cards | 57 | 57 | 0 | 0 | 0/57 | **0** | ONE: hidden draws of other players 52 |

How X cards were counted over all rows: cadence 3804, single 963, multiset 2 (`cadence` = one card seen arriving, `single` = only one card can explain the change, `multiset` = only one set of values can). Three defects were found by this sweep and fixed before these numbers: a quick change across a dropout was taken as one card (now "not seen arriving"), and cards established as a set were checked in sorted order (a false "dealer drew on 17" mismatch), and a ONE round whose clearing was hidden by a pop-up was reported as a mismatch (it is now a missed round end, unverified).

What this means for the gate: on clean or noisy-but-uninterrupted pictures X reconciles every round and unlocks after 300 hands; with frequent pop-ups, dropouts or a small blurred window most rounds are unverified, the streak grows slowly or not at all, and the table stays in LEARNING (no advice), which is the intended failure mode.

### Cost per table

Measured on the 4-core cloud VM used for development, with a fake screen of synthetic tables, a busy table (7 seats), medium noise, and `python -m bjradar benchmark-desktop --fake`:

| Table region | Recognition, wall time per frame | CPU per frame (OpenCV single-threaded) |
|---|---|---|
| 1200x675 | 49 ms | not measured |
| 1600x900 | 60 to 78 ms | 74 ms |
| 1920x1080 | 67 ms | not measured |

At 2 frames/s, one 1600x900 table therefore costs about **15 % of one core** for recognition, plus the screen grab. The grab could not be measured here because the VM has no display; run `benchmark-desktop --region ...` on your machine.

With OpenCV's default multi-threading, the process CPU time per frame is about 3 times higher (about 225 ms at 1600x900) for the same wall time, because of thread overhead.

Your browser decoding several live video streams usually costs more than Blackjack Radar does.

**Recommended:** at most **6 tables** at once (saving more returns a warning; the hard limit is `BJR_DESKTOP_MAX_TABLES`, default 12), each at least 1200 px wide, at 2 fps. `GET /api/desktop/tables` reports the measured grab and recognition time of each table.

### Development: the fake screen

`BJR_DESKTOP_FAKE=synthetic` (with `BJR_DESKTOP_AUTHORIZED=true` and `desktop` enabled) replaces the real screen with a fake one:
- two fake monitors with four synthetic table windows, plus two SIMULATED Pragmatic-style windows (Blackjack X look-alike and ONE look-alike; use the profiles `pragmatic-blackjack-x` / `pragmatic-one-blackjack`);
- every row it produces is labelled SIMULATED;
- `GET /api/desktop/status` lists where the fake windows are.

It is used by the tests and the dashboard's end-to-end run, and is never enabled by default.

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
| `BJR_DESKTOP_AUTHORIZED` | `false` | your acknowledgement that you may observe the windows you mark; nothing is captured without it |
| `BJR_DESKTOP_CONFIG` | `<data dir>/desktop_tables.json` | the desktop table list (edited from the Screen tables page) |
| `BJR_DESKTOP_FPS` | `2` | screenshots per second per desktop table |
| `BJR_DESKTOP_MAX_TABLES` | `12` | hard limit of configured desktop tables (6 or fewer recommended) |
| `BJR_DESKTOP_PROFILES_DIR` | `<data dir>/profiles` | your own table profiles (the built-in ones are always available) |
| `BJR_DESKTOP_ALLOW_REMOTE` | `false` | serve screen snapshots / previews to, and accept table-list changes from, other computers (refused by default) |
| `BJR_ALLOWED_HOSTS` | unset | extra `Host` names the `/api/desktop/*` endpoints answer to, besides `localhost`, IP addresses and `BJR_HOST` (DNS-rebinding guard) |
| `BJR_DESKTOP_FAKE` | unset | development / tests only: `synthetic` replaces the screen by a fake screen of synthetic tables (rows labelled SIMULATED) |

## Tests

```bash
cd backend
python -m pytest -q -m "not slow"      # 952 tests (947 pass, 5 skipped here), about 12 min on 4 cores
python -m pytest -q -m slow            # long statistical / vision sweeps
BJR_TEST_POSTGRES_URL=postgresql+asyncpg://... python -m pytest -q tests/test_storage.py

cd ../frontend
npm run typecheck && npm test && npm run build
npm run e2e                            # real backend + Playwright end-to-end (incl. Screen tables on the FAKE screen)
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
- **Desktop watcher** (`tests/test_desktop.py`, fake screens): three tables on one fake monitor read exactly and VALID, mid-shoe join stays incomplete, a moved window, a blank region or a frozen picture is never counted, one window marked twice is refused, grab errors reconnect, HiDPI scale, uncalibrated profiles give no recommendation or alert, config validation, runtime add / remove / edit, the desktop API (locality, CSRF, foreign `Host` names, profile names only, refusal when not authorised), recorder, video conversion (crop checks) and evaluator (round alignment), and a check that no input or automation module is imported.
- **Platform:**
  - providers, including structured-feed sequencing and dedupe;
  - monitor reconnects, staleness and recovery;
  - storage on SQLite and PostgreSQL;
  - alerts dedupe and re-arm;
  - paper ledger statistics, analytics and CSV export;
  - every API endpoint and the WebSocket.
- **Pragmatic digital UI** (`tests/test_digital_reader.py`, SIMULATED look-alike only):
  - value-only events in the shoe tracker;
  - badge-text conventions and the ambiguity rules (ambiguous, decreasing, unclear-split and unseen-gap changes invalidate);
  - exact reading of badges and icons;
  - exact counts on clean frames for both variants;
  - never VALID-and-wrong under pop-ups, dropouts, fades, hole cards, mid-shoe joins, degraded UI at 960 px and heavy noise (more seeds and the ONE viewer-autostand case under `-m slow`);
  - a change across lost frames is not taken as one card; a ONE deal that appears without the table clearing is a missed round end; cards established as a set are not order-checked;
  - the optional filmed-card cross-check (resolves an ambiguity only with confident matching reads; a disagreement is a mismatch);
  - the gate's lock / unlock / relock and persistence;
  - the desktop wiring (LEARNING until unlocked, persisted across restarts, a preview of an unsaved region does not relock) and, through the TableManager, that a LEARNING row has no advantage and no wager;
  - `evaluate-recording` for digital profiles.
- **Dashboard:** frontend unit tests (142) and a live end-to-end run.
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
- **Pragmatic digital UI reader** (see [its section](#pragmatic-tables-self-calibrating-untested-on-real-streams)):
  - Never tested on a real stream. Its regions, fonts and timing come from a look-alike.
  - It relies on unconfirmed assumptions about the real game, each of which turns into invalidated counts (not wrong counts) when it is too strict, and into risk when it is too loose:
    - two cards never reach one hand within 1.25 s;
    - fades last fewer than 3 frames;
    - a new total stays on screen for more than 2 frames;
    - X shows a total after every card.
  - On the look-alike the reader is weak on small or blurred pictures: at 960 px with a compressed UI only 1 of 57 X rounds reconciled (none wrong). Frequent black dropouts or pop-ups also leave most rounds unverified. Such a table stays in LEARNING; use a window at least 1200 px wide and keep chat and pop-ups away from the badges.
  - ONE Blackjack most likely hides the cards drawn for other players after you stood. Its count is therefore INVALID in most rounds unless you confirm otherwise.
  - The filmed-card cross-check (`cross_check_filmed` in the profile's `digital_reader`) is implemented but OFF by default. The filmed-card classifier was made for the synthetic demo table; on the Pragmatic look-alike it made 5 reads in 3 rounds, all at confidence 0.67 or lower and mostly in the wrong slot, and it costs about 90 ms per frame. When switched on, only reads at confidence 0.97 or higher are used: to resolve a total change that is otherwise ambiguous, and as a round-end check (a disagreement is a mismatch).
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
    recognition/ OpenCV card recognition, frame tracker, banner OCR, Playwright source,
                 desktop capture (mss), fake screen, profiles, recordings / evaluator
    profiles/    desktop table profiles (synthetic-demo, pragmatic-blackjack-x, pragmatic-one-blackjack, legacy pragmatic-UNCALIBRATED)
    providers/   simulated, vision_sim, replay, structured_feed, screen, desktop, disabled real providers
    monitor/     TableManager (workers, reconnects, staleness, dedupe)
    storage/ alerts/ paper/ analytics/ api/ cli.py
  backend/tests/
  frontend/      React + TypeScript + Tailwind dashboard (src/, scripts/, screenshots/)
  scripts/       start-desktop.sh / .ps1 / .bat: desktop watcher launchers for your own computer
```
