"""Command line: ``bjradar serve | simulate | benchmark | replay | record | calibrate``.

``bjradar benchmark`` is how capacity is *measured*: it runs N simulated tables
through the real TableManager (trackers, advantage/wager rows, alerts and
optionally persistence) at a chosen speed for a fixed duration and reports
events/s, latency, CPU and memory, then runs the vision pipeline benchmark.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import math
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Optional

__all__ = ["main", "run_benchmark"]


# ---------------------------------------------------------------------- helpers
def _rules_from_args(a) -> "TableRules":
    from bjradar.core.rules import DoubleRule, HoleCardRule, ShuffleMethod, SurrenderRule, TableRules

    return TableRules(
        decks=a.decks,
        dealer_hits_soft17=a.h17,
        blackjack_payout=a.bj,
        double_on=DoubleRule(a.double_on),
        double_after_split=not a.no_das,
        max_split_hands=a.max_split,
        resplit_aces=a.rsa,
        hit_split_aces=a.hsa,
        surrender=SurrenderRule(a.surrender),
        hole_card=HoleCardRule(a.hole),
        shuffle_method=ShuffleMethod.SHOE,
        rules_confirmed=True,
        penetration=getattr(a, "penetration", None),
    )


def _add_rule_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--decks", type=int, default=8)
    p.add_argument("--h17", action="store_true", help="dealer hits soft 17")
    p.add_argument("--bj", type=float, default=1.5, help="blackjack payout (1.5 = 3:2, 1.2 = 6:5)")
    p.add_argument("--double-on", default="any2", choices=["any2", "9-11", "10-11"])
    p.add_argument("--no-das", action="store_true")
    p.add_argument("--max-split", type=int, default=2)
    p.add_argument("--rsa", action="store_true")
    p.add_argument("--hsa", action="store_true")
    p.add_argument("--surrender", default="none", choices=["none", "late", "early"])
    p.add_argument("--hole", default="peek", choices=["peek", "enhc", "enhc_obo"])


def _parse_ramp(text: Optional[str]) -> dict[int, float]:
    if not text:
        return {}
    out: dict[int, float] = {}
    for part in text.split(","):
        k, v = part.split(":")
        out[int(k)] = float(v)
    return out


def _print(obj) -> None:
    print(json.dumps(obj, indent=2, default=str))


# ---------------------------------------------------------------------- serve
def cmd_serve(a) -> int:
    import uvicorn

    from bjradar.api import create_app
    from bjradar.config import Settings

    overrides: dict = {}
    if a.sim_tables is not None:
        overrides["sim_tables"] = a.sim_tables
    if a.speed is not None:
        overrides["sim_speed"] = a.speed
    if a.providers:
        overrides["providers_enabled"] = a.providers
    if a.db:
        overrides["database_url"] = a.db
    if a.replay:
        overrides["replay_files"] = a.replay
        overrides.setdefault("providers_enabled", "replay")
    settings = Settings(**overrides)
    host = a.host or settings.host
    port = a.port or settings.port
    logging.basicConfig(level=a.log_level.upper(), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    app = create_app(settings)
    uvicorn.run(app, host=host, port=port, log_level=a.log_level.lower())
    return 0


# ---------------------------------------------------------------------- simulate
def cmd_simulate(a) -> int:
    from bjradar.sim.engine import SimConfig, compare_penetrations, run_simulation

    rules = _rules_from_args(a)
    cfg = SimConfig(
        rules=rules,
        penetration=a.penetration,
        rounds=a.rounds,
        seed=a.seed,
        system=a.system,
        bet_ramp=_parse_ramp(a.ramp),
        min_units=a.min_units,
        max_units=a.max_units,
        wong_out_below=a.wong_out_below,
        use_deviations=a.deviations,
        insurance_at_tc=a.insurance_at,
        bankroll_units=a.bankroll_units,
        other_players=a.other_players,
        workers=a.workers,
    )

    def progress(f: float) -> None:
        if not a.quiet:
            print(f"\rprogress {f:6.1%}", end="", file=sys.stderr, flush=True)

    if a.compare:
        pens = [float(x) for x in a.compare.split(",")]
        res = compare_penetrations(cfg, pens, progress)
        out = [{"penetration": r["penetration"], **_sim_summary(r["result"])} for r in res]
    else:
        res = run_simulation(cfg, progress)
        out = res.model_dump(mode="json") if a.full else _sim_summary(res)
    if not a.quiet:
        print(file=sys.stderr)
    _print({"is_simulated": True, "rules": rules.short_label(), "result": out})
    return 0


def _sim_summary(res) -> dict:
    d = res.model_dump(mode="json")
    keys = ("rounds", "hands", "ev_per_round", "sd_per_round", "ci95_ev_per_round", "roi", "avg_bet_units", "hourly_ev_units",
            "hourly_sd_units", "risk_of_ruin_analytic", "risk_of_ruin_empirical", "max_drawdown_units", "elapsed_s",
            "hands_per_second", "engine", "workers")
    return {k: d[k] for k in keys}


# ---------------------------------------------------------------------- benchmark
def _realtime_event_rate(samples: int = 300) -> dict:
    """Events per second of one simulated table at speed 1 (measured from the dealing engine)."""
    from bjradar.providers.game import BlackjackGame
    from bjradar.providers.simulated import _base_specs

    total_t = 0.0
    total_e = 0
    for spec in _base_specs():
        g = BlackjackGame(spec.game_id, spec.profile, seed=7, start_mid_shoe=False)
        for d, e in g.events():
            total_t += d
            total_e += e is not None
            if g.rounds_played > samples // 10:
                break
    return {"events_per_table_per_s_at_speed_1": total_e / total_t, "sampled_events": total_e}


async def run_benchmark(
    n_tables: int,
    duration: float,
    *,
    speed: float = math.inf,
    db: bool = False,
    disconnects: bool = False,
    alerts: bool = True,
) -> dict:
    """Run ``n_tables`` simulated tables through the TableManager and measure throughput."""
    import psutil

    from bjradar.alerts.engine import AlertEngine
    from bjradar.config import Settings
    from bjradar.monitor.manager import TableManager
    from bjradar.providers import build_registry
    from bjradar.storage import Store

    tmp = tempfile.mkdtemp(prefix="bjr-bench-")
    settings = Settings(
        providers_enabled=["simulated"],
        sim_tables=n_tables,
        sim_speed=speed if math.isfinite(speed) else 1e9,
        sim_disconnect_prob=0.004 if disconnects else 0.0,
        worker_limit=max(n_tables, 1),
        database_url=None if db else "none",
        data_dir=Path(tmp),
        record_path=None,
    )
    registry = build_registry(settings, include_dedupe_demo=False)
    store = None
    if db:
        store = Store(settings.resolved_database_url)
        await store.init()
    manager = TableManager(settings, registry, store=store, alerts=AlertEngine() if alerts else None)
    proc = psutil.Process()
    proc.cpu_percent(None)
    rss0 = proc.memory_info().rss
    t0 = time.perf_counter()
    cpu0 = proc.cpu_times()
    await manager.start()
    peak_rss = rss0
    end = time.perf_counter() + duration
    while time.perf_counter() < end:
        await asyncio.sleep(0.5)
        peak_rss = max(peak_rss, proc.memory_info().rss)
    elapsed = time.perf_counter() - t0
    cpu1 = proc.cpu_times()
    events = manager.rate.total
    lat = manager.latency.summary()
    per_table = [st.events_total for st in manager.tables.values()]
    statuses: dict[str, int] = {}
    for st in manager.tables.values():
        statuses[st.tracker.status.value] = statuses.get(st.tracker.status.value, 0) + 1
    rows = manager.rows_computed
    row_ms = 1000.0 * manager.row_time_s / rows if rows else None
    await manager.stop()
    await registry.close()
    if store is not None:
        await store.close()
    cpu_s = (cpu1.user - cpu0.user) + (cpu1.system - cpu0.system)
    return {
        "tables": n_tables,
        "speed": "max" if not math.isfinite(speed) else speed,
        "duration_s": round(elapsed, 2),
        "persistence": "sqlite" if db else "off",
        "events_total": events,
        "events_per_s": round(events / elapsed, 1),
        "events_per_table_per_s": {
            "mean": round(sum(per_table) / len(per_table) / elapsed, 2) if per_table else 0,
            "min": round(min(per_table) / elapsed, 2) if per_table else 0,
            "max": round(max(per_table) / elapsed, 2) if per_table else 0,
        },
        "latency_ms": {k: (round(v, 3) if isinstance(v, float) else v) for k, v in lat.items()},
        "rows_computed": rows,
        "row_compute_ms_avg": round(row_ms, 3) if row_ms else None,
        "cpu_seconds": round(cpu_s, 2),
        "cpu_pct_of_one_core": round(100.0 * cpu_s / elapsed, 1),
        "rss_mb_start": round(rss0 / 2**20, 1),
        "rss_mb_peak": round(peak_rss / 2**20, 1),
        "count_status": statuses,
        "persist_errors": manager.persist_errors,
        "persist_dropped_rows": manager.persist_dropped,
    }


def cmd_benchmark(a) -> int:
    logging.basicConfig(level=logging.WARNING)
    speed = math.inf if a.speed in ("max", "inf") else float(a.speed)
    report: dict = {"host": {"cpu_count": os.cpu_count(), "python": sys.version.split()[0]}}
    rt = _realtime_event_rate()
    report["realtime"] = rt
    runs = []
    for n in a.tables:
        r = asyncio.run(run_benchmark(n, a.duration, speed=speed, db=a.db, disconnects=a.disconnects))
        if math.isfinite(speed):
            r["offered_events_per_s"] = round(n * speed * rt["events_per_table_per_s_at_speed_1"], 1)
        runs.append(r)
        if not a.quiet:
            print(f"tables={n}: {r['events_per_s']} events/s, p95 latency {r['latency_ms']['p95']} ms, "
                  f"CPU {r['cpu_pct_of_one_core']}% of one core, RSS {r['rss_mb_peak']} MB", file=sys.stderr)
    report["monitor"] = runs
    if a.vision_frames > 0:
        from bjradar.recognition.benchmark import benchmark as vision_benchmark

        report["vision"] = vision_benchmark(a.vision_frames, noise="medium", seed=0)
    report["notes"] = [
        "Single asyncio event loop (one core) runs every table worker, tracker, row computation and alert evaluation.",
        "At speed 'max' the numbers are the saturated throughput of one event loop; at a finite speed they show the "
        "CPU / latency cost of N tables at that pace (speed 1 = real time, about 0.5 events/s per table).",
        "Vision fps is per pipeline (one table) excluding frame rendering/capture.",
    ]
    _print(report)
    return 0


# ---------------------------------------------------------------------- replay / record
def cmd_replay(a) -> int:
    if a.serve:
        a.replay = [a.file]
        a.providers = "replay"
        a.sim_tables = None
        a.speed = None
        a.db = a.db_url
        os.environ["BJR_REPLAY_SPEED"] = str(a.speed_replay)
        return cmd_serve(a)
    from bjradar.core.counting import CountConfig
    from bjradar.core.shoe import ShoeTracker
    from bjradar.providers.replay import read_replay

    descs, events = read_replay(a.file)
    trackers: dict[str, ShoeTracker] = {}
    notices: dict[str, dict[str, int]] = {}
    for e in events:
        d = descs[e.table_id]
        tr = trackers.get(e.table_id)
        if tr is None:
            tr = trackers[e.table_id] = ShoeTracker(e.table_id, d.rules, CountConfig(system=a.system))
        for n in tr.apply(e):
            notices.setdefault(e.table_id, {})[n.kind] = notices.setdefault(e.table_id, {}).get(n.kind, 0) + 1
    out = []
    for tid, tr in trackers.items():
        s = tr.snapshot()
        out.append({
            "table_id": tid,
            "table_name": descs[tid].table_name,
            "is_simulated": descs[tid].is_simulated,
            "status": s.status.value,
            "issues": s.issues,
            "running_count": s.running_count,
            "true_count": s.true_count,
            "cards_counted": s.cards_counted,
            "shoes": len(tr.shoes),
            "rounds_in_shoe": s.rounds_in_shoe,
            "notices": notices.get(tid, {}),
        })
    _print({"file": str(a.file), "events": len(events), "tables": out})
    return 0


async def _record(n_tables: int, duration: float, speed: float, out: Path) -> dict:
    from bjradar.config import Settings
    from bjradar.monitor.manager import TableManager
    from bjradar.providers import build_registry
    from bjradar.providers.replay import EventRecorder

    settings = Settings(providers_enabled=["simulated"], sim_tables=n_tables, sim_speed=speed, database_url="none")
    registry = build_registry(settings, include_dedupe_demo=False)
    rec = EventRecorder(out)
    manager = TableManager(settings, registry, recorder=rec)
    await manager.start()
    await asyncio.sleep(duration)
    await manager.stop()
    await registry.close()
    rec.close()
    return {"file": str(out), "lines": rec.lines, "tables": n_tables, "events": manager.rate.total}


def cmd_record(a) -> int:
    _print(asyncio.run(_record(a.tables, a.duration, a.speed, Path(a.out))))
    return 0


# ---------------------------------------------------------------------- calibrate
def cmd_calibrate(a) -> int:
    from bjradar.ev.advantage import AdvantageModel

    rules = _rules_from_args(a)

    def progress(f: float) -> None:
        print(f"\rcalibrating {f:6.1%}", end="", file=sys.stderr, flush=True)

    m = AdvantageModel.calibrate(rules, a.system, a.rounds, workers=a.workers, penetration=a.penetration, progress_cb=progress)
    print(file=sys.stderr)
    d = m.to_dict()
    d.pop("per_tc", None)
    _print(d)
    return 0


# ---------------------------------------------------------------------- main
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="bjradar", description="Blackjack Radar - shoe monitoring, counting and EV analytics (hypothetical wagers only)")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("serve", help="run the API server (+ built frontend)")
    s.add_argument("--host")
    s.add_argument("--port", type=int)
    s.add_argument("--sim-tables", type=int)
    s.add_argument("--speed", type=float, help="simulated table speed multiplier")
    s.add_argument("--providers", help="comma-separated enabled providers (default: simulated,vision_sim)")
    s.add_argument("--db", help="database URL (default SQLite in the data dir; 'none' disables)")
    s.add_argument("--replay", nargs="*", help="replay files (enables the replay provider)")
    s.add_argument("--log-level", default="info")
    s.set_defaults(func=cmd_serve)

    s = sub.add_parser("simulate", help="Monte-Carlo simulation (prints JSON)")
    _add_rule_args(s)
    s.add_argument("--rounds", type=int, default=2_000_000)
    s.add_argument("--penetration", type=float, default=0.75)
    s.add_argument("--seed", type=int)
    s.add_argument("--system", default="hilo")
    s.add_argument("--ramp", help="bet ramp 'tc:units,...', e.g. '1:1,2:2,3:4,4:8'")
    s.add_argument("--min-units", type=float, default=1.0)
    s.add_argument("--max-units", type=float, default=12.0)
    s.add_argument("--wong-out-below", type=float)
    s.add_argument("--deviations", action="store_true", help="Illustrious 18 + Fab 4 (Hi-Lo)")
    s.add_argument("--insurance-at", type=float)
    s.add_argument("--bankroll-units", type=float, default=1000.0)
    s.add_argument("--other-players", type=int, default=0)
    s.add_argument("--workers", type=int, default=1)
    s.add_argument("--compare", help="comma-separated penetrations to compare")
    s.add_argument("--full", action="store_true", help="print the full SimResult")
    s.add_argument("--quiet", action="store_true")
    s.set_defaults(func=cmd_simulate)

    s = sub.add_parser("benchmark", help="measure monitor capacity with simulated tables + vision fps")
    s.add_argument("--tables", type=int, nargs="+", default=[10])
    s.add_argument("--duration", type=float, default=10.0)
    s.add_argument("--speed", default="max", help="'max' or a speed multiplier")
    s.add_argument("--db", action="store_true", help="include SQLite persistence")
    s.add_argument("--disconnects", action="store_true", help="enable simulated disconnects")
    s.add_argument("--vision-frames", type=int, default=100)
    s.add_argument("--quiet", action="store_true")
    s.set_defaults(func=cmd_benchmark)

    s = sub.add_parser("replay", help="replay a JSONL recording through the tracker (or serve it)")
    s.add_argument("file")
    s.add_argument("--system", default="hilo")
    s.add_argument("--serve", action="store_true", help="serve the replay through the API instead")
    s.add_argument("--speed-replay", type=float, default=1.0)
    s.add_argument("--host")
    s.add_argument("--port", type=int)
    s.add_argument("--db-url")
    s.add_argument("--log-level", default="info")
    s.set_defaults(func=cmd_replay)

    s = sub.add_parser("record", help="record simulated tables to a JSONL replay file")
    s.add_argument("--tables", type=int, default=4)
    s.add_argument("--duration", type=float, default=30.0)
    s.add_argument("--speed", type=float, default=20.0)
    s.add_argument("--out", required=True)
    s.set_defaults(func=cmd_record)

    s = sub.add_parser("calibrate", help="Monte-Carlo calibration of the advantage model for a rule set")
    _add_rule_args(s)
    s.add_argument("--system", default="hilo")
    s.add_argument("--rounds", type=int, default=10_000_000)
    s.add_argument("--workers", type=int, default=1)
    s.add_argument("--penetration", type=float)
    s.set_defaults(func=cmd_calibrate)
    return p


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
