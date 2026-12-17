"""Command line: ``bjradar serve | simulate | benchmark | replay | record | calibrate`` and the desktop
watcher tools ``record-screen | evaluate-recording | render-synthetic-recording | benchmark-desktop``.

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

# ---------------------------------------------------------------------- desktop watcher tools
def _err(msg: str) -> None:
    print(msg, file=sys.stderr)


def _desktop_grabber(fake: bool):
    from bjradar.recognition.desktop_source import MssGrabber

    if fake:
        from bjradar.recognition.desktop_fake import default_fake_screen

        _err("FAKE synthetic screen (no real screen is captured): SIMULATED data")
        return default_fake_screen()
    return MssGrabber()


def cmd_record_screen(a) -> int:
    from bjradar.recognition.desktop_source import DesktopUnavailable, parse_region, region_inside
    from bjradar.recognition.recording import convert_video, record_screen

    if a.from_video:
        if not a.out:
            _err("--out DIR is required")
            return 2
        try:
            crop = parse_region(a.crop) if a.crop else None
            meta = convert_video(a.from_video, a.out, fps=a.fps, crop=crop, start_s=a.start_s,
                                 max_s=a.minutes * 60.0 if a.minutes_given else None, image_format=a.format,
                                 jpeg_quality=a.jpeg_quality, overwrite=a.overwrite, log=_err)
        except (ValueError, FileNotFoundError, FileExistsError) as exc:
            _err(f"cannot convert the video: {exc}")
            return 2
        _err(f"done: {meta['frames']} frames in {a.out}")
        _print({k: meta[k] for k in ("frames", "fps", "frame_size", "bytes", "source")})
        return 0
    try:
        grabber = _desktop_grabber(a.fake)
        mons = grabber.monitors()
    except DesktopUnavailable as exc:
        _err(f"screen capture not available: {exc}")
        return 2
    if a.list_monitors:
        _print([m.to_dict() for m in mons])
        return 0
    if not a.out:
        _err("--out DIR is required")
        return 2
    if a.table:
        from bjradar.config import Settings
        from bjradar.providers.desktop import load_desktop_config

        cfgs = {t.id: t for t in load_desktop_config(Settings().resolved_desktop_config())}
        if a.table not in cfgs:
            _err(f"unknown desktop table {a.table!r} (configured: {sorted(cfgs)})")
            return 2
        monitor, region = cfgs[a.table].monitor, tuple(cfgs[a.table].region)
    else:
        if not a.region:
            _err("--region x,y,w,h (or --table ID) is required; see --list-monitors")
            return 2
        monitor, region = a.monitor, parse_region(a.region)
    mon = next((m for m in mons if m.index == monitor), None)
    if mon is None:
        _err(f"monitor {monitor} not found; monitors: {[m.index for m in mons]}")
        return 2
    if not region_inside(region, mon):
        _err(f"region {region} is not inside monitor {monitor} ({mon.width}x{mon.height})")
        return 2
    _err("Read-only screen recording: only pixels of the region are copied; nothing is clicked or typed. "
         "Record only windows you are allowed to record. Press Ctrl+C to stop early.")
    meta = record_screen(grabber, monitor, region, a.out, fps=a.fps, duration_s=a.minutes * 60.0,
                         image_format=a.format, jpeg_quality=a.jpeg_quality, overwrite=a.overwrite, log=_err)
    grabber.close()
    _err(f"done: {meta['frames']} frames in {a.out}")
    _print({k: meta.get(k) for k in ("frames", "fps", "frame_size", "bytes", "capture_errors", "blank_frames")})
    return 0


def cmd_evaluate_recording(a) -> int:
    from bjradar.recognition.profiles import ProfileError, resolve_profile
    from bjradar.recognition.recording import evaluate_recording, format_report, load_truth

    try:
        from bjradar.config import Settings

        profile = resolve_profile(a.profile, Settings().resolved_desktop_profiles_dir())
    except ProfileError as exc:
        _err(str(exc))
        return 2
    from bjradar.recognition.digital_pipeline import (evaluate_digital_recording, format_digital_report,
                                                       uses_digital_reader)

    if uses_digital_reader(profile):
        # digital UI profiles (pragmatic-*): reader + per-round self-check; truth = pp_rounds.jsonl if present
        drep = evaluate_digital_recording(a.dir, profile, joined_at_shoe_start=a.joined_at_shoe_start,
                                          max_frames=a.max_frames, required=a.self_calibration_hands, progress=_err)
        if a.json:
            _print(drep)
        else:
            print(format_digital_report(drep))
        return 0
    truth = load_truth(a.truth) if a.truth else None
    if truth is None and (Path(a.dir) / "truth.jsonl").is_file() and not a.no_truth:
        truth = load_truth(Path(a.dir) / "truth.jsonl")
        _err("using truth.jsonl found in the recording directory")
    rep = evaluate_recording(a.dir, profile, truth=truth, overlays=a.overlays, overlay_dir=a.overlay_dir,
                             joined_at_shoe_start=a.joined_at_shoe_start,
                             use_tesseract=False if a.no_tesseract else None, progress=_err,
                             max_frames=a.max_frames)
    if a.json:
        _print(rep)
    else:
        print(format_report(rep))
    return 0


def cmd_render_synthetic_recording(a) -> int:
    from bjradar.recognition.recording import render_synthetic_recording

    if a.style in ("pragmatic-x", "pragmatic-one"):
        from bjradar.recognition.pragmatic_synth import PPRender, render_pp_recording

        variant = a.style.split("-")[1]
        meta = render_pp_recording(a.out, variant, seed=a.seed, n_rounds=a.rounds,
                                   render=PPRender(width=a.width, height=a.height, noise=a.noise, seed=a.seed),
                                   image_format=a.format, overwrite=a.overwrite)
        _err(f"SIMULATED Pragmatic-style ({variant}) recording written to {a.out} "
             "(truth.jsonl, pp_rounds.jsonl, pp_frames.jsonl, pp_shoes.json) - not a real stream")
        _print({k: meta[k] for k in ("frames", "rounds", "frame_size", "source", "profile_hint")})
        return 0
    meta = render_synthetic_recording(a.out, seed=a.seed, n_rounds=a.rounds,
                                      seats=tuple(int(x) for x in a.seats.split(",")), noise=a.noise,
                                      shoe_change_after=a.shoe_change_after, width=a.width, height=a.height,
                                      image_format=a.format, overwrite=a.overwrite)
    _err(f"SYNTHETIC recording written to {a.out} (with truth.jsonl)")
    _print({k: meta[k] for k in ("frames", "rounds", "shoe_changes", "frame_size", "source")})
    return 0


def measure_desktop_cost(grabber, monitor: int, region, profile, *, frames: int = 40, fps: float = 2.0,
                         use_tesseract: Optional[bool] = None) -> dict:
    """CPU cost of one desktop table: grab + vision pipeline per frame, unpaced, on one thread."""
    from bjradar.recognition.pipeline import VisionPipeline

    pipe = VisionPipeline("bench", layout=profile.layout, classifier=profile.classifier(), rules=profile.rules,
                          use_tesseract=use_tesseract)
    grab_s: list[float] = []
    pipe_s: list[float] = []
    grab_cpu = pipe_cpu = 0.0
    wall0 = time.perf_counter()
    for i in range(frames):
        c0, t0 = time.process_time(), time.perf_counter()
        img = grabber.grab(monitor, tuple(region))
        c1, t1 = time.process_time(), time.perf_counter()
        pipe.process_frame(img, float(i) / fps)
        c2, t2 = time.process_time(), time.perf_counter()
        grab_s.append(t1 - t0)
        pipe_s.append(t2 - t1)
        grab_cpu += c1 - c0
        pipe_cpu += c2 - c1
    wall = time.perf_counter() - wall0
    cores = os.cpu_count() or 1
    # process CPU time (all threads: OpenCV parallelises internally, so this can exceed wall time)
    per_frame_cpu = (grab_cpu + pipe_cpu) / frames
    pct = per_frame_cpu * fps * 100.0
    return {
        "frames": frames,
        "frame_size": [int(region[2]), int(region[3])],
        "grab_ms": round(1000 * sum(grab_s) / frames, 1),
        "pipeline_ms": round(1000 * sum(pipe_s) / frames, 1),
        "grab_cpu_ms": round(1000 * grab_cpu / frames, 1),
        "pipeline_cpu_ms": round(1000 * pipe_cpu / frames, 1),
        "cpu_ms_per_frame": round(1000 * per_frame_cpu, 1),
        "wall_ms_per_frame": round(1000 * wall / frames, 1),
        "fps": fps,
        "cpu_pct_of_one_core_per_table": round(pct, 1),
        "cpu_cores": cores,
        "max_tables_at_50pct_of_all_cores": int((0.5 * cores * 100.0) // max(pct, 1e-6)),
    }


def cmd_benchmark_desktop(a) -> int:
    from bjradar.recognition.desktop_source import parse_region
    from bjradar.recognition.profiles import resolve_profile

    if a.fake:
        # lockstep fake screen: every grab shows the next frame of a busy synthetic session (cards on the table)
        from bjradar.recognition.desktop_fake import FakeWindow, SyntheticScreen, session_steps
        from bjradar.recognition.synth import generate_session

        w, h = (parse_region(a.region)[2:] if a.region else (1200, 675))
        sess = generate_session(seed=1, n_rounds=10, seats=(1, 2, 3, 4, 5, 6, 7), frames_per_step=1, clear_frames=1)
        win = FakeWindow("bench", 1, 0, 0, w, h, noise="medium", script=session_steps(sess))
        grabber = SyntheticScreen({1: (w, h + 40)}, [win], mode="lockstep")
        _err("FAKE synthetic screen (no real screen is captured): SIMULATED data")
        monitor, region = 1, win.content_region
    else:
        grabber = _desktop_grabber(False)
        if not a.region:
            _err("--region x,y,w,h is required")
            return 2
        monitor, region = a.monitor, parse_region(a.region)
    res = measure_desktop_cost(grabber, monitor, region, resolve_profile(a.profile), frames=a.frames, fps=a.fps)
    res["capture_backend"] = getattr(grabber, "kind", "?")
    if a.fake:
        res["note"] = ("fake screen: grab_ms is rendering the synthetic table, not a screen grab; "
                       "pipeline_ms / cpu_ms_per_frame include it - compare pipeline_ms")
    grabber.close()
    _print(res)
    return 0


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

    s = sub.add_parser("record-screen", help="record a screen region (read-only) or convert a video to a frame directory")
    s.add_argument("--list-monitors", action="store_true", help="print the monitors and exit")
    s.add_argument("--monitor", type=int, default=1)
    s.add_argument("--region", help="x,y,w,h in the monitor's screen coordinates")
    s.add_argument("--table", help="use the region of this desktop table id (desktop_tables.json)")
    s.add_argument("--minutes", type=float, default=None, help="recording length (default 15)")
    s.add_argument("--fps", type=float, default=2.0)
    s.add_argument("--out", help="output directory (must be empty or new)")
    s.add_argument("--format", default="png", choices=["png", "jpg"])
    s.add_argument("--jpeg-quality", type=int, default=95)
    s.add_argument("--overwrite", action="store_true")
    s.add_argument("--from-video", help="convert a screen recording (mp4 / mov / mkv) instead of recording")
    s.add_argument("--crop", help="(video) x,y,w,h crop of the table area in video pixels")
    s.add_argument("--start-s", type=float, default=0.0, help="(video) start offset in seconds")
    s.add_argument("--fake", action="store_true", help=argparse.SUPPRESS)  # development: fake synthetic screen
    s.set_defaults(func=cmd_record_screen)

    s = sub.add_parser("evaluate-recording", help="run the vision pipeline over a frame directory and report accuracy")
    s.add_argument("dir")
    s.add_argument("--profile", required=True, help="profile name or directory")
    s.add_argument("--truth", help="truth.jsonl (default: DIR/truth.jsonl if present)")
    s.add_argument("--no-truth", action="store_true", help="ignore DIR/truth.jsonl")
    s.add_argument("--overlays", type=int, default=0, help="write N detection overlay images")
    s.add_argument("--overlay-dir", help="where to write overlays (default DIR/overlays)")
    s.add_argument("--joined-at-shoe-start", action="store_true", help="the recording starts with a fresh shoe")
    s.add_argument("--no-tesseract", action="store_true", help="banner detection without Tesseract")
    s.add_argument("--max-frames", type=int)
    s.add_argument("--self-calibration-hands", type=int, default=300,
                   help="digital UI profiles: hands the gate needs before it would unlock (default 300)")
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=cmd_evaluate_recording)

    s = sub.add_parser("render-synthetic-recording", help="write a SYNTHETIC frame directory + truth.jsonl (evaluator test data)")
    s.add_argument("--out", required=True)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--rounds", type=int, default=4)
    s.add_argument("--seats", default="1,3,5")
    s.add_argument("--noise", default="clean", choices=["clean", "medium", "heavy"])
    s.add_argument("--shoe-change-after", type=int, default=2)
    s.add_argument("--width", type=int, default=1600)
    s.add_argument("--height", type=int, default=900)
    s.add_argument("--format", default="png", choices=["png", "jpg"])
    s.add_argument("--overwrite", action="store_true")
    s.add_argument("--style", default="synthetic", choices=["synthetic", "pragmatic-x", "pragmatic-one"],
                   help="pragmatic-x / pragmatic-one: SIMULATED Pragmatic-style look-alike with digital badges / icons "
                        "(--seats and --shoe-change-after are ignored)")
    s.set_defaults(func=cmd_render_synthetic_recording)

    s = sub.add_parser("benchmark-desktop", help="measure the CPU cost of one desktop table (grab + recognition)")
    s.add_argument("--monitor", type=int, default=1)
    s.add_argument("--region", help="x,y,w,h")
    s.add_argument("--profile", default="synthetic-demo")
    s.add_argument("--frames", type=int, default=40)
    s.add_argument("--fps", type=float, default=2.0, help="capture rate the CPU share is computed for")
    s.add_argument("--fake", action="store_true", help="use the fake synthetic screen (no display needed)")
    s.set_defaults(func=cmd_benchmark_desktop)
    return p


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if getattr(args, "func", None) is cmd_record_screen:
        args.minutes_given = args.minutes is not None
        if args.minutes is None:
            args.minutes = 15.0
    return int(args.func(args) or 0)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
