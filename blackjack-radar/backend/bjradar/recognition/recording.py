"""Frame-directory recordings: record the screen, convert a video, render a synthetic one, evaluate.

Frame-directory format (``bjradar record-screen`` writes it; ``bjradar evaluate-recording`` reads it)::

    DIR/
      meta.json        {"format": "bjradar-frames", "version": 1, "source": "screen"|"video"|"synthetic"|"fake-screen",
                        "fps": 2.0, "frames": N, "image_format": "png"|"jpg", ...}
      frames.jsonl     one line per frame: {"i": 0, "ts": 1700000000.5, "file": "frames/000000.png"}
      frames/000000.png ...
      truth.jsonl      optional ground truth (see below)

``"simulated": true`` marks synthetic data: ``render-synthetic-recording`` output and recordings of the
hidden fake screen (``record-screen --fake``, ``"source": "fake-screen"``). Never use those as a
calibration recording.

``ts`` is epoch seconds for screen recordings and seconds from the start of the video for converted
videos; only differences matter.

Truth file (``truth.jsonl``) - one JSON object per line, in recording order:

* a round: ``{"round": 0, "shoe": 0, "cards": [...]}``. ``round`` counts the rounds seen in the
  recording from 0. Truth rounds are matched to detected rounds by their cards, in order (so one
  round the pipeline did not detect at all is reported as "not detected", not as misreads of every
  later round); ``accuracy.round_alignment`` lists the pairs. ``cards``
  lists the *exposed* cards of the round, either as slot objects
  ``{"seat": 1|"dealer", "hand": 0, "position": 0, "rank": "T"}`` (exact slot comparison) or as plain
  ranks ``"T"`` / ``"10h"`` / ``"K"`` (multiset comparison per round - easiest to write by hand from a
  video). Face-down cards may be listed with ``"rank": null``; they are ignored.
* burn cards: ``{"round": "burn", "shoe": 1, "cards": [...]}`` (compared with every card the pipeline
  saw in the burn area, as one multiset).

``shoe`` is optional (0-based shoe number within the recording); with it the evaluator also checks
the final running count of the last shoe.

Everything here is read-only with respect to the screen and other programs.
"""

from __future__ import annotations

import json
import random
import shutil
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator, Optional, Sequence, Union

import cv2
import numpy as np

from ..core.cards import normalize_rank, parse_card
from ..core.counting import get_system

__all__ = [
    "FrameDirWriter",
    "read_frame_dir",
    "record_screen",
    "convert_video",
    "render_synthetic_recording",
    "load_truth",
    "evaluate_recording",
    "format_report",
    "estimate_bytes_per_frame",
]

FORMAT_NAME = "bjradar-frames"
FORMAT_VERSION = 1


# ====================================================================== writing
class FrameDirWriter:
    """Writes frames + ``frames.jsonl`` incrementally (a recording interrupted half-way is still readable)."""

    def __init__(self, out: Union[str, Path], *, image_format: str = "png", jpeg_quality: int = 95,
                 overwrite: bool = False) -> None:
        self.out = Path(out)
        fmt = image_format.lower()
        if fmt == "jpeg":
            fmt = "jpg"
        if fmt not in ("png", "jpg"):
            raise ValueError("image format must be png or jpg")
        if self.out.exists() and any(self.out.iterdir()):
            if not overwrite:
                raise FileExistsError(f"{self.out} is not empty")
            shutil.rmtree(self.out)
        (self.out / "frames").mkdir(parents=True, exist_ok=True)
        self.fmt = fmt
        self.jpeg_quality = int(jpeg_quality)
        self.n = 0
        self.bytes = 0
        self._index = open(self.out / "frames.jsonl", "w", encoding="utf-8")
        self.first_size: Optional[tuple[int, int]] = None

    def encode(self, frame: np.ndarray) -> bytes:
        if self.fmt == "png":
            ok, buf = cv2.imencode(".png", frame, [int(cv2.IMWRITE_PNG_COMPRESSION), 3])
        else:
            ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality])
        if not ok:
            raise ValueError("image encoding failed")
        return buf.tobytes()

    def add(self, frame: np.ndarray, ts: float, **extra: Any) -> int:
        data = self.encode(frame)
        rel = f"frames/{self.n:06d}.{self.fmt}"
        (self.out / rel).write_bytes(data)
        line = {"i": self.n, "ts": round(float(ts), 4), "file": rel, **extra}
        self._index.write(json.dumps(line) + "\n")
        self._index.flush()
        if self.first_size is None:
            self.first_size = (int(frame.shape[1]), int(frame.shape[0]))
        self.n += 1
        self.bytes += len(data)
        return len(data)

    def close(self, meta: dict) -> dict:
        self._index.close()
        full = {"format": FORMAT_NAME, "version": FORMAT_VERSION, "frames": self.n, "image_format": self.fmt,
                "bytes": self.bytes, "frame_size": list(self.first_size) if self.first_size else None, **meta}
        (self.out / "meta.json").write_text(json.dumps(full, indent=2) + "\n", encoding="utf-8")
        return full


def estimate_bytes_per_frame(frame: np.ndarray, image_format: str = "png", jpeg_quality: int = 95) -> int:
    ext = ".png" if image_format == "png" else ".jpg"
    params = [int(cv2.IMWRITE_PNG_COMPRESSION), 3] if ext == ".png" else [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality]
    ok, buf = cv2.imencode(ext, frame, params)
    return len(buf) if ok else 0


def _human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024.0
    return f"{n:.1f} GB"


def record_screen(grabber, monitor: int, region: Sequence[int], out: Union[str, Path], *, fps: float = 2.0,
                  duration_s: Optional[float] = None, max_frames: Optional[int] = None, image_format: str = "png",
                  jpeg_quality: int = 95, overwrite: bool = False, log: Callable[[str], None] = print,
                  clock: Callable[[], float] = time.time, sleep: Callable[[float], None] = time.sleep,
                  max_consecutive_failures: int = 10) -> dict:
    """Record one screen region to a frame directory (read-only screenshots, paced at ``fps``).

    Grab failures are skipped (logged, counted in ``meta.capture_errors``); the gap is visible in the
    timestamps. ``max_consecutive_failures`` failures in a row stop the recording.
    """
    if fps <= 0:
        raise ValueError("fps must be > 0")
    if duration_s is None and max_frames is None:
        raise ValueError("give duration_s or max_frames")
    region = tuple(int(v) for v in region)
    w = FrameDirWriter(out, image_format=image_format, jpeg_quality=jpeg_quality, overwrite=overwrite)
    total = max_frames if max_frames is not None else int(round(duration_s * fps))
    if max_frames is not None and duration_s is not None:
        total = min(max_frames, int(round(duration_s * fps)))
    period = 1.0 / fps
    start_wall = clock()
    t0 = time.monotonic()
    next_t = t0
    errors = 0
    consecutive = 0
    blank = 0
    est_done = False
    from .desktop_source import frame_is_blank

    try:
        while w.n < total:
            ts = clock()
            try:
                frame = grabber.grab(monitor, region)
                consecutive = 0
            except Exception as exc:  # keep going: a single failed grab is a gap, not the end
                errors += 1
                consecutive += 1
                log(f"grab failed ({errors} total): {exc}")
                if consecutive >= max_consecutive_failures:
                    log("too many failed grabs in a row: stopping")
                    break
                frame = None
            if frame is not None:
                if frame_is_blank(frame):
                    blank += 1
                size = w.add(frame, ts)
                if not est_done:
                    est_done = True
                    log(f"frame {frame.shape[1]}x{frame.shape[0]}, about {_human(size)} per frame; "
                        f"{total} frames -> about {_human(size * total)} on disk")
                if w.n % max(1, int(fps * 30)) == 0 or w.n == total:
                    log(f"{w.n}/{total} frames ({100.0 * w.n / total:.0f}%), {_human(w.bytes)} written"
                        + (f", {blank} blank" if blank else ""))
            next_t += period
            delay = next_t - time.monotonic()
            if delay > 0:
                sleep(delay)
            else:
                next_t = time.monotonic()
    except KeyboardInterrupt:
        log("interrupted: the frames recorded so far are kept")
    mons = {}
    try:
        mons = {m.index: m.to_dict() for m in grabber.monitors()}
    except Exception:
        pass
    backend = str(getattr(grabber, "kind", "unknown"))
    fake = backend.startswith("fake")
    meta = w.close({
        # a recording of the hidden fake screen is synthetic data, never a real screen recording
        "source": "fake-screen" if fake else "screen",
        "simulated": bool(fake),
        "capture_backend": backend,
        "monitor": int(monitor),
        "region": list(region),
        "monitor_geometry": mons.get(int(monitor)),
        "fps": fps,
        "started_ts": start_wall,
        "duration_s": round(time.monotonic() - t0, 2),
        "capture_errors": errors,
        "blank_frames": blank,
        "created_by": "bjradar record-screen (read-only screenshots)",
    })
    return meta


def convert_video(video: Union[str, Path], out: Union[str, Path], *, fps: float = 2.0,
                  crop: Optional[Sequence[int]] = None, start_s: float = 0.0, max_s: Optional[float] = None,
                  image_format: str = "png", jpeg_quality: int = 95, overwrite: bool = False,
                  log: Callable[[str], None] = print) -> dict:
    """Sample a screen recording (phone / OBS video) at ``fps`` into a frame directory."""
    video = Path(video)
    if not video.is_file():
        raise FileNotFoundError(str(video))
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise ValueError(f"cannot open video {video.name} (codec not supported by this OpenCV build?)")
    vfps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if not np.isfinite(vfps) or vfps <= 0:
        vfps = 30.0
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if crop is not None:
        vw, vh = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        x, y, cw, ch = (int(v) for v in crop)
        if vw > 0 and vh > 0 and (x < 0 or y < 0 or cw <= 0 or ch <= 0 or x + cw > vw or y + ch > vh):
            cap.release()
            raise ValueError(f"crop {x},{y},{cw},{ch} is not completely inside the video frame ({vw}x{vh}); "
                             "a crop is never clipped - give one inside the picture")
    w = FrameDirWriter(out, image_format=image_format, jpeg_quality=jpeg_quality, overwrite=overwrite)
    period = 1.0 / fps
    next_t = float(start_s)
    idx = -1
    size_logged = False
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            idx += 1
            t = idx / vfps
            if t + 1e-9 < next_t:
                continue
            if max_s is not None and t > start_s + max_s:
                break
            if crop is not None:
                x, y, cw, ch = (int(v) for v in crop)
                fh, fw = frame.shape[:2]
                if x < 0 or y < 0 or cw <= 0 or ch <= 0 or x + cw > fw or y + ch > fh:
                    raise ValueError(f"crop {x},{y},{cw},{ch} is not completely inside the video frame ({fw}x{fh}); "
                                     "a crop is never clipped - give one inside the picture")
                frame = frame[y:y + ch, x:x + cw]
            size = w.add(frame, t, video_frame=idx)
            if not size_logged:
                size_logged = True
                expected = int(((n_total / vfps if n_total else 0) - start_s) * fps) if n_total else 0
                log(f"video {vfps:.2f} fps, {n_total} frames; sampling at {fps} fps"
                    + (f" -> about {expected} frames, {_human(size * max(expected, 1))}" if expected > 0 else ""))
            if w.n % 100 == 0:
                log(f"{w.n} frames written ({t:.0f} s of video)")
            next_t += period
            while next_t <= t:
                next_t += period
    finally:
        cap.release()
    return w.close({
        "source": "video",
        "video_file": video.name,
        "video_fps": vfps,
        "video_frames": n_total,
        "fps": fps,
        "crop": list(crop) if crop is not None else None,
        "start_s": start_s,
        "created_by": "bjradar record-screen --from-video",
    })


# ====================================================================== reading
def read_frame_dir(d: Union[str, Path]) -> tuple[dict, list[dict]]:
    d = Path(d)
    meta_p = d / "meta.json"
    meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.is_file() else {}
    idx_p = d / "frames.jsonl"
    if not idx_p.is_file():
        raise FileNotFoundError(f"{d}/frames.jsonl missing (not a bjradar frame directory)")
    frames = []
    for line in idx_p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            frames.append(json.loads(line))
    return meta, frames


def load_truth(path: Union[str, Path]) -> list[dict]:
    out = []
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        obj = json.loads(line)
        if not isinstance(obj, dict) or "cards" not in obj or "round" not in obj:
            raise ValueError(f"truth line {n}: needs 'round' and 'cards'")
        out.append(obj)
    return out


def _rank_of(card: Any) -> Optional[str]:
    if card is None:
        return None
    s = str(card).strip()
    if not s:
        return None
    try:
        return normalize_rank(s)
    except Exception:
        return parse_card(s).rank


# ====================================================================== synthetic recordings
def render_synthetic_recording(out: Union[str, Path], *, seed: int = 0, n_rounds: int = 4,
                               seats: Sequence[int] = (1, 3, 5), noise: str = "clean",
                               shoe_change_after: Optional[int] = 2, frames_per_step: int = 3,
                               width: int = 1600, height: int = 900, fps: float = 2.0, decks: int = 6,
                               image_format: str = "png", overwrite: bool = False,
                               truth_slots: bool = True) -> dict:
    """Render a SYNTHETIC session (bjradar.recognition.synth) as a frame directory plus ``truth.jsonl``.

    Labelled ``"source": "synthetic"``: a test fixture for the evaluator, never a real recording.
    """
    from .synth import generate_session, preset, render_table

    session = generate_session(seed=seed, n_rounds=n_rounds, seats=tuple(seats), decks=decks, hole_card=True,
                               burn="face_down", frames_per_step=frames_per_step, clear_frames=5,
                               shoe_change_after=shoe_change_after)
    opts = preset(noise, seed=seed, width=width, height=height)
    w = FrameDirWriter(out, image_format=image_format, overwrite=overwrite)
    for idx, state in session.frames():
        w.add(render_table(state, opts, frame_index=idx), idx / fps)
    rounds: dict[Any, dict] = {}
    for t in session.truth:
        key = ("burn", t.shoe) if t.round_index < 0 else t.round_index
        r = rounds.setdefault(key, {"round": "burn" if t.round_index < 0 else t.round_index, "shoe": t.shoe, "cards": []})
        if truth_slots:
            r["cards"].append({"seat": t.seat, "hand": t.hand, "position": t.position, "rank": t.rank})
        elif t.rank is not None:
            r["cards"].append(t.rank)
    lines = [rounds[k] for k in rounds]
    (Path(out) / "truth.jsonl").write_text("".join(json.dumps(r) + "\n" for r in lines), encoding="utf-8")
    return w.close({
        "source": "synthetic",
        "simulated": True,
        "fps": fps,
        "seed": seed,
        "noise": noise,
        "rounds": session.rounds,
        "shoe_changes": session.shoe_changes,
        "created_by": "bjradar render-synthetic-recording (SYNTHETIC test data)",
    })


# ====================================================================== evaluation
@dataclass
class _RoundObs:
    index: int
    round_id: str
    started_frame: int
    ended_frame: Optional[int] = None
    status_at_end: Optional[str] = None


def _slot_key(seat: Any, hand: Any, pos: Any) -> tuple[str, int, int]:
    return (str(seat), int(hand), int(pos))


def evaluate_recording(d: Union[str, Path], profile, *, truth: Optional[list[dict]] = None, overlays: int = 0,
                       overlay_dir: Optional[Union[str, Path]] = None, joined_at_shoe_start: bool = False,
                       use_tesseract: Optional[bool] = None, progress: Optional[Callable[[str], None]] = None,
                       max_frames: Optional[int] = None) -> dict:
    """Run the vision pipeline of ``profile`` over a frame directory (see module docstring)."""
    from ..core.events import CardMissed, CardObserved, ConnectionLost, HandSplit, RoundEnded, RoundStarted, ShuffleEvidence
    from ..core.shoe import ShoeTracker
    from .overlay import draw_overlay, encode_image
    from .pipeline import VisionPipeline

    d = Path(d)
    meta, frames = read_frame_dir(d)
    if max_frames is not None:
        frames = frames[:max_frames]
    table_id = "recording"
    pipe = VisionPipeline(table_id, layout=profile.layout, classifier=profile.classifier(), rules=profile.rules,
                          use_tesseract=use_tesseract)
    core = ShoeTracker(table_id, profile.rules, joined_at_shoe_start=joined_at_shoe_start)
    rounds: list[_RoundObs] = []
    by_id: dict[str, _RoundObs] = {}
    timeline: list[dict] = []
    events_log: list[dict] = []
    last_status = None
    rng = random.Random(0)
    reservoir: list[tuple[int, bytes]] = []
    event_frames = 0
    live_slots: dict[Any, dict[tuple, dict]] = {}
    t_start = time.perf_counter()
    unreadable = 0
    for fi, rec in enumerate(frames):
        img = cv2.imread(str(d / rec["file"]), cv2.IMREAD_COLOR)
        if img is None:
            unreadable += 1
            continue
        ts = float(rec.get("ts", fi))
        evs = pipe.process_frame(img, ts)
        had_cards = False
        for e in evs:
            notices = core.apply(e)
            if isinstance(e, RoundStarted):
                ro = by_id.get(e.round_id)
                if ro is None:
                    ro = _RoundObs(len(rounds), e.round_id, fi)
                    rounds.append(ro)
                    by_id[e.round_id] = ro
            elif isinstance(e, RoundEnded):
                ro = by_id.get(e.round_id)
                if ro is not None:
                    ro.ended_frame = fi
                    ro.status_at_end = core.snapshot().status.value
            elif isinstance(e, (CardObserved, CardMissed)):
                had_cards = True
                seat = str(e.seat)
                if seat == "burn":
                    rkey: Any = "burn"
                else:
                    ro = by_id.get(e.round_id)
                    rkey = ro.index if ro is not None else f"?{e.round_id}"
                sk = _slot_key(seat, e.hand, e.position)
                cur = live_slots.setdefault(rkey, {})
                prev = cur.get(sk)
                if isinstance(e, CardMissed):
                    val = {"rank": None, "state": "missed", "confidence": None}
                elif e.rank is None:
                    val = {"rank": None, "state": "unseen", "confidence": e.confidence}
                else:
                    val = {"rank": e.rank, "state": "counted", "confidence": round(e.confidence, 3)}
                if prev is not None and prev["state"] == "missed":
                    val = {**val, "state": "missed"}  # a miss is never undone (the core invalidated the count)
                cur[sk] = val
                if isinstance(e, CardMissed):
                    events_log.append({"frame": fi, "ts": ts, "kind": "card_missed", "round": by_id.get(e.round_id).index
                                       if e.round_id in by_id else None, "seat": str(e.seat), "hand": e.hand,
                                       "position": e.position, "reason": e.reason})
            elif isinstance(e, ShuffleEvidence):
                events_log.append({"frame": fi, "ts": ts, "kind": "shuffle_evidence", "evidence": e.kind.value,
                                   "confidence": round(e.confidence, 3), "detail": e.detail})
            elif isinstance(e, ConnectionLost):
                events_log.append({"frame": fi, "ts": ts, "kind": "view_gap", "detail": e.reason})
            elif isinstance(e, HandSplit):
                ro = by_id.get(e.round_id)
                rkey2: Any = ro.index if ro is not None else f"?{e.round_id}"
                cur = live_slots.setdefault(rkey2, {})
                moved = cur.pop(_slot_key(str(e.seat), e.from_hand, 1), None)
                if moved is not None:
                    cur.setdefault(_slot_key(str(e.seat), e.new_hand, 0), moved)
                events_log.append({"frame": fi, "ts": ts, "kind": "split", "round": by_id.get(e.round_id).index
                                   if e.round_id in by_id else None})
            for n in notices:
                events_log.append({"frame": fi, "ts": ts, "kind": f"notice:{n.kind}", "detail": n.detail})
        snap = core.snapshot()
        if snap.status.value != last_status:
            last_status = snap.status.value
            timeline.append({"frame": fi, "ts": ts, "status": last_status, "running_count": snap.running_count,
                             "true_count": snap.true_count, "shoe": snap.shoe_number,
                             "issues": list(snap.issues) if getattr(snap, "issues", None) else []})
        if overlays > 0 and had_cards:
            event_frames += 1
            if len(reservoir) < overlays or rng.random() < overlays / event_frames:
                img_o = draw_overlay(img, profile.layout, pipe.last_raw_detections, note=f"frame {fi}")
                item = (fi, encode_image(img_o, "jpeg", 85))
                if len(reservoir) < overlays:
                    reservoir.append(item)
                else:
                    reservoir[rng.randrange(overlays)] = item
        if progress is not None and (fi + 1) % 200 == 0:
            progress(f"{fi + 1}/{len(frames)} frames")
    elapsed = time.perf_counter() - t_start

    overlay_files: list[str] = []
    if overlays > 0 and reservoir:
        od = Path(overlay_dir) if overlay_dir is not None else d / "overlays"
        od.mkdir(parents=True, exist_ok=True)
        for fi, data in sorted(reservoir):
            p = od / f"overlay_{fi:06d}.jpg"
            p.write_bytes(data)
            overlay_files.append(str(p))

    # ---- what the pipeline reported, per round (from its events: independent of the count status;
    # a split moves card 1 of the old hand to card 0 of the new hand, as in the core tracker)
    obs_rounds = live_slots
    per_round = []
    for ro in rounds:
        slots = obs_rounds.get(ro.index, {})
        cards = [f"{k[0]}/{k[1]}/{k[2]}={'?' if v['state'] == 'missed' else (v['rank'] or 'down')}"
                 for k, v in sorted(slots.items(), key=lambda kv: (kv[0][0] != "dealer", kv[0]))]
        per_round.append({"round": ro.index, "round_id": ro.round_id, "start_frame": ro.started_frame,
                          "end_frame": ro.ended_frame, "status_at_end": ro.status_at_end, "cards": cards,
                          "missed": sum(1 for v in slots.values() if v["state"] == "missed")})
    snap = core.snapshot()
    report: dict = {
        "recording": str(d),
        "meta": {k: meta.get(k) for k in ("source", "fps", "frames", "frame_size", "simulated", "capture_backend")
                 if k in meta},
        "profile": profile.key,
        "profile_calibrated": profile.calibrated,
        "frames_processed": len(frames) - unreadable,
        "frames_unreadable": unreadable,
        "seconds": round(elapsed, 2),
        "ms_per_frame": round(1000.0 * elapsed / max(1, len(frames) - unreadable), 1),
        "rounds_detected": len(rounds),
        "rounds": per_round,
        "burn_cards": [v["rank"] or "down" for v in obs_rounds.get("burn", {}).values()],
        "status_timeline": timeline,
        "events": events_log,
        "cards_missed_reported": sum(r["missed"] for r in per_round),
        "final": {"status": snap.status.value, "running_count": snap.running_count, "true_count": snap.true_count,
                  "shoe": snap.shoe_number, "cards_counted": snap.cards_counted},
        "overlays": overlay_files,
    }
    if truth is not None:
        report["accuracy"] = _score(truth, rounds, obs_rounds, snap, core.system.key, profile.rules.decks)
    return report


def _truth_cards(cards: list) -> tuple[bool, Any]:
    """``(by_slot, truth)``: slot -> rank for slot lists, else a rank multiset (face-down / unknown ignored)."""
    if cards and isinstance(cards[0], dict):
        tslots = {}
        for c in cards:
            r = _rank_of(c.get("rank"))
            if r is not None:
                tslots[_slot_key(c.get("seat"), c.get("hand", 0), c.get("position", 0))] = r
        return True, tslots
    return False, Counter(r for r in (_rank_of(c) for c in cards) if r)


def _compare_round(by_slot: bool, truth: Any, obs: dict) -> tuple[int, int, int, int]:
    """``(n_truth, correct, missed, wrong)`` of one truth round against one detected round."""
    if by_slot:
        correct = missed = wrong = 0
        for k, r in truth.items():
            o = obs.get(k)
            if o is None or o["state"] == "missed" or o["rank"] is None:
                missed += 1
            elif o["rank"] == r:
                correct += 1
            else:
                wrong += 1
        wrong += sum(1 for k, o in obs.items() if k not in truth and o["rank"] is not None)
        return len(truth), correct, missed, wrong
    o = Counter(v["rank"] for v in obs.values() if v["rank"] is not None and v["state"] != "missed")
    return sum(truth.values()), sum((truth & o).values()), sum((truth - o).values()), sum((o - truth).values())


def _align_rounds(truth_rounds: list[tuple[int, bool, Any]], det: list[int], obs_rounds: dict) -> dict[int, int]:
    """Match truth rounds to detected rounds by content, in order (monotone alignment, dynamic programming).

    Matching by position alone turns one undetected round (a freeze, a capture gap) into misreads of every
    later round. Here a pair scores its correctly read cards (plus a tiny bonus so that, without content
    evidence, rounds still pair up in order); unmatched truth rounds are "not detected" and unmatched detected
    rounds are "not in the truth". Returns ``{truth_index: detected_index}``.
    """
    nt, nd = len(truth_rounds), len(det)
    if nt == 0 or nd == 0:
        return {}
    score = [[0.0] * nd for _ in range(nt)]
    for i, (_, by_slot, tr) in enumerate(truth_rounds):
        for j, d in enumerate(det):
            obs = {k: v for k, v in obs_rounds.get(d, {}).items() if k[0] != "burn"}
            _, correct, _, _ = _compare_round(by_slot, tr, obs)
            score[i][j] = correct + 1e-3
    best = [[0.0] * (nd + 1) for _ in range(nt + 1)]
    for i in range(nt - 1, -1, -1):
        for j in range(nd - 1, -1, -1):
            best[i][j] = max(best[i + 1][j], best[i][j + 1], score[i][j] + best[i + 1][j + 1])
    out: dict[int, int] = {}
    i = j = 0
    while i < nt and j < nd:
        if best[i][j] == score[i][j] + best[i + 1][j + 1]:
            out[truth_rounds[i][0]] = det[j]
            i, j = i + 1, j + 1
        elif best[i][j] == best[i + 1][j]:
            i += 1
        else:
            j += 1
    return out


def _score(truth: list[dict], rounds: list[_RoundObs], obs_rounds: dict, snap, system_key: str, decks: int) -> dict:
    status_by_round = {ro.index: ro.status_at_end for ro in rounds}
    m = {"rounds_truth": 0, "rounds_detected": len(rounds), "rounds_exact": 0, "cards_truth": 0, "cards_correct": 0,
         "cards_missed": 0, "cards_wrong": 0, "valid_and_wrong_rounds": [], "rounds_not_exact": [],
         "rounds_not_detected": [], "cards_in_rounds_not_detected": 0, "round_alignment": {},
         "valid_rounds_not_in_truth": []}
    burn_truth: list[str] = []
    truth_rounds: list[tuple[int, bool, Any]] = []
    for line in truth:
        cards = line.get("cards") or []
        if line["round"] == "burn":
            burn_truth.extend(r for r in (_rank_of(c.get("rank") if isinstance(c, dict) else c) for c in cards) if r)
            continue
        by_slot, tr = _truth_cards(cards)
        truth_rounds.append((int(line["round"]), by_slot, tr))
    det = sorted(k for k in set(obs_rounds) | set(status_by_round) if isinstance(k, int))
    align = _align_rounds(truth_rounds, det, obs_rounds)
    m["round_alignment"] = {str(t): d for t, d in align.items()}
    matched_det = set(align.values())
    for ridx, by_slot, tr in truth_rounds:
        m["rounds_truth"] += 1
        d = align.get(ridx)
        if d is None:
            n_truth = len(tr) if by_slot else sum(tr.values())
            m["cards_truth"] += n_truth
            m["cards_missed"] += n_truth
            m["cards_in_rounds_not_detected"] += n_truth
            m["rounds_not_detected"].append(ridx)
            m["rounds_not_exact"].append({"round": ridx, "missed": n_truth, "wrong": 0, "not_detected": True})
            continue
        obs = {k: v for k, v in obs_rounds.get(d, {}).items() if k[0] != "burn"}
        n_truth, correct, missed, wrong = _compare_round(by_slot, tr, obs)
        m["cards_truth"] += n_truth
        m["cards_correct"] += correct
        m["cards_missed"] += missed
        m["cards_wrong"] += wrong
        if missed == 0 and wrong == 0:
            m["rounds_exact"] += 1
        else:
            m["rounds_not_exact"].append({"round": ridx, "detected_round": d, "missed": missed, "wrong": wrong})
            if status_by_round.get(d) == "valid":
                m["valid_and_wrong_rounds"].append(ridx)
    # detected rounds the truth does not have: everything seen there is wrong
    for d in det:
        if d in matched_det:
            continue
        extra = sum(1 for v in obs_rounds.get(d, {}).values() if v["rank"] is not None)
        m["cards_wrong"] += extra
        m["rounds_not_exact"].append({"detected_round": d, "missed": 0, "wrong": extra, "not_in_truth": True})
        if status_by_round.get(d) == "valid" and extra:
            m["valid_rounds_not_in_truth"].append(d)
    bt = Counter(burn_truth)
    bo = Counter(v["rank"] for v in obs_rounds.get("burn", {}).values() if v["rank"] is not None)
    m["burn_truth"] = sum(bt.values())
    m["burn_correct"] = sum((bt & bo).values())
    m["cards_truth"] += m["burn_truth"]
    m["cards_correct"] += m["burn_correct"]
    m["cards_missed"] += sum((bt - bo).values())
    m["cards_wrong"] += sum((bo - bt).values())
    m["card_accuracy"] = round(m["cards_correct"] / m["cards_truth"], 4) if m["cards_truth"] else None
    m["valid_and_wrong"] = len(m["valid_and_wrong_rounds"]) + len(m["valid_rounds_not_in_truth"])
    # final running count of the last shoe (when the truth carries shoe numbers)
    shoes = [line.get("shoe") for line in truth if line.get("shoe") is not None]
    if shoes:
        last = max(int(s) for s in shoes)
        system = get_system(system_key)
        ranks = [r for line in truth if line.get("shoe") is not None and int(line["shoe"]) == last
                 for r in (_rank_of(c.get("rank") if isinstance(c, dict) else c) for c in line.get("cards") or []) if r]
        expected = float(system.initial_running_count(decks) + sum(system.tag(r) for r in ranks))
        m["expected_final_running_count"] = expected
        m["final_count_valid_and_wrong"] = bool(snap.status.value == "valid" and float(snap.running_count) != expected)
    return m


def format_report(rep: dict, *, max_events: int = 200) -> str:
    out: list[str] = []
    meta = rep.get("meta") or {}
    out.append(f"Recording: {rep['recording']}  (source: {meta.get('source', '?')}"
               + (", SYNTHETIC" if meta.get("simulated") or str(meta.get("capture_backend") or "").startswith("fake")
                  else "") + ")")
    out.append(f"Profile: {rep['profile']} ({'calibrated' if rep['profile_calibrated'] else 'UNCALIBRATED'})")
    out.append(f"Frames: {rep['frames_processed']} processed, {rep['frames_unreadable']} unreadable, "
               f"{rep['ms_per_frame']} ms/frame")
    out.append("")
    out.append(f"Rounds detected: {rep['rounds_detected']}")
    for r in rep["rounds"]:
        out.append(f"  round {r['round']:>3}  frames {r['start_frame']}-{r['end_frame']}  status at end: "
                   f"{r['status_at_end'] or '-'}  missed: {r['missed']}")
        out.append("     " + " ".join(r["cards"]))
    if rep.get("burn_cards"):
        out.append(f"  burn: {' '.join(rep['burn_cards'])}")
    out.append("")
    out.append("Count status timeline:")
    for t in rep["status_timeline"]:
        tc = t["true_count"]
        out.append(f"  frame {t['frame']:>6}  {t['status']:<11} RC {t['running_count']:+g}  "
                   f"TC {('%+.2f' % tc) if tc is not None else 'n/a'}  shoe {t['shoe']}"
                   + (f"  issues: {', '.join(map(str, t['issues']))}" if t.get("issues") else ""))
    out.append("")
    ev = rep["events"]
    out.append(f"Events ({len(ev)}):")
    for e in ev[:max_events]:
        rest = {k: v for k, v in e.items() if k not in ("frame", "ts", "kind")}
        out.append(f"  frame {e['frame']:>6}  {e['kind']:<24} {json.dumps(rest) if rest else ''}")
    if len(ev) > max_events:
        out.append(f"  ... {len(ev) - max_events} more (use --json)")
    f = rep["final"]
    out.append("")
    out.append(f"Final: {f['status']}  RC {f['running_count']:+g}  shoe {f['shoe']}  cards counted {f['cards_counted']}")
    out.append(f"Cards reported missed (CardMissed): {rep['cards_missed_reported']}")
    acc = rep.get("accuracy")
    if acc:
        out.append("")
        out.append("Accuracy against truth:")
        out.append(f"  cards: {acc['cards_correct']}/{acc['cards_truth']} correct, {acc['cards_missed']} missed, "
                   f"{acc['cards_wrong']} wrong  (accuracy {acc['card_accuracy']})")
        out.append(f"  rounds: {acc['rounds_exact']}/{acc['rounds_truth']} exact ({acc['rounds_detected']} detected)")
        if acc.get("rounds_not_detected"):
            out.append(f"  truth rounds not detected at all (capture gap / freeze, not misreads): "
                       f"{acc['rounds_not_detected']} ({acc['cards_in_rounds_not_detected']} cards, counted as missed)")
        moved = {t: d for t, d in (acc.get("round_alignment") or {}).items() if str(d) != str(t)}
        if moved:
            out.append(f"  round alignment (truth -> detected), where they differ: {moved}")
        out.append(f"  VALID-and-wrong rounds: {acc['valid_and_wrong']} {acc['valid_and_wrong_rounds'] or ''}"
                   + (f" + detected rounds not in the truth {acc['valid_rounds_not_in_truth']}"
                      if acc.get("valid_rounds_not_in_truth") else ""))
        if "expected_final_running_count" in acc:
            out.append(f"  final running count: expected {acc['expected_final_running_count']:+g}; "
                       f"VALID-and-wrong: {acc['final_count_valid_and_wrong']}")
    if rep.get("overlays"):
        out.append("")
        out.append(f"Overlay images: {len(rep['overlays'])} written to {Path(rep['overlays'][0]).parent}")
    return "\n".join(out)
