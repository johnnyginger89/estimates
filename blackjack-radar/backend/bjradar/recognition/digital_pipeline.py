"""Digital-UI pipeline of one table: reader -> self-checking tracker -> core events (+ gate, learning).

``DigitalPipeline.process_frame(frame, ts)`` has the same contract as
:meth:`bjradar.recognition.pipeline.VisionPipeline.process_frame` (BGR frame of the marked region in,
list of :mod:`bjradar.core.events` out). Used by the desktop watcher for profiles whose
``profile.json`` says ``"reader": "digital_ui"`` (the Pragmatic-style profiles).

Per frame:

1. the shuffle-screen banner (``SHUFFLING`` / ``NEW SHOE`` words -> ``ShuffleEvidence``),
2. :class:`~bjradar.recognition.digital_reader.DigitalReader` reads every badge / icon region,
3. :class:`~bjradar.recognition.digital_events.DigitalTableTracker` turns stable readings into events
   and self-checks every round,
4. each round's result goes to the table's :class:`~bjradar.recognition.self_calibration.SelfCalibrationGate`;
   glyph / icon crops of RECONCILED rounds are added to the table's learnt templates
   (:class:`~bjradar.recognition.digital_reader.LearnedTemplates`, persisted next to the gate state).

Profile knobs (``profile.json`` ``"digital_reader": {...}``, all optional):
``stable_frames`` (3), ``single_card_window_s`` (1.25; an UNCONFIRMED assumption about the real game),
``max_cards`` (4), ``clear_window_s`` (1.25), ``one_all_cards_visible`` (false; UNCONFIRMED - see
:class:`~bjradar.recognition.digital_events.TrackerSettings`), ``cross_check_filmed`` (false: also run the
filmed-card :class:`~bjradar.recognition.pipeline.VisionPipeline` on every frame and cross-check its
confident reads, see :mod:`bjradar.recognition.digital_events`), ``filmed_min_confidence`` (0.97).

Nothing here has been tested on a real Pragmatic Play stream.
"""

from __future__ import annotations

import time
from collections import Counter
from pathlib import Path
from typing import Optional

import numpy as np

from ..core.events import EventSource, ShuffleEvidence, ShuffleEvidenceKind
from .digital_events import DigitalTableTracker, RoundReport, TrackerSettings
from .digital_reader import BANNER_WORDS, DigitalReader, FrameRead, LearnedTemplates, ReaderConfig, read_banner_word
from .self_calibration import DEFAULT_REQUIRED_HANDS, SelfCalibrationGate, state_paths

__all__ = ["DigitalPipeline", "settings_from_profile", "uses_digital_reader"]


def uses_digital_reader(profile) -> bool:
    """Whether a :class:`~bjradar.recognition.profiles.TableProfile` is read with the digital UI reader."""
    return str((profile.extra or {}).get("reader") or "") == "digital_ui" and profile.digital() is not None


def settings_from_profile(profile) -> TrackerSettings:
    dl = profile.digital()
    cfg = dict((profile.extra or {}).get("digital_reader") or {})
    return TrackerSettings(
        stable_frames=int(cfg.get("stable_frames", 3)),
        single_card_window_s=float(cfg.get("single_card_window_s", 1.25)),
        max_cards=int(cfg.get("max_cards", 4)),
        clear_window_s=float(cfg.get("clear_window_s", 1.25)),
        one_all_cards_visible=bool(cfg.get("one_all_cards_visible", False)),
        filmed_min_confidence=float(cfg.get("filmed_min_confidence", 0.97)),
        bust_style=(dl.badge_text.get("bust", "number") if dl is not None else "number"),
    )


class DigitalPipeline:
    def __init__(self, table_id: str, profile, *, state_dir: Optional[Path] = None, table_key: Optional[str] = None,
                 required: int = DEFAULT_REQUIRED_HANDS, region_size: Optional[tuple[int, int]] = None,
                 settings: Optional[TrackerSettings] = None, banners: bool = True, use_tesseract: Optional[bool] = None,
                 learn: bool = True, reader_config: Optional[ReaderConfig] = None, clock=time.time,
                 filmed=None) -> None:
        dl = profile.digital()
        if dl is None:
            raise ValueError(f"profile {profile.key} has no digital UI description (layout.json extra.digital)")
        self.table_id = table_id
        self.profile = profile
        self.learn = learn
        gate_path = tpl_path = None
        if state_dir is not None:
            gate_path, tpl_path = state_paths(Path(state_dir), table_key or table_id, profile.key)
        self.learned = LearnedTemplates(tpl_path)
        self.reader = DigitalReader(dl, self.learned, reader_config)
        self.tracker = DigitalTableTracker(table_id, dl, profile.rules, settings or settings_from_profile(profile))
        self.gate = SelfCalibrationGate(gate_path, required=required, table_key=table_key or table_id,
                                        profile_key=profile.key, region_size=region_size, clock=clock)
        #: optional filmed-card pipeline for the cross-check (anything with ``process_frame(frame, ts)``)
        if filmed is None and bool(((profile.extra or {}).get("digital_reader") or {}).get("cross_check_filmed", False)):
            from .pipeline import VisionPipeline

            filmed = VisionPipeline(table_id, layout=profile.layout, classifier=profile.classifier(), rules=profile.rules,
                                    use_tesseract=bool(use_tesseract), banners=False)
        self.filmed = filmed
        self.banner_rect = profile.layout.banner if banners else None
        self._banner_run: tuple[Optional[str], int] = (None, 0)
        self._banner_fired: set[str] = set()
        self._banner_absent = 0
        self.last_read: Optional[FrameRead] = None
        self.frames = 0
        self.ms: list[float] = []
        self.status_changed = False
        self.reports: list[RoundReport] = []
        self.counters: Counter = Counter()

    # ------------------------------------------------------------------ frames
    def process_frame(self, frame: np.ndarray, ts: Optional[float] = None) -> list:
        if frame is None or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("frame must be a BGR image (H, W, 3)")
        ts = time.time() if ts is None else float(ts)
        t0 = time.perf_counter()
        events: list = []
        if self.banner_rect is not None:
            events.extend(self._banner(frame, ts))
        read = self.reader.read(frame)
        self.last_read = read
        if self.filmed is not None:
            # filmed-card reads of the same frame: only a cross-check / disambiguation input, never emitted
            self.counters["filmed:kept"] += self.tracker.add_filmed(self.filmed.process_frame(frame, ts))
        n_reports = len(self.tracker.reports)
        events.extend(self.tracker.process(read, ts))
        for rep in self.tracker.reports[n_reports:]:
            self._on_report(rep)
        self.frames += 1
        self.ms.append((time.perf_counter() - t0) * 1000.0)
        del self.ms[:-200]
        return events

    def _banner(self, frame: np.ndarray, ts: float) -> list:
        """Shuffle-screen banner words (stable over ``stable_frames`` frames) -> one ``ShuffleEvidence`` each."""
        word, score = read_banner_word(frame, self.banner_rect)
        if word is None:
            self._banner_absent += 1
            if self._banner_absent >= 3:
                self._banner_fired.clear()
            self._banner_run = (None, 0)
            return []
        self._banner_absent = 0
        prev, n = self._banner_run
        n = n + 1 if prev == word else 1
        self._banner_run = (word, n)
        kind = BANNER_WORDS[word]
        if n < self.tracker.s.stable_frames or kind in self._banner_fired:
            return []
        self._banner_fired.add(kind)
        ek = ShuffleEvidenceKind.ANNOUNCEMENT if kind == "shuffle" else ShuffleEvidenceKind.NEW_SHOE_INDICATOR
        conf = 0.85 if kind == "shuffle" else 0.90
        self.counters["banner:" + kind] += 1
        return [ShuffleEvidence(table_id=self.table_id, ts=ts, source=EventSource.VISION, kind=ek, confidence=conf,
                                detail=f"digital UI banner {word!r} (score {score:.2f})")]

    def _on_report(self, rep: RoundReport) -> None:
        self.reports.append(rep)
        del self.reports[:-200]
        self.counters["round:" + rep.result] += 1
        detail = "; ".join(rep.mismatches) if rep.mismatches else "; ".join(rep.notes)
        if self.gate.record(rep.result, detail):
            self.status_changed = True
        if self.learn and rep.result == "reconciled" and rep.samples:
            per_label: Counter = Counter()
            for kind, label, glyph, aspect in rep.samples:
                if per_label[(kind, label)] >= 2:
                    continue
                per_label[(kind, label)] += 1
                self.learned.add(kind, label, glyph, aspect)
            if self.gate.verified % 10 == 0:
                self.learned.save()

    def take_status_change(self) -> bool:
        """True once after the gate's status changed (calibrated <-> learning)."""
        ch, self.status_changed = self.status_changed, False
        return ch

    @property
    def calibrated(self) -> bool:
        return self.gate.calibrated

    def calibration(self) -> dict:
        d = self.gate.to_dict()
        d["learned_templates"] = sum(n for k in self.learned.counts().values() for n in k.values())
        d["last_round"] = self.reports[-1].to_dict() if self.reports else None
        return d

    def stats(self) -> dict:
        c = Counter(self.tracker.counters)
        return {"frames": self.frames, "ms_per_frame": float(np.mean(self.ms)) if self.ms else 0.0,
                "counters": dict(c), "rounds": dict(self.counters)}

    def close(self) -> None:
        self.learned.save()
        self.gate.save()


# ====================================================================== recordings
def evaluate_digital_recording(d, profile, *, joined_at_shoe_start: bool = False, max_frames: Optional[int] = None,
                               required: int = DEFAULT_REQUIRED_HANDS, progress=None) -> dict:
    """Run the digital reader + self-check over a frame directory (``bjradar.recognition.recording`` format).

    Reports the self-check agreement (rounds reconciled vs. mismatched vs. unverified), how cards were
    counted / missed, and what the per-table gate would have done. If the directory holds
    ``pp_rounds.jsonl`` (the SIMULATED renderer's truth), every round end where the count was VALID is
    also compared with the true running count. Nothing is written to the data dir (templates learnt
    during the run are kept in memory only)."""
    import cv2

    from ..core.events import CardMissed, RoundEnded
    from ..core.shoe import ShoeTracker
    from .recording import read_frame_dir

    d = Path(d)
    meta, frames = read_frame_dir(d)
    if max_frames is not None:
        frames = frames[:max_frames]
    pipe = DigitalPipeline("recording", profile, required=required)
    core = ShoeTracker("recording", profile.rules, joined_at_shoe_start=joined_at_shoe_start)
    truth_rounds: list[dict] = []
    tp = d / "pp_rounds.jsonl"
    if tp.is_file():
        import json

        truth_rounds = [json.loads(line) for line in tp.read_text(encoding="utf-8").splitlines() if line.strip()]
    status = Counter()
    vs_truth = Counter()
    missed_reasons = Counter()
    wrong: list[dict] = []
    unreadable = 0
    for fi, rec in enumerate(frames):
        img = cv2.imread(str(d / rec["file"]), cv2.IMREAD_COLOR)
        if img is None:
            unreadable += 1
            continue
        ts = float(rec.get("ts", fi))
        for e in pipe.process_frame(img, ts):
            core.apply(e)
            if isinstance(e, CardMissed):
                missed_reasons[str(e.reason).split(":")[0][:60]] += 1
            if isinstance(e, RoundEnded):
                snap = core.snapshot()
                st = snap.status.value
                status[st] += 1
                if truth_rounds:
                    done = [r for r in truth_rounds if r.get("last_frame", -1) < fi]
                    if not done:
                        continue
                    tr = done[-1]
                    if st == "valid":
                        if tr.get("running_count_after") is not None and tr["running_count_after"] == snap.running_count:
                            vs_truth["valid_and_right"] += 1
                        else:
                            vs_truth["VALID_AND_WRONG"] += 1
                            wrong.append({"frame": fi, "running_count": snap.running_count,
                                          "truth": tr.get("running_count_after")})
                    else:
                        vs_truth[st] += 1
        if progress is not None and fi and fi % 500 == 0:
            progress(f"{fi}/{len(frames)} frames")
    results = Counter(r.result for r in pipe.reports)
    checked = results.get("reconciled", 0) + results.get("mismatch", 0)
    st = pipe.stats()
    return {
        "mode": "digital_ui",
        "profile": profile.key,
        "tested_on_real_stream": False,
        "frames": len(frames),
        "unreadable_files": unreadable,
        "rounds": dict(results),
        "self_check_agreement": round(results.get("reconciled", 0) / checked, 4) if checked else None,
        "mismatches": [m for r in pipe.reports for m in r.mismatches][:50],
        "count_status_at_round_end": dict(status),
        "vs_truth": dict(vs_truth) if truth_rounds else None,
        "valid_and_wrong_examples": wrong[:20],
        "missed_reasons": dict(missed_reasons),
        "counters": st.get("counters", {}),
        "gate": pipe.gate.to_dict(),
        "ms_per_frame": st.get("ms_per_frame"),
        "meta": {k: meta.get(k) for k in ("source", "fps", "frames", "frame_size", "simulated")},
    }


def format_digital_report(rep: dict) -> str:
    r = rep["rounds"]
    lines = [
        f"digital UI self-check over {rep['frames']} frames (profile {rep['profile']}; "
        "NOT tested on a real Pragmatic Play stream)",
        f"rounds: reconciled {r.get('reconciled', 0)}, mismatch {r.get('mismatch', 0)}, "
        f"unverified {r.get('unverified', 0)}, empty {r.get('empty', 0)}",
        f"self-check agreement (reconciled / (reconciled + mismatch)): {rep['self_check_agreement']}",
        f"count status at round end: {rep['count_status_at_round_end']}",
        f"gate: {rep['gate'].get('status')} streak {rep['gate'].get('streak')}/{rep['gate'].get('required')} "
        f"mismatches {rep['gate'].get('mismatches')}",
    ]
    if rep.get("vs_truth") is not None:
        lines.append(f"vs truth (pp_rounds.jsonl): {rep['vs_truth']}")
    if rep["mismatches"]:
        lines.append("mismatches:")
        lines += [f"  - {m}" for m in rep["mismatches"][:20]]
    if rep["missed_reasons"]:
        lines.append(f"cards missed by reason: {rep['missed_reasons']}")
    lines.append(f"ms per frame: {rep.get('ms_per_frame')}")
    return "\n".join(lines)
