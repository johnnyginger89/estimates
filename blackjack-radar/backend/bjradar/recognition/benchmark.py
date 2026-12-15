"""Throughput benchmark of the vision pipeline on synthetic frames."""

from __future__ import annotations

import time
from typing import Optional

import numpy as np

from .pipeline import VisionPipeline
from .synth import generate_session, preset, render_table


def benchmark(n_frames: int = 200, *, noise: str = "medium", seed: int = 0, banners: bool = True,
              use_tesseract: Optional[bool] = None) -> dict:
    """Run the full pipeline over ``n_frames`` pre-rendered synthetic frames (1600x900, scripted rounds).

    Rendering is not timed. Returns ``{"fps", "ms_per_frame", "ms_p95", "n_frames", "frame_size",
    "detections_per_frame", "cards_reported"}``.
    """
    if n_frames < 1:
        raise ValueError("n_frames must be >= 1")
    opts = preset(noise, seed=seed)
    session = generate_session(seed=seed, n_rounds=max(2, n_frames // 60 + 1), seats=(1, 2, 4, 5, 7),
                               frames_per_step=3, clear_frames=4)
    frames = []
    for idx, state in session.frames():
        if len(frames) >= n_frames:
            break
        frames.append(render_table(state, opts, frame_index=idx))
    while len(frames) < n_frames:  # short session: cycle (tracker state stays consistent enough for timing)
        frames.append(frames[len(frames) % max(1, len(frames))])
    pipe = VisionPipeline("bench", banners=banners, use_tesseract=use_tesseract)
    pipe.process_frame(frames[0], 0.0)  # warm-up (template build, first OCR)
    times = []
    dets = 0
    for i, f in enumerate(frames):
        t0 = time.perf_counter()
        pipe.process_frame(f, float(i + 1) * 0.25)
        times.append(time.perf_counter() - t0)
        dets += len(pipe.last_detections)
    arr = np.array(times)
    return {
        "fps": float(1.0 / arr.mean()),
        "ms_per_frame": float(arr.mean() * 1000.0),
        "ms_p95": float(np.percentile(arr, 95) * 1000.0),
        "n_frames": n_frames,
        "frame_size": [int(frames[0].shape[1]), int(frames[0].shape[0])],
        "detections_per_frame": dets / n_frames,
        "cards_reported": pipe.tracker.stats.cards_reported,
    }
