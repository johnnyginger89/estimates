"""A change of frame size (window resize, new capture region) must not leave the vision pipeline blind.

The camera registration learns a table reference at one frame size. A frame of another size cannot be
registered against it: that frame is a view gap, the reference is dropped and learnt again, and
counting resumes. A resize must never produce a VALID count that is wrong.
"""
from __future__ import annotations

import cv2
import pytest

from bjradar.core.events import CardObserved, RoundStarted
from bjradar.core.shoe import CountStatus, ShoeTracker
from bjradar.recognition.evaluate import default_rules, hilo_running_count
from bjradar.recognition.pipeline import VisionPipeline
from bjradar.recognition.synth import generate_session, preset, render_table


def _run(seed: int, cut_at_round_start: bool, size=(1280, 720)):
    s = generate_session(seed=seed, n_rounds=2, seats=(1, 3))
    opts = preset("clean", seed=seed)
    frames = [st.state for st in s.steps for _ in range(st.frames)]
    cut = len(frames) // 2
    if cut_at_round_start:
        while cut < len(frames) and not frames[cut].is_empty():
            cut += 1
    pipe = VisionPipeline("t", use_tesseract=False, rules=default_rules(6))
    core = ShoeTracker("t", default_rules(6), joined_at_shoe_start=True)
    after = 0
    for i, st in enumerate(frames):
        img = render_table(st, opts, frame_index=i)
        if i >= cut:
            img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
        for e in pipe.process_frame(img, i * 0.5):
            core.apply(e)
            if isinstance(e, CardObserved) and i >= cut:
                after += 1
    expected_rc = float(hilo_running_count(s.exposed_ranks(s.shoe_changes)))
    return core.snapshot(), expected_rc, after, pipe


@pytest.mark.parametrize("size", [(1280, 720), (1600, 898), (1920, 1080)])
def test_resize_between_rounds_keeps_counting(size):
    snap, expected_rc, after, pipe = _run(1, True, size)
    assert after > 0, "no card was observed after the resize: the pipeline went blind"
    assert pipe.last_view is not None and pipe.last_view.ok
    assert snap.status is CountStatus.VALID
    assert snap.running_count == expected_rc


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_resize_mid_round_is_never_valid_and_wrong(seed):
    snap, expected_rc, after, _ = _run(seed, False)
    assert after > 0
    if snap.status is CountStatus.VALID:
        assert snap.running_count == expected_rc
