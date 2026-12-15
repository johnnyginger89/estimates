"""Vision simulator: synthetic table frames recognised by the *real* VisionPipeline.

Each table plays scripted rounds with :func:`bjradar.recognition.synth.generate_session`
(one session per shoe), renders every frame with
:func:`~bjradar.recognition.synth.render_table` (``medium`` noise preset) and feeds
it to :class:`~bjradar.recognition.pipeline.VisionPipeline`, whose events are
streamed to the monitor exactly like a real screen source. Between shoes the
cut card and the ``SHUFFLING`` / ``NEW SHOE`` banners are shown, so the core
tracker confirms the shuffle from the recognised evidence. The first shoe is
joined part-way (no banner seen): its count is ``incomplete``.

After every shoe the recognised ranks are compared with the session's ground
truth and the result is published in the descriptor notes (a measured accuracy,
not an assumption). Labelled ``is_simulated``. CPU cost: about 60-110 ms to
render plus about 40 ms to recognise one 1600x900 frame (run in a worker
thread), i.e. roughly 0.3 CPU core per table at 2 frames/s.
"""

from __future__ import annotations

import asyncio
import random
import time
from collections import Counter
from typing import AsyncIterator, Optional

from bjradar.core.events import CardObserved, EventSource
from bjradar.core.rules import ShuffleMethod, TableRules

from .base import ProviderAdapter, StreamItem, TableDescriptor

__all__ = ["VisionSimAdapter"]


class VisionSimAdapter(ProviderAdapter):
    key = "vision_sim"
    name = "Vision simulator"
    description = (
        "Synthetic table video rendered frame by frame and recognised by the real computer-vision pipeline "
        "(card detection, rank classification, multi-frame tracking, shuffle-banner OCR). Simulated data."
    )
    simulated = True

    def __init__(
        self,
        n_tables: int = 2,
        *,
        fps: float = 2.0,
        speed: float = 1.0,
        seed: Optional[int] = 99,
        noise: str = "medium",
        rounds_per_shoe: tuple[int, int] = (5, 8),
        use_tesseract: Optional[bool] = None,
    ) -> None:
        super().__init__()
        self.n_tables = n_tables
        self.fps = fps
        self.speed = speed
        self.seed = seed
        self.noise = noise
        self.rounds_per_shoe = rounds_per_shoe
        self.use_tesseract = use_tesseract
        self.accuracy: dict[str, dict] = {}
        self.frames_processed = 0
        if n_tables <= 0:
            self.enabled = False
            self.blocker = "No vision simulator tables configured (BJR_VISION_SIM_TABLES=0)."

    def _descriptor(self, i: int, notes: Optional[list[str]] = None) -> TableDescriptor:
        tid = f"vision-{i}"
        return TableDescriptor(
            table_id=tid,
            provider=self.key,
            provider_table_id=tid,
            physical_key=f"vision-sim:{tid}",
            table_name=f"SIM Vision Table {i}",
            casino="Vision simulator",
            min_bet=5,
            max_bet=2000,
            seats_total=7,
            variant="Classic (rendered)",
            rules=TableRules(decks=6, shuffle_method=ShuffleMethod.SHOE, rules_confirmed=True),
            is_simulated=True,
            source=EventSource.VISION,
            notes=notes
            or [
                "Synthetic frames rendered by recognition.synth and recognised by the real VisionPipeline.",
                "Vision recognition is validated on synthetic frames only.",
            ],
        )

    async def discover(self) -> list[TableDescriptor]:
        return [self._descriptor(i) for i in range(1, self.n_tables + 1)]

    async def stream(self, table: TableDescriptor) -> AsyncIterator[StreamItem]:
        from bjradar.recognition.pipeline import VisionPipeline
        from bjradar.recognition.synth import TableVisualState, generate_session, preset, render_table

        idx = int(table.table_id.rsplit("-", 1)[-1]) if table.table_id.rsplit("-", 1)[-1].isdigit() else 1
        rng = random.Random(None if self.seed is None else self.seed * 100 + idx)
        pipeline = VisionPipeline(table.table_id, use_tesseract=self.use_tesseract)
        options = preset(self.noise, seed=rng.randrange(1 << 30))
        interval = 1.0 / max(self.fps * self.speed, 1e-6)
        frame_index = 0
        shoe = 0
        acc = self.accuracy.setdefault(table.table_id, {"shoes": 0, "exact_shoes": 0, "cards_truth": 0, "cards_correct": 0, "cards_reported": 0})

        def work(state, fi: int, ts: float) -> list:
            img = render_table(state, options, frame_index=fi)
            return pipeline.process_frame(img, ts)

        while True:
            seats = tuple(sorted(rng.sample(range(1, 8), rng.randint(2, 5))))
            session = generate_session(
                seed=rng.randrange(1 << 30),
                n_rounds=rng.randint(*self.rounds_per_shoe),
                seats=seats,
                decks=6,
                hole_card=True,
                burn="face_down",
                frames_per_step=3,
                clear_frames=5,
            )
            steps: list = []
            if shoe > 0:
                steps += [(TableVisualState(cut_card=True), 4), (TableVisualState(banner="SHUFFLING"), 6), (TableVisualState(banner="NEW SHOE"), 6), (TableVisualState(), 3)]
            steps += [(st.state, st.frames) for st in session.steps]
            reported: list[str] = []
            next_due = time.monotonic()
            for state, n in steps:
                for _ in range(n):
                    now = time.monotonic()
                    if next_due > now:
                        await asyncio.sleep(next_due - now)
                    next_due = max(next_due + interval, time.monotonic() - interval)
                    events = await asyncio.to_thread(work, state, frame_index, time.time())
                    frame_index += 1
                    self.frames_processed += 1
                    for e in events:
                        if isinstance(e, CardObserved) and e.rank is not None:
                            reported.append(e.rank)
                        yield e
            truth = session.exposed_ranks()
            correct = sum((Counter(truth) & Counter(reported)).values())
            acc["shoes"] += 1
            acc["exact_shoes"] += int(Counter(truth) == Counter(reported))
            acc["cards_truth"] += len(truth)
            acc["cards_correct"] += correct
            acc["cards_reported"] += len(reported)
            shoe += 1
            yield self._descriptor(
                idx,
                [
                    "Synthetic frames rendered by recognition.synth and recognised by the real VisionPipeline.",
                    f"Measured vs ground truth: {acc['cards_correct']}/{acc['cards_truth']} exposed cards recognised "
                    f"({acc['cards_reported']} reported); {acc['exact_shoes']}/{acc['shoes']} shoes exact.",
                    "Vision recognition is validated on synthetic frames only.",
                ],
            )
