"""Vision simulator provider: synthetic frames rendered and recognised by the real VisionPipeline."""

from __future__ import annotations

import asyncio

from bjradar.core.events import CardObserved, EventSource
from bjradar.core.shoe import ShoeTracker
from bjradar.providers.base import TableDescriptor
from bjradar.providers.vision_sim import VisionSimAdapter


async def test_vision_sim_streams_recognised_cards():
    adapter = VisionSimAdapter(1, fps=1000.0, seed=4, rounds_per_shoe=(1, 1), use_tesseract=False)
    (desc,) = await adapter.discover()
    assert desc.is_simulated and desc.source == EventSource.VISION and desc.table_id == "vision-1"
    events: list = []
    update = None

    async def run():
        nonlocal update
        async for item in adapter.stream(desc):
            if isinstance(item, TableDescriptor):
                update = item
                return
            events.append(item)

    await asyncio.wait_for(run(), timeout=60)
    assert adapter.frames_processed > 10
    cards = [e for e in events if isinstance(e, CardObserved) and e.rank is not None]
    assert cards and all(e.source == EventSource.VISION for e in events)
    acc = adapter.accuracy["vision-1"]
    assert acc["shoes"] == 1 and acc["cards_truth"] > 0
    assert acc["cards_correct"] / acc["cards_truth"] >= 0.9, acc
    assert any("Measured vs ground truth" in n for n in update.notes)
    # the events drive a tracker like any other source
    tracker = ShoeTracker(desc.table_id, desc.rules)
    for e in events:
        tracker.apply(e)
    assert tracker.n_counted > 0


def test_vision_sim_disabled_without_tables():
    a = VisionSimAdapter(0)
    assert not a.enabled and "BJR_VISION_SIM_TABLES" in a.blocker
