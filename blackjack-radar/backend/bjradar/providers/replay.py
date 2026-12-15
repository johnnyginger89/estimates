"""Replay of recorded sessions (JSONL) and the recorder that writes them.

File format: one JSON object per line. A line with ``"kind": "descriptor"``
holds a :class:`TableDescriptor` (``"table": {...}``); every other line is a
core event as produced by :func:`bjradar.core.events.dump_event`. Lines may
interleave several tables.

Replay emits events in file (arrival) order and paces them with the recorded
relative timing divided by ``speed`` (``speed=0`` replays as fast as possible).
The recorded *source* timestamp ``ts`` of every event is kept unchanged - the
tracker's out-of-order logic (late shoe announcements, a shuffle that began
before the round being counted, late previous-shoe events) depends on it, and a
historical recording must never look fresh. Only ``received_ts`` (local receipt
time) is set to the emission time. The event ``source`` becomes ``replay``.

Replayed tables are never presented as live data: every descriptor has
``source=replay`` and a note saying so, and it is labelled simulated when the
recording says so (descriptor flag) *or* when any of its events was recorded
from a simulated source (a file without a descriptor line). A replay ends at the
end of the file (no reconnection).
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from pathlib import Path
from typing import IO, AsyncIterator, Iterable, Optional, Union

from bjradar.core.events import EventSource, dump_event, parse_event
from bjradar.core.rules import TableRules

from .base import ProviderAdapter, StreamItem, TableDescriptor

log = logging.getLogger(__name__)

__all__ = ["ReplayAdapter", "EventRecorder", "read_replay", "REPLAY_NOTE"]

#: note attached to every replayed table (a replay is historical data, never live)
REPLAY_NOTE = "Replay of recorded data - not live: no live recommendation."


class EventRecorder:
    """Append descriptors and events to a JSONL file (used by ``bjradar record`` and the monitor)."""

    def __init__(self, path: Union[str, Path]) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh: Optional[IO[str]] = self.path.open("a", encoding="utf-8")
        self._described: set[str] = set()
        self.lines = 0

    def describe(self, desc: TableDescriptor) -> None:
        self._write({"kind": "descriptor", "table": desc.model_dump(mode="json")})
        self._described.add(desc.table_id)

    def record(self, event, desc: Optional[TableDescriptor] = None) -> None:
        if desc is not None and desc.table_id not in self._described:
            self.describe(desc)
        self._write(dump_event(event))

    def _write(self, obj: dict) -> None:
        if self._fh is None:
            raise RuntimeError("recorder is closed")
        self._fh.write(json.dumps(obj, separators=(",", ":")) + "\n")
        self.lines += 1

    def flush(self) -> None:
        if self._fh is not None:
            self._fh.flush()

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None


def read_replay(path: Union[str, Path]) -> tuple[dict[str, TableDescriptor], list]:
    """Parse a replay file -> ``(descriptors by table_id, events in file order)``."""
    descs: dict[str, TableDescriptor] = {}
    events: list = []
    with Path(path).open(encoding="utf-8") as fh:
        for n, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if obj.get("kind") == "descriptor":
                    d = TableDescriptor.model_validate(obj["table"])
                    descs[d.table_id] = d
                else:
                    events.append(parse_event(obj))
            except (ValueError, KeyError) as exc:
                raise ValueError(f"{path}:{n}: invalid replay line: {exc}") from exc
    simulated_tables = {e.table_id for e in events if e.source == EventSource.SIMULATED}
    for tid in simulated_tables:
        if tid in descs and not descs[tid].is_simulated:
            # recorded events say "simulated": never let the descriptor claim otherwise
            descs[tid] = descs[tid].model_copy(update={"is_simulated": True})
    for e in events:
        if e.table_id not in descs:
            descs[e.table_id] = TableDescriptor(
                table_id=e.table_id,
                provider="replay",
                provider_table_id=e.table_id,
                physical_key=f"replay:{e.table_id}",
                table_name=f"Replay {e.table_id}",
                rules=TableRules(),  # unknown rules: not confirmed -> no recommendation
                is_simulated=e.table_id in simulated_tables,
                source=EventSource.REPLAY,
                notes=["Replay without a recorded descriptor: rules unknown (unconfirmed)."],
            )
    return descs, events


class ReplayAdapter(ProviderAdapter):
    """Replays JSONL recordings."""

    key = "replay"
    name = "Replay"
    description = "Replays recorded JSONL event files (bjradar record / BJR_RECORD_PATH)."
    supports_reconnect = False

    def __init__(self, files: Iterable[Union[str, Path]] = (), *, speed: float = 1.0) -> None:
        super().__init__()
        self.files = [Path(f) for f in files]
        self.speed = speed
        self._loaded: Optional[tuple[dict[str, TableDescriptor], dict[str, list]]] = None
        if not self.files:
            self.enabled = False
            self.blocker = "No replay files configured (BJR_REPLAY_FILES or `bjradar replay FILE`)."

    def _load(self) -> tuple[dict[str, TableDescriptor], dict[str, list]]:
        if self._loaded is None:
            descs: dict[str, TableDescriptor] = {}
            by_table: dict[str, list] = {}
            for f in self.files:
                d, evs = read_replay(f)
                for tid, desc in d.items():
                    notes = list(desc.notes)
                    if REPLAY_NOTE not in notes:
                        notes.insert(0, REPLAY_NOTE)
                    desc = desc.model_copy(update={"provider": self.key, "source": EventSource.REPLAY, "notes": notes})
                    descs[tid] = desc
                for e in evs:
                    by_table.setdefault(e.table_id, []).append(e)
            self._loaded = (descs, by_table)
        return self._loaded

    async def discover(self) -> list[TableDescriptor]:
        if not self.enabled:
            return []
        try:
            descs, _ = self._load()
        except (OSError, ValueError) as exc:
            self.last_error = str(exc)
            return []
        return [d.model_copy(deep=True) for d in descs.values()]

    async def stream(self, table: TableDescriptor) -> AsyncIterator[StreamItem]:
        _, by_table = self._load()
        events = by_table.get(table.table_id, [])
        if not events:
            return
        # Pace on file order: the delay of each event is measured from the latest
        # source ts seen so far, so an out-of-order (earlier) ts is emitted right
        # away. The source ts itself is preserved, never replaced by the clock.
        t0_src = events[0].ts
        t0 = time.time()
        high_src = t0_src
        for e in events:
            if self.speed > 0:
                high_src = max(high_src, e.ts)
                due = t0 + (high_src - t0_src) / self.speed
                delay = due - time.time()
                if delay > 0:
                    await asyncio.sleep(delay)
            else:
                await asyncio.sleep(0)
            yield e.model_copy(update={"received_ts": time.time(), "source": EventSource.REPLAY})
