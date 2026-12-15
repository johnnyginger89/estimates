"""Background Monte-Carlo simulation runs with progress (``/api/sim/*``).

Runs execute in a small thread pool. The numba kernels release the GIL
(``nogil=True``), so the event loop stays responsive; with ``workers > 1`` the
simulator itself spreads the work over ``spawn``-ed processes. Results are kept
in memory and persisted to the ``sim_runs`` table when a store is available.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Optional

from bjradar.sim.engine import SimConfig, compare_penetrations, run_simulation

log = logging.getLogger(__name__)

__all__ = ["SimRunManager"]


def _summary(result: Any) -> Optional[dict]:
    if not isinstance(result, dict):
        return None
    keys = ("rounds", "ev_per_round", "sd_per_round", "roi", "hourly_ev_units", "risk_of_ruin_analytic", "elapsed_s", "hands_per_second")
    return {k: result.get(k) for k in keys}


class SimRunManager:
    def __init__(self, store=None, *, max_parallel: int = 1, max_rounds: int = 200_000_000) -> None:
        self.store = store
        self.max_rounds = max_rounds
        self.runs: dict[str, dict] = {}
        self._pool = ThreadPoolExecutor(max_workers=max_parallel, thread_name_prefix="bjr-sim")
        self._tasks: set[asyncio.Task] = set()

    def validate(self, cfg: dict) -> SimConfig:
        sc = SimConfig.model_validate(cfg)
        if sc.rounds > self.max_rounds:
            raise ValueError(f"rounds must be <= {self.max_rounds}")
        cpu = os.cpu_count() or 1
        if sc.workers > cpu:
            sc = sc.model_copy(update={"workers": cpu})
        return sc

    def _record(self, run_id: str, kind: str, cfg: dict) -> dict:
        rec = {
            "run_id": run_id,
            "kind": kind,
            "status": "queued",
            "progress": 0.0,
            "config": cfg,
            "result": None,
            "error": None,
            "created_ts": time.time(),
            "finished_ts": None,
        }
        self.runs[run_id] = rec
        return rec

    async def _persist(self, rec: dict) -> None:
        if self.store is None:
            return
        try:
            await self.store.save_sim_run(dict(rec))
        except Exception as exc:  # pragma: no cover - persistence must not break runs
            log.warning("could not persist sim run %s: %s", rec["run_id"], exc)

    def submit(self, cfg: SimConfig, *, penetrations: Optional[list[float]] = None) -> str:
        run_id = uuid.uuid4().hex[:12]
        kind = "compare_penetration" if penetrations is not None else "simulation"
        cfg_dict = cfg.model_dump(mode="json")
        if penetrations is not None:
            cfg_dict = {"config": cfg_dict, "penetrations": list(penetrations)}
        rec = self._record(run_id, kind, cfg_dict)
        task = asyncio.get_running_loop().create_task(self._run(rec, cfg, penetrations))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return run_id

    async def _run(self, rec: dict, cfg: SimConfig, penetrations: Optional[list[float]]) -> None:
        await self._persist(rec)

        def progress(f: float) -> None:
            rec["progress"] = float(min(max(f, 0.0), 1.0))

        def work() -> Any:
            rec["status"] = "running"
            if penetrations is None:
                return run_simulation(cfg, progress).model_dump(mode="json")
            out = compare_penetrations(cfg, penetrations, progress)
            return [{"penetration": o["penetration"], "result": o["result"].model_dump(mode="json")} for o in out]

        loop = asyncio.get_running_loop()
        try:
            rec["result"] = await loop.run_in_executor(self._pool, work)
            rec["status"] = "done"
            rec["progress"] = 1.0
        except Exception as exc:
            log.warning("sim run %s failed: %s", rec["run_id"], exc)
            rec["status"] = "error"
            rec["error"] = f"{type(exc).__name__}: {exc}"
        rec["finished_ts"] = time.time()
        await self._persist(rec)

    async def list(self, limit: int = 100) -> list[dict]:
        runs = {r["run_id"]: r for r in self.runs.values()}
        if self.store is not None:
            try:
                for r in await self.store.list_sim_runs(limit):
                    if r["run_id"] not in runs:
                        runs[r["run_id"]] = self._from_store(r)
            except Exception:  # pragma: no cover
                pass
        items = sorted(runs.values(), key=lambda r: r["created_ts"], reverse=True)[:limit]
        out = []
        for r in items:
            res = r.get("result")
            summary = _summary(res) if isinstance(res, dict) else ([{"penetration": x["penetration"], **(_summary(x["result"]) or {})} for x in res] if isinstance(res, list) else None)
            out.append({k: r.get(k) for k in ("run_id", "kind", "status", "progress", "config", "error", "created_ts", "finished_ts")} | {"summary": summary})
        return out

    @staticmethod
    def _from_store(rec: dict) -> dict:
        """A persisted run that is not in memory and not finished cannot be running any more
        (a previous process was stopped): report it as interrupted, in ``list`` and ``get`` alike."""
        if rec.get("status") in ("queued", "running"):
            return dict(rec, status="error", error=rec.get("error") or "interrupted by a restart")
        return rec

    async def get(self, run_id: str) -> Optional[dict]:
        rec = self.runs.get(run_id)
        if rec is None and self.store is not None:
            rec = await self.store.get_sim_run(run_id)
            if rec is not None:
                rec = self._from_store(rec)
        return rec

    async def close(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)
        # runs still queued/running are abandoned: record that instead of leaving "queued" behind
        tasks = list(self._tasks)
        for t in tasks:
            t.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        for rec in list(self.runs.values()):
            if rec["status"] in ("queued", "running"):
                rec["status"] = "error"
                rec["error"] = "interrupted by shutdown"
                rec["finished_ts"] = time.time()
                await self._persist(rec)
