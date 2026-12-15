"""FastAPI application: REST API under ``/api``, WebSocket ``/ws`` and the built frontend at ``/``.

See ARCHITECTURE.md ("API") for the contract. Everything returned is analytics:
wagers are hypothetical, simulated data carries ``is_simulated: true``.
"""

from __future__ import annotations

import asyncio
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Optional

from fastapi import Body, FastAPI, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, Response
from pydantic import BaseModel, Field, ValidationError

from bjradar.betting.strategy import BettingConfig
from bjradar.core.counting import SYSTEMS, DeckEstimation, TrueCountRounding
from bjradar.ev.advantage import AdvantageModel
from bjradar.sim.engine import SimConfig

from ..alerts.engine import AlertConfig
from ..analytics.service import EXPORT_KINDS, analytics_summary, export_rows, rows_to_csv
from ..config import Settings
from ..providers import ProviderRegistry
from ..storage import Store
from .state import COUNT_SETTING_KEYS, AppState

log = logging.getLogger(__name__)

__all__ = ["create_app"]


class SettingsUpdate(BaseModel):
    model_config = {"extra": "forbid"}

    counting_system: Optional[str] = None
    tc_rounding: Optional[TrueCountRounding] = None
    deck_estimation: Optional[DeckEstimation] = None
    worker_limit: Optional[int] = Field(None, ge=1, le=10_000)
    stale_after_s: Optional[float] = Field(None, gt=0)
    min_card_confidence: Optional[float] = Field(None, ge=0, le=1)
    flag_card_confidence: Optional[float] = Field(None, ge=0, le=1)
    shuffle_confirm_threshold: Optional[float] = Field(None, gt=0, le=1)


class PaperEnable(BaseModel):
    enabled: bool


class ComparePenetration(BaseModel):
    config: dict[str, Any] = Field(default_factory=dict)
    penetrations: list[float]


def _state(request_or_ws) -> AppState:
    return request_or_ws.app.state.bjr


def create_app(
    settings: Optional[Settings] = None,
    *,
    registry: Optional[ProviderRegistry] = None,
    store: Optional[Store] = None,
    telegram_transport=None,
) -> FastAPI:
    """Application factory. ``registry`` / ``store`` / ``telegram_transport`` are injectable for tests."""
    settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        st = AppState(settings, registry=registry, store=store, telegram_transport=telegram_transport)
        app.state.bjr = st
        await st.start()
        try:
            yield
        finally:
            await st.stop()

    app = FastAPI(title="Blackjack Radar", version="0.1.0", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "PUT", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    # ================================================================== health / system / providers
    @app.get("/api/health")
    async def health(request: Request) -> dict:
        st = _state(request)
        return {
            "status": "ok",
            "version": st.version,
            "data_mode": st.manager.data_mode(),
            "uptime_s": st.manager.clock() - st.started,
        }

    @app.get("/api/system")
    async def system(request: Request) -> dict:
        return _state(request).manager.system_info()

    @app.get("/api/providers")
    async def providers(request: Request) -> list[dict]:
        st = _state(request)
        counts: dict[str, int] = {}
        for t in st.manager.tables.values():
            counts[t.adapter_key] = counts.get(t.adapter_key, 0) + 1
        return [a.info(tables=counts.get(a.key, 0)) for a in st.registry.all()]

    # ================================================================== tables
    @app.get("/api/tables")
    async def tables(request: Request) -> list[dict]:
        return _state(request).manager.rows()

    @app.get("/api/tables/{table_id}")
    async def table_detail(table_id: str, request: Request) -> dict:
        d = await _state(request).manager.detail(table_id)
        if d is None:
            raise HTTPException(404, f"unknown table {table_id!r}")
        return d

    # ================================================================== settings
    @app.get("/api/settings")
    async def get_settings(request: Request) -> dict:
        return _state(request).count_settings()

    @app.put("/api/settings")
    async def put_settings(request: Request, body: SettingsUpdate) -> dict:
        st = _state(request)
        upd = body.model_dump(exclude_none=True)
        if "counting_system" in upd:
            upd["counting_system"] = upd["counting_system"].lower()
            if upd["counting_system"] not in SYSTEMS:
                raise HTTPException(422, f"unknown counting system; available: {sorted(SYSTEMS)}")
        merged = {**st.count_settings(), **{k: getattr(v, "value", v) for k, v in upd.items()}}
        if merged["flag_card_confidence"] < merged["min_card_confidence"]:
            raise HTTPException(422, "flag_card_confidence must be >= min_card_confidence")
        m = st.manager
        if "worker_limit" in upd:
            await m.set_worker_limit(upd["worker_limit"])
        if "stale_after_s" in upd:
            m.stale_after_s = float(upd["stale_after_s"])
            st.settings.stale_after_s = float(upd["stale_after_s"])
            for t in m.tables.values():
                t.dirty = True
        count_kw = {COUNT_SETTING_KEYS[k]: getattr(v, "value", v) for k, v in upd.items() if k in COUNT_SETTING_KEYS}
        restarted = m.update_count_settings(**count_kw) if count_kw else False
        for k, v in upd.items():
            if k in COUNT_SETTING_KEYS:
                setattr(st.settings, k, getattr(v, "value", v))
        out = st.count_settings()
        await st.persist_setting("settings", out)
        return {**out, "counts_restarted": restarted}

    @app.get("/api/betting/config")
    async def get_betting(request: Request) -> dict:
        return _state(request).manager.betting.model_dump(mode="json")

    @app.put("/api/betting/config")
    async def put_betting(request: Request, body: dict = Body(...)) -> dict:
        st = _state(request)
        try:
            cfg = BettingConfig.model_validate({**st.manager.betting.model_dump(), **body})
        except ValidationError as exc:
            raise HTTPException(422, exc.errors(include_url=False, include_context=False)) from exc
        st.manager.betting = cfg
        for t in st.manager.tables.values():
            t.dirty = True
        await st.persist_setting("betting_config", cfg.model_dump(mode="json"))
        return cfg.model_dump(mode="json")

    # ================================================================== alerts
    @app.get("/api/alerts")
    async def alerts(request: Request, limit: int = Query(200, ge=1, le=5000)) -> list[dict]:
        st = _state(request)
        out = list(st.alerts.recent)[:limit]
        if len(out) < limit and st.store is not None:
            seen = {a["id"] for a in out}
            for a in await st.store.list_alerts(limit):
                if a["id"] not in seen:
                    out.append(a)
            out = sorted(out, key=lambda a: a["ts"], reverse=True)[:limit]
        return out

    @app.get("/api/alerts/config")
    async def get_alert_config(request: Request) -> dict:
        st = _state(request)
        return {**st.alerts.config.model_dump(), "channel_status": st.alerts.channel_status()}

    @app.put("/api/alerts/config")
    async def put_alert_config(request: Request, body: dict = Body(...)) -> dict:
        st = _state(request)
        body = {k: v for k, v in body.items() if k != "channel_status"}
        try:
            cfg = AlertConfig.model_validate({**st.alerts.config.model_dump(), **body})
        except ValidationError as exc:
            raise HTTPException(422, exc.errors(include_url=False, include_context=False)) from exc
        st.alerts.config = cfg
        await st.persist_setting("alert_config", cfg.model_dump(mode="json"))
        return {**cfg.model_dump(), "channel_status": st.alerts.channel_status()}

    @app.post("/api/alerts/test")
    async def test_alert(request: Request) -> dict:
        st = _state(request)
        alert = st.alerts.test_alert()
        return await st.alerts.dispatch(alert)

    # ================================================================== simulations
    @app.post("/api/sim/run")
    async def sim_run(request: Request, body: dict = Body(...)) -> dict:
        st = _state(request)
        try:
            cfg = st.sim_runs.validate(body)
        except (ValidationError, ValueError) as exc:
            detail = exc.errors(include_url=False, include_context=False) if isinstance(exc, ValidationError) else str(exc)
            raise HTTPException(422, detail) from exc
        return {"run_id": st.sim_runs.submit(cfg)}

    @app.post("/api/sim/compare-penetration")
    async def sim_compare(request: Request, body: ComparePenetration) -> dict:
        st = _state(request)
        if not body.penetrations or len(body.penetrations) > 12:
            raise HTTPException(422, "penetrations must contain 1..12 values")
        try:
            cfg = st.sim_runs.validate(body.config)
            for p in body.penetrations:
                SimConfig.model_validate({**cfg.model_dump(), "penetration": p})
        except (ValidationError, ValueError) as exc:
            detail = exc.errors(include_url=False, include_context=False) if isinstance(exc, ValidationError) else str(exc)
            raise HTTPException(422, detail) from exc
        return {"run_id": st.sim_runs.submit(cfg, penetrations=list(body.penetrations))}

    @app.get("/api/sim/runs")
    async def sim_runs(request: Request, limit: int = Query(100, ge=1, le=1000)) -> list[dict]:
        return await _state(request).sim_runs.list(limit)

    @app.get("/api/sim/runs/{run_id}")
    async def sim_run_get(run_id: str, request: Request) -> dict:
        rec = await _state(request).sim_runs.get(run_id)
        if rec is None:
            raise HTTPException(404, f"unknown run {run_id!r}")
        return {k: rec.get(k) for k in ("run_id", "kind", "status", "progress", "config", "result", "error", "created_ts", "finished_ts")}

    # ================================================================== paper
    @app.get("/api/paper/summary")
    async def paper_summary(request: Request) -> dict:
        return _state(request).paper.summary()

    @app.get("/api/paper/bets")
    async def paper_bets(request: Request, limit: int = Query(200, ge=1, le=100_000)) -> list[dict]:
        return _state(request).paper.list(limit)

    @app.post("/api/paper/enable")
    async def paper_enable(request: Request, body: PaperEnable) -> dict:
        st = _state(request)
        st.paper.set_enabled(body.enabled)
        await st.persist_setting("paper_enabled", body.enabled)
        return st.paper.summary()

    @app.post("/api/paper/reset")
    async def paper_reset(request: Request) -> dict:
        st = _state(request)
        st.paper.reset(bankroll=st.manager.betting.bankroll)
        if st.store is not None:
            st.manager._pending["paper_bets"].clear()
            await st.store.delete_paper_bets()
        return st.paper.summary()

    # ================================================================== analytics / ev
    @app.get("/api/analytics/summary")
    async def analytics(request: Request) -> dict:
        st = _state(request)
        return await analytics_summary(st.manager, st.store)

    @app.get("/api/analytics/export.csv")
    async def export_csv(request: Request, kind: str = Query("shoes"), limit: Optional[int] = Query(None, ge=1)) -> Response:
        st = _state(request)
        if kind not in EXPORT_KINDS:
            raise HTTPException(422, f"kind must be one of {list(EXPORT_KINDS)}")
        rows = await export_rows(kind, st.manager, st.store, limit=limit)
        return PlainTextResponse(
            rows_to_csv(rows),
            media_type="text/csv",
            headers={"Content-Disposition": f'attachment; filename="bjradar-{kind}.csv"'},
        )

    @app.get("/api/ev/models")
    async def ev_models() -> list[dict]:
        return AdvantageModel.calibration_status()

    # ================================================================== websocket
    @app.websocket("/ws")
    async def ws_endpoint(ws: WebSocket) -> None:
        st = _state(ws)
        await ws.accept()
        q = st.manager.subscribe()
        try:
            await ws.send_json({"type": "snapshot", "tables": st.manager.rows()})
            await ws.send_json({"type": "system", "system": st.manager.system_info()})

            async def reader() -> None:
                while True:
                    msg = await ws.receive_text()
                    if msg.strip().lower() in ("ping", '{"type":"ping"}'):
                        await ws.send_json({"type": "pong"})

            rtask = asyncio.create_task(reader())
            try:
                while True:
                    get = asyncio.create_task(q.get())
                    done, _ = await asyncio.wait({get, rtask}, return_when=asyncio.FIRST_COMPLETED)
                    if rtask in done:
                        get.cancel()
                        rtask.result()  # raises WebSocketDisconnect
                        break
                    await ws.send_json(get.result())
            finally:
                rtask.cancel()
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            st.manager.unsubscribe(q)

    # ================================================================== frontend (SPA)
    dist = settings.resolved_frontend_dist()

    @app.get("/{path:path}", include_in_schema=False)
    async def spa(path: str) -> Response:
        if path.startswith("api/") or path == "api" or path.startswith("ws"):
            raise HTTPException(404, "not found")
        index = dist / "index.html"
        if not index.is_file():
            return JSONResponse(
                {"detail": "frontend not built (expected frontend/dist/index.html)", "api": "/api/health"}, status_code=404
            )
        if path:
            candidate = (dist / path).resolve()
            try:
                candidate.relative_to(dist.resolve())
            except ValueError:
                raise HTTPException(404, "not found")
            if candidate.is_file():
                return FileResponse(candidate)
        return FileResponse(index)

    return app


def app_from_env() -> FastAPI:  # pragma: no cover - used by `uvicorn bjradar.api.app:app_from_env --factory`
    logging.basicConfig(level=os.environ.get("BJR_LOG_LEVEL", "INFO"))
    return create_app(Settings())
