"""FastAPI application: REST API under ``/api``, WebSocket ``/ws`` and the built frontend at ``/``.

See ARCHITECTURE.md ("API") for the contract. Everything returned is analytics:
wagers are hypothetical, simulated data carries ``is_simulated: true``.
"""

from __future__ import annotations

import asyncio
import ipaddress
import logging
import math
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Iterable, Literal, Optional
from urllib.parse import urlsplit

from fastapi import Body, FastAPI, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, Response
from pydantic import BaseModel, Field, ValidationError
from starlette.datastructures import Headers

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
    model_config = {"extra": "forbid", "allow_inf_nan": False}

    counting_system: Optional[str] = None
    tc_rounding: Optional[TrueCountRounding] = None
    deck_estimation: Optional[DeckEstimation] = None
    worker_limit: Optional[int] = Field(None, ge=1, le=10_000)
    #: bounded: a huge value would effectively disable the staleness guard
    stale_after_s: Optional[float] = Field(None, gt=0, le=3600)
    min_card_confidence: Optional[float] = Field(None, ge=0, le=1)
    flag_card_confidence: Optional[float] = Field(None, ge=0, le=1)
    shuffle_confirm_threshold: Optional[float] = Field(None, gt=0, le=1)


class DesktopSnapshotRequest(BaseModel):
    model_config = {"extra": "forbid"}

    monitor: int = Field(1, ge=1, le=16)
    max_width: int = Field(1600, ge=160, le=3840)
    format: Literal["jpeg", "png"] = "jpeg"


def _is_loopback(host: str) -> bool:
    if host in ("localhost",):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def host_name(host_header: str) -> str:
    """Host name of a ``Host`` header value (port and IPv6 brackets removed, lower case)."""
    h = (host_header or "").strip().lower()
    if h.startswith("["):
        return h[1:h.find("]")] if "]" in h else h[1:]
    if h.count(":") == 1:
        h = h.split(":", 1)[0]
    return h.rstrip(".")


def host_trusted(host_header: str, extra: Iterable[str] = ()) -> bool:
    """Whether a ``Host`` header names this computer directly: ``localhost`` (or ``*.localhost``), an IP
    address, or a configured name. Any other name may be a DNS-rebinding page (its own domain resolving to
    127.0.0.1: same origin from the browser's view, loopback from the server's), so it is refused."""
    name = host_name(host_header)
    if not name:
        return False
    if name == "localhost" or name.endswith(".localhost"):
        return True
    try:
        ipaddress.ip_address(name)
        return True
    except ValueError:
        pass
    return name in {host_name(e) for e in extra if e and e.strip() not in ("0.0.0.0", "::")}


class PaperEnable(BaseModel):
    enabled: bool


class ComparePenetration(BaseModel):
    model_config = {"allow_inf_nan": False}

    config: dict[str, Any] = Field(default_factory=dict)
    penetrations: list[float]


# ---------------------------------------------------------------------------- input hygiene
def _json_safe(obj: Any) -> Any:
    """Replace non-finite floats (not representable in JSON) by their string form."""
    if isinstance(obj, float) and not math.isfinite(obj):
        return str(obj)
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return obj


def _errors(exc: ValidationError) -> list:
    return _json_safe(jsonable_encoder(exc.errors(include_url=False, include_context=False)))


def _non_finite(obj: Any, path: str = "") -> list[str]:
    """Dotted paths of every non-finite number in ``obj``."""
    if isinstance(obj, float):
        return [] if math.isfinite(obj) else [path or "body"]
    if isinstance(obj, dict):
        return [p for k, v in obj.items() for p in _non_finite(v, f"{path}.{k}" if path else str(k))]
    if isinstance(obj, (list, tuple)):
        return [p for i, v in enumerate(obj) for p in _non_finite(v, f"{path}.{i}" if path else str(i))]
    return []


def _require_finite(*objs: Any) -> None:
    """422 when a (validated) config contains NaN / +-inf: such values silently disable limits and guards."""
    bad = [p for o in objs for p in _non_finite(o)]
    if bad:
        raise HTTPException(422, [{"loc": ["body", *p.split(".")], "msg": "Input should be a finite number", "type": "finite_number"} for p in bad])


def _require_object(body: Any) -> dict:
    if not isinstance(body, dict):
        raise HTTPException(422, "request body must be a JSON object")
    return body


# ---------------------------------------------------------------------------- CSRF / origin guard
_UNSAFE_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})


def _origin_of(headers: Headers) -> Optional[str]:
    """The request's ``Origin`` or, without one, the scheme+host of its ``Referer`` (None: neither sent)."""
    origin = headers.get("origin")
    if origin is not None:
        return origin.strip()
    referer = headers.get("referer")
    if referer:
        parts = urlsplit(referer.strip())
        return f"{parts.scheme}://{parts.netloc}" if parts.scheme and parts.netloc else "null"
    return None


def origin_allowed(origin: str, headers: Headers, allowed: Iterable[str]) -> bool:
    """Same host as the server (``Host`` / ``X-Forwarded-Host``) or listed in ``cors_origins``."""
    allowed = {a.strip().rstrip("/").lower() for a in allowed}
    if "*" in allowed:
        return True
    o = origin.strip().rstrip("/").lower()
    if o in allowed:
        return True
    parts = urlsplit(o)
    if parts.scheme not in ("http", "https", "ws", "wss") or not parts.netloc:
        return False  # includes the opaque origin "null" (sandboxed frames, file://, data:)
    hosts = [headers.get("host") or ""]
    fwd = headers.get("x-forwarded-host")  # cannot be set by a cross-site simple request
    if fwd:
        hosts.extend(fwd.split(","))
    return parts.netloc in {h.strip().lower() for h in hosts if h.strip()}


class CSRFGuard:
    """Rejects cross-site state-changing requests (pure ASGI middleware, HTTP only).

    * ``POST|PUT|PATCH|DELETE`` whose ``Origin`` (or, without one, ``Referer``) is present and is
      neither the server's own host nor in ``cors_origins`` -> 403. Browsers always send
      ``Origin`` on cross-site POSTs, including form posts and ``fetch(..., {mode: "no-cors"})``.
    * Under ``/api``: ``Content-Type: application/json`` is required, with or without a body
      -> otherwise 415. HTML forms can only produce urlencoded / multipart / text/plain, and a
      cross-site ``fetch`` with a JSON content type needs a CORS preflight, which is not granted.

    CORS alone does not prevent these: it only withholds the *response* of a simple request.
    The WebSocket handshake is checked in the ``/ws`` handler.
    """

    def __init__(self, app, allowed_origins: Iterable[str]) -> None:
        self.app = app
        self.allowed = list(allowed_origins)

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] == "http" and scope.get("method", "GET").upper() in _UNSAFE_METHODS:
            headers = Headers(scope=scope)
            problem = self._check(scope, headers)
            if problem is not None:
                status, msg = problem
                log.warning("rejected %s %s: %s", scope.get("method"), scope.get("path"), msg)
                await JSONResponse({"detail": msg}, status_code=status)(scope, receive, send)
                return
        await self.app(scope, receive, send)

    def _check(self, scope, headers: Headers) -> Optional[tuple[int, str]]:
        origin = _origin_of(headers)
        if origin is not None and not origin_allowed(origin, headers, self.allowed):
            return 403, f"cross-origin request from {origin!r} rejected"
        if not str(scope.get("path", "")).startswith("/api/"):
            return None
        # Every state-changing API request must declare JSON, even without a body: a
        # cross-site page cannot send this content type without a CORS preflight.
        ctype = headers.get("content-type")
        if ctype is None or ctype.split(";", 1)[0].strip().lower() != "application/json":
            return 415, "Content-Type must be application/json"
        return None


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
    # inner: the CSRF guard; outer: CORS (answers preflights)
    app.add_middleware(CSRFGuard, allowed_origins=settings.cors_origins)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "PUT", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    @app.exception_handler(RequestValidationError)
    async def _validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        # like FastAPI's default handler, but a non-finite input (e.g. 1e309) cannot break the
        # JSON encoding of the error (which would turn a 422 into a 500)
        return JSONResponse({"detail": _json_safe(jsonable_encoder(exc.errors()))}, status_code=422)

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
    async def put_betting(request: Request, body: Any = Body(...)) -> dict:
        st = _state(request)
        body = _require_object(body)
        _require_finite(body)
        try:
            cfg = BettingConfig.model_validate({**st.manager.betting.model_dump(), **body})
        except ValidationError as exc:
            raise HTTPException(422, _errors(exc)) from exc
        _require_finite(cfg.model_dump())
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
    async def put_alert_config(request: Request, body: Any = Body(...)) -> dict:
        st = _state(request)
        body = {k: v for k, v in _require_object(body).items() if k != "channel_status"}
        _require_finite(body)
        try:
            cfg = AlertConfig.model_validate({**st.alerts.config.model_dump(), **body})
        except ValidationError as exc:
            raise HTTPException(422, _errors(exc)) from exc
        _require_finite(cfg.model_dump())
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
    async def sim_run(request: Request, body: Any = Body(...)) -> dict:
        st = _state(request)
        body = _require_object(body)
        _require_finite(body)
        try:
            cfg = st.sim_runs.validate(body)
        except (ValidationError, ValueError) as exc:
            detail = _errors(exc) if isinstance(exc, ValidationError) else str(exc)
            raise HTTPException(422, detail) from exc
        _require_finite(cfg.model_dump())
        return {"run_id": st.sim_runs.submit(cfg)}

    @app.post("/api/sim/compare-penetration")
    async def sim_compare(request: Request, body: ComparePenetration) -> dict:
        st = _state(request)
        if not body.penetrations or len(body.penetrations) > 12:
            raise HTTPException(422, "penetrations must contain 1..12 values")
        _require_finite(body.config)
        try:
            cfg = st.sim_runs.validate(body.config)
            for p in body.penetrations:
                SimConfig.model_validate({**cfg.model_dump(), "penetration": p})
        except (ValidationError, ValueError) as exc:
            detail = _errors(exc) if isinstance(exc, ValidationError) else str(exc)
            raise HTTPException(422, detail) from exc
        _require_finite(cfg.model_dump())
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
        origin = ws.headers.get("origin")
        if origin is not None and not origin_allowed(origin, ws.headers, settings.cors_origins):
            # cross-site WebSocket hijacking: a foreign page must not read the live stream
            log.warning("rejected /ws handshake from origin %r", origin)
            await ws.close(code=1008)
            return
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
    # ================================================================== desktop watcher (read-only screen regions)
    def _desktop(request: Request):
        # every desktop endpoint (screen images, the watched regions) is refused under a foreign Host name
        if not host_trusted(request.headers.get("host", ""), [settings.host, *settings.allowed_hosts]):
            raise HTTPException(403, "untrusted Host header: the desktop endpoints answer only to localhost, an IP "
                                     "address or a name listed in BJR_ALLOWED_HOSTS (DNS-rebinding guard)")
        reg = _state(request).registry
        if reg is None or "desktop" not in reg:
            raise HTTPException(404, "desktop provider not available")
        return reg.get("desktop")

    def _require_local(request: Request, what: str) -> None:
        host = request.client.host if request.client is not None else ""
        if not settings.desktop_allow_remote and not _is_loopback(host):
            raise HTTPException(403, f"{what} (set BJR_DESKTOP_ALLOW_REMOTE=true to override)")

    def _require_capture(request: Request, adapter) -> None:
        """Screen pixels leave the process only when capture is authorised and enabled, and (by default)
        only to a client on this computer."""
        if not adapter.enabled:
            raise HTTPException(403, f"screen capture not allowed: {adapter.blocker or 'desktop provider disabled'}")
        _require_local(request, "screen images are only served to this computer")

    @app.get("/api/desktop/status")
    async def desktop_status(request: Request) -> dict:
        adapter = _desktop(request)
        out = await asyncio.to_thread(adapter.capture_status)
        m = _state(request).manager
        out["tables_configured"] = len(adapter.tables)
        out["tables_monitored"] = sum(1 for t in m.tables.values() if t.adapter_key == "desktop")
        out["worker_limit"] = m.limiter.limit
        return out

    @app.get("/api/desktop/profiles")
    async def desktop_profiles(request: Request) -> list[dict]:
        return await asyncio.to_thread(_desktop(request).list_profiles)

    @app.post("/api/desktop/snapshot")
    async def desktop_snapshot(request: Request, body: DesktopSnapshotRequest) -> dict:
        adapter = _desktop(request)
        _require_capture(request, adapter)
        try:
            return await asyncio.to_thread(adapter.snapshot, body.monitor, max_width=body.max_width, fmt=body.format)
        except KeyError:
            raise HTTPException(404, f"monitor {body.monitor} not found")
        except Exception as exc:
            raise HTTPException(503, f"screen capture failed: {type(exc).__name__}: {exc}")

    @app.get("/api/desktop/tables")
    async def desktop_tables(request: Request) -> dict:
        adapter = _desktop(request)
        return {"tables": adapter.tables_view(_state(request).manager), "config_path": str(adapter.config_path),
                "config_error": adapter.config_error}

    @app.put("/api/desktop/tables")
    async def desktop_tables_put(request: Request, body: Any = Body(...)) -> dict:
        from ..providers.desktop import DesktopTableConfig

        adapter = _desktop(request)
        if not adapter.enabled:
            raise HTTPException(403, f"desktop tables cannot be changed: {adapter.blocker or 'provider disabled'}")
        _require_local(request, "the watched screen regions can only be changed from this computer")
        body = _require_object(body)
        items = body.get("tables")
        if not isinstance(items, list):
            raise HTTPException(422, [{"loc": ["body", "tables"], "msg": "tables must be a list", "type": "list_type"}])
        tables = []
        for i, item in enumerate(items):
            try:
                tables.append(DesktopTableConfig.model_validate(item))
            except ValidationError as exc:
                raise HTTPException(422, [{**e, "loc": ["body", "tables", i, *e.get("loc", ())]} for e in _errors(exc)])
        errors, warnings = await asyncio.to_thread(lambda: adapter.validate(tables, names_only=True))
        if errors:
            raise HTTPException(422, [{"loc": ["body", "tables"], "msg": e, "type": "desktop_table"} for e in errors])
        diff = await adapter.apply_tables(tables, _state(request).manager)
        return {"tables": adapter.tables_view(_state(request).manager), "warnings": warnings, "applied": diff,
                "config_path": str(adapter.config_path)}

    @app.post("/api/desktop/tables/{table_id}/preview")
    async def desktop_preview(table_id: str, request: Request, body: Any = Body(None)) -> dict:
        adapter = _desktop(request)
        _require_capture(request, adapter)
        body = {} if body is None else _require_object(body)
        try:
            max_width = int(body.pop("max_width", 1280))
        except (TypeError, ValueError):
            raise HTTPException(422, "max_width must be an integer")
        max_width = min(max(max_width, 160), 3840)
        override = {k: v for k, v in body.items() if k in ("monitor", "region", "profile", "name")} or None
        if override is not None and "profile" in override:
            from ..recognition.profiles import is_profile_name

            if not is_profile_name(str(override["profile"])):
                raise HTTPException(422, "profile must be a profile name, not a path")
        if override is None and table_id not in adapter.tables:
            raise HTTPException(404, f"unknown desktop table {table_id!r}")
        try:
            return await asyncio.to_thread(adapter.preview, table_id, override, max_width=max_width)
        except ValidationError as exc:
            raise HTTPException(422, _errors(exc))
        except (ValueError, KeyError) as exc:
            raise HTTPException(422, str(exc))
        except Exception as exc:
            raise HTTPException(503, f"screen capture failed: {type(exc).__name__}: {exc}")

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
