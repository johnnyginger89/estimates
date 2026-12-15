"""Application state: wires settings, storage, providers, monitor, alerts, paper ledger and sim runs."""

from __future__ import annotations

import logging
import math
import time
from typing import Optional

from bjradar import __version__
from bjradar.betting.strategy import BettingConfig
from bjradar.core.counting import SYSTEMS

from ..alerts.channels import BrowserChannel, DesktopChannel, TelegramChannel
from ..alerts.engine import AlertConfig, AlertEngine
from ..config import Settings
from ..monitor.manager import TableManager
from ..paper.ledger import PaperLedger
from ..providers import ProviderRegistry, build_registry
from ..providers.replay import EventRecorder
from ..storage import Store
from .simruns import SimRunManager

log = logging.getLogger(__name__)

__all__ = ["AppState", "COUNT_SETTING_KEYS"]

#: API names of the counting settings -> CountConfig attribute names
COUNT_SETTING_KEYS = {
    "counting_system": "system",
    "tc_rounding": "rounding",
    "deck_estimation": "deck_estimation",
    "min_card_confidence": "min_card_confidence",
    "flag_card_confidence": "flag_card_confidence",
    "shuffle_confirm_threshold": "shuffle_confirm_threshold",
}


def _load_config(model, data, name: str):
    """Validate a persisted config; fall back to the defaults (safe) when it no longer validates."""
    if not data:
        return model()
    try:
        cfg = model.model_validate(data)
    except Exception as exc:
        log.warning("ignoring invalid persisted %s (defaults used): %s", name, exc)
        return model()
    if not _all_finite(cfg.model_dump()):
        log.warning("ignoring persisted %s with non-finite numbers (defaults used)", name)
        return model()
    return cfg


def _all_finite(obj) -> bool:
    if isinstance(obj, float):
        return math.isfinite(obj)
    if isinstance(obj, dict):
        return all(_all_finite(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return all(_all_finite(v) for v in obj)
    return True


class AppState:
    def __init__(
        self,
        settings: Settings,
        *,
        registry: Optional[ProviderRegistry] = None,
        store: Optional[Store] = None,
        telegram_transport=None,
    ) -> None:
        self.settings = settings
        self.registry = registry
        self.store = store
        self._own_store = store is None
        self.telegram_transport = telegram_transport
        self.started = time.time()
        self.version = __version__
        self.manager: Optional[TableManager] = None
        self.alerts: Optional[AlertEngine] = None
        self.paper: Optional[PaperLedger] = None
        self.sim_runs: Optional[SimRunManager] = None
        self.recorder: Optional[EventRecorder] = None

    # ------------------------------------------------------------------ lifecycle
    async def start(self) -> None:
        s = self.settings
        url = s.resolved_database_url
        if self.store is None and url is not None:
            self.store = Store(url)
        if self.store is not None:
            await self.store.init()
        persisted = await self.store.all_settings() if self.store is not None else {}

        # persisted user settings override the environment defaults; each value is re-validated
        # with the API's rules (e.g. a non-finite stale_after_s persisted by an older version would
        # disable the staleness guard for good) and invalid values are dropped
        from .app import SettingsUpdate  # local import: app imports this module

        for api_key, value in (persisted.get("settings") or {}).items():
            if api_key in COUNT_SETTING_KEYS or api_key in ("worker_limit", "stale_after_s"):
                try:
                    checked = SettingsUpdate.model_validate({api_key: value})
                    v = getattr(checked, api_key)
                    if v is None:
                        raise ValueError("null")
                    v = getattr(v, "value", v)
                    if api_key == "counting_system":
                        v = str(v).lower()
                        if v not in SYSTEMS:
                            raise ValueError(f"unknown counting system {v!r}")
                    setattr(s, api_key, v)
                except Exception as exc:
                    log.warning("ignoring invalid persisted setting %s=%r: %s", api_key, value, exc)
        betting = _load_config(BettingConfig, persisted.get("betting_config"), "betting_config")
        alert_cfg = _load_config(AlertConfig, persisted.get("alert_config"), "alert_config")

        browser = BrowserChannel()
        token = s.telegram_bot_token.get_secret_value() if s.telegram_bot_token else None
        channels = {
            "browser": browser,
            "desktop": DesktopChannel(),
            "telegram": TelegramChannel(token, s.telegram_chat_id, transport=self.telegram_transport),
        }
        self.alerts = AlertEngine(alert_cfg, channels)
        self.paper = PaperLedger(betting.bankroll, enabled=bool(persisted.get("paper_enabled", False)))
        if self.store is not None:
            voided = self.paper.load(await self.store.list_paper_bets())
            if voided:
                # persist the voiding now (the ledger's on_change is wired only by the TableManager)
                try:
                    await self.store.write_batch(paper_bets=[b.to_row() for b in voided])
                except Exception as exc:  # pragma: no cover - persistence must not prevent startup
                    log.warning("could not persist %d voided paper bets: %s", len(voided), exc)
        if self.registry is None:
            self.registry = build_registry(s)
        if s.record_path is not None:
            self.recorder = EventRecorder(s.record_path)
        self.manager = TableManager(
            s, self.registry, store=self.store, alerts=self.alerts, paper=self.paper, betting=betting, recorder=self.recorder
        )
        browser.broadcast = self.manager._broadcast
        if self.store is not None and self.alerts is not None:
            try:
                for a in reversed(await self.store.list_alerts(200)):
                    self.alerts.recent.appendleft(a)
            except Exception:  # pragma: no cover
                pass
        self.sim_runs = SimRunManager(self.store, max_parallel=s.sim_run_workers, max_rounds=s.max_sim_rounds)
        await self.manager.start()
        log.info("Blackjack Radar %s started: %d tables, db=%s", self.version, len(self.manager.tables), s.db_url_kind)

    async def stop(self) -> None:
        if self.manager is not None:
            await self.manager.stop()
        if self.alerts is not None:
            await self.alerts.close()
        if self.registry is not None:
            await self.registry.close()
        if self.sim_runs is not None:
            await self.sim_runs.close()
        if self.recorder is not None:
            self.recorder.close()
        if self.store is not None:
            await self.store.close()

    # ------------------------------------------------------------------ settings
    def count_settings(self) -> dict:
        s = self.settings
        m = self.manager
        cfg = m.count_config if m is not None else s.count_config()
        return {
            "counting_system": cfg.system,
            "tc_rounding": getattr(cfg.rounding, "value", cfg.rounding),
            "deck_estimation": getattr(cfg.deck_estimation, "value", cfg.deck_estimation),
            "worker_limit": m.limiter.limit if m is not None else s.worker_limit,
            "stale_after_s": m.stale_after_s if m is not None else s.stale_after_s,
            "min_card_confidence": cfg.min_card_confidence,
            "flag_card_confidence": cfg.flag_card_confidence,
            "shuffle_confirm_threshold": cfg.shuffle_confirm_threshold,
        }

    async def persist_setting(self, key: str, value) -> None:
        if self.store is not None:
            await self.store.set_setting(key, value)
