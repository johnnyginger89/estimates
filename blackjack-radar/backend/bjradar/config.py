"""Application settings (pydantic-settings, environment prefix ``BJR_``).

Every field can be set through the environment, e.g. ``BJR_SIM_TABLES=20`` or
``BJR_PROVIDERS_ENABLED=simulated,vision_sim``. List fields accept either a
JSON list or a comma-separated string.

Secrets (``telegram_bot_token``) are :class:`~pydantic.SecretStr`: they are
read from the environment only, are never written to the database, never
returned by the API and never logged (``repr`` shows ``**********``).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Annotated, Any, Literal, Optional

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

from bjradar.core.counting import SYSTEMS, CountConfig, DeckEstimation, TrueCountRounding

__all__ = ["Settings", "default_data_dir", "PROVIDER_KEYS"]

#: provider adapter keys known to the registry
PROVIDER_KEYS = ("simulated", "vision_sim", "replay", "structured_feed", "screen", "desktop", "pragmatic", "evolution", "playtech")


def default_data_dir() -> Path:
    """``$BJR_DATA_DIR`` or ``backend/data`` (same default as :func:`bjradar.ev.advantage.data_dir`)."""
    env = os.environ.get("BJR_DATA_DIR")
    if env:
        return Path(env)
    return Path(__file__).resolve().parents[1] / "data"


def _split_list(v: Any) -> Any:
    if isinstance(v, str):
        s = v.strip()
        if not s:
            return []
        if s.startswith("["):
            import json

            return json.loads(s)
        return [p.strip() for p in s.split(",") if p.strip()]
    return v


class Settings(BaseSettings):
    """Runtime configuration of the backend."""

    # non-finite numbers (``inf``/``nan``) would silently disable guards such as the staleness check
    model_config = SettingsConfigDict(env_prefix="BJR_", extra="ignore", validate_default=True, allow_inf_nan=False)

    # ------------------------------------------------------------------ storage
    data_dir: Path = Field(default_factory=default_data_dir)
    #: SQLAlchemy async URL. Default: SQLite file ``<data_dir>/bjradar.db``.
    #: PostgreSQL: ``postgresql+asyncpg://user:pass@host/db`` (requires ``asyncpg``).
    #: ``none`` disables persistence.
    database_url: Optional[str] = None
    persist_interval_s: float = Field(1.0, gt=0)

    # ------------------------------------------------------------------ monitor
    worker_limit: int = Field(64, ge=1, le=10_000)
    stale_after_s: float = Field(30.0, gt=0, le=3600)
    broadcast_hz: float = Field(4.0, gt=0, le=4.0)
    system_broadcast_s: float = Field(2.0, gt=0)
    reconnect_base_s: float = Field(1.0, gt=0)
    reconnect_max_s: float = Field(60.0, gt=0)
    #: optional JSONL file every received event is appended to (see :mod:`bjradar.providers.replay`)
    record_path: Optional[Path] = None

    # ------------------------------------------------------------------ counting defaults
    counting_system: str = "hilo"
    tc_rounding: TrueCountRounding = TrueCountRounding.EXACT
    deck_estimation: DeckEstimation = DeckEstimation.EXACT
    min_card_confidence: float = Field(0.60, ge=0, le=1)
    flag_card_confidence: float = Field(0.90, ge=0, le=1)
    shuffle_confirm_threshold: float = Field(0.95, gt=0, le=1)

    # ------------------------------------------------------------------ providers
    providers_enabled: Annotated[list[str], NoDecode] = Field(default_factory=lambda: ["simulated", "vision_sim"])
    sim_tables: int = Field(12, ge=0, le=5000)
    sim_speed: float = Field(1.0, gt=0)
    sim_seed: Optional[int] = 1234
    #: per-round probability of a simulated disconnect (0 disables)
    sim_disconnect_prob: float = Field(0.004, ge=0, le=1)
    #: probability that a face-up card on a "noisy" simulated table is reported as missed
    sim_miss_prob: float = Field(0.004, ge=0, le=1)
    vision_sim_tables: int = Field(2, ge=0, le=16)
    vision_sim_fps: float = Field(2.0, gt=0, le=30)
    replay_files: Annotated[list[Path], NoDecode] = Field(default_factory=list)
    replay_speed: float = Field(1.0, ge=0)
    #: JSON file with authorised structured feed definitions (see :mod:`bjradar.providers.structured_feed`)
    feeds_config: Optional[Path] = None
    screen_url: Optional[str] = None
    screen_selector: Optional[str] = None
    screen_fps: float = Field(2.0, gt=0, le=10)
    #: the user's explicit acknowledgement that they are authorised to observe ``screen_url``
    screen_authorized: bool = False
    screen_layout: Optional[Path] = None
    screen_templates: Optional[Path] = None
    screen_rules: Optional[str] = None  # JSON TableRules confirmed by the user
    #: desktop watcher (read-only screenshots of regions of the user's own screen, see
    #: :mod:`bjradar.providers.desktop`): table list file (default ``<data_dir>/desktop_tables.json``)
    desktop_config: Optional[Path] = None
    #: the user's explicit acknowledgement that they may observe the windows they mark
    desktop_authorized: bool = False
    desktop_fps: float = Field(2.0, gt=0, le=10)
    desktop_max_tables: int = Field(12, ge=1, le=64)
    #: user profile directory (default ``<data_dir>/profiles``); built-in profiles are always available
    desktop_profiles_dir: Optional[Path] = None
    #: DEVELOPMENT / TEST ONLY: ``synthetic`` replaces the real screen by a fake screen of synthetic tables
    #: (rows are labelled SIMULATED). Never set by default.
    desktop_fake: Optional[Literal["synthetic"]] = None
    #: serve the screen snapshot / preview endpoints to non-loopback clients (default: refused)
    desktop_allow_remote: bool = False
    #: tables read with a self-calibrating profile (``calibration_mode: earned_per_table``, the
    #: Pragmatic-style digital UI profiles) unlock advice only after this many consecutive rounds that
    #: passed every self-check with zero mismatches (per table, per profile)
    self_calibration_hands: int = Field(300, ge=1, le=100_000)

    # ------------------------------------------------------------------ alerts (secrets: env only)
    telegram_bot_token: Optional[SecretStr] = None
    telegram_chat_id: Optional[str] = None

    # ------------------------------------------------------------------ server
    host: str = "127.0.0.1"
    port: int = Field(8000, ge=1, le=65535)
    #: browser origins allowed besides the server's own host: CORS *and* the CSRF guard for
    #: state-changing requests / the ``/ws`` handshake (Vite dev server 5173, ``vite preview`` 4173)
    cors_origins: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: ["http://localhost:5173", "http://127.0.0.1:5173", "http://localhost:4173", "http://127.0.0.1:4173"]
    )
    #: extra host names (``Host`` header) accepted by the screen endpoints ``/api/desktop/*`` besides
    #: ``localhost``, IP addresses and ``host`` - a guard against DNS rebinding (a web page whose own
    #: domain resolves to 127.0.0.1 would otherwise reach the screen snapshots)
    allowed_hosts: Annotated[list[str], NoDecode] = Field(default_factory=list)
    frontend_dist: Optional[Path] = None
    sim_run_workers: int = Field(1, ge=1, le=8)
    max_sim_rounds: int = Field(200_000_000, ge=1)

    # ------------------------------------------------------------------ validators
    @field_validator("providers_enabled", "cors_origins", "replay_files", "allowed_hosts", mode="before")
    @classmethod
    def _lists(cls, v: Any) -> Any:
        return _split_list(v)

    @field_validator("providers_enabled")
    @classmethod
    def _known_providers(cls, v: list[str]) -> list[str]:
        out = [p.strip().lower() for p in v]
        unknown = [p for p in out if p not in PROVIDER_KEYS]
        if unknown:
            raise ValueError(f"unknown provider(s) {unknown}; known: {list(PROVIDER_KEYS)}")
        return out

    @field_validator("counting_system")
    @classmethod
    def _known_system(cls, v: str) -> str:
        v = v.lower()
        if v not in SYSTEMS:
            raise ValueError(f"unknown counting system {v!r}")
        return v

    # ------------------------------------------------------------------ helpers
    @property
    def resolved_database_url(self) -> Optional[str]:
        """Database URL with the SQLite default applied (``None`` = persistence disabled)."""
        if self.database_url is not None and self.database_url.strip().lower() in ("", "none", "off", "disabled"):
            return None
        if self.database_url:
            return self.database_url
        return f"sqlite+aiosqlite:///{(self.data_dir / 'bjradar.db').resolve()}"

    @property
    def db_url_kind(self) -> str:
        url = self.resolved_database_url
        if url is None:
            return "none"
        if url.startswith("sqlite"):
            return "sqlite"
        if url.startswith("postgres"):
            return "postgresql"
        return url.split(":", 1)[0]

    def count_config(self) -> CountConfig:
        return CountConfig(
            system=self.counting_system,
            rounding=TrueCountRounding(self.tc_rounding),
            deck_estimation=DeckEstimation(self.deck_estimation),
            min_card_confidence=self.min_card_confidence,
            flag_card_confidence=self.flag_card_confidence,
            shuffle_confirm_threshold=self.shuffle_confirm_threshold,
        )

    def resolved_desktop_config(self) -> Path:
        return self.desktop_config if self.desktop_config is not None else self.data_dir / "desktop_tables.json"

    def resolved_desktop_profiles_dir(self) -> Path:
        return self.desktop_profiles_dir if self.desktop_profiles_dir is not None else self.data_dir / "profiles"

    @field_validator("desktop_fake", mode="before")
    @classmethod
    def _fake_mode(cls, v: Any) -> Any:
        if isinstance(v, str) and v.strip().lower() in ("", "none", "off", "false", "0"):
            return None
        return v.strip().lower() if isinstance(v, str) else v

    def resolved_frontend_dist(self) -> Path:
        if self.frontend_dist is not None:
            return self.frontend_dist
        return Path(__file__).resolve().parents[2] / "frontend" / "dist"
