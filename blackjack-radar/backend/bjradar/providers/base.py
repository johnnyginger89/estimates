"""Provider adapter interface, table descriptors and the provider registry.

A *provider adapter* discovers tables and streams normalised
:mod:`bjradar.core.events` for one table at a time. The
:class:`~bjradar.monitor.manager.TableManager` owns reconnection, counting and
persistence; adapters only translate a source into events.

Stream contract
---------------
``adapter.stream(table)`` is an async iterator of ``TableEvent`` or
:class:`TableDescriptor` items (descriptor items are metadata updates). It

* raises :class:`ProviderConnectionError` (or any exception) when the source
  connection fails. The manager then applies ``ConnectionLost`` to the table's
  tracker and - only if :attr:`ProviderAdapter.supports_reconnect` - calls
  ``stream`` again after an exponential back-off with jitter;
* may yield ``ConnectionRestored(gap_free=True)`` as its first item after a
  reconnection **only** when it can guarantee that every event of the outage is
  re-delivered (e.g. a feed resumed from the last acknowledged sequence
  number). Otherwise the manager injects ``ConnectionRestored(gap_free=False)``;
* ends normally when the source is exhausted (e.g. a replay file).
"""

from __future__ import annotations

import abc
import unicodedata
from typing import AsyncIterator, Literal, Optional, Union

from pydantic import BaseModel, Field

from bjradar.core.events import EventSource, TableEvent
from bjradar.core.rules import TableRules

__all__ = [
    "TableDescriptor",
    "ProviderAdapter",
    "ProviderRegistry",
    "ProviderConnectionError",
    "ProviderUnavailable",
    "canonical_physical_key",
    "StreamItem",
]


class ProviderConnectionError(ConnectionError):
    """The provider connection failed or was dropped (the manager may reconnect)."""


class ProviderUnavailable(RuntimeError):
    """The provider cannot be used (disabled / not configured / not authorised)."""


class TableDescriptor(BaseModel):
    """Metadata of one table as offered by one provider."""

    table_id: str = Field(..., description="unique id inside Blackjack Radar")
    provider: str
    provider_table_id: str
    physical_key: str = Field(..., description="dedupe key of the physical table across casinos")
    table_name: str
    casino: Optional[str] = None
    url: Optional[str] = None
    min_bet: float = 0.0
    max_bet: Optional[float] = None
    currency: str = "EUR"
    players: Optional[int] = None
    seats_total: Optional[int] = None
    seats_available: Optional[int] = None
    variant: str = "Classic"
    rules: TableRules = Field(default_factory=TableRules)
    phase: str = "unknown"
    shoe_status: Optional[str] = None
    is_simulated: bool = False
    source: EventSource = EventSource.STRUCTURED
    #: free-form notes shown in the table detail (e.g. validation status of a vision source)
    notes: list[str] = Field(default_factory=list)
    #: recognition profile (desktop watcher) - ``None`` for other sources
    profile: Optional[str] = None
    #: the table is read with a profile that was never calibrated on real recordings: its rows get no
    #: advantage, no recommendation and no alerts (``rules unconfirmed`` is not enough: an uncalibrated
    #: profile may misread cards even with known rules)
    uncalibrated: bool = False
    #: self-calibrating profiles (desktop digital UI reader): the table's gate state
    #: (``status`` learning | calibrated, ``streak``, ``required``, ``verified``, ``mismatches``, ...)
    self_calibration: Optional[dict] = None

    model_config = {"use_enum_values": False}


StreamItem = Union[TableEvent, TableDescriptor]

def canonical_physical_key(key: str) -> str:
    """Canonical form of a physical table key used for de-duplication.

    Case, punctuation and whitespace differences are ignored:
    ``"Studio Riga / Blackjack 7"`` and ``"studio-riga blackjack 7 "`` map to
    ``"studio-riga-blackjack-7"``.

    Unicode letters, combining marks and digits are kept (after NFKC
    normalisation and case folding), so ``"Mesa Ñ"`` and ``"Mesa Ü"`` - or two
    Cyrillic / CJK table names - never collapse into the same key. A key with no
    letter or digit at all is returned unchanged (never as ``""``), so two
    different punctuation-only keys cannot be merged either.
    """
    norm = unicodedata.normalize("NFKC", key).casefold()
    out: list[str] = []
    sep = False
    for ch in norm:
        if unicodedata.category(ch)[0] in "LMN":  # letters, marks, numbers
            if sep and out:
                out.append("-")
            out.append(ch)
            sep = False
        else:
            sep = True
    canonical = "".join(out)
    return canonical if canonical else key


class ProviderAdapter(abc.ABC):
    """Base class of every provider adapter."""

    key: str = ""
    name: str = ""
    description: str = ""
    simulated: bool = False
    #: whether the manager may reconnect after a dropped stream
    supports_reconnect: bool = True

    def __init__(self) -> None:
        self.enabled: bool = True
        self.blocker: Optional[str] = None
        self.last_error: Optional[str] = None

    # ------------------------------------------------------------------ API
    @abc.abstractmethod
    async def discover(self) -> list[TableDescriptor]:
        """Tables currently offered by this provider."""

    @abc.abstractmethod
    def stream(self, table: TableDescriptor) -> AsyncIterator[StreamItem]:
        """Async iterator of events / descriptor updates for ``table`` (see module docstring)."""

    async def close(self) -> None:
        """Release resources (connections, browsers, background tasks)."""

    # ------------------------------------------------------------------ status
    def status(self) -> Literal["active", "disabled", "error"]:
        if not self.enabled:
            return "disabled"
        if self.last_error:
            return "error"
        return "active"

    def info(self, tables: int = 0) -> dict:
        return {
            "key": self.key,
            "name": self.name,
            "enabled": self.enabled,
            "simulated": self.simulated,
            "status": self.status(),
            "blocker": self.blocker,
            "tables": tables,
            "description": self.description,
            "last_error": self.last_error,
        }


class ProviderRegistry:
    """Registered adapters (enabled and disabled)."""

    def __init__(self) -> None:
        self._adapters: dict[str, ProviderAdapter] = {}

    def register(self, adapter: ProviderAdapter) -> ProviderAdapter:
        if not adapter.key:
            raise ValueError("adapter.key must be set")
        if adapter.key in self._adapters:
            raise ValueError(f"provider {adapter.key!r} already registered")
        self._adapters[adapter.key] = adapter
        return adapter

    def get(self, key: str) -> ProviderAdapter:
        try:
            return self._adapters[key]
        except KeyError as exc:
            raise KeyError(f"unknown provider {key!r}") from exc

    def __contains__(self, key: str) -> bool:
        return key in self._adapters

    def all(self) -> list[ProviderAdapter]:
        return list(self._adapters.values())

    def enabled(self) -> list[ProviderAdapter]:
        return [a for a in self._adapters.values() if a.enabled]

    def disabled(self) -> list[ProviderAdapter]:
        return [a for a in self._adapters.values() if not a.enabled]

    async def close(self) -> None:
        for a in self._adapters.values():
            try:
                await a.close()
            except Exception:  # pragma: no cover - best effort on shutdown
                pass
