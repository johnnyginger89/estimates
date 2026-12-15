"""Base class for real casino-game providers that are disabled by design.

Blackjack Radar never logs in to casino accounts, never scrapes operator
lobbies and never bypasses authentication, geo-restrictions or anti-bot
protection (ARCHITECTURE.md, rule 2). Real live-casino studios therefore stay
disabled unless the user has an *operator-authorised* data feed, which is
plugged in through :mod:`bjradar.providers.structured_feed` (it then appears
as a ``structured`` source, not under these adapters). No endpoint of these
providers is implemented or assumed here.
"""

from __future__ import annotations

from typing import AsyncIterator

from .base import ProviderAdapter, ProviderUnavailable, StreamItem, TableDescriptor

__all__ = ["DisabledProviderAdapter", "blocker_text"]


def blocker_text(studio: str) -> str:
    return (
        f"Disabled: no public or authorised observation API for {studio} live blackjack tables is available to "
        "this project. Their tables are only reachable inside logged-in casino (operator) sessions, and casino "
        "terms typically prohibit automated observation, scraping and assistive/advantage software. Blackjack "
        "Radar will not log in, scrape lobbies or bypass authentication/anti-bot measures. If you hold an "
        "operator-authorised data feed (round/card data provided to you under an agreement with the operator), "
        "configure it with the structured_feed adapter (BJR_FEEDS_CONFIG: JSON/WebSocket or HTTP polling with a "
        "field mapping); it then appears as an authorised 'structured' source."
    )


class DisabledProviderAdapter(ProviderAdapter):
    """A provider listed for transparency, permanently disabled with a documented blocker."""

    studio: str = ""

    def __init__(self) -> None:
        super().__init__()
        self.enabled = False
        self.blocker = blocker_text(self.studio or self.name)

    async def discover(self) -> list[TableDescriptor]:
        return []

    async def stream(self, table: TableDescriptor) -> AsyncIterator[StreamItem]:
        raise ProviderUnavailable(self.blocker)
        yield  # pragma: no cover - makes this an async generator
