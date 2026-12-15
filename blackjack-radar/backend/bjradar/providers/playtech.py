"""Playtech Live adapter - disabled (see :mod:`bjradar.providers.disabled` for the reason).

No Playtech API endpoint is implemented or assumed. To monitor Playtech tables you
need an operator-authorised data feed, configured through
:mod:`bjradar.providers.structured_feed`.
"""

from __future__ import annotations

from .disabled import DisabledProviderAdapter

__all__ = ["PlaytechAdapter"]


class PlaytechAdapter(DisabledProviderAdapter):
    key = "playtech"
    name = "Playtech Live"
    studio = "Playtech"
    description = "Playtech live blackjack (disabled: no authorised observation API available)."
