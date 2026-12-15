"""Pragmatic Play Live adapter - disabled (see :mod:`bjradar.providers.disabled` for the reason).

No Pragmatic Play API endpoint is implemented or assumed. To monitor Pragmatic Play tables you
need an operator-authorised data feed, configured through
:mod:`bjradar.providers.structured_feed`.
"""

from __future__ import annotations

from .disabled import DisabledProviderAdapter

__all__ = ["PragmaticPlayAdapter"]


class PragmaticPlayAdapter(DisabledProviderAdapter):
    key = "pragmatic"
    name = "Pragmatic Play Live"
    studio = "Pragmatic Play"
    description = "Pragmatic Play live blackjack (disabled: no authorised observation API available)."
