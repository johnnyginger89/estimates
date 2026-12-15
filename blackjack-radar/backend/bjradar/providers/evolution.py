"""Evolution adapter - disabled (see :mod:`bjradar.providers.disabled` for the reason).

No Evolution API endpoint is implemented or assumed. To monitor Evolution tables you
need an operator-authorised data feed, configured through
:mod:`bjradar.providers.structured_feed`.
"""

from __future__ import annotations

from .disabled import DisabledProviderAdapter

__all__ = ["EvolutionAdapter"]


class EvolutionAdapter(DisabledProviderAdapter):
    key = "evolution"
    name = "Evolution"
    studio = "Evolution"
    description = "Evolution live blackjack (disabled: no authorised observation API available)."
