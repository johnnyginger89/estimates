"""Provider adapters and the registry.

* :mod:`.base` - :class:`TableDescriptor`, :class:`ProviderAdapter`, :class:`ProviderRegistry`
* :mod:`.simulated` - simulated live tables (real dealing engine, :mod:`.game`)
* :mod:`.vision_sim` - synthetic video through the real vision pipeline
* :mod:`.replay` - JSONL replay + :class:`EventRecorder`
* :mod:`.structured_feed` - generic authorised JSON feed (WebSocket / HTTP polling)
* :mod:`.screen` - vision on a page the user is authorised to observe
* :mod:`.pragmatic`, :mod:`.evolution`, :mod:`.playtech` - disabled (documented blocker)
"""

from __future__ import annotations

import logging
from typing import Optional

from .base import (
    ProviderAdapter,
    ProviderConnectionError,
    ProviderRegistry,
    ProviderUnavailable,
    TableDescriptor,
    canonical_physical_key,
)

log = logging.getLogger(__name__)

__all__ = [
    "ProviderAdapter",
    "ProviderConnectionError",
    "ProviderRegistry",
    "ProviderUnavailable",
    "TableDescriptor",
    "canonical_physical_key",
    "build_registry",
]


def build_registry(settings, *, sim_speed: Optional[float] = None, include_dedupe_demo: bool = True) -> ProviderRegistry:
    """Registry with every known adapter; only those in ``settings.providers_enabled`` may run.

    Adapters that are not selected are still registered (listed as disabled with a reason)
    so the UI can show every provider and why it is or is not active.
    """
    from .evolution import EvolutionAdapter
    from .playtech import PlaytechAdapter
    from .pragmatic import PragmaticPlayAdapter
    from .replay import ReplayAdapter
    from .screen import ScreenAdapter
    from .simulated import SimulatedAdapter
    from .structured_feed import StructuredFeedAdapter, load_feed_configs
    from .vision_sim import VisionSimAdapter

    enabled = set(settings.providers_enabled)
    reg = ProviderRegistry()
    speed = settings.sim_speed if sim_speed is None else sim_speed

    sim = SimulatedAdapter(
        settings.sim_tables,
        speed=speed,
        seed=settings.sim_seed,
        p_disconnect=settings.sim_disconnect_prob,
        p_miss=settings.sim_miss_prob,
        include_dedupe_demo=include_dedupe_demo,
    )
    reg.register(sim)

    vis = VisionSimAdapter(settings.vision_sim_tables, fps=settings.vision_sim_fps, speed=min(speed, 4.0), seed=settings.sim_seed)
    reg.register(vis)

    reg.register(ReplayAdapter(settings.replay_files, speed=settings.replay_speed))

    feed_cfgs = []
    feed_error = None
    if settings.feeds_config:
        try:
            feed_cfgs = load_feed_configs(settings.feeds_config)
        except Exception as exc:
            feed_error = f"could not load {settings.feeds_config}: {exc}"
    feeds = StructuredFeedAdapter(feed_cfgs)
    if feed_error:
        feeds.enabled = False
        feeds.blocker = feed_error
    reg.register(feeds)

    reg.register(
        ScreenAdapter(
            settings.screen_url,
            authorized=settings.screen_authorized,
            selector=settings.screen_selector,
            fps=settings.screen_fps,
            layout_path=settings.screen_layout,
            templates_path=settings.screen_templates,
            rules_json=settings.screen_rules,
        )
    )
    reg.register(PragmaticPlayAdapter())
    reg.register(EvolutionAdapter())
    reg.register(PlaytechAdapter())

    for a in reg.all():
        if a.enabled and a.key not in enabled:
            a.enabled = False
            a.blocker = f"Not enabled (add '{a.key}' to BJR_PROVIDERS_ENABLED)."
    return reg
