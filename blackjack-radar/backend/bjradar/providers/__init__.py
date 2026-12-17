"""Provider adapters and the registry.

* :mod:`.base` - :class:`TableDescriptor`, :class:`ProviderAdapter`, :class:`ProviderRegistry`
* :mod:`.simulated` - simulated live tables (real dealing engine, :mod:`.game`)
* :mod:`.vision_sim` - synthetic video through the real vision pipeline
* :mod:`.replay` - JSONL replay + :class:`EventRecorder`
* :mod:`.structured_feed` - generic authorised JSON feed (WebSocket / HTTP polling)
* :mod:`.screen` - vision on a page the user is authorised to observe
* :mod:`.desktop` - vision on regions of the user's own screen (read-only screenshots)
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


def _safe_config_error(exc: Exception) -> str:
    """Describe a feed-config loading error without echoing any configured value.

    The feed configuration holds secrets (header values such as API keys), and the
    blocker is returned by ``GET /api/providers``. Pydantic's default message embeds
    a repr of the offending input, so only error locations and types are kept.
    """
    from pydantic import ValidationError

    if isinstance(exc, ValidationError):
        parts = []
        for err in exc.errors(include_input=False, include_url=False, include_context=False):
            loc = ".".join(str(p) for p in err.get("loc", ())) or "<root>"
            parts.append(f"{loc}: {err.get('type', 'invalid')}")
        shown = "; ".join(parts[:5]) + (f"; (+{len(parts) - 5} more)" if len(parts) > 5 else "")
        return f"invalid feed configuration ({exc.error_count()} error(s)): {shown}"
    if isinstance(exc, ValueError):
        # json.JSONDecodeError and similar: position only (the message may quote file content)
        lineno = getattr(exc, "lineno", None)
        return "invalid JSON" + (f" at line {lineno}" if lineno is not None else "")
    if isinstance(exc, OSError):
        return f"{type(exc).__name__} (errno {exc.errno})" if exc.errno is not None else type(exc).__name__
    return type(exc).__name__


def build_registry(settings, *, sim_speed: Optional[float] = None, include_dedupe_demo: bool = True) -> ProviderRegistry:
    """Registry with every known adapter; only those in ``settings.providers_enabled`` may run.

    Adapters that are not selected are still registered (listed as disabled with a reason)
    so the UI can show every provider and why it is or is not active.
    """
    from .desktop import DesktopAdapter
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
            feed_error = f"could not load {settings.feeds_config}: {_safe_config_error(exc)}"
            log.warning("feed configuration not loaded: %s", feed_error)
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
    reg.register(
        DesktopAdapter(
            config_path=settings.resolved_desktop_config(),
            authorized=settings.desktop_authorized,
            fps=settings.desktop_fps,
            fake=settings.desktop_fake,
            profiles_dir=settings.resolved_desktop_profiles_dir(),
            max_tables=settings.desktop_max_tables,
            state_dir=settings.data_dir / "self_calibration",
            self_calibration_hands=settings.self_calibration_hands,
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
