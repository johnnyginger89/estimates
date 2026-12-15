"""Screen source: computer vision on a page the user is authorised to observe.

Disabled unless **both** ``BJR_SCREEN_URL`` is set **and** the user has
acknowledged authorisation with ``BJR_SCREEN_AUTHORIZED=true``. Frames come
from :class:`~bjradar.recognition.screen_source.PlaywrightFrameSource`
(screenshots only: it never logs in, clicks, types or touches wagering
controls, and never bypasses authentication or anti-bot measures) and are
recognised by :class:`~bjradar.recognition.pipeline.VisionPipeline`.

Real use needs a measured table layout (``BJR_SCREEN_LAYOUT``, a
:class:`~bjradar.recognition.layout.TableLayout` JSON) and, ideally, rank
templates built from the user's own labelled screenshots
(``BJR_SCREEN_TEMPLATES``). Rules are unconfirmed (no recommendation) unless the
user supplies them in ``BJR_SCREEN_RULES`` (TableRules JSON with
``rules_confirmed: true``). The recognition stack is validated on synthetic
frames only.
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import AsyncIterator, Optional

from bjradar.core.events import EventSource
from bjradar.core.rules import TableRules

from .base import ProviderAdapter, ProviderConnectionError, StreamItem, TableDescriptor

log = logging.getLogger(__name__)

__all__ = ["ScreenAdapter"]


class ScreenAdapter(ProviderAdapter):
    key = "screen"
    name = "Screen (vision)"
    description = "Card recognition on screenshots of one web page you are authorised to observe (Playwright, read-only)."

    def __init__(
        self,
        url: Optional[str] = None,
        *,
        authorized: bool = False,
        selector: Optional[str] = None,
        fps: float = 2.0,
        layout_path: Optional[Path] = None,
        templates_path: Optional[Path] = None,
        rules_json: Optional[str] = None,
        executable_path: Optional[str] = None,
        table_name: str = "Screen table",
    ) -> None:
        super().__init__()
        self.url = url
        self.selector = selector
        self.fps = fps
        self.layout_path = layout_path
        self.templates_path = templates_path
        self.executable_path = executable_path
        self.table_name = table_name
        self.rules = TableRules.model_validate_json(rules_json) if rules_json else TableRules()
        if not url:
            self.enabled = False
            self.blocker = "Not configured: set BJR_SCREEN_URL to a page you are authorised to observe."
        elif not authorized:
            self.enabled = False
            self.blocker = (
                "Authorisation not acknowledged: set BJR_SCREEN_AUTHORIZED=true only if you are permitted to observe "
                "this page with automated software (site terms / local law). Nothing is captured until then."
            )

    async def discover(self) -> list[TableDescriptor]:
        if not self.enabled:
            return []
        notes = ["Vision on screenshots of a user-configured page; recognition validated on synthetic frames only."]
        if not self.rules.rules_confirmed:
            notes.append("Rules not confirmed (set BJR_SCREEN_RULES): no recommendation is made.")
        return [
            TableDescriptor(
                table_id="screen-1",
                provider=self.key,
                provider_table_id="screen-1",
                physical_key=f"screen:{self.url}",
                table_name=self.table_name,
                url=self.url,
                rules=self.rules,
                is_simulated=False,
                source=EventSource.VISION,
                notes=notes,
            )
        ]

    async def stream(self, table: TableDescriptor) -> AsyncIterator[StreamItem]:
        from bjradar.recognition.classifier import RankClassifier
        from bjradar.recognition.layout import TableLayout
        from bjradar.recognition.pipeline import VisionPipeline
        from bjradar.recognition.screen_source import PlaywrightFrameSource, ScreenSourceUnavailable

        if not self.enabled or not self.url:
            raise ProviderConnectionError(self.blocker or "screen source disabled")
        layout = TableLayout.load(self.layout_path) if self.layout_path else None
        classifier = RankClassifier.load(self.templates_path) if self.templates_path else None
        pipeline = VisionPipeline(table.table_id, layout=layout, classifier=classifier)
        try:
            async with PlaywrightFrameSource(self.url, self.selector, self.fps, executable_path=self.executable_path) as src:
                self.last_error = None
                async for ts, frame in src.frames():
                    events = await asyncio.to_thread(pipeline.process_frame, frame, ts)
                    for e in events:
                        yield e
        except ScreenSourceUnavailable as exc:
            self.last_error = str(exc)
            raise ProviderConnectionError(f"screen source unavailable: {exc}") from exc
        raise ProviderConnectionError("screen capture ended")
