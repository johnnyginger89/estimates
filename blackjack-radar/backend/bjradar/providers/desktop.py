"""Desktop watcher: computer vision on regions of the user's own screen (read-only screenshots).

The only supported route for watching live tables the user plays at: **the user** logs in to the
casino in their own browser and opens the tables themselves (tabs / windows on their screen).
Blackjack Radar runs on the same computer and copies the pixels of the screen rectangles the user
marked - nothing else. There is deliberately no code here (or in
:mod:`bjradar.recognition.desktop_source`) that logs in, clicks, types, moves the mouse, focuses,
opens or navigates windows, automates a browser, opens a casino URL, sends any input event or
evades anti-bot measures. No casino API is used or invented.

Off unless **all** of:

* ``desktop`` is in ``BJR_PROVIDERS_ENABLED``;
* ``BJR_DESKTOP_AUTHORIZED=true`` - the user's acknowledgement that they are allowed to observe the
  windows they mark with software (casino terms commonly prohibit such aids: the user's decision);
* screen capture works (the optional ``mss`` package; see ``pip install "bjradar[desktop]"``),
  or the development-only fake screen ``BJR_DESKTOP_FAKE=synthetic`` is selected (its rows are
  labelled SIMULATED).

Tables
------
The table list lives in a JSON file (``BJR_DESKTOP_CONFIG``, default
``<data dir>/desktop_tables.json``)::

    {"version": 1, "tables": [
      {"id": "t1", "name": "Table 1", "monitor": 1, "region": [x, y, w, h],
       "profile": "pragmatic-UNCALIBRATED", "enabled": true}
    ]}

``region`` is in the monitor's screen coordinates (see :mod:`bjradar.recognition.desktop_source`).
``profile`` names a :mod:`~bjradar.recognition.profiles` directory. Each enabled table becomes one
monitored table (``table_id = "desktop-<id>"``) with its own
:class:`~bjradar.recognition.pipeline.VisionPipeline` in its own worker (``BJR_WORKER_LIMIT``
applies). Tables are added / removed / edited at run time through :meth:`DesktopAdapter.apply_tables`
without restarting the others; a table whose region, monitor or profile changed restarts its
count (incomplete until the next confirmed shoe).

Data labelling: a real desktop table is a real observation (``source = "vision"``, not simulated).
A table read with an *uncalibrated* profile is flagged ``uncalibrated``: no advantage
classification, no recommendation, no alerts. Its rules are those of the profile's ``rules.json``
(unconfirmed unless the profile says ``rules_confirmed``).

Cost: one table costs a screen grab plus about 25-40 ms of recognition per frame; at the default
2 frames/s that is roughly 5-10 % of one CPU core per table (``GET /api/desktop/tables`` reports the
measured value per table). See README for the recommended maximum.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, AsyncIterator, Optional

from pydantic import BaseModel, Field, field_validator

from bjradar.core.events import EventSource

from .base import ProviderAdapter, ProviderConnectionError, StreamItem, TableDescriptor

log = logging.getLogger(__name__)

__all__ = [
    "DesktopAdapter",
    "DesktopTableConfig",
    "load_desktop_config",
    "save_desktop_config",
    "RECOMMENDED_MAX_TABLES",
    "TABLE_ID_PREFIX",
]

TABLE_ID_PREFIX = "desktop-"
#: recommended number of simultaneously watched tables (accuracy over table count, see README)
RECOMMENDED_MAX_TABLES = 6
_ID_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9_-]{0,39}$"


#: two enabled regions sharing more than this part of the smaller one are the same table marked twice
OVERLAP_MAX = 0.5


def region_overlap(a, b) -> float:
    """Intersection area / area of the smaller region (0 = disjoint, 1 = one inside the other)."""
    ax, ay, aw, ah = (int(v) for v in a)
    bx, by, bw, bh = (int(v) for v in b)
    iw = min(ax + aw, bx + bw) - max(ax, bx)
    ih = min(ay + ah, by + bh) - max(ay, by)
    if iw <= 0 or ih <= 0:
        return 0.0
    return (iw * ih) / float(max(1, min(aw * ah, bw * bh)))


class DesktopTableConfig(BaseModel):
    """One screen region to watch."""

    model_config = {"extra": "forbid"}

    id: str = Field(..., pattern=_ID_PATTERN)
    name: str = Field(..., min_length=1, max_length=80)
    monitor: int = Field(1, ge=1, le=16)
    region: list[int] = Field(..., min_length=4, max_length=4, description="x, y, w, h in screen coordinates of the monitor")
    profile: str = Field(..., min_length=1, max_length=255)
    enabled: bool = True

    @field_validator("name")
    @classmethod
    def _name(cls, v: str) -> str:
        v = v.strip()
        if not v or any(ord(c) < 32 for c in v):
            raise ValueError("name must be non-empty printable text")
        return v

    @field_validator("region")
    @classmethod
    def _region(cls, v: list[int]) -> list[int]:
        from bjradar.recognition.desktop_source import MIN_REGION_H, MIN_REGION_W

        x, y, w, h = v
        if x < 0 or y < 0:
            raise ValueError("region x / y must be >= 0 (relative to the monitor's top-left corner)")
        if w < MIN_REGION_W or h < MIN_REGION_H:
            raise ValueError(f"region must be at least {MIN_REGION_W}x{MIN_REGION_H}")
        return [int(x), int(y), int(w), int(h)]

    def geometry_key(self) -> tuple:
        return (self.monitor, tuple(self.region), self.profile)


def load_desktop_config(path: Path) -> list[DesktopTableConfig]:
    """Tables of a config file (a missing file is an empty list). Raises ``ValueError`` if invalid."""
    path = Path(path)
    if not path.is_file():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    items = data.get("tables") if isinstance(data, dict) else data
    if not isinstance(items, list):
        raise ValueError("desktop table config must be a list or {\"tables\": [...]}")
    tables = [DesktopTableConfig.model_validate(t) for t in items]
    ids = [t.id for t in tables]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate table ids")
    return tables


def save_desktop_config(path: Path, tables: list[DesktopTableConfig]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps({"version": 1, "tables": [t.model_dump() for t in tables]}, indent=2) + "\n",
                   encoding="utf-8")
    os.replace(tmp, path)


class DesktopAdapter(ProviderAdapter):
    key = "desktop"
    name = "Desktop (your screen)"
    description = (
        "Read-only screenshots of screen regions you mark around casino tables you opened yourself in your own "
        "browser, recognised by the vision pipeline. Never logs in, clicks, types or navigates."
    )

    def __init__(
        self,
        *,
        config_path: Path,
        authorized: bool = False,
        fps: float = 2.0,
        fake: Optional[str] = None,
        grabber: Any = None,
        profiles_dir: Optional[Path] = None,
        max_tables: int = 12,
        use_tesseract: Optional[bool] = None,
        max_blank_s: Optional[float] = None,
        max_frozen_s: Optional[float] = None,
        max_frozen_frames: int = 3,
        state_dir: Optional[Path] = None,
        self_calibration_hands: int = 300,
    ) -> None:
        super().__init__()
        from bjradar.recognition.desktop_source import mss_available

        if fake not in (None, "synthetic"):
            raise ValueError("fake must be None or 'synthetic'")
        self.config_path = Path(config_path)
        self.authorized = bool(authorized)
        self.fps = float(fps)
        self.fake = fake
        # a fake screen (dev mode or an injected test grabber) produces synthetic data: labelled SIMULATED
        self.simulated = fake is not None or str(getattr(grabber, "kind", "")).startswith("fake")
        self.profiles_dir = profiles_dir
        self.max_tables = int(max_tables)
        self.use_tesseract = use_tesseract
        self.max_blank_s = max_blank_s
        self.max_frozen_s = max_frozen_s
        self.max_frozen_frames = max_frozen_frames
        #: per-table self-calibration state + learnt templates of self-calibrating profiles
        self.state_dir = Path(state_dir) if state_dir is not None else self.config_path.parent / "self_calibration"
        self.self_calibration_hands = int(self_calibration_hands)
        self._grabber = grabber
        self._grabber_error: Optional[str] = None
        self.tables: dict[str, DesktopTableConfig] = {}
        self.config_error: Optional[str] = None
        self.runtime: dict[str, dict] = {}
        self._lock = asyncio.Lock()
        try:
            self.tables = {t.id: t for t in load_desktop_config(self.config_path)}
        except Exception as exc:
            self.config_error = f"could not load {self.config_path.name}: {type(exc).__name__}"
            log.warning("desktop table config not loaded: %s (%s)", self.config_error, exc)
        if fake is not None:
            self.name = "Desktop (FAKE synthetic screen)"
        if not self.authorized:
            self.enabled = False
            self.blocker = (
                "Authorisation not acknowledged: set BJR_DESKTOP_AUTHORIZED=true only if you are allowed to observe the "
                "casino windows you mark with software (check the casino's terms and your local law). Nothing is "
                "captured until then."
            )
        elif fake is None and grabber is None and not mss_available():
            self.enabled = False
            self.blocker = "Screen capture package missing: pip install \"bjradar[desktop]\" (installs mss)."

    # ------------------------------------------------------------------ capture backend
    @property
    def grabber(self):
        if self._grabber is None:
            from bjradar.recognition.desktop_source import DesktopUnavailable, MssGrabber

            if self.fake == "synthetic":
                from bjradar.recognition.desktop_fake import default_fake_screen

                self._grabber = default_fake_screen(anim_fps=self.fps)
            else:
                try:
                    self._grabber = MssGrabber()
                except DesktopUnavailable as exc:
                    self._grabber_error = str(exc)
                    raise
        return self._grabber

    def monitors(self) -> list:
        return self.grabber.monitors()

    def resolve_profile(self, ref: str):
        from bjradar.recognition.profiles import resolve_profile

        return resolve_profile(ref, self.profiles_dir)

    def list_profiles(self) -> list[dict]:
        from bjradar.recognition.profiles import list_profiles

        return list_profiles(self.profiles_dir)

    # ------------------------------------------------------------------ descriptors
    def table_id(self, cfg_id: str) -> str:
        return f"{TABLE_ID_PREFIX}{cfg_id}"

    def _gate(self, cfg: DesktopTableConfig, profile, *, read_only: bool = False):
        """The table's self-calibration gate (``None`` unless the profile earns calibration per table).

        ``read_only``: only look at the saved state (no region-size check, so nothing is relocked or written;
        used by the preview, whose region may be an unsaved edit)."""
        from bjradar.recognition.digital_pipeline import uses_digital_reader
        from bjradar.recognition.self_calibration import SelfCalibrationGate, state_paths

        if profile.calibration_mode != "earned_per_table" or not uses_digital_reader(profile):
            return None
        path, _ = state_paths(self.state_dir, cfg.id, profile.key)
        return SelfCalibrationGate(path, required=self.self_calibration_hands, table_key=cfg.id, profile_key=profile.key,
                                   region_size=None if read_only else (cfg.region[2], cfg.region[3]))

    def _descriptor(self, cfg: DesktopTableConfig, profile, gate=None) -> TableDescriptor:
        x, y, w, h = cfg.region
        if gate is None:
            gate = self._gate(cfg, profile)
        calibrated = bool(profile.calibrated) or (gate is not None and gate.calibrated)
        if gate is not None:
            state = (f"SELF-CALIBRATED on this table ({gate.streak} consecutive verified rounds)" if gate.calibrated else
                     f"LEARNING {gate.streak}/{gate.required} consecutive verified rounds")
        else:
            state = "calibrated" if profile.calibrated else "UNCALIBRATED"
        notes = [
            f"Read-only screenshots of monitor {cfg.monitor}, region x={x} y={y} w={w} h={h} (you opened this table "
            "yourself; Blackjack Radar never interacts with it).",
            f"Profile: {profile.name} ({state}).",
        ]
        if gate is not None:
            notes.append("Self-calibrating digital UI reader: every round is self-checked; advice unlocks only after "
                         f"{gate.required} consecutive verified rounds with zero mismatches on THIS table, and any "
                         "mismatch relocks it. Not tested on a real Pragmatic Play stream.")
        if not calibrated:
            notes.append("UNCALIBRATED: recognition not validated for this game - no advantage, no recommendation, no alerts.")
        if not profile.rules.rules_confirmed:
            notes.append("Rules not confirmed in the profile's rules.json: no recommendation is made.")
        if self.simulated:
            notes.insert(0, "FAKE synthetic screen (BJR_DESKTOP_FAKE=synthetic or a test grabber): SIMULATED data.")
        return TableDescriptor(
            table_id=self.table_id(cfg.id),
            provider=self.key,
            provider_table_id=cfg.id,
            physical_key=f"desktop:{cfg.id}",
            table_name=cfg.name,
            casino="Your screen" if not self.fake else "FAKE screen",
            rules=profile.rules.model_copy(deep=True),
            is_simulated=self.simulated,
            source=EventSource.VISION,
            variant="Screen region",
            notes=notes,
            profile=profile.key,
            uncalibrated=not calibrated,
            self_calibration=gate.to_dict() if gate is not None else None,
        )

    def _rt(self, cfg_id: str) -> dict:
        rt = self.runtime.get(cfg_id)
        if rt is None:
            rt = self.runtime[cfg_id] = {
                "state": "idle", "frames": 0, "blank_frames": 0, "frozen_frames": 0, "capture_errors": 0, "last_frame_ts": None,
                "last_error": None, "grab_ms": None, "pipeline_ms": None, "cpu_pct_of_core": None,
                "frame_size": None, "profile_error": None,
            }
        return rt

    def descriptor_for(self, cfg: DesktopTableConfig) -> Optional[TableDescriptor]:
        from bjradar.recognition.profiles import ProfileError

        rt = self._rt(cfg.id)
        try:
            profile = self.resolve_profile(cfg.profile)
        except ProfileError as exc:
            rt["profile_error"] = str(exc)
            rt["state"] = "error"
            return None
        rt["profile_error"] = None
        return self._descriptor(cfg, profile)

    async def discover(self) -> list[TableDescriptor]:
        if not self.enabled:
            return []
        out = []
        for cfg in self.tables.values():
            if not cfg.enabled:
                self._rt(cfg.id)["state"] = "disabled"
                continue
            d = self.descriptor_for(cfg)
            if d is not None:
                out.append(d)
        return out

    # ------------------------------------------------------------------ stream
    async def stream(self, table: TableDescriptor) -> AsyncIterator[StreamItem]:
        from bjradar.recognition.desktop_source import DesktopCaptureError, DesktopFrameSource, DesktopUnavailable
        from bjradar.recognition.pipeline import VisionPipeline
        from bjradar.recognition.profiles import ProfileError

        if not self.enabled:
            raise ProviderConnectionError(self.blocker or "desktop capture disabled")
        cfg = self.tables.get(table.provider_table_id)
        if cfg is None or not cfg.enabled:
            raise ProviderConnectionError("table no longer configured")
        rt = self._rt(cfg.id)
        try:
            profile = self.resolve_profile(cfg.profile)
            grabber = self.grabber
        except (ProfileError, DesktopUnavailable) as exc:
            rt["state"], rt["last_error"] = "error", str(exc)
            self.last_error = str(exc)
            raise ProviderConnectionError(str(exc)) from exc
        from bjradar.recognition.digital_pipeline import DigitalPipeline, uses_digital_reader

        digital = None
        if uses_digital_reader(profile):
            # Pragmatic-style digital UI (total badges / card icons) with per-round self-checks; a
            # self-calibrating profile earns calibration per table through its gate
            digital = pipeline = DigitalPipeline(
                table.table_id, profile, state_dir=self.state_dir, table_key=cfg.id, required=self.self_calibration_hands,
                region_size=(cfg.region[2], cfg.region[3]))
            rt["self_calibration"] = digital.calibration()
        else:
            pipeline = VisionPipeline(table.table_id, layout=profile.layout, classifier=profile.classifier(),
                                      rules=profile.rules, use_tesseract=self.use_tesseract)
        src = DesktopFrameSource(grabber, cfg.monitor, cfg.region, self.fps, max_blank_s=self.max_blank_s,
                                 max_frozen_s=self.max_frozen_s, max_frozen_frames=self.max_frozen_frames)
        rt["state"] = "running"
        # per-table totals across reconnects (each stream has a fresh frame source)
        blank0, frozen0 = rt.get("blank_frames", 0), rt.get("frozen_frames", 0)

        def counters() -> None:
            rt["blank_frames"] = blank0 + src.blank_frames
            rt["frozen_frames"] = frozen0 + src.frozen_frames

        def work(frame, ts):
            t0 = time.perf_counter()
            evs = pipeline.process_frame(frame, ts)
            return evs, (time.perf_counter() - t0) * 1000.0

        try:
            async for ts, frame, blank in src.frames():
                events, ms = await asyncio.to_thread(work, frame, ts)
                rt["frames"] += 1
                counters()
                rt["last_frame_ts"] = ts
                rt["frame_size"] = [int(frame.shape[1]), int(frame.shape[0])]
                rt["pipeline_ms"] = ms if rt["pipeline_ms"] is None else 0.9 * rt["pipeline_ms"] + 0.1 * ms
                gms = src.last_grab_ms
                if gms is not None:
                    rt["grab_ms"] = gms if rt["grab_ms"] is None else 0.9 * rt["grab_ms"] + 0.1 * gms
                rt["cpu_pct_of_core"] = round(((rt["grab_ms"] or 0.0) + rt["pipeline_ms"]) * self.fps / 10.0, 1)
                rt["last_error"] = None
                self.last_error = None
                for e in events:
                    yield e
                if digital is not None and digital.reports and digital.reports[-1] is not rt.get("_last_report"):
                    # a round was self-checked: refresh the row's calibration state (and unlock / relock advice)
                    rt["_last_report"] = digital.reports[-1]
                    rt["self_calibration"] = digital.calibration()
                    if digital.take_status_change():
                        log.info("desktop table %s: self-calibration status now %s", cfg.id, digital.gate.status)
                    if profile.calibration_mode == "earned_per_table":
                        yield self._descriptor(cfg, profile, gate=digital.gate)
        except DesktopCaptureError as exc:
            counters()
            rt["capture_errors"] += 1
            rt["state"], rt["last_error"] = "error", str(exc)
            raise ProviderConnectionError(f"screen capture: {exc}") from exc
        except DesktopUnavailable as exc:
            rt["state"], rt["last_error"] = "error", str(exc)
            self.last_error = str(exc)
            raise ProviderConnectionError(str(exc)) from exc
        finally:
            if digital is not None:
                try:
                    digital.close()
                except Exception:  # pragma: no cover - persistence is best effort
                    log.warning("could not save the self-calibration state of %s", cfg.id)
            if rt["state"] == "running":
                rt["state"] = "stopped"

    async def close(self) -> None:
        g = self._grabber
        if g is not None:
            try:
                g.close()
            except Exception:  # pragma: no cover
                pass

    # ------------------------------------------------------------------ configuration
    def validate(self, tables: list[DesktopTableConfig], *, names_only: bool = False) -> tuple[list[str], list[str]]:
        """``(errors, warnings)`` of a proposed table list (unique ids, profiles, regions inside monitors, no
        two enabled regions over the same window).

        ``names_only`` (the HTTP API): profiles must be referenced by name (user or built-in profile
        directory), never by a path on disk.
        """
        from bjradar.recognition.desktop_source import region_inside
        from bjradar.recognition.profiles import ProfileError, is_profile_name

        errors: list[str] = []
        warnings: list[str] = []
        ids = [t.id for t in tables]
        dup = sorted({i for i in ids if ids.count(i) > 1})
        if dup:
            errors.append(f"duplicate table ids: {', '.join(dup)}")
        if len(tables) > self.max_tables:
            errors.append(f"at most {self.max_tables} tables (BJR_DESKTOP_MAX_TABLES)")
        enabled = [t for t in tables if t.enabled]
        if len(enabled) > RECOMMENDED_MAX_TABLES:
            warnings.append(f"{len(enabled)} tables enabled; more than {RECOMMENDED_MAX_TABLES} at once is not "
                            "recommended (accuracy over table count, see README)")
        mons = None
        try:
            mons = {m.index: m for m in self.monitors()}
        except Exception as exc:
            errors.append(f"cannot read the monitor layout to check the regions: {exc}")
        for t in tables:
            if names_only and not is_profile_name(t.profile):
                errors.append(f"{t.id}: profile must be a profile name (letters, digits, '.', '_', '-'), not a path")
                continue
            try:
                p = self.resolve_profile(t.profile)
                if p.recommended_min_width and t.region[2] < p.recommended_min_width:
                    warnings.append(f"{t.id}: region is {t.region[2]} wide; profile {p.key} is only reliable from "
                                    f"{p.recommended_min_width} (make the casino window larger)")
            except ProfileError as exc:
                errors.append(f"{t.id}: {exc}")
            if mons is not None:
                m = mons.get(t.monitor)
                if m is None:
                    errors.append(f"{t.id}: monitor {t.monitor} not found (monitors: {sorted(mons)})")
                elif not region_inside(t.region, m):
                    errors.append(f"{t.id}: region {t.region} is not completely inside monitor {t.monitor} "
                                  f"({m.width}x{m.height})")
        for i, a in enumerate(enabled):
            for b in enabled[i + 1:]:
                if a.monitor != b.monitor:
                    continue
                share = region_overlap(a.region, b.region)
                if share > OVERLAP_MAX:
                    errors.append(f"{a.id} and {b.id}: regions overlap by {share:.0%} - the same table marked twice? "
                                  "(it would be counted as two tables)")
                elif share > 0:
                    warnings.append(f"{a.id} and {b.id}: regions overlap ({share:.0%}); a window covering another one "
                                    "hides its cards")
        return errors, warnings

    async def apply_tables(self, tables: list[DesktopTableConfig], manager=None) -> dict:
        """Save a new table list and apply it to the running monitor without touching unchanged tables.

        Returns ``{"added", "removed", "restarted", "renamed"}`` (config ids)."""
        async with self._lock:
            old = dict(self.tables)
            new = {t.id: t for t in tables}
            save_desktop_config(self.config_path, tables)
            self.tables = new
            self.config_error = None
            diff: dict[str, list[str]] = {"added": [], "removed": [], "restarted": [], "renamed": []}
            for cid in list(self.runtime):
                if cid not in new:
                    del self.runtime[cid]
            if manager is None or not self.enabled:
                return diff
            for cid, o in old.items():
                tid = self.table_id(cid)
                n = new.get(cid)
                running = tid in manager.tables
                if not running:
                    continue
                if n is None or not n.enabled:
                    await manager.remove_table(tid, "removed from the desktop table list" if n is None else "disabled")
                    diff["removed"].append(cid)
                    if n is not None:
                        self._rt(cid)["state"] = "disabled"
                elif n.geometry_key() != o.geometry_key():
                    await manager.remove_table(tid, "region / monitor / profile changed")
                    diff["restarted"].append(cid)
                elif n.name != o.name:
                    d = self.descriptor_for(n)
                    if d is not None:
                        manager.replace_descriptor(tid, d)
                        diff["renamed"].append(cid)
            for cid, n in new.items():
                tid = self.table_id(cid)
                if not n.enabled:
                    self._rt(cid)["state"] = "disabled"
                    continue
                if tid in manager.tables:
                    continue
                d = self.descriptor_for(n)
                if d is None:
                    continue
                self._rt(cid)["state"] = "starting"
                manager.add_table(d, self)
                if cid not in diff["restarted"]:
                    diff["added"].append(cid)
            return diff

    # ------------------------------------------------------------------ views
    def capture_status(self) -> dict:
        from bjradar.recognition.desktop_source import mss_available, mss_version

        monitors: list[dict] = []
        monitor_error = None
        if self.authorized and (self.enabled or self.fake):
            try:
                monitors = [m.to_dict() for m in self.monitors()]
            except Exception as exc:
                monitor_error = str(exc)
        out = {
            "provider_enabled": self.enabled,
            "available": bool(self.enabled and monitors),
            "blocker": self.blocker,
            "authorized": self.authorized,
            "mss_installed": mss_available(),
            "mss_version": mss_version(),
            "fake": self.fake,
            "simulated": self.simulated,
            "capture_backend": (getattr(self._grabber, "kind", None) if self._grabber is not None else
                                ("fake-synthetic" if self.fake else ("mss" if mss_available() else None))),
            "monitors": monitors,
            "monitor_error": monitor_error,
            "fps": self.fps,
            "max_tables": self.max_tables,
            "recommended_max_tables": RECOMMENDED_MAX_TABLES,
            "config_path": str(self.config_path),
            "config_error": self.config_error,
            "platform": sys.platform,
            "coordinates": "screen coordinates of the monitor (physical pixels on Windows/Linux, points on macOS)",
        }
        if self.fake and self._grabber is not None and hasattr(self._grabber, "describe"):
            out["fake_windows"] = self._grabber.describe()
        return out

    def tables_view(self, manager=None) -> list[dict]:
        out = []
        profiles: dict[str, Any] = {}
        for cfg in self.tables.values():
            rt = dict(self._rt(cfg.id))
            prof = profiles.get(cfg.profile)
            if prof is None:
                try:
                    prof = profiles[cfg.profile] = self.resolve_profile(cfg.profile).summary()
                except Exception as exc:
                    prof = profiles[cfg.profile] = {"key": cfg.profile, "error": str(exc), "calibrated": False}
            tid = self.table_id(cfg.id)
            st = manager.tables.get(tid) if manager is not None else None
            row = st.last_row if st is not None else None
            sc = rt.get("self_calibration")
            if sc is None and prof.get("calibration_mode") == "earned_per_table" and "error" not in prof:
                try:
                    g = self._gate(cfg, self.resolve_profile(cfg.profile))
                    sc = g.to_dict() if g is not None else None
                except Exception:
                    sc = None
            rt.pop("_last_report", None)
            rt.pop("self_calibration", None)
            out.append({
                **cfg.model_dump(),
                "table_id": tid,
                "calibrated": ((bool(prof.get("calibrated")) or (sc is not None and sc.get("status") == "calibrated"))
                               and "error" not in prof),
                "calibration_mode": prof.get("calibration_mode", "manual"),
                "self_calibration": sc,
                "profile_name": prof.get("name", cfg.profile),
                "profile_error": prof.get("error"),
                "rules_confirmed": prof.get("rules_confirmed", False),
                "monitoring": st is not None,
                "monitor_state": st.monitor_state if st is not None else None,
                "connection": st.connection if st is not None else None,
                "count_status": st.tracker.snapshot().status.value if st is not None else None,
                "condition": row.get("condition") if row else None,
                "is_simulated": self.simulated,
                "runtime": rt,
            })
        return out

    def _cfg_from(self, table_id: Optional[str], override: Optional[dict]) -> DesktopTableConfig:
        base = self.tables.get(table_id) if table_id else None
        if override:
            data = {**(base.model_dump() if base is not None else {"id": table_id or "preview", "name": "preview"}),
                    **{k: v for k, v in override.items() if k in ("monitor", "region", "profile", "name")}}
            return DesktopTableConfig.model_validate(data)
        if base is None:
            raise KeyError(table_id)
        return base

    def preview(self, table_id: Optional[str], override: Optional[dict] = None, *, max_width: int = 1280) -> dict:
        """One fresh grab of a table region with the profile's regions and the detections drawn on it.

        Uses a throw-away pipeline (the running count is not touched)."""
        from bjradar.recognition.desktop_source import frame_is_blank, region_inside
        from bjradar.recognition.overlay import data_url, detections_json, downscale, draw_overlay
        from bjradar.recognition.pipeline import VisionPipeline

        cfg = self._cfg_from(table_id, override)
        profile = self.resolve_profile(cfg.profile)
        mons = {m.index: m for m in self.monitors()}
        m = mons.get(cfg.monitor)
        if m is None or not region_inside(cfg.region, m):
            raise ValueError(f"region {cfg.region} is not inside monitor {cfg.monitor}")
        grabber = self.grabber
        if hasattr(grabber, "compose") and getattr(grabber, "mode", "") == "lockstep":
            x, y, w, h = cfg.region
            frame = grabber.compose(cfg.monitor)[y:y + h, x:x + w].copy()  # do not advance test animations
        else:
            frame = grabber.grab(cfg.monitor, tuple(cfg.region))
        ts = time.time()
        blank = frame_is_blank(frame)
        pipe = VisionPipeline("preview", layout=profile.layout, classifier=profile.classifier(), rules=profile.rules,
                              banners=False)
        pipe.process_frame(frame, ts)
        dets = pipe.last_raw_detections
        from bjradar.recognition.digital_pipeline import uses_digital_reader

        digital_reading = None
        if uses_digital_reader(profile):
            # what the digital UI reader sees in this frame (one frame: no stability, nothing counted)
            from bjradar.recognition.digital_reader import DigitalReader

            fr = DigitalReader(profile.digital()).read(frame)
            digital_reading = {"blank": fr.blank, "regions": [
                {"kind": "badge", "owner": o, "state": r.state, "texts": [p.text for p in r.pills],
                 "boxes": [list(map(int, p.bbox)) for p in r.pills], "reason": r.reason} for o, r in fr.badges.items()] + [
                {"kind": "icons", "owner": o, "state": r.state, "texts": [i.rank for i in r.icons],
                 "boxes": [list(map(int, i.bbox)) for i in r.icons], "reason": r.reason} for o, r in fr.icons.items()]}
        state = "" if profile.calibrated else " | UNCALIBRATED"
        if profile.calibration_mode == "earned_per_table":
            try:
                g = self._gate(cfg, profile, read_only=True) if cfg.id in self.tables else None
            except Exception:  # pragma: no cover - a damaged state file only changes the label
                g = None
            state = (" | SELF-CALIBRATED" if g is not None and g.calibrated else
                     f" | LEARNING {g.streak}/{g.required}" if g is not None else " | LEARNING")
        note = f"{cfg.name} | {profile.name}" + state
        if self.fake:
            note = "FAKE SCREEN | " + note
        img = draw_overlay(frame, profile.layout, dets, note=note, view_ok=False if blank else None)
        small, f = downscale(img, max_width)
        px_scale = frame.shape[1] / float(cfg.region[2])
        return {
            "table_id": cfg.id,
            "name": cfg.name,
            "profile": profile.key,
            "calibrated": profile.calibrated,
            "monitor": cfg.monitor,
            "region": list(cfg.region),
            "image": data_url(small, "jpeg", 85),
            "image_width": int(small.shape[1]),
            "image_height": int(small.shape[0]),
            "frame_width": int(frame.shape[1]),
            "frame_height": int(frame.shape[0]),
            "image_scale": f,  # frame px per image px
            "pixel_scale": round(px_scale, 3),  # frame px per screen coordinate
            "blank": blank,
            "detections": detections_json(dets),  # frame px
            "cards_detected": sum(1 for d in dets if d.face_up and d.rank is not None),
            "grabbed_ts": ts,
            "simulated": self.simulated,
            "digital_reading": digital_reading,
        }

    def snapshot(self, monitor: int, *, max_width: int = 1600, fmt: str = "jpeg") -> dict:
        """Downscaled image of one whole monitor for the region picker (``scale`` = screen coords per image px)."""
        from bjradar.recognition.overlay import data_url, downscale

        mons = {m.index: m for m in self.monitors()}
        m = mons.get(int(monitor))
        if m is None:
            raise KeyError(monitor)
        grabber = self.grabber
        if hasattr(grabber, "compose"):
            frame = grabber.compose(m.index)
        else:
            frame = grabber.grab(m.index, (0, 0, m.width, m.height))
        small, _ = downscale(frame, max_width)
        return {
            "monitor": m.index,
            "monitor_width": m.width,
            "monitor_height": m.height,
            "image_width": int(small.shape[1]),
            "image_height": int(small.shape[0]),
            "scale": m.width / float(small.shape[1]),
            "pixel_scale": round(frame.shape[1] / float(m.width), 3),
            "format": "png" if fmt == "png" else "jpeg",
            "image": data_url(small, "png" if fmt == "png" else "jpeg", 80),
            "ts": time.time(),
            "simulated": self.simulated,
            "fake_windows": grabber.describe() if self.fake and hasattr(grabber, "describe") else None,
        }
