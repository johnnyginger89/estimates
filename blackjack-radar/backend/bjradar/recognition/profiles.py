"""Table profiles for the desktop watcher: how one casino game looks on screen.

A profile is a directory::

    <profile>/
      profile.json    {"name": str, "calibrated": bool, "notes": str, "recommended_min_width": int?,
                       "calibration_mode": "manual" | "earned_per_table"?, ...}
      layout.json     TableLayout (relative regions: dealer, seats, burn, banner, cut card; optional
                      ``extra.digital`` = regions of the game's digital UI, see digital_layout.py)
      rules.json      TableRules (rules_confirmed only when the user / profile confirms them)
      templates.npz   optional RankClassifier templates (RankClassifier.save); default: built-in

``calibrated`` is a claim that the layout and templates were measured on real recordings of that
game and checked with ``bjradar evaluate-recording``. An uncalibrated profile still runs the
pipeline (to check alignment) but its tables never get an advantage, a bet recommendation or an
alert. Missing ``rules.json`` means unconfirmed default rules. ``calibration_mode: "earned_per_table"``
says that ``calibrated`` stays false in the file and that a table must earn trust at run time (the
digital UI reader's self-checks); the file never claims it.

Profiles are looked up by name in the user's profile directory (``<data dir>/profiles``) first,
then in the profiles shipped with Blackjack Radar (``bjradar/profiles``); a path to a profile
directory is accepted as well.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence

from ..core.rules import TableRules
from .layout import TableLayout

__all__ = ["TableProfile", "ProfileError", "builtin_profiles_dir", "load_profile", "resolve_profile", "list_profiles"]

_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")


class ProfileError(ValueError):
    """A profile is missing or invalid."""


def builtin_profiles_dir() -> Path:
    return Path(__file__).resolve().parents[1] / "profiles"


@dataclass
class TableProfile:
    key: str  # directory name (what the table config refers to)
    path: Path
    name: str
    calibrated: bool
    notes: str
    layout: TableLayout
    rules: TableRules
    templates_path: Optional[Path] = None
    builtin: bool = False
    recommended_min_width: Optional[int] = None
    extra: dict = field(default_factory=dict)

    @property
    def calibration_mode(self) -> str:
        return str(self.extra.get("calibration_mode") or "manual")

    def digital(self):
        """The profile's :class:`~bjradar.recognition.digital_layout.DigitalLayout` (``None`` if it has none)."""
        from .digital_layout import DigitalLayout

        return DigitalLayout.from_layout(self.layout)

    def summary(self) -> dict:
        dig = self.digital()
        return {
            "key": self.key,
            "name": self.name,
            "calibrated": self.calibrated,
            "notes": self.notes,
            "builtin": self.builtin,
            "has_templates": self.templates_path is not None,
            "rules_confirmed": self.rules.rules_confirmed,
            "rules_label": self.rules.short_label(),
            "recommended_min_width": self.recommended_min_width,
            "calibration_mode": self.calibration_mode,
            "digital_ui": dig.variant if dig is not None else None,
            "tested_on_real_stream": bool(self.extra.get("tested_on_real_stream", False)),
            "path": str(self.path),
        }

    def classifier(self):
        """The profile's RankClassifier (``None`` = the built-in default templates)."""
        if self.templates_path is None:
            return None
        from .classifier import RankClassifier

        return RankClassifier.load(self.templates_path)


def load_profile(path: Path, *, key: Optional[str] = None, builtin: bool = False) -> TableProfile:
    path = Path(path)
    if not path.is_dir():
        raise ProfileError(f"profile directory {path} does not exist")
    meta_p = path / "profile.json"
    if not meta_p.is_file():
        raise ProfileError(f"{path.name}: profile.json missing")
    try:
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ProfileError(f"{path.name}: profile.json is not valid JSON") from exc
    if not isinstance(meta, dict) or not isinstance(meta.get("calibrated"), bool):
        raise ProfileError(f"{path.name}: profile.json needs a boolean 'calibrated'")
    try:
        layout = TableLayout.load(path / "layout.json")
    except FileNotFoundError as exc:
        raise ProfileError(f"{path.name}: layout.json missing") from exc
    except Exception as exc:
        raise ProfileError(f"{path.name}: invalid layout.json ({type(exc).__name__})") from exc
    rules_p = path / "rules.json"
    try:
        rules = TableRules.model_validate_json(rules_p.read_text(encoding="utf-8")) if rules_p.is_file() else TableRules()
    except Exception as exc:
        raise ProfileError(f"{path.name}: invalid rules.json ({type(exc).__name__})") from exc
    try:
        from .digital_layout import DigitalLayout

        DigitalLayout.from_layout(layout)
    except ValueError as exc:
        raise ProfileError(f"{path.name}: invalid layout.json extra.digital ({exc})") from exc
    if meta.get("calibration_mode") not in (None, "manual", "earned_per_table"):
        raise ProfileError(f"{path.name}: profile.json calibration_mode must be 'manual' or 'earned_per_table'")
    if meta.get("calibration_mode") == "earned_per_table" and meta["calibrated"]:
        raise ProfileError(f"{path.name}: an 'earned_per_table' profile must say calibrated: false")
    tpl = path / "templates.npz"
    mw = meta.get("recommended_min_width")
    return TableProfile(
        key=key or path.name,
        path=path,
        name=str(meta.get("name") or path.name),
        calibrated=bool(meta["calibrated"]),
        notes=str(meta.get("notes") or ""),
        layout=layout,
        rules=rules,
        templates_path=tpl if tpl.is_file() else None,
        builtin=builtin,
        recommended_min_width=int(mw) if isinstance(mw, (int, float)) and not isinstance(mw, bool) else None,
        extra={k: v for k, v in meta.items() if k not in ("name", "calibrated", "notes", "recommended_min_width")},
    )


def _search_dirs(user_dir: Optional[Path]) -> list[tuple[Path, bool]]:
    dirs: list[tuple[Path, bool]] = []
    if user_dir is not None:
        dirs.append((Path(user_dir), False))
    dirs.append((builtin_profiles_dir(), True))
    return dirs


def is_profile_name(ref: str) -> bool:
    """A plain profile name (looked up in the user / built-in profile directories), not a path."""
    return bool(_NAME_RE.match(str(ref or "").strip())) and str(ref).strip() not in (".", "..")


def resolve_profile(ref: str, user_dir: Optional[Path] = None) -> TableProfile:
    """A profile by name (user dir first, then built-in) or by directory path."""
    ref = str(ref or "").strip()
    if not ref:
        raise ProfileError("no profile given")
    if _NAME_RE.match(ref):
        for d, builtin in _search_dirs(user_dir):
            p = d / ref
            if p.is_dir():
                return load_profile(p, key=ref, builtin=builtin)
    p = Path(ref).expanduser()
    if ("/" in ref or "\\" in ref) and p.is_dir():
        return load_profile(p, key=str(p))
    raise ProfileError(f"unknown profile {ref!r}")


def list_profiles(user_dir: Optional[Path] = None) -> list[dict]:
    """Every loadable profile (user profiles shadow built-in ones of the same name); broken ones with an error."""
    seen: set[str] = set()
    out: list[dict] = []
    for d, builtin in _search_dirs(user_dir):
        if not d.is_dir():
            continue
        for p in sorted(d.iterdir()):
            if not p.is_dir() or p.name in seen or not _NAME_RE.match(p.name):
                continue
            seen.add(p.name)
            try:
                out.append(load_profile(p, key=p.name, builtin=builtin).summary())
            except ProfileError as exc:
                out.append({"key": p.name, "name": p.name, "calibrated": False, "error": str(exc), "builtin": builtin})
    return out


def profile_keys(profiles: Sequence[dict]) -> set[str]:
    return {p["key"] for p in profiles if "error" not in p}
