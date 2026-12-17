"""Per-table, per-profile self-calibration gate (status "learning" until the table has proven itself).

A profile with ``calibration_mode: "earned_per_table"`` never claims to be calibrated. Instead each
table read with it starts in status ``learning``: no advantage, no recommendation, no alerts (exactly
the behaviour of an uncalibrated profile). Every completed round is self-checked by the digital
tracker (:mod:`bjradar.recognition.digital_events`) and reported here as

* ``reconciled`` - every card established and every check passed: the streak grows by one;
* ``mismatch`` - two observations contradicted each other: the table RELOCKS to ``learning``, the
  streak restarts at 0 (history and totals are kept);
* ``unverified`` - cards were missed / unreadable but nothing contradicted: no change;
* ``empty`` - nothing to check: ignored.

After ``required`` (default 300, ``BJR_SELF_CALIBRATION_HANDS``) consecutive reconciled rounds with
zero mismatches the table becomes ``calibrated`` automatically - for this table and this profile
only. A change of the marked region's size also relocks (the reader's proof was made at another size).

State is persisted as JSON (``<data dir>/self_calibration/<table>__<profile>.json``) so a restart
keeps the proof (and the history). Nothing here has been tested on a real Pragmatic Play stream.
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Optional

__all__ = ["SelfCalibrationGate", "DEFAULT_REQUIRED_HANDS", "state_paths"]

DEFAULT_REQUIRED_HANDS = 300
_SAFE = re.compile(r"[^A-Za-z0-9_.-]+")


def state_paths(state_dir: Path, table_key: str, profile_key: str) -> tuple[Path, Path]:
    """``(gate json, learnt templates npz)`` paths of one table + profile."""
    base = f"{_SAFE.sub('_', table_key)}__{_SAFE.sub('_', Path(profile_key).name)}"
    d = Path(state_dir)
    return d / f"{base}.json", d / f"{base}.templates.npz"


class SelfCalibrationGate:
    def __init__(self, path: Optional[Path] = None, *, required: int = DEFAULT_REQUIRED_HANDS, table_key: str = "",
                 profile_key: str = "", region_size: Optional[tuple[int, int]] = None,
                 clock=time.time) -> None:
        self.path = Path(path) if path is not None else None
        self.required = max(1, int(required))
        self.table_key = table_key
        self.profile_key = profile_key
        self.clock = clock
        self.status = "learning"
        self.streak = 0
        self.verified = 0
        self.mismatches = 0
        self.unverified = 0
        self.rounds = 0
        self.calibrated_since: Optional[float] = None
        self.region_size: Optional[list[int]] = list(region_size) if region_size else None
        self.history: list[dict] = []  # lock / unlock / mismatch events (most recent last)
        self.last_result: Optional[str] = None
        self.changed = False
        if self.path is not None and self.path.is_file():
            try:
                self._load(json.loads(self.path.read_text(encoding="utf-8")))
            except Exception:
                self.history.append({"ts": clock(), "kind": "state_unreadable", "detail": "saved state ignored"})
        if region_size is not None and self.region_size != list(region_size):
            if self.status == "calibrated" or self.streak:
                self._relock(f"marked region changed size {self.region_size} -> {list(region_size)}")
            self.region_size = list(region_size)
            self.save()

    # ------------------------------------------------------------------ state
    def _load(self, d: dict) -> None:
        self.status = "calibrated" if d.get("status") == "calibrated" else "learning"
        for k in ("streak", "verified", "mismatches", "unverified", "rounds"):
            setattr(self, k, int(d.get(k, 0)))
        self.calibrated_since = d.get("calibrated_since")
        self.region_size = d.get("region_size")
        self.history = list(d.get("history") or [])[-200:]
        self.last_result = d.get("last_result")
        # the file may come from a run with another threshold: re-derive the status from the streak
        if self.status == "calibrated" and self.streak < self.required:
            self.status = "learning"
            self.calibrated_since = None
        elif self.status == "learning" and self.streak >= self.required:
            self.status = "calibrated"
            self.calibrated_since = self.clock()

    @property
    def calibrated(self) -> bool:
        return self.status == "calibrated"

    @property
    def accuracy(self) -> Optional[float]:
        n = self.verified + self.mismatches
        return None if n == 0 else self.verified / n

    def to_dict(self) -> dict:
        return {
            "status": self.status,
            "required": self.required,
            "streak": self.streak,
            "verified": self.verified,
            "mismatches": self.mismatches,
            "unverified": self.unverified,
            "rounds": self.rounds,
            "accuracy": None if self.accuracy is None else round(self.accuracy, 4),
            "calibrated_since": self.calibrated_since,
            "last_result": self.last_result,
            "region_size": self.region_size,
            "history": self.history[-20:],
            "table_key": self.table_key,
            "profile": self.profile_key,
            "tested_on_real_stream": False,
        }

    def save(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        d = self.to_dict()
        d["history"] = self.history[-200:]
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(json.dumps(d, indent=1), encoding="utf-8")
        os.replace(tmp, self.path)

    # ------------------------------------------------------------------ updates
    def _relock(self, detail: str) -> None:
        was = self.status
        self.status = "learning"
        self.streak = 0
        self.calibrated_since = None
        self.history.append({"ts": self.clock(), "kind": "relock" if was == "calibrated" else "reset", "detail": detail[:300]})
        del self.history[:-200]

    def record(self, result: str, detail: str = "") -> bool:
        """Record one round's self-check result; returns True when the status changed."""
        before = self.status
        self.last_result = result
        if result == "empty":
            return False
        self.rounds += 1
        if result == "reconciled":
            self.verified += 1
            self.streak += 1
            if self.status != "calibrated" and self.streak >= self.required:
                self.status = "calibrated"
                self.calibrated_since = self.clock()
                self.history.append({"ts": self.clock(), "kind": "unlock",
                                     "detail": f"{self.streak} consecutive reconciled rounds"})
        elif result == "mismatch":
            self.mismatches += 1
            self.history.append({"ts": self.clock(), "kind": "mismatch", "detail": detail[:300]})
            self._relock(f"mismatch: {detail}")
        else:
            self.unverified += 1
        self.changed = True
        self.save()
        return self.status != before
