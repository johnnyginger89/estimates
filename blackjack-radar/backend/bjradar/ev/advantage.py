"""Player advantage as a function of the true count, with uncertainty.

Model
-----
The expected return per unit initial bet at true count ``t`` is modelled as

    EV(t) = a + b * clip(t, t_min, t_max)

*Analytic prior* (used until a Monte-Carlo calibration exists):

* ``a`` (the off-the-top edge) = :func:`infinite_deck_expected_return` + a
  finite-deck correction ``0.0058 / decks``. The constant is a least-squares
  fit of this package's simulator (flat bet, 75 % penetration, 24 M rounds per
  deck count, S17 DAS 3:2): measured corrections vs the infinite deck were
  +0.57 % (1 deck), +0.32 % (2), +0.14 % (4), +0.10 % (6), +0.08 % (8), which
  also matches the published deck-number effect (about +0.48 % from 8 decks
  to 1 deck).
* ``b`` (slope per true count) = ``0.0050 * (BC_sys / BC_hilo) * (sigma_hilo / sigma_sys)``.
  0.50 %/TC is the textbook Hi-Lo value for shoe games. ``BC`` is the system's
  betting correlation (:attr:`CountingSystem.betting_correlation`); ``sigma`` is
  the standard deviation of the system's tags over a full deck. The ``sigma``
  ratio is required because a true count of a level-2 system is on a larger
  scale (one Hi-Opt II true count is worth about half a Hi-Lo true count).
* Prior uncertainty: ``se(a) = 0.15 %``, ``se(b) = 0.05 %/TC`` (independent).

*Monte-Carlo calibration* (:meth:`AdvantageModel.calibrate`): a flat-bet,
basic-strategy simulation for the exact rules / system / penetration produces
the EV per unit and its standard error per true-count bin; a weighted
least-squares line (weights ``1/se^2``, bins with >= 2000 rounds and
``-6 <= TC <= 8``, regressor = mean exact TC in the bin) gives ``a``, ``b`` and
their covariance. The covariance is inflated by the reduced chi-square when
> 1, and a 0.05 % model-misspecification floor is added. Results are cached
as JSON under ``$BJR_DATA_DIR/advantage_models`` (default ``backend/data``);
failures to write the cache are logged, never raised.

Estimation (:func:`estimate_advantage`): the actual true count is uncertain
(``snapshot.true_count_std``, from unseen / low-confidence cards). The
advantage is integrated over ``N(tc, std^2)`` with 24-point Gauss-Hermite
quadrature: ``mean = E[EV(T)]``, ``var = Var[EV(T)] + se_model(tc)^2``; the 95 %
interval is ``mean +/- 1.96 sqrt(var)``. A positive true count alone never
makes a table favourable: the off-the-top house edge must be overcome first
(about +1 TC for 6-8 deck S17 3:2 games, much more at 6:5 tables).

Classification: ``grey`` when the count status is not ``valid``, the rules are
unconfirmed or unsupported, the data is stale or the table is disconnected;
otherwise ``green`` if ``lo > 0`` and ``confidence >= min_confidence``,
``yellow`` if ``mean > 0``, ``red`` if ``mean <= 0``. Only ``green`` estimates
are ``recommendable``.
"""

from __future__ import annotations

import json
import logging
import math
import os
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable, Literal, Optional

import numpy as np
from pydantic import BaseModel, Field

from bjradar.core.cards import CARDS_PER_DECK_BY_INDEX
from bjradar.core.counting import get_system
from bjradar.core.rules import TableRules
from bjradar.core.shoe import CountSnapshot
from bjradar.sim.strategy import infinite_deck_expected_return

log = logging.getLogger(__name__)

__all__ = [
    "AdvantageEstimate",
    "AdvantageModel",
    "estimate_advantage",
    "data_dir",
    "deck_adjustment",
    "prior_slope",
]

#: finite-deck correction to the infinite-deck expectation: + DECK_EFFECT / decks
DECK_EFFECT = 0.0058
HILO_SLOPE = 0.0050
PRIOR_BASE_SE = 0.0015
PRIOR_SLOPE_SE = 0.0005
MODEL_SE_FLOOR = 0.0005
TC_CLIP = (-10.0, 10.0)
MODEL_VERSION = 1
_GH_X, _GH_W = np.polynomial.hermite.hermgauss(24)


def data_dir() -> Path:
    """Data directory (``$BJR_DATA_DIR`` or ``backend/data``)."""
    env = os.environ.get("BJR_DATA_DIR")
    if env:
        return Path(env)
    return Path(__file__).resolve().parents[2] / "data"


def deck_adjustment(decks: int) -> float:
    """Finite-deck correction added to the infinite-deck expectation (fraction)."""
    return DECK_EFFECT / max(decks, 1)


def _tag_sd(system_key: str) -> float:
    s = get_system(system_key)
    n = 52.0
    mean = sum(s.tags[i] * CARDS_PER_DECK_BY_INDEX[i] for i in s.tags) / n
    return math.sqrt(sum(CARDS_PER_DECK_BY_INDEX[i] * (s.tags[i] - mean) ** 2 for i in s.tags) / n)


def prior_slope(system_key: str) -> float:
    """Prior EV gain per true count for a counting system (fraction per TC)."""
    s = get_system(system_key)
    hilo = get_system("hilo")
    bc = (s.betting_correlation or 0.9) / (hilo.betting_correlation or 0.97)
    return HILO_SLOPE * bc * _tag_sd("hilo") / _tag_sd(system_key)


# --------------------------------------------------------------------------- estimate
class AdvantageEstimate(BaseModel):
    """Estimated player advantage (fractions: 0.012 = +1.2 %)."""

    mean: float
    lo: float
    hi: float
    base_edge: float
    slope_per_tc: float
    method: Literal["analytic", "monte_carlo"]
    classification: Literal["green", "yellow", "red", "grey"]
    reasons: list[str] = Field(default_factory=list)
    recommendable: bool = False
    #: the reasons that made the estimate ``grey`` (empty otherwise)
    blockers: list[str] = Field(default_factory=list)
    true_count: Optional[float] = None
    true_count_std: Optional[float] = None
    model_se: float = 0.0
    confidence: float = 0.0
    break_even_tc: Optional[float] = None
    system: str = "hilo"
    rules_label: str = ""


# --------------------------------------------------------------------------- model
class AdvantageModel:
    """EV-vs-true-count model for one rule set and counting system."""

    _cache: dict[tuple[str, str], "AdvantageModel"] = {}
    _lock = threading.Lock()

    def __init__(
        self,
        *,
        rules_key: str,
        rules_label: str,
        system: str,
        decks: int,
        base_edge: float,
        intercept: float,
        slope: float,
        cov: list[list[float]],
        calibrated: bool,
        per_tc: Optional[list[dict]] = None,
        rounds: int = 0,
        penetration: Optional[float] = None,
        tc_min: float = TC_CLIP[0],
        tc_max: float = TC_CLIP[1],
        created_ts: Optional[float] = None,
        se_floor: float = 0.0,
    ) -> None:
        self.rules_key = rules_key
        self.rules_label = rules_label
        self.system = system
        self.decks = decks
        self.base_edge = base_edge
        self.intercept = intercept
        self.slope = slope
        self.cov = np.asarray(cov, dtype=float)
        self.calibrated = calibrated
        self.per_tc = per_tc or []
        self.rounds = rounds
        self.penetration = penetration
        self.tc_min = tc_min
        self.tc_max = tc_max
        self.created_ts = created_ts if created_ts is not None else time.time()
        self.se_floor = se_floor

    # ------------------------------------------------------------- construction
    @property
    def method(self) -> Literal["analytic", "monte_carlo"]:
        return "monte_carlo" if self.calibrated else "analytic"

    @classmethod
    def analytic(cls, rules: TableRules, system: str = "hilo") -> "AdvantageModel":
        """Analytic prior (see module docstring)."""
        system = get_system(system).key
        base = infinite_deck_expected_return(rules) + deck_adjustment(rules.decks)
        return cls(
            rules_key=rules.strategy_key(),
            rules_label=rules.short_label(),
            system=system,
            decks=rules.decks,
            base_edge=base,
            intercept=base,
            slope=prior_slope(system),
            cov=[[PRIOR_BASE_SE**2, 0.0], [0.0, PRIOR_SLOPE_SE**2]],
            calibrated=False,
        )

    @classmethod
    def get(cls, rules: TableRules, system: str = "hilo") -> "AdvantageModel":
        """Cached model: a disk calibration if one exists, otherwise the analytic prior."""
        system = get_system(system).key
        key = (rules.strategy_key(), system)
        with cls._lock:
            model = cls._cache.get(key)
        if model is not None:
            return model
        model = cls._load(rules, system) or cls.analytic(rules, system)
        with cls._lock:
            cls._cache[key] = model
        return model

    @classmethod
    def clear_cache(cls) -> None:
        with cls._lock:
            cls._cache.clear()

    @classmethod
    def calibrate(
        cls,
        rules: TableRules,
        system: str = "hilo",
        rounds: int = 10_000_000,
        *,
        workers: int = 1,
        seed: int = 20240601,
        penetration: Optional[float] = None,
        progress_cb: Optional[Callable[[float], None]] = None,
    ) -> "AdvantageModel":
        """Calibrate by Monte Carlo (flat bet, basic strategy) and cache to disk."""
        from bjradar.sim.engine import SimConfig, run_simulation

        system = get_system(system).key
        pen = penetration if penetration is not None else (rules.penetration or 0.75)
        cfg = SimConfig(
            rules=rules,
            penetration=pen,
            rounds=rounds,
            seed=seed,
            system=system,
            workers=workers,
            min_units=1.0,
            max_units=1.0,
        )
        res = run_simulation(cfg, progress_cb)
        model = cls._from_sim(rules, system, res, pen)
        model._save()
        with cls._lock:
            cls._cache[(rules.strategy_key(), system)] = model
        return model

    @classmethod
    def _from_sim(cls, rules: TableRules, system: str, res: Any, penetration: float) -> "AdvantageModel":
        rows = [r for r in res.by_true_count if r.rounds >= 2000 and -6 <= r.tc <= 8 and r.se > 0]
        per_tc = [
            {"tc": r.tc, "mean_tc": r.mean_tc, "rounds": r.rounds, "freq": r.freq, "ev": r.ev_per_unit, "se": r.se}
            for r in res.by_true_count
        ]
        se_round = res.sd_per_round / math.sqrt(res.rounds)
        if len(rows) < 3:
            prior = cls.analytic(rules, system)
            log.warning("calibration for %s/%s had too few TC bins; keeping the slope prior", rules.short_label(), system)
            return cls(
                rules_key=rules.strategy_key(),
                rules_label=rules.short_label(),
                system=system,
                decks=rules.decks,
                base_edge=res.ev_per_round,
                intercept=res.ev_per_round,
                slope=prior.slope,
                cov=[[se_round**2 + MODEL_SE_FLOOR**2, 0.0], [0.0, PRIOR_SLOPE_SE**2]],
                calibrated=True,
                per_tc=per_tc,
                rounds=res.rounds,
                penetration=penetration,
            )
        x = np.array([r.mean_tc for r in rows])
        y = np.array([r.ev_per_unit for r in rows])
        w = 1.0 / np.array([r.se for r in rows]) ** 2
        X = np.vstack([np.ones_like(x), x]).T
        xtwx = X.T @ (X * w[:, None])
        cov = np.linalg.inv(xtwx)
        beta = cov @ (X.T @ (w * y))
        resid = y - X @ beta
        dof = max(len(rows) - 2, 1)
        chi2 = float(np.sum(w * resid**2) / dof)
        if chi2 > 1.0:
            cov = cov * chi2
        populated = [r.tc for r in res.by_true_count if r.rounds >= 2000]
        tc_lo = float(max(TC_CLIP[0], min(populated))) if populated else TC_CLIP[0]
        tc_hi = float(min(TC_CLIP[1], max(populated) + 1)) if populated else TC_CLIP[1]
        return cls(
            rules_key=rules.strategy_key(),
            rules_label=rules.short_label(),
            system=system,
            decks=rules.decks,
            base_edge=res.ev_per_round,
            intercept=float(beta[0]),
            slope=float(beta[1]),
            cov=cov.tolist(),
            calibrated=True,
            per_tc=per_tc,
            rounds=res.rounds,
            penetration=penetration,
            tc_min=tc_lo,
            tc_max=tc_hi,
            se_floor=MODEL_SE_FLOOR,
        )

    # ------------------------------------------------------------- persistence
    @staticmethod
    def _path(rules_key: str, system: str) -> Path:
        return data_dir() / "advantage_models" / f"{rules_key}_{system}.json"

    def to_dict(self) -> dict:
        return {
            "version": MODEL_VERSION,
            "rules_key": self.rules_key,
            "rules_label": self.rules_label,
            "system": self.system,
            "decks": self.decks,
            "base_edge": self.base_edge,
            "intercept": self.intercept,
            "slope": self.slope,
            "cov": self.cov.tolist(),
            "calibrated": self.calibrated,
            "method": self.method,
            "per_tc": self.per_tc,
            "rounds": self.rounds,
            "penetration": self.penetration,
            "tc_min": self.tc_min,
            "tc_max": self.tc_max,
            "created_ts": self.created_ts,
            "se_floor": self.se_floor,
            "slope_se": self.slope_se,
            "base_se": self.base_se,
            "break_even_tc": self.break_even_tc(),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "AdvantageModel":
        return cls(
            rules_key=d["rules_key"],
            rules_label=d.get("rules_label", ""),
            system=d["system"],
            decks=int(d["decks"]),
            base_edge=float(d["base_edge"]),
            intercept=float(d["intercept"]),
            slope=float(d["slope"]),
            cov=d["cov"],
            calibrated=bool(d["calibrated"]),
            per_tc=d.get("per_tc") or [],
            rounds=int(d.get("rounds", 0)),
            penetration=d.get("penetration"),
            tc_min=float(d.get("tc_min", TC_CLIP[0])),
            tc_max=float(d.get("tc_max", TC_CLIP[1])),
            created_ts=d.get("created_ts"),
            se_floor=float(d.get("se_floor", 0.0)),
        )

    def _save(self) -> bool:
        path = self._path(self.rules_key, self.system)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=".adv-", suffix=".json")
            with os.fdopen(fd, "w") as fh:
                json.dump(self.to_dict(), fh, indent=1)
            os.replace(tmp, path)
            return True
        except OSError as exc:
            log.warning("could not write advantage model cache %s: %s", path, exc)
            return False

    @classmethod
    def _load(cls, rules: TableRules, system: str) -> Optional["AdvantageModel"]:
        path = cls._path(rules.strategy_key(), system)
        try:
            with open(path) as fh:
                d = json.load(fh)
            if d.get("version") != MODEL_VERSION or d.get("rules_key") != rules.strategy_key():
                return None
            return cls.from_dict(d)
        except FileNotFoundError:
            return None
        except (OSError, ValueError, KeyError, TypeError) as exc:
            log.warning("ignoring unreadable advantage model cache %s: %s", path, exc)
            return None

    @classmethod
    def calibration_status(cls) -> list[dict]:
        """Summary of the models in memory and on disk (for ``GET /api/ev/models``)."""
        seen: dict[tuple[str, str], dict] = {}
        folder = data_dir() / "advantage_models"
        try:
            files = sorted(folder.glob("*.json"))
        except OSError:
            files = []
        for f in files:
            try:
                d = json.loads(f.read_text())
                seen[(d["rules_key"], d["system"])] = {
                    k: d.get(k)
                    for k in ("rules_key", "rules_label", "system", "calibrated", "rounds", "base_edge", "slope", "penetration", "created_ts", "break_even_tc")
                }
            except (OSError, ValueError, KeyError):
                continue
        with cls._lock:
            models = list(cls._cache.values())
        for m in models:
            d = m.to_dict()
            seen.setdefault((m.rules_key, m.system), {k: d.get(k) for k in ("rules_key", "rules_label", "system", "calibrated", "rounds", "base_edge", "slope", "penetration", "created_ts", "break_even_tc")})
        return list(seen.values())

    # ------------------------------------------------------------- evaluation
    @property
    def base_se(self) -> float:
        return float(math.sqrt(max(self.cov[0, 0], 0.0)))

    @property
    def slope_se(self) -> float:
        return float(math.sqrt(max(self.cov[1, 1], 0.0)))

    def _clip(self, tc: float) -> float:
        return min(max(tc, self.tc_min), self.tc_max)

    def ev(self, tc: float) -> float:
        """Expected return per unit initial bet at true count ``tc``."""
        return self.intercept + self.slope * self._clip(tc)

    def se(self, tc: float) -> float:
        """Model standard error of :meth:`ev` at ``tc``."""
        t = self._clip(tc)
        v = self.cov[0, 0] + t * t * self.cov[1, 1] + 2.0 * t * self.cov[0, 1]
        return float(math.sqrt(max(v, 0.0) + self.se_floor**2))

    def break_even_tc(self) -> Optional[float]:
        """True count at which the modelled EV crosses zero (``None`` if never)."""
        if self.slope <= 0:
            return None
        t = -self.intercept / self.slope
        if t > self.tc_max:
            return None
        return float(t)

    def curve(self, tcs: Optional[list[float]] = None) -> list[dict]:
        """``[{tc, ev, se}]`` for display."""
        pts = tcs if tcs is not None else [float(t) for t in range(-5, 11)]
        return [{"tc": float(t), "ev": self.ev(t), "se": self.se(t)} for t in pts]

    def integrate(self, tc: float, tc_std: float) -> tuple[float, float]:
        """Mean and variance of ``EV(T)`` for ``T ~ N(tc, tc_std^2)``."""
        if tc_std <= 1e-12:
            return self.ev(tc), 0.0
        pts = tc + math.sqrt(2.0) * tc_std * _GH_X
        vals = np.array([self.ev(float(p)) for p in pts])
        w = _GH_W / math.sqrt(math.pi)
        mean = float(np.sum(w * vals))
        var = float(np.sum(w * (vals - mean) ** 2))
        return mean, var


# --------------------------------------------------------------------------- estimate_advantage
def _snap_dict(snapshot: Any) -> dict:
    if isinstance(snapshot, CountSnapshot):
        return snapshot.to_dict()
    if isinstance(snapshot, dict):
        return snapshot
    if hasattr(snapshot, "to_dict"):
        return snapshot.to_dict()
    raise TypeError("snapshot must be a dict or CountSnapshot")


def _finite(x: Any) -> bool:
    try:
        return x is not None and math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def _pct(x: float) -> str:
    return f"{x * 100:+.2f}%"


def estimate_advantage(
    snapshot: Any,
    rules: TableRules,
    *,
    stale: bool,
    connected: bool,
    min_confidence: float,
    model: Optional[AdvantageModel] = None,
) -> AdvantageEstimate:
    """Estimate the player's advantage for the next round from a count snapshot."""
    snap = _snap_dict(snapshot)
    system = str(snap.get("system") or "hilo")
    if model is None:
        model = AdvantageModel.get(rules, system)
    status = snap.get("status")
    status = getattr(status, "value", status)
    tc = snap.get("true_count_raw")
    if tc is None:
        tc = snap.get("true_count")
    tc_std_raw = snap.get("true_count_std")
    tc_std = float(tc_std_raw) if _finite(tc_std_raw) and float(tc_std_raw) >= 0 else 0.0
    conf_raw = snap.get("confidence")
    confidence = float(conf_raw) if _finite(conf_raw) else 0.0

    grey: list[str] = []
    if status != "valid":
        issues = snap.get("issue_text") or []
        detail = f" ({'; '.join(issues)})" if issues else ""
        grey.append(f"Count status is '{status}', not valid{detail}")
    if not rules.rules_confirmed:
        grey.append("Table rules are not confirmed")
    unsupported = rules.unsupported_reason()
    if unsupported:
        grey.append(f"Rules not supported for counting: {unsupported}")
    if stale:
        grey.append("Table data is stale")
    if not connected:
        grey.append("Table is disconnected")
    if tc is None:
        grey.append("No true count available")
    elif not _finite(tc):
        grey.append("True count is not a finite number")
        tc = None
    if not rules.countable:
        grey.append(
            f"Shuffle method '{getattr(rules.shuffle_method, 'value', rules.shuffle_method)}' is not a confirmed "
            "hand-shuffled shoe (could be a continuous shuffler)"
        )
    if status == "valid" and not (_finite(tc_std_raw) and float(tc_std_raw) >= 0):
        grey.append("True-count uncertainty is missing or invalid")
    if not _finite(conf_raw) or not 0.0 <= float(conf_raw) <= 1.0:
        grey.append("Count confidence is missing or invalid")

    be = model.break_even_tc()
    method = model.method
    src = (
        f"Monte Carlo calibration ({model.rounds:,} rounds, penetration {model.penetration or 0:.0%})"
        if model.calibrated
        else "analytic prior (not yet calibrated by Monte Carlo)"
    )
    base_line = (
        f"{rules.short_label()}: off-the-top edge {_pct(model.base_edge)}, "
        f"{model.slope * 100:+.2f}% per true count ({system}); model: {src}"
    )

    if grey or tc is None:
        # Evaluate off the top (TC unknown or untrustworthy) for information only.
        use_tc = float(tc) if (tc is not None and status == "valid") else 0.0
        mean, var_tc = model.integrate(use_tc, float(tc_std) if status == "valid" else 0.0)
        sd = math.sqrt(var_tc + model.se(use_tc) ** 2)
        return AdvantageEstimate(
            mean=mean,
            lo=mean - 1.96 * sd,
            hi=mean + 1.96 * sd,
            base_edge=model.base_edge,
            slope_per_tc=model.slope,
            method=method,
            classification="grey",
            reasons=grey + ["No recommendation while the data is not trustworthy", base_line],
            recommendable=False,
            blockers=list(grey),
            true_count=float(tc) if tc is not None else None,
            true_count_std=float(tc_std) if tc is not None else None,
            model_se=model.se(use_tc),
            confidence=confidence,
            break_even_tc=be,
            system=system,
            rules_label=rules.short_label(),
        )

    tc = float(tc)
    tc_std = float(tc_std)
    mean, var_tc = model.integrate(tc, tc_std)
    mse = model.se(tc)
    sd = math.sqrt(var_tc + mse**2)
    lo, hi = mean - 1.96 * sd, mean + 1.96 * sd
    reasons = [
        f"True count {tc:+.2f} (+/-{tc_std:.2f}): estimated advantage {_pct(mean)} "
        f"(95% interval {_pct(lo)} .. {_pct(hi)})",
        base_line,
    ]
    if be is not None:
        reasons.append(f"Break-even true count for these rules is about {be:+.1f}")
    else:
        reasons.append("The modelled advantage never becomes positive for these rules")
    if mean <= 0:
        classification = "red"
        if tc > 0:
            reasons.append("A positive true count is not enough here: the house edge is not yet overcome")
        else:
            reasons.append("House edge: the player is at a disadvantage")
    elif lo > 0 and confidence >= min_confidence:
        classification = "green"
        reasons.append("Advantage is positive with 95% confidence")
    else:
        classification = "yellow"
        if lo <= 0:
            reasons.append("Advantage is positive on average but not with 95% confidence")
        if confidence < min_confidence:
            reasons.append(f"Count confidence {confidence:.2f} below the required {min_confidence:.2f}")
    if system == "ko":
        reasons.append("KO true count is a balanced-equivalent conversion of the running count")
    return AdvantageEstimate(
        mean=mean,
        lo=lo,
        hi=hi,
        base_edge=model.base_edge,
        slope_per_tc=model.slope,
        method=method,
        classification=classification,
        reasons=reasons,
        recommendable=classification == "green",
        true_count=tc,
        true_count_std=tc_std,
        model_se=mse,
        confidence=confidence,
        break_even_tc=be,
        system=system,
        rules_label=rules.short_label(),
    )
