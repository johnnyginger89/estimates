"""Hypothetical bet sizing: flat, true-count ramp and fractional Kelly, with limits.

Nothing here places a wager: :func:`suggest_wager` returns a *modelled* amount
for display / paper trading only.

Mathematics
-----------
* One blackjack round with initial bet ``w`` and advantage ``A`` (fraction) has
  expectation ``A * w`` and variance ``V * w^2`` where ``V ~= 1.3`` is the
  variance of a blackjack hand per unit initial bet (splits and doubles raise
  it above 1; simulations of 6-8 deck basic strategy give 1.29-1.33).
* Kelly: the growth-optimal bet for a small edge is ``w* = bankroll * A / V``.
  ``kelly_optimal`` reports ``w*``; the ``kelly`` model bets
  ``kelly_fraction * w*``.
* Risk of ruin (diffusion approximation) for a constant bet with
  per-round mean ``mu`` and standard deviation ``sigma`` and bankroll ``B``:
  ``RoR = exp(-2 mu B / sigma^2)`` (``1`` if ``mu <= 0``). For the suggested bet
  ``RoR = exp(-2 A B / (V w))``; if it exceeds ``max_risk_of_ruin`` the bet is
  scaled down to ``w = 2 A B / (V * -ln(max_risk_of_ruin))``.

Gates (any one blocks the recommendation; ``amount = 0`` with explicit
reasons): the advantage estimate is ``grey`` (count not valid, rules not
confirmed / unsupported, stale data, disconnected), the estimated advantage is
``<= 0`` or not positive with 95 % confidence, the true count is below
``min_true_count``, the count confidence is below ``min_confidence``, a session
or daily loss stop has been reached, the bankroll is exhausted, or the bet that
survives all limits is below the table minimum.

Limits (bets are only ever *reduced* by them): ``max_wager``, the table
maximum, ``spread * base_unit``, the bankroll, the loss remaining before a
session/daily stop, the risk-of-ruin cap; the result is rounded *down* to a
multiple of the table minimum (or to cents when there is no table minimum).
The suggestion never depends on previous results other than through the loss
stops and the bankroll passed in (the caller may pass the *current* paper
bankroll, which can only lower sizing after losses): no progression, no loss
chasing.

``kelly_optimal`` is ``0`` whenever the recommendation is blocked: no stake
figure is shown for a table without a recommendation.
"""

from __future__ import annotations

import math
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator, model_validator

from bjradar.ev.advantage import AdvantageEstimate

__all__ = ["BettingConfig", "WagerSuggestion", "suggest_wager", "risk_of_ruin", "BLACKJACK_VARIANCE"]

#: variance of one blackjack round per unit initial bet (see module docstring)
BLACKJACK_VARIANCE = 1.3


class BettingConfig(BaseModel):
    """Hypothetical bet-sizing configuration (money values in the table currency)."""

    bankroll: float = Field(10_000.0, ge=0)
    base_unit: float = Field(10.0, gt=0)
    max_wager: float = Field(500.0, gt=0)
    max_session_loss: Optional[float] = Field(None, gt=0)
    max_daily_loss: Optional[float] = Field(None, gt=0)
    min_true_count: float = 1.0
    min_confidence: float = Field(0.8, ge=0, le=1)
    max_risk_of_ruin: float = Field(0.05, gt=0, le=1)
    #: maximum bet in units of ``base_unit``
    spread: float = Field(12.0, ge=1)
    kelly_fraction: float = Field(0.5, gt=0, le=1)
    model: Literal["flat", "ramp", "kelly"] = "ramp"
    #: true count (lower bound, as a string key) -> units
    ramp: dict[str, float] = Field(default_factory=lambda: {"1": 1, "2": 2, "3": 4, "4": 6, "5": 8, "6": 12})
    variance_per_round: float = Field(BLACKJACK_VARIANCE, gt=0)

    @field_validator("ramp")
    @classmethod
    def _ramp_ok(cls, v: dict[str, float]) -> dict[str, float]:
        out: dict[str, float] = {}
        for k, units in v.items():
            try:
                float(k)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"ramp key {k!r} is not a number") from exc
            if units < 0:
                raise ValueError(f"ramp[{k}] must be >= 0")
            out[str(k)] = float(units)
        return out

    @model_validator(mode="after")
    def _ramp_required(self) -> "BettingConfig":
        if self.model == "ramp" and not self.ramp:
            raise ValueError("model 'ramp' requires a non-empty ramp")
        return self

    def ramp_units(self, true_count: float) -> Optional[float]:
        """Units for the largest ramp key ``<= true_count`` (``None`` below the first step)."""
        steps = sorted((float(k), u) for k, u in self.ramp.items())
        units: Optional[float] = None
        for k, u in steps:
            if true_count >= k:
                units = u
        return units


class WagerSuggestion(BaseModel):
    """A *hypothetical* wager (never placed)."""

    amount: float
    units: float
    model: Literal["flat", "ramp", "kelly"]
    blocked_reasons: list[str] = Field(default_factory=list)
    kelly_optimal: float = 0.0
    notes: list[str] = Field(default_factory=list)
    risk_of_ruin: Optional[float] = None
    is_hypothetical: bool = True

    @property
    def blocked(self) -> bool:
        return bool(self.blocked_reasons)


def risk_of_ruin(ev_per_round: float, sd_per_round: float, bankroll: float) -> float:
    """Diffusion approximation ``exp(-2 mu B / sigma^2)`` (consistent units)."""
    if bankroll <= 0 or ev_per_round <= 0:
        return 1.0
    if sd_per_round <= 0:
        return 0.0
    return float(min(1.0, math.exp(-2.0 * ev_per_round * bankroll / (sd_per_round**2))))


def _money(x: float) -> str:
    return f"{x:,.2f}"


def _finite(x) -> bool:
    try:
        return math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def suggest_wager(
    cfg: BettingConfig,
    estimate: AdvantageEstimate,
    *,
    true_count: Optional[float],
    confidence: float,
    table_min: float,
    table_max: Optional[float],
    session_pnl: float = 0.0,
    daily_pnl: float = 0.0,
    bankroll: Optional[float] = None,
) -> WagerSuggestion:
    """Suggest a hypothetical wager for the next round (see module docstring).

    ``bankroll`` overrides ``cfg.bankroll`` (``None`` -> ``cfg.bankroll``); it is
    used for the exhausted gate, the bankroll cap, Kelly and risk of ruin.
    """
    blocked: list[str] = []
    notes: list[str] = []
    # Every numeric input must be a finite number: NaN compares False with everything and
    # would silently pass the gates below.
    numeric = {
        "true count": true_count,
        "count confidence": confidence,
        "table minimum": table_min if table_min is not None else 0.0,
        "table maximum": table_max if table_max is not None else 0.0,
        "session P&L": session_pnl,
        "daily P&L": daily_pnl,
        "bankroll": cfg.bankroll if bankroll is None else bankroll,
        "advantage estimate": estimate.mean,
        "advantage lower bound": estimate.lo,
    }
    bad = [name for name, v in numeric.items() if v is not None and not _finite(v)]
    if bad:
        return WagerSuggestion(
            amount=0.0,
            units=0.0,
            model=cfg.model,
            blocked_reasons=[f"Invalid (non-finite) input: {', '.join(bad)}"],
            kelly_optimal=0.0,
            notes=notes,
        )
    bank = float(cfg.bankroll if bankroll is None else bankroll)
    adv = float(estimate.mean)
    var = cfg.variance_per_round
    kelly_opt = bank * adv / var if adv > 0 and bank > 0 else 0.0
    table_min = max(float(table_min or 0.0), 0.0)
    tmax = float(table_max) if table_max is not None and table_max > 0 else math.inf

    # ---------------------------------------------------------------- gates
    if estimate.classification == "grey":
        blocked.extend(estimate.blockers or ["Count / table data not trustworthy"])
    if adv <= 0:
        blocked.append(f"Estimated advantage {adv * 100:+.2f}% is not positive")
    elif not estimate.recommendable and estimate.classification != "grey":
        if estimate.lo <= 0:
            blocked.append(f"Advantage not positive with 95% confidence (lower bound {estimate.lo * 100:+.2f}%)")
        else:
            blocked.append(f"Advantage estimate classified '{estimate.classification}', not recommendable")
    if true_count is None:
        blocked.append("No true count available")
    elif not true_count >= cfg.min_true_count:
        blocked.append(f"True count {true_count:+.2f} below the minimum {cfg.min_true_count:+.2f}")
    if confidence is None or not confidence >= cfg.min_confidence:
        blocked.append(f"Count confidence {confidence:.2f} below the minimum {cfg.min_confidence:.2f}")
    if cfg.max_session_loss is not None and session_pnl <= -cfg.max_session_loss:
        blocked.append(f"Session loss stop reached ({_money(session_pnl)} <= -{_money(cfg.max_session_loss)})")
    if cfg.max_daily_loss is not None and daily_pnl <= -cfg.max_daily_loss:
        blocked.append(f"Daily loss stop reached ({_money(daily_pnl)} <= -{_money(cfg.max_daily_loss)})")
    if bank <= 0:
        blocked.append("Bankroll exhausted")
    if tmax < table_min:
        blocked.append("Invalid table limits (maximum below minimum)")

    # ---------------------------------------------------------------- raw size
    raw = 0.0
    if not blocked:
        if cfg.model == "flat":
            raw = cfg.base_unit
        elif cfg.model == "ramp":
            units = cfg.ramp_units(float(true_count))  # type: ignore[arg-type]
            if units is None or units <= 0:
                blocked.append(f"True count {true_count:+.2f} below the first ramp step")
            else:
                raw = units * cfg.base_unit
        else:
            raw = cfg.kelly_fraction * kelly_opt
            notes.append(f"Kelly: full Kelly {_money(kelly_opt)} x fraction {cfg.kelly_fraction:g}")

    if blocked:
        return WagerSuggestion(
            amount=0.0, units=0.0, model=cfg.model, blocked_reasons=blocked, kelly_optimal=0.0, notes=notes
        )

    # ---------------------------------------------------------------- limits (only reduce)
    caps: list[tuple[float, str]] = [
        (cfg.max_wager, "maximum wager"),
        (tmax, "table maximum"),
        (cfg.spread * cfg.base_unit, f"spread limit ({cfg.spread:g} units)"),
        (bank, "bankroll"),
    ]
    if cfg.max_session_loss is not None:
        caps.append((cfg.max_session_loss + session_pnl, "remaining session loss allowance"))
    if cfg.max_daily_loss is not None:
        caps.append((cfg.max_daily_loss + daily_pnl, "remaining daily loss allowance"))
    amount = raw
    for cap, name in caps:
        if amount > cap:
            amount = cap
            notes.append(f"Capped by {name} ({_money(cap)})")

    ror = risk_of_ruin(adv * amount, math.sqrt(var) * amount, bank)
    if ror > cfg.max_risk_of_ruin:
        cap = 2.0 * adv * bank / (var * -math.log(cfg.max_risk_of_ruin))
        if cap < amount:
            notes.append(f"Reduced from {_money(amount)} to keep risk of ruin <= {cfg.max_risk_of_ruin:.1%} (was {ror:.1%})")
            amount = cap

    # ---------------------------------------------------------------- rounding / table minimum
    inc = table_min if table_min > 0 else 0.01
    amount = math.floor(amount / inc + 1e-9) * inc
    amount = round(amount, 2)
    if amount <= 0 or amount < table_min:
        blocked.append(
            f"Suggested wager {_money(max(amount, 0.0))} is below the table minimum {_money(table_min)} after limits"
            if table_min > 0
            else "Suggested wager rounds to zero"
        )
        return WagerSuggestion(
            amount=0.0, units=0.0, model=cfg.model, blocked_reasons=blocked, kelly_optimal=0.0, notes=notes
        )
    final_ror = risk_of_ruin(adv * amount, math.sqrt(var) * amount, bank)
    notes.append(f"Hypothetical only: modelled edge {adv * 100:+.2f}%, risk of ruin at this bet {final_ror:.2%}")
    return WagerSuggestion(
        amount=amount,
        units=amount / cfg.base_unit,
        model=cfg.model,
        blocked_reasons=[],
        kelly_optimal=kelly_opt,
        notes=notes,
        risk_of_ruin=final_ror,
    )
