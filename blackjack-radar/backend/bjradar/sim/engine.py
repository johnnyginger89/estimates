"""Finite-shoe Monte-Carlo blackjack simulator.

Model
-----
* A real shoe of ``rules.decks`` decks is shuffled (NumPy ``Generator`` seeded
  from :class:`numpy.random.SeedSequence`), one card is burned, rounds are dealt
  until the cut card (``penetration`` x shoe size) comes out; the round in
  progress is completed and the shoe is then reshuffled. Optional
  ``infinite_deck`` mode draws every card i.i.d. (used to validate the
  simulator against :func:`bjradar.sim.strategy.infinite_deck_expected_return`).
* Our seat plays the basic strategy generated for the exact rules
  (:func:`bjradar.sim.strategy.compute_basic_strategy`), optionally with the
  Hi-Lo Illustrious 18 + Fab 4 index plays (``use_deviations``) and insurance
  at ``TC >= insurance_at_tc``. ``other_players`` seats play basic strategy and
  only consume cards. Splits (``max_split_hands``, RSA, DAS, hit split aces),
  doubles (DoubleRule), late/early surrender, PEEK/ENHC/ENHC-OBO dealer
  blackjack handling and the blackjack payout are modelled exactly.
* Counting uses the tags of any :data:`bjradar.core.counting.SYSTEMS` system.
  True count = running count / decks remaining, decks remaining = cards not yet
  dealt (burn and hole cards count as removed) / 52, floored at 0.25 deck; for
  unbalanced systems (KO) the running count is first converted to a
  balanced-equivalent exactly as in :func:`bjradar.core.counting.true_count`.
* The bet for a round is ``bet_ramp[k]`` for the largest ramp key ``k <= floor(TC)``
  (TC first rounded with ``tc_rounding``), clipped to ``[min_units, max_units]``;
  below the smallest key the bet is ``min_units``. If ``TC < wong_out_below`` we
  sit out: no bet, but the cards are still dealt (our seat's hand is dealt and
  played as a phantom hand so card consumption and the per-TC statistics are
  unaffected).

Statistics
----------
* ``ev_per_round``/``sd_per_round`` are over *all* observed rounds (sat-out
  rounds contribute 0). ``ci95_ev_per_round = ev +/- 1.96 sd / sqrt(rounds)``.
* ``roi`` = net / total initial wagers; ``total_wagered`` counts initial bets,
  ``total_action`` additionally counts double/split/insurance money.
* ``risk_of_ruin_analytic = exp(-2 * ev * B / sd^2)`` (diffusion approximation
  of the probability of ever losing bankroll ``B``; 1.0 if ``ev <= 0``).
* ``risk_of_ruin_empirical``: bankroll paths are built by bootstrapping whole
  shoes (shoes are independent because every shoe is a fresh shuffle, and
  resampling whole shoes keeps the within-shoe correlation of bet size and
  result). A path is ruined when the bankroll drops to ``<= 0`` at any
  round (the within-shoe minimum is tracked) within ``ror_horizon_rounds``
  rounds. It is therefore a finite-horizon ruin probability; ``None`` when
  fewer than 50 complete shoes were simulated.
* ``hourly_ev_units = ev * rounds_per_hour``, ``hourly_sd_units = sd * sqrt(rounds_per_hour)``.
* ``by_true_count``: per ``floor(TC)`` bin (clipped to -10..+10) the number of
  rounds, frequency, EV per unit initial bet (computed for every round, including
  phantom hands, so it is independent of the bet ramp) and its standard error.
* ``hands_per_second`` = rounds of our seat simulated per wall-clock second
  (including process start-up and JIT/cached-compile time).

Parallelism: ``workers`` processes (``spawn`` context) each simulate
``rounds / workers`` rounds with independent child seeds of the master seed,
results are merged in worker order, so a fixed ``seed`` + ``workers`` pair is
reproducible.
"""

from __future__ import annotations

import importlib.util
import logging
import math
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal, Optional

import numpy as np
from pydantic import BaseModel, Field, field_validator, model_validator

from bjradar.core.counting import SYSTEMS, TrueCountRounding, get_system
from bjradar.core.rules import DoubleRule, HoleCardRule, SurrenderRule, TableRules

from . import _kernel as K
from .strategy import ACTION_CODE, Action, compute_basic_strategy, hand_type_hard, hand_type_pair

log = logging.getLogger(__name__)

__all__ = [
    "SimConfig",
    "SimResult",
    "TrueCountRow",
    "RoundOutcome",
    "run_simulation",
    "compare_penetrations",
    "simulate_round",
    "numba_available",
    "ILLUSTRIOUS_18",
    "FAB_4",
]

ProgressCallback = Callable[[float], None]


# --------------------------------------------------------------------------- kernels
def _load_kernel(use_numba: bool):
    """Load ``_kernel.py`` as a pure-Python module or as a numba-compiled module."""
    name = "bjradar.sim._kernel_nb" if use_numba else "bjradar.sim._kernel_py"
    mod = sys.modules.get(name)
    if mod is not None:
        return mod
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name("_kernel.py"))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    mod._USE_NUMBA = use_numba  # type: ignore[attr-defined]
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
    except Exception:
        sys.modules.pop(name, None)
        raise
    return mod


def numba_available() -> bool:
    """Whether numba can be imported (and is not disabled via ``BJR_DISABLE_NUMBA=1``)."""
    if os.environ.get("BJR_DISABLE_NUMBA", "").strip() in ("1", "true", "yes"):
        return False
    try:
        import numba  # noqa: F401
    except Exception:
        return False
    return True


def _select_engine(engine: str) -> bool:
    if engine == "python":
        return False
    if engine == "numba":
        if not numba_available():
            raise RuntimeError("engine='numba' requested but numba is not installed (or BJR_DISABLE_NUMBA is set)")
        return True
    return numba_available()


# --------------------------------------------------------------------------- index plays
#: Illustrious 18 play indices (Hi-Lo, multi-deck S17): (hard total, upcard, index, action at/above, action below).
#: Insurance (the first Illustrious 18 entry) is controlled separately by ``insurance_at_tc``.
ILLUSTRIOUS_18: tuple[tuple[int, int, float, Action, Action], ...] = (
    (16, 10, 0, Action.S, Action.H),
    (15, 10, 4, Action.S, Action.H),
    (10, 10, 4, Action.D, Action.H),
    (12, 3, 2, Action.S, Action.H),
    (12, 2, 3, Action.S, Action.H),
    (11, 1, 1, Action.D, Action.H),
    (9, 2, 1, Action.D, Action.H),
    (10, 1, 4, Action.D, Action.H),
    (9, 7, 3, Action.D, Action.H),
    (16, 9, 5, Action.S, Action.H),
    (13, 2, -1, Action.S, Action.H),
    (12, 4, 0, Action.S, Action.H),
    (12, 5, -2, Action.S, Action.H),
    (12, 6, -1, Action.S, Action.H),
    (13, 3, -2, Action.S, Action.H),
)
#: Illustrious 18 pair splits: (pair value, upcard, index) - split tens at/above the index.
ILLUSTRIOUS_18_SPLITS: tuple[tuple[int, int, float], ...] = ((10, 5, 5), (10, 6, 4))
#: Fab 4 late-surrender indices (Hi-Lo): (hard total, upcard, index) - surrender at/above.
FAB_4: tuple[tuple[int, int, float], ...] = ((14, 10, 3), (15, 10, 0), (15, 9, 2), (15, 1, 1))


def _deviation_table(rules: TableRules) -> np.ndarray:
    """Index plays applicable to ``rules`` as a float array (see ``_kernel.DEV_*``).

    A play index is only used when the generated basic strategy for that cell is
    the index's "below" action, or its "above" action with a non-positive index
    (i.e. the index describes a departure from *this* rule set's basic strategy;
    e.g. the S17 index for 11 vs A is skipped in H17 games, where doubling is
    already basic strategy). Fab 4 is used only with late surrender.
    """
    bs = compute_basic_strategy(rules)
    rows: list[list[float]] = []
    for total, up, idx, above, below in ILLUSTRIOUS_18:
        rk = bs.ranking(hand_type_hard(total), up)
        basic = next(a for a in rk if a in (Action.H, Action.S, Action.D))
        if basic == below or (basic == above and idx <= 0):
            rows.append([0, total, up, idx, ACTION_CODE[above], ACTION_CODE[below]])
    if rules.max_split_hands >= 2:
        for card, up, idx in ILLUSTRIOUS_18_SPLITS:
            if bs.ranking(hand_type_pair(card, 1), up)[0] is not Action.P:
                rows.append([2, card, up, idx, ACTION_CODE[Action.P], ACTION_CODE[Action.S]])
    if rules.surrender is SurrenderRule.LATE:
        for total, up, idx in FAB_4:
            basic_r = bs.ranking(hand_type_hard(total), up)[0] is Action.R
            if not basic_r or idx <= 0:
                rows.append([1, total, up, idx, ACTION_CODE[Action.R], -1])
    if not rows:
        return np.zeros((0, 6), dtype=np.float64)
    return np.asarray(rows, dtype=np.float64)


# --------------------------------------------------------------------------- config / result
class SimConfig(BaseModel):
    """Monte-Carlo simulation configuration (units = betting units)."""

    rules: TableRules = Field(default_factory=TableRules)
    #: fraction of the shoe dealt before the cut card
    penetration: float = Field(0.75, gt=0.05, le=1.0)
    rounds: int = Field(1_000_000, ge=1, le=2_000_000_000)
    seed: Optional[int] = Field(None, ge=0)
    system: str = "hilo"
    #: floor(TC) -> bet in units; empty = flat betting at ``min_units``
    bet_ramp: dict[int, float] = Field(default_factory=dict)
    min_units: float = Field(1.0, gt=0)
    max_units: float = Field(12.0, gt=0)
    wong_out_below: Optional[float] = None
    use_deviations: bool = False
    insurance_at_tc: Optional[float] = None
    bankroll_units: float = Field(1000.0, gt=0)
    other_players: int = Field(0, ge=0, le=6)
    rounds_per_hour: float = Field(100.0, gt=0)
    workers: int = Field(1, ge=1, le=64)
    tc_rounding: TrueCountRounding = TrueCountRounding.FLOOR
    #: draw cards i.i.d. from an infinite deck (no counting); validation mode
    infinite_deck: bool = False
    #: ``auto`` = numba when available, else pure Python
    engine: Literal["auto", "numba", "python"] = "auto"
    ror_horizon_rounds: int = Field(500_000, ge=1)
    ror_paths: int = Field(2000, ge=10, le=100_000)
    curve_points: int = Field(500, ge=2, le=100_000)

    @field_validator("system")
    @classmethod
    def _known_system(cls, v: str) -> str:
        v = v.lower()
        if v not in SYSTEMS:
            raise ValueError(f"unknown counting system {v!r}; available: {sorted(SYSTEMS)}")
        return v

    @field_validator("bet_ramp")
    @classmethod
    def _positive_ramp(cls, v: dict[int, float]) -> dict[int, float]:
        for k, units in v.items():
            if units < 0:
                raise ValueError(f"bet_ramp[{k}] must be >= 0")
        return v

    @model_validator(mode="after")
    def _check(self) -> "SimConfig":
        if self.max_units < self.min_units:
            raise ValueError("max_units must be >= min_units")
        if self.use_deviations and self.system != "hilo":
            raise ValueError("use_deviations: the Illustrious 18 / Fab 4 indices are Hi-Lo indices (system must be 'hilo')")
        if self.rules.max_split_hands > K.MAX_HANDS:
            raise ValueError(f"max_split_hands > {K.MAX_HANDS} is not supported by the simulator")
        return self


class TrueCountRow(BaseModel):
    """One ``floor(TC)`` bin (``tc = -10`` / ``+10`` collect everything below / above)."""

    tc: int
    mean_tc: float
    rounds: int
    freq: float
    ev_per_unit: float
    se: float
    avg_bet_units: float
    net_units: float


class SimResult(BaseModel):
    rounds: int
    hands: int
    rounds_with_bet: int
    shoes: int
    total_wagered: float
    total_action: float
    net_units: float
    roi: float
    ev_per_round: float
    sd_per_round: float
    ci95_ev_per_round: tuple[float, float]
    avg_bet_units: float
    max_drawdown_units: float
    risk_of_ruin_analytic: float
    risk_of_ruin_empirical: Optional[float]
    ror_horizon_rounds: int
    bankroll_units: float
    hourly_ev_units: float
    hourly_sd_units: float
    by_true_count: list[TrueCountRow]
    bankroll_curve: list[float]
    bankroll_curve_rounds: list[int]
    insurance_taken: int
    elapsed_s: float
    hands_per_second: float
    workers: int
    engine: Literal["numba", "python"]
    seed: Optional[int]
    is_simulated: bool = True


# --------------------------------------------------------------------------- inputs
def _ramp_array(cfg: SimConfig) -> np.ndarray:
    ramp = np.full(2 * K.RAMP_OFFSET + 1, cfg.min_units, dtype=np.float64)
    if cfg.bet_ramp:
        keys = sorted(cfg.bet_ramp)
        for i, k in enumerate(range(-K.RAMP_OFFSET, K.RAMP_OFFSET + 1)):
            le = [kk for kk in keys if kk <= k]
            if le:
                ramp[i] = cfg.bet_ramp[le[-1]]
    return np.clip(ramp, cfg.min_units, cfg.max_units)


_ROUNDING_CODE = {
    TrueCountRounding.EXACT: 0,
    TrueCountRounding.TRUNCATE: 1,
    TrueCountRounding.FLOOR: 2,
    TrueCountRounding.NEAREST: 3,
    TrueCountRounding.HALF: 4,
}


def _params(cfg: SimConfig, *, n_cards: Optional[int] = None) -> np.ndarray:
    r = cfg.rules
    sysm = get_system(cfg.system)
    p = np.zeros(K.N_PARAMS, dtype=np.float64)
    total = r.decks * 52
    p[K.P_DECKS] = r.decks
    p[K.P_H17] = 1.0 if r.dealer_hits_soft17 else 0.0
    p[K.P_BJPAY] = r.blackjack_payout
    p[K.P_DAS] = 1.0 if r.double_after_split else 0.0
    p[K.P_MAXSPLIT] = r.max_split_hands
    p[K.P_RSA] = 1.0 if r.resplit_aces else 0.0
    p[K.P_HSA] = 1.0 if r.hit_split_aces else 0.0
    p[K.P_SURR] = {SurrenderRule.NONE: 0, SurrenderRule.LATE: 1, SurrenderRule.EARLY: 2}[r.surrender]
    p[K.P_HOLE] = {HoleCardRule.PEEK: 0, HoleCardRule.ENHC: 1, HoleCardRule.ENHC_OBO: 2}[r.hole_card]
    p[K.P_INS_OFFERED] = 1.0 if r.insurance_offered else 0.0
    p[K.P_DBL] = {DoubleRule.ANY_TWO: 0, DoubleRule.NINE_TO_ELEVEN: 1, DoubleRule.TEN_ELEVEN: 2}[r.double_on]
    p[K.P_USE_DEV] = 1.0 if cfg.use_deviations else 0.0
    p[K.P_INS_TC] = cfg.insurance_at_tc if cfg.insurance_at_tc is not None else 1e9
    p[K.P_WONG] = cfg.wong_out_below if cfg.wong_out_below is not None else -1e9
    p[K.P_OTHERS] = cfg.other_players
    p[K.P_CUT] = max(2, min(total, int(round(cfg.penetration * total))))
    p[K.P_INFINITE] = 1.0 if cfg.infinite_deck else 0.0
    p[K.P_IRC] = sysm.initial_running_count(r.decks)
    p[K.P_FDS] = sysm.full_deck_sum()
    p[K.P_BALANCED] = 1.0 if sysm.balanced else 0.0
    p[K.P_MINU] = cfg.min_units
    p[K.P_MAXU] = cfg.max_units
    p[K.P_ROUND] = _ROUNDING_CODE[TrueCountRounding(cfg.tc_rounding)]
    p[K.P_NCARDS] = total if n_cards is None else n_cards
    p[K.P_CURVE_EVERY] = 0
    return p


def _tags(system: str) -> np.ndarray:
    s = get_system(system)
    t = np.zeros(11, dtype=np.float64)
    for i in range(1, 11):
        t[i] = s.tags[i]
    return t


@dataclass
class _Inputs:
    params: np.ndarray
    rank: np.ndarray
    devs: np.ndarray
    tags: np.ndarray
    ramp: np.ndarray


def _inputs(cfg: SimConfig) -> _Inputs:
    bs = compute_basic_strategy(cfg.rules)
    return _Inputs(
        params=_params(cfg),
        rank=bs.kernel_ranking_table(),
        devs=_deviation_table(cfg.rules) if cfg.use_deviations else np.zeros((0, 6), dtype=np.float64),
        tags=_tags(cfg.system),
        ramp=_ramp_array(cfg),
    )


_DECK = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 10, 10, 10] * 4, dtype=np.int8)
_RANK_VALUES = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 10, 10, 10], dtype=np.int8)
#: extra cards appended to every shoe so a round in progress can always complete
_EXTENSION_CARDS = 52


def _make_shoes(rng: np.random.Generator, decks: int, count: int, infinite: bool) -> np.ndarray:
    n = decks * 52
    if infinite:
        return _RANK_VALUES[rng.integers(0, 13, size=(count, n + _EXTENSION_CARDS))]
    main = np.tile(np.tile(_DECK, decks), (count, 1))
    rng.permuted(main, axis=1, out=main)
    ext = np.tile(_DECK, (count, 1))
    rng.permuted(ext, axis=1, out=ext)
    return np.ascontiguousarray(np.concatenate([main, ext], axis=1))


# --------------------------------------------------------------------------- worker
_PROGRESS: Any = None


def _init_worker(progress: Any) -> None:  # pragma: no cover - runs in child processes
    global _PROGRESS
    _PROGRESS = progress


def _run_worker(
    cfg_json: str,
    seed_seq: np.random.SeedSequence,
    rounds: int,
    index: int,
    use_numba: bool,
    progress_cb: Optional[Callable[[int], None]] = None,
) -> dict:
    cfg = SimConfig.model_validate_json(cfg_json)
    kern = _load_kernel(use_numba)
    inp = _inputs(cfg)
    params = inp.params.copy()
    curve_points = cfg.curve_points
    curve_every = max(1, rounds // curve_points)
    params[K.P_CURVE_EVERY] = curve_every
    curve = np.zeros(rounds // curve_every + 2, dtype=np.float64)
    curve_n = np.zeros(1, dtype=np.int64)
    acc = np.zeros(K.N_ACC, dtype=np.float64)
    tc_stats = np.zeros((K.TC_BINS, K.TC_COLS), dtype=np.float64)
    rng = np.random.default_rng(seed_seq)
    decks = cfg.rules.decks
    cut = params[K.P_CUT]
    est_rps = max(1.0, cut / (5.4 * (1 + cfg.other_players) + 2.6))  # rounds per shoe estimate
    shoe_parts: list[np.ndarray] = []
    # compile / warm up outside the timed loop
    warm = _make_shoes(np.random.default_rng(0), decks, 1, cfg.infinite_deck)
    kern.play_shoes(warm, params, inp.rank, inp.devs, inp.tags, inp.ramp, np.zeros(K.N_ACC), np.zeros((K.TC_BINS, K.TC_COLS)),
                    np.zeros(1), np.zeros(1, dtype=np.int64), np.zeros((1, 3)), 0)
    done = 0
    t0 = time.perf_counter()
    while done < rounds:
        remaining = rounds - done
        count = int(min(512, max(1, math.ceil(remaining / est_rps * 1.05) + 1)))
        shoes = _make_shoes(rng, decks, count, cfg.infinite_deck)
        rec = np.zeros((count, 3), dtype=np.float64)
        played, rows, completed = kern.play_shoes(
            shoes, params, inp.rank, inp.devs, inp.tags, inp.ramp, acc, tc_stats, curve, curve_n, rec, remaining
        )
        done += int(played)
        if completed:
            shoe_parts.append(rec[: int(completed)].copy())
            est_rps = max(1.0, float(np.mean(rec[: int(completed), 2])))
        if _PROGRESS is not None:
            _PROGRESS[index] = done
        if progress_cb is not None:
            progress_cb(done)
    elapsed = time.perf_counter() - t0
    shoe_rec = np.concatenate(shoe_parts) if shoe_parts else np.zeros((0, 3))
    return {
        "acc": acc,
        "tc_stats": tc_stats,
        "curve": curve[: int(curve_n[0])].copy(),
        "curve_every": curve_every,
        "shoe_rec": shoe_rec,
        "elapsed": elapsed,
        "rounds": done,
    }


# --------------------------------------------------------------------------- merge
def _empirical_ror(shoe_rec: np.ndarray, bankroll: float, horizon: int, paths: int, seed: Optional[int]) -> Optional[float]:
    n = shoe_rec.shape[0]
    if n < 50:
        return None
    nets = shoe_rec[:, 0]
    mins = shoe_rec[:, 1]
    mean_rounds = float(np.mean(shoe_rec[:, 2]))
    if mean_rounds <= 0:
        return None
    steps = int(math.ceil(horizon / mean_rounds))
    rng = np.random.default_rng(np.random.SeedSequence(seed if seed is not None else None).spawn(1)[0])
    cum = np.zeros(paths)
    alive = np.ones(paths, dtype=bool)
    chunk = 256
    done = 0
    while done < steps and alive.any():
        m = min(chunk, steps - done)
        idx = rng.integers(0, n, size=(int(alive.sum()), m))
        sel_net = nets[idx]
        start = cum[alive][:, None] + np.cumsum(sel_net, axis=1) - sel_net
        lowest = start + mins[idx]
        ruined = (lowest <= -bankroll).any(axis=1)
        new_cum = cum[alive] + sel_net.sum(axis=1)
        alive_idx = np.flatnonzero(alive)
        cum[alive_idx] = new_cum
        alive[alive_idx[ruined]] = False
        done += m
    return float(1.0 - alive.mean())


def _merge(cfg: SimConfig, parts: list[dict], elapsed: float, use_numba: bool) -> SimResult:
    acc = np.zeros(K.N_ACC)
    tc_stats = np.zeros((K.TC_BINS, K.TC_COLS))
    curve: list[float] = []
    curve_rounds: list[int] = []
    offset = 0.0
    round_offset = 0
    peak = 0.0
    max_dd = 0.0
    shoe_recs = []
    for part in parts:
        a = part["acc"]
        for k in (K.A_ROUNDS, K.A_NET, K.A_NET2, K.A_INIT, K.A_ACTION, K.A_HANDS, K.A_BET_ROUNDS, K.A_SHOES, K.A_INS):
            acc[k] += a[k]
        tc_stats += part["tc_stats"]
        # exact drawdown of the concatenated path
        max_dd = max(max_dd, a[K.A_MAXDD], peak - (offset + a[K.A_MINPRE]))
        peak = max(peak, offset + a[K.A_MAXPRE])
        every = part["curve_every"]
        for j, v in enumerate(part["curve"]):
            curve.append(offset + float(v))
            curve_rounds.append(round_offset + (j + 1) * every)
        offset += a[K.A_CUM]
        round_offset += part["rounds"]
        shoe_recs.append(part["shoe_rec"])
    rounds = int(acc[K.A_ROUNDS])
    net = float(acc[K.A_NET])
    ev = net / rounds
    var = max(acc[K.A_NET2] / rounds - ev * ev, 0.0) * (rounds / max(rounds - 1, 1))
    sd = math.sqrt(var)
    half = 1.96 * sd / math.sqrt(rounds)
    init = float(acc[K.A_INIT])
    B = cfg.bankroll_units
    ror_a = 1.0 if ev <= 0 else (0.0 if var <= 0 else min(1.0, math.exp(-2.0 * ev * B / var)))
    shoe_rec = np.concatenate(shoe_recs) if shoe_recs else np.zeros((0, 3))
    ror_e = _empirical_ror(shoe_rec, B, cfg.ror_horizon_rounds, cfg.ror_paths, cfg.seed)
    # downsample the curve
    if curve and (not curve_rounds or curve_rounds[-1] != rounds):
        curve.append(offset)
        curve_rounds.append(rounds)
    if len(curve) > cfg.curve_points:
        idx = np.unique(np.linspace(0, len(curve) - 1, cfg.curve_points).round().astype(int))
        curve = [curve[i] for i in idx]
        curve_rounds = [curve_rounds[i] for i in idx]
    rows: list[TrueCountRow] = []
    for b in range(K.TC_BINS):
        n = tc_stats[b, 0]
        if n <= 0:
            continue
        mean = tc_stats[b, 1] / n
        v = max(tc_stats[b, 2] / n - mean * mean, 0.0)
        se = math.sqrt(v / n) if n > 1 else float("inf")
        rows.append(
            TrueCountRow(
                tc=b - K.TC_OFFSET,
                mean_tc=float(tc_stats[b, 5] / n),
                rounds=int(n),
                freq=float(n / rounds),
                ev_per_unit=float(mean),
                se=float(se) if math.isfinite(se) else 1.0,
                avg_bet_units=float(tc_stats[b, 4] / n),
                net_units=float(tc_stats[b, 3]),
            )
        )
    return SimResult(
        rounds=rounds,
        hands=int(acc[K.A_HANDS]),
        rounds_with_bet=int(acc[K.A_BET_ROUNDS]),
        shoes=int(acc[K.A_SHOES]),
        total_wagered=init,
        total_action=float(acc[K.A_ACTION]),
        net_units=net,
        roi=net / init if init > 0 else 0.0,
        ev_per_round=ev,
        sd_per_round=sd,
        ci95_ev_per_round=(ev - half, ev + half),
        avg_bet_units=init / max(acc[K.A_BET_ROUNDS], 1.0),
        max_drawdown_units=float(max_dd),
        risk_of_ruin_analytic=ror_a,
        risk_of_ruin_empirical=ror_e,
        ror_horizon_rounds=cfg.ror_horizon_rounds,
        bankroll_units=B,
        hourly_ev_units=ev * cfg.rounds_per_hour,
        hourly_sd_units=sd * math.sqrt(cfg.rounds_per_hour),
        by_true_count=rows,
        bankroll_curve=[float(x) for x in curve],
        bankroll_curve_rounds=[int(x) for x in curve_rounds],
        insurance_taken=int(acc[K.A_INS]),
        elapsed_s=elapsed,
        hands_per_second=rounds / elapsed if elapsed > 0 else 0.0,
        workers=cfg.workers,
        engine="numba" if use_numba else "python",
        seed=cfg.seed,
    )


# --------------------------------------------------------------------------- public API
def run_simulation(cfg: SimConfig, progress_cb: Optional[ProgressCallback] = None) -> SimResult:
    """Run the Monte-Carlo simulation described by ``cfg``.

    ``progress_cb`` (optional) receives the completed fraction in ``[0, 1]``.
    With ``workers > 1`` the work is spread over ``spawn``-ed processes.
    """
    use_numba = _select_engine(cfg.engine)
    t0 = time.perf_counter()
    master = np.random.SeedSequence(cfg.seed)
    workers = max(1, min(cfg.workers, cfg.rounds))
    seeds = master.spawn(workers)
    base, extra = divmod(cfg.rounds, workers)
    shares = [base + (1 if i < extra else 0) for i in range(workers)]
    cfg_json = cfg.model_dump_json()
    total = cfg.rounds

    if workers == 1:
        cb = (lambda done: progress_cb(done / total)) if progress_cb else None
        parts = [_run_worker(cfg_json, seeds[0], shares[0], 0, use_numba, cb)]
    else:
        ctx = mp.get_context("spawn")
        progress = ctx.Array("q", workers, lock=False)
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx, initializer=_init_worker, initargs=(progress,)) as ex:
            futs = [ex.submit(_run_worker, cfg_json, seeds[i], shares[i], i, use_numba) for i in range(workers)]
            pending = set(futs)
            while pending:
                _, pending = wait(pending, timeout=0.25, return_when=FIRST_COMPLETED)
                if progress_cb is not None:
                    progress_cb(min(1.0, sum(progress[:]) / total))
            parts = [f.result() for f in futs]
    if progress_cb is not None:
        progress_cb(1.0)
    elapsed = time.perf_counter() - t0
    return _merge(cfg, parts, elapsed, use_numba)


def compare_penetrations(
    cfg: SimConfig, penetrations: list[float], progress_cb: Optional[ProgressCallback] = None
) -> list[dict]:
    """Run ``cfg`` once per penetration (same seed) -> ``[{penetration, result}]``."""
    if not penetrations:
        raise ValueError("penetrations must not be empty")
    out: list[dict] = []
    n = len(penetrations)
    for i, pen in enumerate(penetrations):
        sub = cfg.model_copy(update={"penetration": float(pen)})
        SimConfig.model_validate(sub.model_dump())  # validate the new penetration
        cb = (lambda f, i=i: progress_cb((i + f) / n)) if progress_cb else None
        out.append({"penetration": float(pen), "result": run_simulation(sub, cb)})
    return out


# --------------------------------------------------------------------------- single rounds
@dataclass
class RoundOutcome:
    """Result of :func:`simulate_round` (units of the initial bet)."""

    net: float
    action: float
    cards_used: int
    running_count: float
    dealer_total: int  # 22 = bust, 0 = dealer did not play
    dealer_blackjack: bool
    player_blackjack: bool
    insurance: float
    early_surrender: bool
    hands: list[dict] = field(default_factory=list)


def simulate_round(
    rules: TableRules,
    cards: list[int],
    *,
    other_players: int = 0,
    use_deviations: bool = False,
    insurance_at_tc: Optional[float] = None,
    running_count: float = 0.0,
    cards_remaining: Optional[int] = None,
    system: str = "hilo",
    engine: Literal["auto", "numba", "python"] = "python",
) -> RoundOutcome:
    """Play one round from a fixed card order (rigged shoe) with the simulator kernel.

    ``cards`` are value indices (ace = 1) in dealing order: first card of each
    seat (ours first), dealer upcard, second card of each seat, the hole card
    (PEEK games only), then every drawn card in play order (our hands, other
    seats, dealer; ENHC dealers draw their second card after the players).
    ``running_count``/``cards_remaining`` set the count before the round (for
    insurance and index plays). Raises ``ValueError`` if the sequence runs out.
    """
    cfg = SimConfig(
        rules=rules,
        other_players=other_players,
        use_deviations=use_deviations,
        insurance_at_tc=insurance_at_tc,
        system=system,
        engine=engine,
        rounds=1,
    )
    use_numba = _select_engine(engine)
    kern = _load_kernel(use_numba)
    inp = _inputs(cfg)
    n_cards = cards_remaining if cards_remaining is not None else rules.decks * 52
    params = _params(cfg, n_cards=n_cards)
    arr = np.asarray(cards, dtype=np.int8)
    if arr.ndim != 1 or arr.size == 0 or arr.min() < 1 or arr.max() > 10:
        raise ValueError("cards must be a non-empty list of value indices 1..10")
    out = np.zeros(K.O_SIZE, dtype=np.float64)
    used, net, action, nh, rc, wraps = kern.run_single_round(arr, params, inp.rank, inp.devs, inp.tags, float(running_count), out)
    if wraps > 0:
        raise ValueError("card sequence exhausted before the round completed")
    hands = []
    for h in range(int(out[K.O_NHANDS])):
        base = K.O_HAND0 + 4 * h
        state = {K.HS_LIVE: "live", K.HS_BUST: "bust", K.HS_SURR: "surrendered"}[int(out[base + 2])]
        hands.append({"total": int(out[base]), "bet": float(out[base + 1]), "state": state, "cards": int(out[base + 3])})
    return RoundOutcome(
        net=float(net),
        action=float(action),
        cards_used=int(used),
        running_count=float(rc),
        dealer_total=int(out[K.O_DEALER_TOTAL]),
        dealer_blackjack=bool(out[K.O_DEALER_BJ]),
        player_blackjack=bool(out[K.O_PLAYER_BJ]),
        insurance=float(out[K.O_INSURANCE]),
        early_surrender=bool(out[K.O_EARLY_SURR]),
        hands=hands,
    )
