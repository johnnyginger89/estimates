"""Computation of the API ``TableRow`` (count + advantage + hypothetical wager + condition)."""

from __future__ import annotations

from typing import Optional

from bjradar.betting.strategy import BettingConfig, WagerSuggestion, suggest_wager
from bjradar.core.events import EventSource
from bjradar.core.rules import ShuffleMethod, TableRules
from bjradar.core.shoe import CountSnapshot, ShoeTracker
from bjradar.ev.advantage import AdvantageEstimate, estimate_advantage

from ..providers.base import TableDescriptor

__all__ = [
    "shuffle_method_blocker", "derive_shoe_status", "condition_reason", "evaluate_table", "REPLAY_BLOCKER",
    "UNCALIBRATED_BLOCKER", "is_replay",
]

#: blocker of every table whose data comes from a replayed recording (rules 6 / 7: never live)
REPLAY_BLOCKER = "Replayed recording - historical data, not a live table"
#: blocker of every table read with an uncalibrated recognition profile
UNCALIBRATED_BLOCKER = (
    "UNCALIBRATED profile: card recognition for this game has not been validated on real recordings "
    "(no advantage, no recommendation, no alerts)"
)


def is_replay(desc: TableDescriptor) -> bool:
    """Whether the table's data is a replay of a recorded session (never live data)."""
    return desc.source == EventSource.REPLAY


def shuffle_method_blocker(rules: TableRules, tracker: ShoeTracker) -> Optional[str]:
    """Extra recommendation blocker for tables whose shuffle method is not known.

    A table whose rules say ``shuffle_method=unknown`` might be reshuffled after
    every round (the tracker detects that after a few short shoes). Until a
    confirmed shoe with at least two rounds has been observed, counting is not
    known to be meaningful, so no recommendation is made.
    """
    if rules.shuffle_method is not ShuffleMethod.UNKNOWN:
        return None
    for s in tracker.shoes:
        if s.confirmed_start and s.rounds >= 2:
            return None
    return "Shuffle method not confirmed: waiting to observe a multi-round shoe (it may be reshuffled every round)"


def derive_shoe_status(snap: CountSnapshot, desc: TableDescriptor) -> str:
    if desc.shoe_status:
        return desc.shoe_status
    if snap.status.value == "unsupported":
        return "unsupported"
    if snap.phase == "shuffling":
        return "shuffling"
    if snap.cut_card_seen:
        return "cut_card"
    if snap.rounds_in_shoe == 0:
        return "new"
    return "in_progress"


def _pct(x: float) -> str:
    return f"{x * 100:+.2f}%"


def condition_reason(est: AdvantageEstimate) -> str:
    if est.classification == "grey":
        return "; ".join(est.blockers) or "Data not trustworthy"
    tc = est.true_count
    tc_s = f"TC {tc:+.1f}" if tc is not None else "TC n/a"
    if est.classification == "green":
        return f"Estimated advantage {_pct(est.mean)} (95% {_pct(est.lo)}..{_pct(est.hi)}) at {tc_s}"
    if est.classification == "yellow":
        if est.lo <= 0:
            return f"Advantage {_pct(est.mean)} at {tc_s} but not positive with 95% confidence (lower bound {_pct(est.lo)})"
        return f"Advantage {_pct(est.mean)} at {tc_s}; count confidence {est.confidence:.2f} below the required level"
    be = f" (break-even about TC {est.break_even_tc:+.1f})" if est.break_even_tc is not None else " (never favourable under these rules)"
    return f"House edge: estimated {_pct(est.mean)} at {tc_s}{be}"


def evaluate_table(
    desc: TableDescriptor,
    tracker: ShoeTracker,
    snap: CountSnapshot,
    *,
    stale: bool,
    connected: bool,
    betting: BettingConfig,
    session_pnl: float = 0.0,
    daily_pnl: float = 0.0,
    extra_blockers: Optional[list[str]] = None,
    bankroll: Optional[float] = None,
) -> tuple[AdvantageEstimate, WagerSuggestion]:
    """Advantage estimate + hypothetical wager for one table (rule 5: grey -> no wager).

    ``bankroll`` overrides ``betting.bankroll`` (e.g. the current paper bankroll).
    A replayed recording is always grey: historical data never yields a wager
    or an opportunity alert.
    """
    rules = desc.rules
    est = estimate_advantage(snap, rules, stale=stale, connected=connected, min_confidence=betting.min_confidence)
    blockers = list(extra_blockers or [])
    if is_replay(desc):
        blockers.insert(0, REPLAY_BLOCKER)
    if desc.uncalibrated:
        blockers.insert(0, UNCALIBRATED_BLOCKER)
    sm = shuffle_method_blocker(rules, tracker)
    if sm:
        blockers.append(sm)
    if blockers:
        est = est.model_copy(
            update={
                "classification": "grey",
                "recommendable": False,
                "blockers": [*est.blockers, *blockers],
                "reasons": [*blockers, *est.reasons],
            }
        )
    wager = suggest_wager(
        betting,
        est,
        true_count=snap.true_count,
        confidence=snap.confidence,
        table_min=desc.min_bet,
        table_max=desc.max_bet,
        session_pnl=session_pnl,
        daily_pnl=daily_pnl,
        bankroll=bankroll,
    )
    return est, wager
