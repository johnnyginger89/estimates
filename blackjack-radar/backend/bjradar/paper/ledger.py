"""Paper-betting ledger: *hypothetical* wagers only - nothing is ever placed.

When paper mode is on and a table's :class:`~bjradar.betting.strategy.WagerSuggestion`
is positive at the start of a round, a paper bet of that amount is recorded
together with its expected value (``amount x estimated advantage``) and the
remaining shoe composition at that moment (known exactly: suggestions require a
``valid`` count).

Settlement (at the end of the round) does **not** use the cards dealt at the
table - we do not know which seat a hypothetical player would have occupied.
Instead one round is *simulated* with :func:`bjradar.sim.engine.simulate_round`
(basic strategy for the table's rules) from a random permutation of that
remaining composition. The result is labelled ``outcome_basis =
"simulated outcome"``; other players' cards are not modelled.

Summary statistics (:meth:`PaperLedger.summary`): bankroll, net, ROI, total EV vs
realised, standard deviation per bet, maximum drawdown, risk of ruin (diffusion
approximation with the model EV and the observed SD) and 95 % confidence
intervals of the realised mean (both use the model SD below 30 settled bets,
see ``risk_of_ruin_basis`` / ``ci_basis``).
"""

from __future__ import annotations

import math
import random
import time
import uuid
from datetime import datetime
from typing import Callable, Literal, Optional

from pydantic import BaseModel, Field

from bjradar.betting.strategy import BLACKJACK_VARIANCE, risk_of_ruin
from bjradar.core.cards import RANK_TO_INDEX
from bjradar.core.rules import TableRules
from bjradar.sim.engine import simulate_round

__all__ = ["PaperBet", "PaperLedger", "OUTCOME_BASIS"]

OUTCOME_BASIS = "simulated outcome"


class PaperBet(BaseModel):
    id: str
    ts: float
    table_id: str
    table_name: str
    round_id: str
    amount: float
    units: float
    true_count: Optional[float]
    advantage: float
    expected_value: float
    status: Literal["open", "settled", "void"] = "open"
    outcome_net: Optional[float] = None
    settled_ts: Optional[float] = None
    outcome_basis: str = OUTCOME_BASIS
    is_simulated: bool = False
    is_hypothetical: bool = True
    detail: dict = Field(default_factory=dict)

    def to_row(self) -> dict:
        d = self.model_dump()
        d.pop("is_hypothetical", None)
        return d


def composition_cards(composition: dict[str, int]) -> list[int]:
    """Value indices (ace = 1) for a ``{rank: count}`` composition."""
    cards: list[int] = []
    for rank, n in composition.items():
        cards.extend([RANK_TO_INDEX[rank]] * max(int(n), 0))
    return cards


class PaperLedger:
    """In-memory ledger (persisted by the monitor through ``on_change``)."""

    def __init__(
        self,
        bankroll: float = 10_000.0,
        *,
        enabled: bool = False,
        seed: Optional[int] = None,
        on_change: Optional[Callable[[PaperBet], None]] = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.bankroll_start = float(bankroll)
        self.enabled = enabled
        self.rng = random.Random(seed)
        self.on_change = on_change
        self.clock = clock
        self.bets: list[PaperBet] = []
        self._open: dict[str, PaperBet] = {}
        self.session_start = clock()
        #: incremented on every change (consumers cache derived figures against it)
        self.revision = 0

    # ------------------------------------------------------------------ lifecycle
    def set_enabled(self, enabled: bool) -> None:
        if enabled and not self.enabled:
            self.session_start = self.clock()
        self.enabled = enabled

    def reset(self, bankroll: Optional[float] = None) -> None:
        self.revision += 1
        self.bets.clear()
        self._open.clear()
        if bankroll is not None:
            self.bankroll_start = float(bankroll)
        self.session_start = self.clock()

    def load(self, rows: list[dict]) -> list[PaperBet]:
        """Restore persisted bets. Open bets from a previous run are voided; the voided bets are
        returned so that the caller can persist the change (``on_change`` is usually not wired yet
        at load time, so without that the database would keep them ``open`` forever)."""
        self.revision += 1
        self.bets = []
        self._open.clear()
        voided: list[PaperBet] = []
        for r in sorted(rows, key=lambda x: x["ts"]):
            bet = PaperBet(**{k: v for k, v in r.items() if k in PaperBet.model_fields})
            if bet.status == "open":
                bet.status = "void"
                bet.settled_ts = bet.settled_ts or self.clock()
                bet.detail = {**bet.detail, "void_reason": "monitor restarted before settlement"}
                self._changed(bet)
                voided.append(bet)
            self.bets.append(bet)
        return voided

    def _changed(self, bet: PaperBet) -> None:
        self.revision += 1
        if self.on_change is not None:
            self.on_change(bet)

    # ------------------------------------------------------------------ bets
    def open_bet(
        self,
        *,
        table_id: str,
        table_name: str,
        round_id: str,
        amount: float,
        units: float,
        advantage: float,
        true_count: Optional[float],
        composition: Optional[dict[str, int]],
        rules: TableRules,
        is_simulated: bool,
    ) -> Optional[PaperBet]:
        """Record a hypothetical wager at the start of ``round_id`` (paper mode only)."""
        if not self.enabled or amount <= 0 or not composition:
            return None
        prev = self._open.pop(table_id, None)
        if prev is not None:  # round end never arrived: settle the previous bet now
            self._settle(prev, rules)
        bet = PaperBet(
            id=uuid.uuid4().hex[:16],
            ts=self.clock(),
            table_id=table_id,
            table_name=table_name,
            round_id=round_id,
            amount=float(amount),
            units=float(units),
            true_count=true_count,
            advantage=float(advantage),
            expected_value=float(amount) * float(advantage),
            is_simulated=is_simulated,
            detail={"composition": dict(composition), "rules": rules.model_dump(mode="json"), "rules_label": rules.short_label()},
        )
        self._open[table_id] = bet
        self.bets.append(bet)
        self._changed(bet)
        return bet

    def settle(self, table_id: str, round_id: Optional[str] = None) -> Optional[PaperBet]:
        """Settle the open bet of ``table_id`` (at its round end) with a simulated round."""
        bet = self._open.get(table_id)
        if bet is None or (round_id is not None and bet.round_id != round_id):
            return None
        self._open.pop(table_id, None)
        rules = TableRules(**bet.detail["rules"])
        return self._settle(bet, rules)

    def void(self, table_id: str, reason: str) -> Optional[PaperBet]:
        bet = self._open.pop(table_id, None)
        if bet is None:
            return None
        bet.status = "void"
        bet.settled_ts = self.clock()
        bet.detail = {**bet.detail, "void_reason": reason}
        self._changed(bet)
        return bet

    def _settle(self, bet: PaperBet, rules: TableRules) -> PaperBet:
        cards = composition_cards(bet.detail.get("composition") or {})
        self.rng.shuffle(cards)
        try:
            out = simulate_round(rules, cards, engine="python")
        except ValueError as exc:  # composition too small to complete a round
            bet.status = "void"
            bet.settled_ts = self.clock()
            bet.detail = {**bet.detail, "void_reason": f"cannot simulate: {exc}"}
            self._changed(bet)
            return bet
        bet.outcome_net = round(out.net * bet.amount, 2)
        bet.status = "settled"
        bet.settled_ts = self.clock()
        bet.detail = {
            **bet.detail,
            "simulated_net_units": out.net,
            "simulated_hands": out.hands,
            "dealer_total": out.dealer_total,
            "dealer_blackjack": out.dealer_blackjack,
            "player_blackjack": out.player_blackjack,
            "note": "simulated outcome from the remaining composition; other players' cards not modelled",
        }
        self._changed(bet)
        return bet

    # ------------------------------------------------------------------ stats
    def settled(self) -> list[PaperBet]:
        return [b for b in self.bets if b.status == "settled"]

    def _net_since(self, since: float) -> float:
        return sum(b.outcome_net or 0.0 for b in self.bets if b.status == "settled" and (b.settled_ts or 0) >= since)

    @property
    def session_pnl(self) -> float:
        return self._net_since(self.session_start)

    @property
    def daily_pnl(self) -> float:
        now = datetime.fromtimestamp(self.clock())
        midnight = now.replace(hour=0, minute=0, second=0, microsecond=0).timestamp()
        return self._net_since(midnight)

    def summary(self) -> dict:
        s = self.settled()
        n = len(s)
        nets = [b.outcome_net or 0.0 for b in s]
        wagered = sum(b.amount for b in s)
        net = sum(nets)
        ev_total = sum(b.expected_value for b in s)
        mean = net / n if n else 0.0
        sd = math.sqrt(sum((x - mean) ** 2 for x in nets) / (n - 1)) if n > 1 else 0.0
        avg_amount = wagered / n if n else 0.0
        sd_model = math.sqrt(BLACKJACK_VARIANCE) * avg_amount
        sd_used = sd if n >= 30 else sd_model
        peak = trough_dd = cum = 0.0
        for x in nets:
            cum += x
            peak = max(peak, cum)
            trough_dd = max(trough_dd, peak - cum)
        bankroll = self.bankroll_start + net
        ev_per_bet = ev_total / n if n else 0.0
        # same SD basis as the risk of ruin: with < 30 settled bets the observed SD is unreliable
        # (e.g. two identical outcomes give SD 0 and a zero-width "95 % CI"), so the model SD is used
        half = 1.96 * sd_used / math.sqrt(n) if n >= 1 and sd_used > 0 else None
        return {
            "is_hypothetical": True,
            "outcome_basis": OUTCOME_BASIS,
            "enabled": self.enabled,
            "bankroll_start": self.bankroll_start,
            "bankroll": bankroll,
            "bets": n,
            "open_bets": len(self._open),
            "void_bets": sum(1 for b in self.bets if b.status == "void"),
            "total_wagered": wagered,
            "net": net,
            "roi": net / wagered if wagered else 0.0,
            "ev_total": ev_total,
            "realised_minus_ev": net - ev_total,
            "mean_net_per_bet": mean,
            "sd_per_bet": sd,
            "sd_total": sd * math.sqrt(n) if n else 0.0,
            "ci95_mean_net_per_bet": [mean - half, mean + half] if half is not None else None,
            "ci95_net_total": [n * (mean - half), n * (mean + half)] if half is not None else None,
            "ci_basis": "normal approximation, "
            + ("observed SD" if n >= 30 else "model SD (sqrt(1.3) x average bet; < 30 settled bets)"),
            "max_drawdown": trough_dd,
            "risk_of_ruin": risk_of_ruin(ev_per_bet, sd_used, bankroll) if n else None,
            "risk_of_ruin_basis": "diffusion approximation: model EV per bet, "
            + ("observed SD" if n >= 30 else "model SD (sqrt(1.3) x average bet; < 30 settled bets)"),
            "session_pnl": self.session_pnl,
            "daily_pnl": self.daily_pnl,
        }

    def list(self, limit: Optional[int] = None) -> list[dict]:
        items = list(reversed(self.bets))
        if limit is not None:
            items = items[:limit]
        return [b.model_dump() for b in items]
