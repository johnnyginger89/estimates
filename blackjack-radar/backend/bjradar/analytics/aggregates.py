"""Historical per-table aggregates and a "worth studying?" verdict.

Inputs are plain rows (as stored by :mod:`bjradar.storage`): shoe records,
history points (``round_end`` / ``new_shoe`` / ``reconciled``), card-slot
counts and paper bets. Everything is computed from observations - nothing is
assumed about a table that was not seen.

Definitions
-----------
* ``avg_penetration_pct``: mean penetration of *completed* shoes whose start was
  confirmed (so the whole shoe was observed).
* ``tc_histogram``: ``floor(true_count_raw)`` of ``round_end`` points with a
  ``valid`` count, clipped to -6..+8.
* ``freq_tc_positive``: share of those points with ``TC > 0``;
  ``freq_positive_advantage``: share with a modelled advantage ``> 0`` (the
  advantage model evaluated at the point's true count).
* ``observed_hours``: sum of gaps between consecutive points that are shorter
  than 10 minutes (longer gaps = not monitored). ``hands_per_hour`` =
  rounds / observed hours, ``shuffles_per_hour`` = confirmed new shoes / observed hours.
* ``recognition_accuracy_proxy`` = (counted - flagged) / (counted + missed): the
  share of exposed cards read with full confidence. It is a proxy - a confidently
  *wrong* read cannot be detected without ground truth.

Verdict (``insufficient_data`` / ``unfavourable`` / ``worth_studying``):

* ``unfavourable`` if counting is unsupported (CSM / reshuffle every round), or
  - with enough data - penetration < 60 %, positive-advantage frequency < 5 %,
  break-even true count > +3, or recognition proxy < 97 %;
* ``insufficient_data`` if fewer than 300 valid rounds or 3 complete shoes, or
  if the table's rules are not confirmed or its shuffle method is unknown (the
  EV model would describe rules that were never verified: no positive verdict);
* ``worth_studying`` otherwise (positive-advantage states >= 5 % of rounds with
  adequate penetration and recognition). It is a research hint, not a promise
  of profit.
"""

from __future__ import annotations

import math
from typing import Any, Iterable, Optional

from bjradar.core.rules import ShuffleMethod, TableRules
from bjradar.ev.advantage import AdvantageModel

__all__ = ["table_analytics", "overall_analytics", "MIN_VALID_ROUNDS", "MIN_SHOES"]

MIN_VALID_ROUNDS = 300
MIN_SHOES = 3
GAP_S = 600.0
TC_RANGE = (-6, 8)


def _observed_seconds(ts: list[float]) -> float:
    ts = sorted(ts)
    return sum(b - a for a, b in zip(ts, ts[1:]) if 0 < b - a < GAP_S)


def table_analytics(
    meta: dict,
    shoes: Iterable[dict],
    history: Iterable[dict],
    card_stats: Optional[dict] = None,
    paper_bets: Iterable[dict] = (),
    *,
    rules: Optional[TableRules] = None,
    system: str = "hilo",
    live_status: Optional[str] = None,
) -> dict:
    rules = rules or TableRules()
    shoes = list(shoes)
    history = list(history)
    card_stats = card_stats or {}
    model = AdvantageModel.get(rules, system)

    complete = [s for s in shoes if s.get("confirmed_start") and s.get("ended_ts") is not None]
    pens = [float(s["penetration_pct"]) for s in complete if s.get("penetration_pct") is not None]
    durations = [s["ended_ts"] - s["started_ts"] for s in complete if s.get("started_ts") and s.get("ended_ts") and s["ended_ts"] > s["started_ts"]]

    round_pts = [p for p in history if p.get("kind") == "round_end"]
    valid_pts = [p for p in round_pts if p.get("status") == "valid" and p.get("true_count_raw") is not None]
    hist: dict[int, int] = {}
    pos_tc = 0
    pos_adv = 0
    for p in valid_pts:
        tc = float(p["true_count_raw"])
        b = int(min(max(math.floor(tc), TC_RANGE[0]), TC_RANGE[1]))
        hist[b] = hist.get(b, 0) + 1
        pos_tc += tc > 0
        adv = p.get("advantage")
        if adv is None:
            adv = model.ev(tc)
        pos_adv += adv > 0
    nv = len(valid_pts)
    tc_histogram = [{"tc": t, "count": hist.get(t, 0), "freq": hist.get(t, 0) / nv if nv else 0.0} for t in range(TC_RANGE[0], TC_RANGE[1] + 1)]

    obs_s = _observed_seconds([float(p["ts"]) for p in history if p.get("ts") is not None])
    obs_h = obs_s / 3600.0
    new_shoes = sum(1 for p in history if p.get("kind") == "new_shoe")

    counted = int(card_stats.get("counted", 0))
    missed = int(card_stats.get("missed", 0))
    flagged = int(card_stats.get("flagged", 0))
    exposed = counted + missed
    accuracy = (counted - flagged) / exposed if exposed else None

    bets = [b for b in paper_bets if b.get("status") == "settled"]
    paper = {
        "bets": len(bets),
        "wagered": sum(b["amount"] for b in bets),
        "ev_total": sum(b["expected_value"] for b in bets),
        "realised": sum(b.get("outcome_net") or 0.0 for b in bets),
        "outcome_basis": "simulated outcome",
    }
    paper["roi"] = paper["realised"] / paper["wagered"] if paper["wagered"] else None
    paper["estimated_roi"] = paper["ev_total"] / paper["wagered"] if paper["wagered"] else None

    avg_pen = sum(pens) / len(pens) if pens else None
    freq_adv = pos_adv / nv if nv else None
    be = model.break_even_tc()

    # ---------------------------------------------------------------- verdict
    reasons: list[str] = []
    unsupported = rules.shuffle_method in (ShuffleMethod.CSM, ShuffleMethod.EVERY_ROUND) or live_status == "unsupported"
    enough = nv >= MIN_VALID_ROUNDS and len(complete) >= MIN_SHOES
    if unsupported:
        verdict = "unfavourable"
        reasons.append("Counting not applicable: continuous shuffling or reshuffle every round")
    else:
        bad: list[str] = []
        if be is None:
            bad.append("The modelled advantage never becomes positive under these rules")
        elif be > 3.0:
            bad.append(f"Break-even true count is high ({be:+.1f}) for these rules")
        if enough:
            if avg_pen is not None and avg_pen < 60.0:
                bad.append(f"Shallow average penetration ({avg_pen:.0f}%)")
            if freq_adv is not None and freq_adv < 0.05:
                bad.append(f"Positive-advantage states are rare ({freq_adv:.1%} of valid rounds)")
            if accuracy is not None and accuracy < 0.97:
                bad.append(f"Recognition proxy only {accuracy:.1%} (missed / low-confidence cards)")
        unconfirmed: list[str] = []
        if not rules.rules_confirmed:
            unconfirmed.append("Rules not confirmed: no verdict")
        if rules.shuffle_method == ShuffleMethod.UNKNOWN:
            unconfirmed.append("Shuffle method unknown: no verdict")
        if bad:
            verdict = "unfavourable"
            reasons.extend(bad)
        elif unconfirmed or not enough:
            verdict = "insufficient_data"
            if not enough:
                reasons.append(
                    f"Need >= {MIN_VALID_ROUNDS} valid rounds and >= {MIN_SHOES} complete shoes "
                    f"(have {nv} and {len(complete)})"
                )
            reasons.extend(unconfirmed)
        else:
            verdict = "worth_studying"
            reasons.append(
                f"Positive modelled advantage in {freq_adv:.1%} of valid rounds"
                + (f", average penetration {avg_pen:.0f}%" if avg_pen is not None else "")
            )
            reasons.append("Research hint only: verify with simulation; no profit is implied")
    if meta.get("is_simulated"):
        reasons.append("Simulated table (synthetic data)")

    return {
        "table_id": meta.get("table_id"),
        "table_name": meta.get("table_name"),
        "provider": meta.get("provider"),
        "casino": meta.get("casino"),
        "is_simulated": bool(meta.get("is_simulated")),
        "rules_label": rules.short_label(),
        "shuffle_method": rules.shuffle_method.value,
        "shoes_observed": len(shoes),
        "shoes_complete": len(complete),
        "avg_penetration_pct": avg_pen,
        "avg_shoe_duration_s": sum(durations) / len(durations) if durations else None,
        "rounds_observed": len(round_pts),
        "valid_rounds": nv,
        "tc_histogram": tc_histogram,
        "freq_tc_positive": pos_tc / nv if nv else None,
        "freq_positive_advantage": freq_adv,
        "break_even_tc": be,
        "observed_hours": obs_h,
        "hands_per_hour": len(round_pts) / obs_h if obs_h > 0 else None,
        "shuffles_per_hour": new_shoes / obs_h if obs_h > 0 else None,
        "cards_counted": counted,
        "cards_missed": missed,
        "cards_flagged": flagged,
        "recognition_accuracy_proxy": accuracy,
        "paper": paper,
        "verdict": verdict,
        "verdict_reasons": reasons,
    }


def overall_analytics(rows: list[dict]) -> dict[str, Any]:
    verdicts: dict[str, int] = {}
    for r in rows:
        verdicts[r["verdict"]] = verdicts.get(r["verdict"], 0) + 1
    valid = sum(r["valid_rounds"] for r in rows)
    pos = sum((r["freq_positive_advantage"] or 0.0) * r["valid_rounds"] for r in rows)
    counted = sum(r["cards_counted"] for r in rows)
    missed = sum(r["cards_missed"] for r in rows)
    flagged = sum(r["cards_flagged"] for r in rows)
    return {
        "tables": len(rows),
        "verdicts": verdicts,
        "rounds_observed": sum(r["rounds_observed"] for r in rows),
        "valid_rounds": valid,
        "freq_positive_advantage": pos / valid if valid else None,
        "observed_hours": sum(r["observed_hours"] for r in rows),
        "cards_counted": counted,
        "cards_missed": missed,
        "recognition_accuracy_proxy": (counted - flagged) / (counted + missed) if counted + missed else None,
        "paper_ev_total": sum(r["paper"]["ev_total"] for r in rows),
        "paper_realised": sum(r["paper"]["realised"] for r in rows),
    }
