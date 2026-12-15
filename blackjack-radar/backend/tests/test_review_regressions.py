"""Regression tests for defects found in an adversarial correctness review.

Each test reproduces the original failing input and asserts the safe behaviour.
"""

import math

import pytest

from bjradar.betting.strategy import BettingConfig, suggest_wager
from bjradar.core.counting import DeckEstimation, estimate_decks_remaining
from bjradar.core.events import (
    CardObserved,
    HandSplit,
    PhaseChanged,
    GamePhase,
    RoundEnded,
    RoundReconciled,
    RoundStarted,
    ShoeProgress,
    ShoeStarted,
    ShuffleEvidence,
    ShuffleEvidenceKind,
)
from bjradar.core.rules import HoleCardRule, ShuffleMethod, TableRules
from bjradar.core.shoe import CountStatus, Issue, ShoeTracker
from bjradar.ev.advantage import AdvantageEstimate, estimate_advantage
from bjradar.sim.engine import simulate_round

T = "t"


def rules(**kw):
    base = dict(decks=6, shuffle_method=ShuffleMethod.SHOE, rules_confirmed=True)
    base.update(kw)
    return TableRules(**base)


def tracker(**kw):
    return ShoeTracker(T, rules(), joined_at_shoe_start=True, **kw)


def C(rid, seat, pos, rank, hand=0, ts=None):
    kw = {} if ts is None else {"ts": ts}
    return CardObserved(table_id=T, round_id=rid, seat=seat, hand=hand, position=pos, rank=rank, **kw)


# ----------------------------------------------------------------- 1. cut card mid-round
def test_cut_card_alone_never_confirms_a_new_shoe():
    t = tracker()
    t.apply(RoundStarted(table_id=T, round_id="r1"))
    for seat, pos, rank in [(1, 0, "5"), (1, 1, "6"), ("dealer", 0, "3"), (2, 0, "4")]:
        t.apply(C("r1", seat, pos, rank))
    notices = t.apply(ShuffleEvidence(table_id=T, kind=ShuffleEvidenceKind.CUT_CARD, confidence=1.0))
    assert [n.kind for n in notices] == ["cut_card"]
    assert t.shoe_number == 1
    # the rest of r1 is dealt from the old shoe
    t.apply(C("r1", "dealer", 1, "5"))
    t.apply(C("r1", "dealer", 2, "6"))
    assert t.running_count == 6
    t.apply(RoundEnded(table_id=T, round_id="r1"))
    assert t.shoe_number == 1
    # next round without a confirmed shuffle -> invalid, never silently valid
    t.apply(RoundStarted(table_id=T, round_id="r2"))
    assert t.status is CountStatus.INVALID
    assert Issue.UNCONFIRMED_SHUFFLE in t.issues


def test_shuffle_evidence_mid_round_is_deferred_until_round_end():
    t = tracker()
    t.apply(RoundStarted(table_id=T, round_id="r1"))
    t.apply(C("r1", 1, 0, "5"))
    t.apply(ShuffleEvidence(table_id=T, kind=ShuffleEvidenceKind.CUT_CARD, confidence=0.9))
    t.apply(PhaseChanged(table_id=T, phase=GamePhase.SHUFFLING))  # combined 0.96, but round open
    assert t.shoe_number == 1
    t.apply(C("r1", "dealer", 0, "6"))
    assert t.running_count == 2
    notices = t.apply(RoundEnded(table_id=T, round_id="r1"))
    assert "new_shoe" in [n.kind for n in notices]
    assert t.shoe_number == 2 and t.running_count == 0 and t.status is CountStatus.VALID


# ----------------------------------------------------------------- 2. repeated ShoeStarted
def test_redelivered_shoe_started_with_same_source_id_is_ignored():
    t = ShoeTracker(T, rules())
    t.apply(ShoeStarted(table_id=T, source_shoe_id="S1"))
    for i in range(3):
        rid = f"r{i}"
        t.apply(RoundStarted(table_id=T, round_id=rid))
        for pos, rank in enumerate(["2", "3", "4", "5"]):
            t.apply(C(rid, 1, pos, rank))
        t.apply(RoundEnded(table_id=T, round_id=rid))
    assert t.running_count == 12
    t.apply(ShoeStarted(table_id=T, source_shoe_id="S1"))
    assert t.running_count == 12 and t.shoe_number == 2  # (1 = initial mid-shoe, 2 = S1)
    t.apply(ShoeStarted(table_id=T, source_shoe_id="S2"))
    assert t.running_count == 0 and t.shoe_number == 3


def test_late_shoe_started_after_banner_confirmation_is_ignored():
    t = ShoeTracker(T, rules())
    t.apply(ShuffleEvidence(table_id=T, kind=ShuffleEvidenceKind.ANNOUNCEMENT, confidence=0.97, ts=100.0))
    assert t.status is CountStatus.VALID
    t.apply(RoundStarted(table_id=T, round_id="r1", ts=110.0))
    for pos, rank in enumerate(["2", "3", "4", "5"]):
        t.apply(C("r1", 1, pos, rank, ts=111.0 + pos))
    # the feed's own announcement of that same shuffle arrives late (source ts before r1)
    t.apply(ShoeStarted(table_id=T, ts=101.0))
    assert t.running_count == 4 and t.cards_removed() == 4
    assert t.status is CountStatus.VALID


def test_new_shoe_announced_after_its_cards_were_counted_invalidates():
    t = tracker()
    t.apply(RoundStarted(table_id=T, round_id="r1", ts=10.0))
    t.apply(C("r1", 1, 0, "5", ts=11.0))
    t.apply(RoundEnded(table_id=T, round_id="r1", ts=12.0))
    t.apply(RoundStarted(table_id=T, round_id="r2", ts=30.0))
    t.apply(C("r2", 1, 0, "6", ts=31.0))
    t.apply(ShoeStarted(table_id=T, ts=20.0))  # shuffle happened between r1 and r2
    assert t.status is CountStatus.INVALID
    assert Issue.UNCONFIRMED_SHUFFLE in t.issues


# ----------------------------------------------------------------- 3. late previous-shoe data
def test_late_reconciliation_of_previous_shoe_round_is_ignored():
    t = tracker()
    t.apply(RoundStarted(table_id=T, round_id="r1"))
    for seat, pos, rank in [(1, 0, "5"), (1, 1, "6"), ("dealer", 0, "4")]:
        t.apply(C("r1", seat, pos, rank))
    t.apply(RoundEnded(table_id=T, round_id="r1"))
    t.apply(ShoeStarted(table_id=T))
    t.apply(
        RoundReconciled(
            table_id=T,
            round_id="r1",
            cards=[
                {"seat": 1, "position": 0, "rank": "5"},
                {"seat": 1, "position": 1, "rank": "6"},
                {"seat": "dealer", "position": 0, "rank": "4"},
            ],
        )
    )
    s = t.snapshot()
    assert s.running_count == 0 and s.cards_counted == 0 and s.status is CountStatus.VALID


def test_late_card_of_previous_shoe_round_is_ignored():
    t = tracker()
    t.apply(RoundStarted(table_id=T, round_id="r1", ts=1.0))
    t.apply(C("r1", 1, 0, "5", ts=2.0))
    t.apply(RoundEnded(table_id=T, round_id="r1", ts=3.0))
    t.apply(ShoeStarted(table_id=T, ts=10.0))
    t.apply(C("r1", 1, 1, "6", ts=4.0))  # delayed frame from before the shuffle
    assert t.running_count == 0 and t.cards_removed() == 0


# ----------------------------------------------------------------- 4. implicit round start
def test_cards_without_round_started_still_run_the_shuffle_gate():
    t = tracker()
    t.apply(RoundStarted(table_id=T, round_id="r1"))
    t.apply(C("r1", 1, 0, "5"))
    t.apply(ShuffleEvidence(table_id=T, kind=ShuffleEvidenceKind.CUT_CARD, confidence=0.5))
    t.apply(RoundEnded(table_id=T, round_id="r1"))
    t.apply(C("r2", 1, 0, "6"))  # no RoundStarted for r2
    assert t.status is CountStatus.INVALID
    assert Issue.UNCONFIRMED_SHUFFLE in t.issues


# ----------------------------------------------------------------- 5. one ShoeStarted = one piece of evidence
def test_shoe_started_listing_many_kinds_counts_once():
    t = ShoeTracker(T, rules())
    t.apply(
        ShoeStarted(
            table_id=T,
            confidence=0.7,
            evidence=[ShuffleEvidenceKind.ANNOUNCEMENT, ShuffleEvidenceKind.PHASE_CHANGE, ShuffleEvidenceKind.CUT_CARD],
        )
    )
    assert t.status is CountStatus.INCOMPLETE
    assert t.shoe_number == 1


# ----------------------------------------------------------------- 6. unknown shuffle method
def _valid_snap(tc=4.0, **kw):
    d = {"status": "valid", "system": "hilo", "true_count_raw": tc, "true_count": tc,
         "true_count_std": 0.0, "confidence": 1.0, "issue_text": []}
    d.update(kw)
    return d


def test_unknown_shuffle_method_is_never_recommendable():
    r = TableRules(decks=6, rules_confirmed=True)  # shuffle_method defaults to UNKNOWN
    e = estimate_advantage(_valid_snap(), r, stale=False, connected=True, min_confidence=0.8)
    assert e.classification == "grey" and not e.recommendable
    assert any("Shuffle method" in b for b in e.blockers)
    e2 = estimate_advantage(_valid_snap(), rules(), stale=False, connected=True, min_confidence=0.8)
    assert e2.classification == "green"


# ----------------------------------------------------------------- 7. NaN inputs to betting
def _green():
    return AdvantageEstimate(mean=0.01, lo=0.006, hi=0.014, base_edge=-0.005, slope_per_tc=0.005,
                             method="analytic", classification="green", reasons=[], recommendable=True)


def _cfg(**kw):
    base = dict(bankroll=10_000, base_unit=10, max_wager=500, min_true_count=1.0, min_confidence=0.8,
                max_risk_of_ruin=0.5, spread=12, model="flat", max_session_loss=100)
    base.update(kw)
    return BettingConfig(**base)


@pytest.mark.parametrize(
    "kw",
    [
        dict(true_count=math.nan),
        dict(confidence=math.nan),
        dict(session_pnl=math.nan),
        dict(daily_pnl=math.inf),
        dict(table_min=math.nan),
        dict(table_max=math.nan),
    ],
)
@pytest.mark.parametrize("model", ["flat", "ramp", "kelly"])
def test_non_finite_inputs_block(kw, model):
    args = dict(true_count=3.0, confidence=1.0, table_min=5.0, table_max=1000.0, session_pnl=0.0, daily_pnl=0.0)
    args.update(kw)
    w = suggest_wager(_cfg(model=model), _green(), **args)
    assert w.amount == 0.0 and w.blocked_reasons


def test_nan_advantage_blocks():
    e = _green().model_copy(update={"mean": math.nan})
    w = suggest_wager(_cfg(), e, true_count=3.0, confidence=1.0, table_min=5.0, table_max=1000.0)
    assert w.amount == 0.0 and w.blocked_reasons


# ----------------------------------------------------------------- 8. rounded deck estimates
def test_rounded_deck_estimates_do_not_collapse():
    assert estimate_decks_remaining(26, DeckEstimation.FULL_DECK) == 1.0
    assert estimate_decks_remaining(26, DeckEstimation.HALF_DECK) == 0.5
    assert estimate_decks_remaining(65, DeckEstimation.HALF_DECK) == 1.5  # 1.25 -> rounds half up
    assert estimate_decks_remaining(5, DeckEstimation.HALF_DECK) == 0.5
    assert estimate_decks_remaining(78, DeckEstimation.FULL_DECK) == 2.0  # 1.5 -> 2
    assert estimate_decks_remaining(13, DeckEstimation.EXACT) == 0.25


# ----------------------------------------------------------------- 9. provider-reported unseen cards
def test_cards_reported_dealt_but_never_seen_invalidate_until_reconciled():
    t = tracker()
    t.apply(RoundStarted(table_id=T, round_id="r1"))
    for pos, rank in enumerate(["2", "3", "4", "5", "6"]):
        t.apply(C("r1", 1, pos, rank))
    t.apply(ShoeProgress(table_id=T, cards_dealt=8))
    assert t.status is CountStatus.VALID  # mid-round: feed latency tolerated
    t.apply(RoundEnded(table_id=T, round_id="r1"))
    assert t.status is CountStatus.INVALID and Issue.MISSED_CARDS in t.issues
    assert t.snapshot().confidence == 0.0
    t.apply(RoundReconciled(table_id=T, round_id="r1", cards=[
        {"seat": "dealer", "position": 0, "rank": "T"},
        {"seat": "dealer", "position": 1, "rank": "9"},
        {"seat": "dealer", "position": 2, "rank": "8"},
    ]))
    assert t.status is CountStatus.VALID
    assert t.running_count == 5 - 1


# ----------------------------------------------------------------- 10. split after new-hand card seen
def test_split_after_new_hand_card_was_already_reported_does_not_double_count():
    t = tracker()
    t.apply(RoundStarted(table_id=T, round_id="r1"))
    t.apply(C("r1", 1, 0, "5"))
    t.apply(C("r1", 1, 1, "5"))
    t.apply(C("r1", 1, 0, "5", hand=1))  # vision sees the moved card on hand 1 first
    t.apply(HandSplit(table_id=T, round_id="r1", seat=1, from_hand=0, new_hand=1))
    s = t.snapshot()
    assert s.running_count == 2 and s.cards_counted == 2
    assert len(t.slots) == 2
    # hand 0 then receives a genuinely new second card
    t.apply(C("r1", 1, 1, "6"))
    assert t.running_count == 3 and t.snapshot().cards_counted == 3


# ----------------------------------------------------------------- 11. ENHC insurance settlement
@pytest.mark.parametrize("engine", ["python", "numba"])
def test_enhc_insurance_settles_when_player_busts(engine):
    r = TableRules(decks=6, hole_card=HoleCardRule.ENHC)
    o = simulate_round(r, [10, 1, 6, 10, 10], insurance_at_tc=-100, engine=engine)
    assert o.dealer_blackjack and o.insurance == 0.5
    assert o.net == pytest.approx(0.0)  # -1 (bust) + 2 * 0.5 (insurance pays 2:1)


# ----------------------------------------------------------------- 12. bad uncertainty values
@pytest.mark.parametrize("snap", [
    _valid_snap(true_count_std=-5.0),
    {k: v for k, v in _valid_snap().items() if k != "true_count_std"},
    _valid_snap(true_count_std=math.nan),
    _valid_snap(tc=math.nan),
    _valid_snap(confidence=math.nan),
])
def test_invalid_uncertainty_is_grey(snap):
    e = estimate_advantage(snap, rules(), stale=False, connected=True, min_confidence=0.8)
    assert e.classification == "grey" and not e.recommendable
