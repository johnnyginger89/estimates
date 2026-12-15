"""Tests for the per-table shoe tracker state machine."""

import pytest

from bjradar.core.counting import CountConfig, TrueCountRounding
from bjradar.core.events import (
    CardMissed,
    CardObserved,
    ConnectionLost,
    ConnectionRestored,
    GamePhase,
    HandSplit,
    PhaseChanged,
    RoundEnded,
    RoundReconciled,
    RoundStarted,
    ShoeProgress,
    ShoeStarted,
    ShuffleEvidence,
    ShuffleEvidenceKind,
    parse_event,
)
from bjradar.core.rules import ShuffleMethod, TableRules
from bjradar.core.shoe import CountStatus, Issue, ShoeTracker

T = "tbl-1"


def rules(**kw):
    base = dict(decks=6, shuffle_method=ShuffleMethod.SHOE, rules_confirmed=True)
    base.update(kw)
    return TableRules(**base)


def fresh(**kw) -> ShoeTracker:
    t = ShoeTracker(T, rules(), **kw)
    t.apply(ShoeStarted(table_id=T))
    return t


def card(round_id, seat, pos, rank, hand=0, **kw):
    return CardObserved(table_id=T, round_id=round_id, seat=seat, hand=hand, position=pos, rank=rank, **kw)


def deal_round(t, rid, cards):
    """cards: list of (seat, hand, pos, rank)."""
    t.apply(RoundStarted(table_id=T, round_id=rid))
    for seat, hand, pos, rank in cards:
        t.apply(card(rid, seat, pos, rank, hand=hand))
    t.apply(RoundEnded(table_id=T, round_id=rid))


def test_initial_state_is_incomplete_until_shuffle_confirmed():
    t = ShoeTracker(T, rules())
    assert t.status is CountStatus.INCOMPLETE
    assert t.snapshot().confidence == 0.0
    notices = t.apply(ShoeStarted(table_id=T))
    assert t.status is CountStatus.VALID
    assert [n.kind for n in notices] == ["new_shoe"]


def test_joined_at_shoe_start_is_valid():
    t = ShoeTracker(T, rules(), joined_at_shoe_start=True)
    assert t.status is CountStatus.VALID


def test_known_sequence_running_and_true_count():
    t = fresh()
    seq = ["2", "3", "4", "5", "6", "K", "7", "8", "A", "5", "3", "Q"]  # tags: +5, -1, 0, 0, -1, +1, +1, -1 = +4
    t.apply(RoundStarted(table_id=T, round_id="r1"))
    for i, r in enumerate(seq):
        t.apply(card("r1", i % 4 + 1, i // 4, r))
    s = t.snapshot()
    assert s.running_count == 4
    assert s.cards_counted == 12
    assert s.cards_remaining == 312 - 12
    assert s.decks_remaining == pytest.approx(300 / 52)
    assert s.true_count == pytest.approx(4 / (300 / 52))
    assert s.penetration_pct == pytest.approx(100 * 12 / 312)
    assert s.composition_remaining["T"] == 96 - 2
    assert s.composition_remaining["A"] == 24 - 1
    assert s.confidence == 1.0


def test_true_count_rounding_config():
    t = ShoeTracker(T, rules(), CountConfig(rounding=TrueCountRounding.FLOOR), joined_at_shoe_start=True)
    t.apply(RoundStarted(table_id=T, round_id="r1"))
    t.apply(card("r1", 1, 0, "K"))
    s = t.snapshot()
    assert s.true_count == -1.0  # floor of a small negative
    assert s.true_count_raw < 0


def test_duplicate_frames_do_not_double_count():
    t = fresh()
    t.apply(RoundStarted(table_id=T, round_id="r1"))
    for _ in range(10):  # same card visible across 10 frames
        t.apply(card("r1", 1, 0, "5"))
    s = t.snapshot()
    assert s.running_count == 1
    assert s.cards_counted == 1
    assert s.duplicates_suppressed == 9


def test_same_value_refinement_is_not_conflict():
    t = fresh()
    t.apply(RoundStarted(table_id=T, round_id="r1"))
    t.apply(card("r1", 1, 0, "T", confidence=0.95))
    t.apply(card("r1", 1, 0, "K", confidence=0.99))
    assert t.status is CountStatus.VALID
    assert t.snapshot().running_count == -1


def test_conflicting_identity_invalidates():
    t = fresh()
    t.apply(RoundStarted(table_id=T, round_id="r1"))
    t.apply(card("r1", 1, 0, "5"))
    notices = t.apply(card("r1", 1, 0, "K"))
    assert t.status is CountStatus.INVALID
    assert Issue.CONFLICT.value in t.snapshot().issues
    assert any(n.kind == "count_invalidated" for n in notices)


def test_hidden_hole_card_counted_only_when_revealed():
    t = fresh()
    t.apply(RoundStarted(table_id=T, round_id="r1"))
    t.apply(card("r1", "dealer", 0, "6"))
    t.apply(card("r1", "dealer", 1, None))  # face-down hole card
    s = t.snapshot()
    assert s.running_count == 1
    assert s.cards_unseen == 1
    assert s.cards_removed == 2
    assert s.status is CountStatus.VALID  # face-down cards are not recognition misses
    assert s.confidence < 1.0  # but they add uncertainty
    t.apply(card("r1", "dealer", 1, "A"))
    s = t.snapshot()
    assert s.running_count == 0
    assert s.cards_unseen == 0
    assert s.cards_counted == 2
    assert s.confidence == 1.0


def test_unrevealed_face_down_burn_card_reduces_remaining_but_not_count():
    t = ShoeTracker(T, rules())
    t.apply(ShoeStarted(table_id=T, cards_burned=1))
    s = t.snapshot()
    assert s.cards_removed == 1 and s.cards_unseen == 1 and s.running_count == 0
    assert s.status is CountStatus.VALID


def test_visible_burn_card_is_counted():
    t = fresh()
    t.apply(CardObserved(table_id=T, round_id="shoe-start", seat="burn", position=0, rank="3"))
    assert t.snapshot().running_count == 1


def test_multiple_players_and_split_hands():
    t = fresh()
    t.apply(RoundStarted(table_id=T, round_id="r1"))
    # seat 1: 8,8 -> split; seat 2: 10,6 hits 5; dealer 5, hole 9
    for c in [card("r1", 1, 0, "8"), card("r1", 2, 0, "T"), card("r1", "dealer", 0, "5"),
              card("r1", 1, 1, "8"), card("r1", 2, 1, "6"), card("r1", "dealer", 1, None)]:
        t.apply(c)
    t.apply(HandSplit(table_id=T, round_id="r1", seat=1, from_hand=0, new_hand=1))
    # The moved 8 re-reported at its new position must not be counted again
    t.apply(card("r1", 1, 0, "8", hand=1))
    # split draws: hand0 gets a 3 at position 1, hand1 gets a K at position 1
    t.apply(card("r1", 1, 1, "3", hand=0))
    t.apply(card("r1", 1, 1, "K", hand=1))
    t.apply(card("r1", 2, 2, "5"))
    t.apply(card("r1", "dealer", 1, "9"))
    t.apply(RoundEnded(table_id=T, round_id="r1"))
    s = t.snapshot()
    # tags: 8:0, T:-1, 5:+1, 8:0, 6:+1, 3:+1, K:-1, 5:+1, 9:0 => +2
    assert s.cards_counted == 9
    assert s.running_count == 2
    assert s.status is CountStatus.VALID


def test_missed_card_invalidates_until_new_shoe():
    t = fresh()
    t.apply(RoundStarted(table_id=T, round_id="r1"))
    t.apply(card("r1", 1, 0, "5"))
    notices = t.apply(CardMissed(table_id=T, round_id="r1", seat=1, position=1, reason="occluded"))
    assert t.status is CountStatus.INVALID
    assert t.snapshot().confidence == 0.0
    assert {n.kind for n in notices} >= {"recognition_issue", "count_invalidated"}
    t.apply(RoundEnded(table_id=T, round_id="r1"))
    t.apply(RoundStarted(table_id=T, round_id="r2"))
    assert t.status is CountStatus.INVALID
    t.apply(ShoeStarted(table_id=T))
    assert t.status is CountStatus.VALID
    assert t.snapshot().running_count == 0


def test_missed_card_reconstructed_from_round_history():
    t = fresh()
    t.apply(RoundStarted(table_id=T, round_id="r1"))
    t.apply(card("r1", 1, 0, "5"))
    t.apply(CardMissed(table_id=T, round_id="r1", seat=1, position=1))
    assert t.status is CountStatus.INVALID
    notices = t.apply(RoundReconciled(table_id=T, round_id="r1", cards=[
        {"seat": 1, "hand": 0, "position": 0, "rank": "5"},
        {"seat": 1, "hand": 0, "position": 1, "rank": "K"},
    ]))
    assert t.status is CountStatus.VALID
    assert t.snapshot().running_count == 0
    assert t.snapshot().cards_counted == 2
    assert any(n.kind == "count_restored" for n in notices)


def test_low_confidence_card_is_treated_as_missed_and_never_assumed():
    t = fresh()
    t.apply(RoundStarted(table_id=T, round_id="r1"))
    t.apply(card("r1", 1, 0, "5", confidence=0.3))
    s = t.snapshot()
    assert s.running_count == 0  # identity not assumed
    assert s.cards_missed == 1
    assert s.status is CountStatus.INVALID


def test_uncertain_card_is_counted_but_flagged():
    t = fresh()
    t.apply(RoundStarted(table_id=T, round_id="r1"))
    t.apply(card("r1", 1, 0, "5", confidence=0.8))
    s = t.snapshot()
    assert s.running_count == 1
    assert s.flagged_cards == 1
    assert s.status is CountStatus.VALID
    assert s.confidence < 1.0
    assert any(e["kind"] == "uncertain" for e in t.error_log())


def test_mid_shoe_connection_is_incomplete_until_verified_shuffle():
    t = ShoeTracker(T, rules())
    deal_round(t, "r1", [(1, 0, 0, "5"), (1, 0, 1, "6")])
    s = t.snapshot()
    assert s.status is CountStatus.INCOMPLETE
    assert s.confidence == 0.0
    # a weak shuffle hint alone is not enough
    t.apply(ShuffleEvidence(table_id=T, kind=ShuffleEvidenceKind.ANNOUNCEMENT, confidence=0.6))
    assert t.status is CountStatus.INCOMPLETE
    # corroborating evidence confirms the new shoe
    notices = t.apply(ShuffleEvidence(table_id=T, kind=ShuffleEvidenceKind.NEW_SHOE_INDICATOR, confidence=0.9))
    assert any(n.kind == "new_shoe" for n in notices)
    assert t.status is CountStatus.VALID
    assert t.snapshot().running_count == 0


def test_repeated_same_kind_evidence_is_not_compounded():
    t = fresh()
    for _ in range(10):
        t.apply(ShuffleEvidence(table_id=T, kind=ShuffleEvidenceKind.ANNOUNCEMENT, confidence=0.6))
    assert t.shoe_number == 2  # no new shoe from repeated weak evidence of one kind


def test_shoe_provider_progress_used_for_mid_shoe_decks():
    t = ShoeTracker(T, rules())
    t.apply(ShoeProgress(table_id=T, cards_dealt=156))
    s = t.snapshot()
    assert s.decks_remaining == pytest.approx(3.0)
    assert s.decks_estimate_reliable


def test_round_after_cut_card_without_confirmed_shuffle_invalidates():
    t = fresh()
    deal_round(t, "r1", [(1, 0, 0, "5")])
    t.apply(RoundStarted(table_id=T, round_id="r2"))
    t.apply(ShuffleEvidence(table_id=T, kind=ShuffleEvidenceKind.CUT_CARD, confidence=0.5))
    t.apply(card("r2", 1, 0, "6"))
    t.apply(RoundEnded(table_id=T, round_id="r2"))
    assert t.status is CountStatus.VALID  # the cut-card round itself is still the old shoe
    t.apply(RoundStarted(table_id=T, round_id="r3"))
    assert t.status is CountStatus.INVALID
    assert Issue.UNCONFIRMED_SHUFFLE.value in t.snapshot().issues


def test_cut_card_plus_announcement_confirms_shuffle_and_resets():
    t = fresh()
    deal_round(t, "r1", [(1, 0, 0, "5"), (1, 0, 1, "5")])
    assert t.snapshot().running_count == 2
    t.apply(ShuffleEvidence(table_id=T, kind=ShuffleEvidenceKind.CUT_CARD, confidence=0.5))
    t.apply(PhaseChanged(table_id=T, phase=GamePhase.SHUFFLING))  # 0.6
    assert t.shoe_number == 2  # 1-(0.5*0.4)=0.8 < 0.95 not yet
    t.apply(ShuffleEvidence(table_id=T, kind=ShuffleEvidenceKind.ANNOUNCEMENT, confidence=0.9))
    assert t.shoe_number == 3
    s = t.snapshot()
    assert s.running_count == 0 and s.cards_removed == 0 and s.status is CountStatus.VALID
    assert len(t.shoe_history()) == 3
    assert t.shoe_history()[1]["cards_removed"] == 2


def test_disconnect_invalidates_and_gap_free_restore_recovers():
    t = fresh()
    notices = t.apply(ConnectionLost(table_id=T, reason="socket closed"))
    assert t.status is CountStatus.INVALID
    assert any(n.kind == "count_invalidated" for n in notices)
    t.apply(ConnectionRestored(table_id=T, gap_free=False))
    assert t.status is CountStatus.INVALID
    t.apply(ConnectionLost(table_id=T))
    t2 = fresh()
    t2.apply(ConnectionLost(table_id=T))
    t2.apply(ConnectionRestored(table_id=T, gap_free=True))
    assert t2.status is CountStatus.VALID


def test_sequence_gap_invalidates_and_duplicates_ignored():
    t = ShoeTracker(T, rules())
    t.apply(ShoeStarted(table_id=T, seq=1))
    t.apply(RoundStarted(table_id=T, round_id="r1", seq=2))
    t.apply(card("r1", 1, 0, "5", seq=3))
    t.apply(card("r1", 1, 0, "5", seq=3))  # redelivery
    assert t.snapshot().running_count == 1
    assert t.status is CountStatus.VALID
    t.apply(card("r1", 1, 1, "5", seq=5))  # seq 4 missing
    assert t.status is CountStatus.INVALID
    assert Issue.SEQUENCE_GAP.value in t.snapshot().issues


def test_overflow_detects_missed_shuffle():
    t = ShoeTracker(T, rules(decks=1), joined_at_shoe_start=True)
    t.apply(RoundStarted(table_id=T, round_id="r1"))
    for i in range(53):
        t.apply(card("r1", 1, i, "7"))
    assert t.status is CountStatus.INVALID
    assert set(t.snapshot().issues) >= {"overflow", "composition_impossible"}


def test_csm_table_is_unsupported():
    t = ShoeTracker(T, rules(shuffle_method=ShuffleMethod.CSM))
    t.apply(ShoeStarted(table_id=T))
    assert t.status is CountStatus.UNSUPPORTED
    assert t.snapshot().confidence == 0.0


def test_reshuffle_every_round_detected():
    t = ShoeTracker(T, rules(shuffle_method=ShuffleMethod.UNKNOWN))
    t.apply(ShoeStarted(table_id=T))
    notices = []
    for r in range(5):
        deal_round(t, f"r{r}", [(1, 0, 0, "5")])
        notices += t.apply(ShoeStarted(table_id=T))
    assert t.detected_every_round
    assert t.status is CountStatus.UNSUPPORTED
    assert any(n.kind == "unsupported_detected" for n in notices)


def test_independent_table_state():
    a = ShoeTracker("A", rules(), joined_at_shoe_start=True)
    b = ShoeTracker("B", rules(), joined_at_shoe_start=True)
    a.apply(RoundStarted(table_id="A", round_id="r1"))
    a.apply(CardObserved(table_id="A", round_id="r1", seat=1, position=0, rank="5"))
    assert a.snapshot().running_count == 1
    assert b.snapshot().running_count == 0
    with pytest.raises(ValueError):
        a.apply(RoundStarted(table_id="B", round_id="r1"))


def test_unique_card_ids_include_table_shoe_round_seat_hand_position():
    t = fresh()
    t.apply(RoundStarted(table_id=T, round_id="r9"))
    t.apply(card("r9", 3, 1, "9", hand=1))
    uid = t.card_history()[-1]["uid"]
    assert uid == f"{T}:{t.shoe_id}:r9:3:1:1"


def test_event_json_roundtrip():
    e = card("r1", "dealer", 1, "10", confidence=0.97)
    e2 = parse_event(e.model_dump_json())
    assert e2 == e
    assert e2.rank == "T"


def test_history_points_recorded_per_round():
    t = fresh()
    deal_round(t, "r1", [(1, 0, 0, "5")])
    deal_round(t, "r2", [(1, 0, 0, "6")])
    kinds = [h["kind"] for h in t.history]
    assert kinds.count("round_end") == 2
    assert t.history[-1]["running_count"] == 2
