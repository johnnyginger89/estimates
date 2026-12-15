"""Tests for the card detector (bjradar.recognition.detector) on rendered synthetic tables."""

from __future__ import annotations

import math

import numpy as np
import pytest

from bjradar.core.cards import RANK_TO_INDEX
from bjradar.recognition.detector import CardDetector, Detection, DetectorConfig
from bjradar.recognition.evaluate import evaluate_detections
from bjradar.recognition.layout import default_layout
from bjradar.recognition.synth import HandVisual, Occlusion, TableVisualState, preset, render_table

LAYOUT = default_layout()


@pytest.fixture(scope="module")
def detector() -> CardDetector:
    return CardDetector()


def _detect(detector: CardDetector, image: np.ndarray) -> list[Detection]:
    H, W = image.shape[:2]
    return detector.detect(image, LAYOUT.roi_rects_px(W, H), LAYOUT.card_height_px(H))


def _match(dets, ann, frac=0.3):
    out = {}
    used = set()
    for j, a in enumerate(ann):
        best = None
        for i, d in enumerate(dets):
            if i in used or (d.orientation == "landscape") != a.landscape:
                continue
            dist = math.hypot(d.corner[0] - a.corner[0], d.corner[1] - a.corner[1])
            if dist <= frac * a.size[0] and (best is None or dist < best[0]):
                best = (dist, i)
        if best is not None:
            used.add(best[1])
            out[j] = dets[best[1]]
    return out


SCENE = TableVisualState(
    dealer=["Kh", None],
    seats={
        1: [["8s", "8d"]],
        2: [HandVisual(["5h", "6c", "Td"], doubled=True)],
        3: [["Ah", "Qs"], ["8h", "3c", "4s"]],
        4: [["7d", "9s", "2h", "3s"]],
        6: [["Th", "Js"]],
    },
    burn=["4c", None],
    banner="SHUFFLING",
    cut_card=True,
    chips=(1, 4),
    occlusions=(Occlusion(target=(6, 0, 1)),),
)


@pytest.mark.parametrize("level", ["clean", "medium", "heavy"])
def test_scene_all_cards_found_and_read(detector, level):
    rf = render_table(SCENE, preset(level), with_annotations=True)
    dets = _detect(detector, rf.image)
    assert len(rf.annotations) == 20
    matched = _match(dets, rf.annotations)
    assert len(matched) == len(dets) == 20, "every card found exactly once, cut card / chips / banner ignored"
    for j, a in enumerate(rf.annotations):
        d = matched[j]
        if a.occluded:
            # index covered: never a guess
            assert d.rank is None or d.confidence < 0.6
            assert d.face_up
            continue
        if not a.face_up:
            assert d.rank is None, (level, a)
            if level != "heavy":
                # under heavy blur + noise a plain back can lose its texture: reported as an
                # unreadable card (rank None, confidence 0) - never as a rank
                assert not d.face_up, (level, a)
            continue
        assert d.face_up and d.rank is not None, (level, a, d)
        assert RANK_TO_INDEX[d.rank] == RANK_TO_INDEX[a.rank]
        assert d.rank == a.rank, "T/J/Q/K keep their rank"
        assert d.confidence >= 0.85, (level, a, d)
        assert d.orientation == ("landscape" if a.landscape else "portrait")


def test_detection_geometry(detector):
    rf = render_table(SCENE, preset("clean"), with_annotations=True)
    dets = _detect(detector, rf.image)
    matched = _match(dets, rf.annotations)
    for j, a in enumerate(rf.annotations):
        d = matched[j]
        assert abs(d.center[0] - a.center[0]) < 0.15 * a.size[0]
        assert abs(d.center[1] - a.center[1]) < 0.15 * a.size[0]
        assert d.card_size == pytest.approx((90 / 1.4, 90.0), rel=0.01)
        assert abs(d.angle_deg) < 4.0
        x, y, w, h = d.bbox
        assert x <= d.center[0] <= x + w and y <= d.center[1] <= y + h


def test_empty_table_has_no_detections(detector):
    for level in ("clean", "heavy"):
        img = render_table(TableVisualState(chips=(1, 2, 3, 4, 5, 6, 7), banner="PLACE YOUR BETS"), preset(level))
        assert _detect(detector, img) == []


def test_cut_card_alone_is_not_a_card(detector):
    img = render_table(TableVisualState(cut_card=True), preset("medium"))
    assert _detect(detector, img) == []


def test_fully_covered_card_is_unreadable_not_guessed(detector):
    st = TableVisualState(seats={4: [["9s", "Kd"]]}, occlusions=(Occlusion(target=(4, 0, 1)),))
    rf = render_table(st, preset("medium"), with_annotations=True)
    dets = _detect(detector, rf.image)
    covered = [d for d in dets if d.corner[0] > rf.annotations[0].corner[0] + 10]
    assert covered and all(d.rank is None or d.confidence < 0.6 for d in covered)


@pytest.mark.parametrize("level", ["clean", "heavy"])
def test_doubled_card_under_chip_is_read_at_its_second_index(detector, level):
    # the chip stack covers the first index of the sideways card; the opposite index is read instead
    st = TableVisualState(seats={3: [HandVisual(["5s", "5h", "Ts"], doubled=True)]}, chips=(3,))
    rf = render_table(st, preset(level, seed=2), frame_index=181, with_annotations=True)
    dets = _detect(detector, rf.image)
    side = [d for d in dets if d.orientation == "landscape"]
    assert len(side) == 1
    assert side[0].rank == "T" and side[0].confidence >= 0.9
    assert sorted(d.rank for d in dets) == ["5", "5", "T"]


def test_sideways_card_with_both_indices_covered_is_not_guessed(detector):
    st = TableVisualState(seats={3: [HandVisual(["5s", "5h", "Ts"], doubled=True)]}, chips=(3,),
                          occlusions=(Occlusion(target=(3, 0, 2), part="full"),))
    rf = render_table(st, preset("medium", seed=2), frame_index=3, with_annotations=True)
    for d in _detect(detector, rf.image):
        assert d.rank in ("5", None) or d.confidence < 0.6


def test_detection_without_rois_and_card_height(detector):
    st = TableVisualState(seats={3: [["Qh", "2c"]]})
    img = render_table(st, preset("clean"))
    dets = detector.detect(img)  # whole frame, card size estimated from the blobs
    assert sorted(d.rank for d in dets) == ["2", "Q"]


def test_index_crops_for_labelling(detector):
    st = TableVisualState(dealer=["7c", "Jd"])
    img = render_table(st, preset("clean"))
    crops = detector.index_crops(img, LAYOUT.roi_rects_px(1600, 900), 90)
    assert len(crops) == 2
    for d, crop in crops:
        assert crop.ndim == 3 and crop.shape[0] > 20 and crop.shape[1] > 20


def test_rejects_bad_input(detector):
    with pytest.raises(ValueError):
        detector.detect(np.zeros((10, 10), np.uint8))


def test_config_is_respected():
    det = CardDetector(config=DetectorConfig(card_height_px=90.0))
    img = render_table(TableVisualState(seats={5: [["6d", "6h"]]}), preset("clean"))
    assert [d.rank for d in sorted(det.detect(img), key=lambda d: d.center[0])] == ["6", "6"]


@pytest.mark.parametrize("level,min_recall", [("clean", 0.99), ("medium", 0.99), ("heavy", 0.98)])
def test_per_card_statistics(detector, level, min_recall):
    """Detection / reading statistics over 36 random tables (500+ cards) per noise level."""
    stats = evaluate_detections(36, preset(level, seed=11), seed=3, detector=detector)
    assert stats.cards >= 500
    assert stats.recall >= min_recall, stats.errors[:10]
    assert stats.precision >= 0.99
    assert stats.wrong_confident == 0, stats.errors
    assert stats.accuracy >= min_recall - 0.01
    assert np.mean(np.array(stats.confidences_correct) > 0.9) >= 0.97


@pytest.mark.slow
@pytest.mark.parametrize("level", ["clean", "medium", "heavy"])
def test_per_card_statistics_large(detector, level):
    stats = evaluate_detections(150, preset(level, seed=21), seed=17, detector=detector)
    assert stats.cards >= 2000
    assert stats.wrong_confident == 0, stats.errors
    assert stats.recall >= 0.985
    assert stats.precision >= 0.99
