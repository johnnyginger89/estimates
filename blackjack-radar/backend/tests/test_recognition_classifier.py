"""Tests for the corner-index rank classifier (bjradar.recognition.classifier)."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from bjradar.core.cards import RANK_TO_INDEX, RANKS
from bjradar.recognition.classifier import (
    CANON_W,
    INDEX_CROP,
    RankClassifier,
    canonical_index_crop_from_card,
    extract_rank_glyph,
)
from bjradar.recognition.synth import HELD_OUT_STYLES, STYLES, render_card

FELT = (40, 100, 30)
LEVELS = {"clean": (0.0, 1.5, 95), "medium": (0.7, 5.0, 80), "heavy": (1.05, 9.0, 55)}


@pytest.fixture(scope="module")
def clf() -> RankClassifier:
    return RankClassifier.default()


def _index_crop(card: str, width: int, style, level: str, rng: np.random.Generator) -> np.ndarray:
    """Render a card on felt, degrade it like a video frame, and cut the canonical index crop."""
    img, alpha = render_card(card, width, style)
    pad = 8
    canvas = np.zeros((img.shape[0] + 2 * pad, img.shape[1] + 2 * pad, 3), np.uint8)
    canvas[:] = FELT
    sub = canvas[pad:pad + img.shape[0], pad:pad + img.shape[1]]
    sub[:] = (img * alpha[..., None] + sub * (1 - alpha[..., None])).astype(np.uint8)
    blur, noise, q = LEVELS[level]
    f = canvas.astype(np.float32)
    if blur:
        f = cv2.GaussianBlur(f, (0, 0), blur)
    f += rng.normal(0, noise, f.shape)
    ok, buf = cv2.imencode(".jpg", np.clip(f, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, q])
    frame = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    dx, dy = rng.uniform(-2, 2, 2)
    s = CANON_W / width
    M = np.array([[1 / s, 0, pad + dx + INDEX_CROP[0] / s], [0, 1 / s, pad + dy + INDEX_CROP[1] / s]], np.float32)
    size = (INDEX_CROP[2] - INDEX_CROP[0], INDEX_CROP[3] - INDEX_CROP[1])
    return cv2.warpAffine(frame, M, size, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)


def _evaluate(clf: RankClassifier, styles, level: str, widths=(56, 64, 76), suits="sh", seed=0):
    rng = np.random.default_rng(seed)
    results = []
    for style in styles:
        for w in widths:
            for r in RANKS:
                for s in suits:
                    c = clf.classify_crop(_index_crop(r + s, w, style, level, rng))
                    ok = c.rank is not None and RANK_TO_INDEX[c.rank] == RANK_TO_INDEX[r]
                    results.append((ok, c.confidence, r, c.rank))
    return results


@pytest.mark.parametrize("level", ["clean", "medium", "heavy"])
def test_accuracy_and_calibration_on_training_styles(clf, level):
    res = _evaluate(clf, STYLES.values(), level, suits="sd")
    n = len(res)
    correct = [r for r in res if r[0]]
    wrong = [r for r in res if not r[0]]
    assert n == len(STYLES) * 3 * 13 * 2
    assert len(correct) / n >= 0.98, wrong
    # no confident misread
    assert all(c < 0.60 for _, c, _, _ in wrong), wrong
    # correct reads are almost always > 0.9
    assert np.mean([c > 0.9 for _, c, _, _ in correct]) >= 0.97


@pytest.mark.parametrize("level", ["clean", "heavy"])
def test_generalises_to_held_out_fonts(clf, level):
    res = _evaluate(clf, HELD_OUT_STYLES.values(), level, widths=(60, 72), suits="ch", seed=1)
    acc = np.mean([r[0] for r in res])
    assert acc >= 0.95
    assert all(c < 0.60 for ok, c, _, _ in res if not ok)


def test_court_cards_and_ten_keep_their_rank(clf):
    rng = np.random.default_rng(3)
    for r in ("T", "J", "Q", "K"):
        for style in STYLES.values():
            c = clf.classify_crop(_index_crop(r + "c", 64, style, "clean", rng))
            assert c.rank == r, (style.name, r, c)
            assert c.confidence > 0.9


def test_ten_margin_is_against_other_values_only(clf):
    rng = np.random.default_rng(4)
    c = clf.classify_crop(_index_crop("Kh", 64, STYLES["classic"], "clean", rng))
    assert c.rank == "K"
    # J/Q/T score high too, but the margin is measured against different counting values
    other_value = max(s for r, s in c.scores.items() if RANK_TO_INDEX[r] != RANK_TO_INDEX["K"])
    assert c.margin == pytest.approx(c.score - other_value)


def test_blank_and_noise_crops_are_not_confident(clf):
    rng = np.random.default_rng(5)
    h, w = INDEX_CROP[3] - INDEX_CROP[1], INDEX_CROP[2] - INDEX_CROP[0]
    blank = np.full((h, w, 3), 235, np.uint8)
    assert clf.classify_crop(blank).rank is None
    felt = np.zeros((h, w, 3), np.uint8)
    felt[:] = FELT
    assert clf.classify_crop(felt).confidence < 0.6
    for _ in range(20):
        noise = rng.integers(0, 255, (h, w, 3), dtype=np.uint8)
        assert clf.classify_crop(noise).confidence < 0.6


def test_partially_covered_index_is_not_confident(clf):
    rng = np.random.default_rng(6)
    confident_wrong = 0
    for r in RANKS:
        crop = _index_crop(r + "s", 64, STYLES["classic"], "medium", rng)
        covered = crop.copy()
        # cover the lower 55 % of the glyph area (like a chip or a finger over the index)
        covered[int(0.45 * crop.shape[0]):, :] = (30, 30, 150)
        c = clf.classify_crop(covered)
        if c.rank is not None and RANK_TO_INDEX[c.rank] != RANK_TO_INDEX[r] and c.confidence >= 0.6:
            confident_wrong += 1
    assert confident_wrong == 0


def test_visible_width_blanks_covered_part(clf):
    rng = np.random.default_rng(7)
    crop = _index_crop("8d", 64, STYLES["classic"], "clean", rng)
    full = clf.classify_crop(crop)
    assert full.rank == "8"
    # only a sliver visible: must not produce a confident read
    sliver = clf.classify_crop(crop, visible_width=8)
    assert sliver.rank is None or sliver.confidence < 0.6


def test_save_load_roundtrip(tmp_path, clf):
    path = tmp_path / "templates.npz"
    clf.save(path)
    loaded = RankClassifier.load(path)
    assert loaded.labels == clf.labels
    np.testing.assert_allclose(loaded.templates, clf.templates)
    assert loaded.calibration == clf.calibration
    rng = np.random.default_rng(8)
    crop = _index_crop("Qd", 64, STYLES["bold"], "medium", rng)
    a, b = clf.classify_crop(crop), loaded.classify_crop(crop)
    assert a.rank == b.rank and a.confidence == pytest.approx(b.confidence)


def test_from_labeled_samples_learns_a_new_font():
    style = HELD_OUT_STYLES["script_plain"]
    samples = []
    for r in RANKS:
        img, alpha = render_card(r + "s", 72, style)
        card = (img * alpha[..., None] + np.array(FELT) * (1 - alpha[..., None])).astype(np.uint8)
        samples.append((canonical_index_crop_from_card(card), r))
    custom = RankClassifier.from_labeled_samples(samples)
    assert custom.source == "labeled" and custom.ranks == list(RANKS)
    rng = np.random.default_rng(9)
    res = _evaluate(custom, [style], "medium", widths=(60, 70), suits="h", seed=9)
    assert np.mean([r[0] for r in res]) >= 0.95
    assert all(c < 0.6 for ok, c, _, _ in res if not ok)


def test_from_labeled_samples_tight_and_errors():
    style = STYLES["classic"]
    rng = np.random.default_rng(10)
    samples = []
    for r in RANKS:
        crop = _index_crop(r + "s", 72, style, "clean", rng)
        g = extract_rank_glyph(crop)
        assert g is not None
        x, y, w, h = g.bbox
        samples.append((crop[y:y + h, x:x + w], r))
    tight = RankClassifier.from_labeled_samples(samples, tight=True)
    assert len(tight.labels) == 13
    with pytest.raises(ValueError):
        RankClassifier.from_labeled_samples([])
    with pytest.raises(ValueError):
        RankClassifier.from_labeled_samples([(samples[0][0], "Z")], tight=True)


def test_constructor_validates_shapes():
    with pytest.raises(ValueError):
        RankClassifier(np.zeros((2, 10, 10)), ["A", "2"], [1.0, 1.0])
    with pytest.raises(ValueError):
        RankClassifier(np.zeros((2, 32, 24)), ["A"], [1.0, 1.0])
