"""Tests for table layouts (bjradar.recognition.layout)."""

from __future__ import annotations

import json

import pytest

from bjradar.recognition.detector import Detection
from bjradar.recognition.layout import Rect, TableLayout, default_layout, default_seat_center


def det(x: float, y: float, w: float = 64, h: float = 90) -> Detection:
    return Detection(bbox=(int(x), int(y), int(w), int(h)), rank="5", confidence=0.99, face_up=True,
                     center=(x + w / 2, y + h / 2), corner=(x, y), card_size=(64.0, 90.0))


def test_rect_helpers():
    r = Rect(0.1, 0.2, 0.3, 0.4)
    assert r.to_px(1000, 500) == (100, 100, 400, 300)
    assert r.contains_px(150, 150, 1000, 500)
    assert not r.contains_px(50, 150, 1000, 500)
    assert r.center == pytest.approx((0.25, 0.4))
    assert Rect.from_any(r.to_list()) == r
    assert Rect.from_any({"x": 0.1, "y": 0.2, "w": 0.3, "h": 0.4}) == r


def test_default_layout_regions():
    lay = default_layout()
    assert sorted(lay.seats) == [1, 2, 3, 4, 5, 6, 7]
    assert lay.banner is not None and lay.burn is not None and lay.cut_card is not None
    W, H = 1600, 900
    assert lay.card_height_px(H) == pytest.approx(90.0)
    # seat centres are inside their own region and nowhere else
    for s in range(1, 8):
        cx, cy = default_seat_center(s)
        assert lay.region_of(cx * W, cy * H, W, H) == ("seat", s)
    assert lay.region_of(0.5 * W, 0.15 * H, W, H) == ("dealer", "dealer")
    assert lay.region_of(lay.burn.center[0] * W, lay.burn.center[1] * H, W, H) == ("burn", "burn")
    assert lay.region_of(5, 5, W, H) is None
    rois = lay.roi_rects_px(W, H)
    assert len(rois) == 9  # dealer, burn, 7 seats


def test_json_roundtrip(tmp_path):
    lay = default_layout()
    p = tmp_path / "layout.json"
    lay.save(p)
    data = json.loads(p.read_text())
    assert data["name"] == "synthetic-default" and set(data["seats"]) == {str(i) for i in range(1, 8)}
    back = TableLayout.load(p)
    assert back == lay
    assert TableLayout.from_json(lay.to_json()) == lay


def test_from_dict_rejects_unknown_keys():
    d = default_layout().to_dict()
    d["bogus"] = 1
    with pytest.raises(ValueError):
        TableLayout.from_dict(d)


def test_minimal_custom_layout():
    lay = TableLayout.from_dict({"dealer": [0.3, 0.0, 0.4, 0.3], "seats": {"1": [0.0, 0.5, 0.5, 0.5],
                                                                         "2": [0.5, 0.5, 0.5, 0.5]}})
    assert lay.burn is None and lay.banner is None
    assert lay.region_of(100, 300, 400, 400) == ("seat", 1)
    assert lay.region_of(300, 300, 400, 400) == ("seat", 2)
    assert len(lay.roi_rects_px(400, 400)) == 3


def test_assign_orders_and_groups_hands():
    lay = default_layout()
    shape = (900, 1600, 3)
    cx = default_seat_center(4)[0] * 1600
    y = default_seat_center(4)[1] * 900 - 50
    # split at seat 4: two fanned hands separated by a gap
    hand0 = [det(cx - 120, y), det(cx - 88, y - 4)]
    hand1 = [det(cx + 20, y), det(cx + 52, y - 4), det(cx + 84, y - 8)]
    dealer = [det(700, 100), det(735, 100)]
    out = lay.assign(list(reversed(hand1 + hand0)) + dealer, shape)
    seat = [a for a in out if a.region == "seat"]
    assert {a.seat for a in seat} == {4}
    groups = {(a.group, a.order): a.detection.bbox[0] for a in seat}
    assert sorted(groups) == [(0, 0), (0, 1), (1, 0), (1, 1), (1, 2)]
    assert groups[(0, 0)] < groups[(0, 1)] < groups[(1, 0)] < groups[(1, 1)] < groups[(1, 2)]
    assert all(a.n_groups == 2 for a in seat)
    dl = sorted((a.order, a.detection.bbox[0]) for a in out if a.region == "dealer")
    assert [o for o, _ in dl] == [0, 1]


def test_hand_poking_into_neighbour_seat_stays_together():
    lay = default_layout()
    shape = (900, 1600, 3)
    left_edge_seat7 = lay.seats[7].x * 1600
    y = default_seat_center(7)[1] * 900 - 50
    # first card's centre lies a little inside seat 6's region, the hand's centre is in seat 7
    hand = [det(left_edge_seat7 - 40, y), det(left_edge_seat7 - 8, y - 4), det(left_edge_seat7 + 24, y - 8)]
    out = lay.assign(hand, shape)
    assert {a.seat for a in out} == {7}
    assert [a.order for a in sorted(out, key=lambda a: a.detection.bbox[0])] == [0, 1, 2]


def test_detections_outside_regions_are_dropped():
    lay = default_layout()
    out = lay.assign([det(2, 2)], (900, 1600, 3))
    assert out == []
