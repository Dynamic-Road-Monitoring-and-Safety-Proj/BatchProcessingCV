"""Damage boxes that cannot be road damage are dropped before counting (dash-mounted phone clips)."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

pytest.importorskip('torch')
from src.models.detection_model import filter_damage_boxes

H, W = 720, 1280


def kept(box, name, conf):
    return bool(filter_damage_boxes([(box, name, conf)], H, W))


def test_pothole_on_the_road_is_kept():
    assert kept((600, 450, 660, 480), 'pothole', 0.51)       # small, mid-road
    assert kept((300, 660, 380, 712), 'pothole', 0.68)       # close, broken lane, short box at the bottom


def test_boxes_in_the_sky_are_dropped():
    assert not kept((700, 230, 760, 245), 'pothole', 0.40)   # signboard above the horizon
    assert not kept((700, 200, 730, 220), 'garbage', 0.85)


def test_dashboard_and_windscreen_reflections_are_dropped():
    assert not kept((10, 560, 330, 705), 'crack', 0.96)      # tall, wide box resting on the bottom edge


def test_lengthwise_crack_reaching_the_bottom_is_kept():
    assert kept((620, 560, 700, 705), 'crack', 0.78)         # tall but narrow


def test_weak_cracks_are_dropped_strong_ones_kept():
    assert not kept((500, 560, 620, 600), 'crack', 0.42)
    assert kept((500, 560, 620, 600), 'crack', 0.72)
