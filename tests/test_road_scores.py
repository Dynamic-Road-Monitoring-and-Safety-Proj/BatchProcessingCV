"""Shared road scores: severity scale, damage classes, traffic levels, vehicle class names."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.processing.road_scores import (damage_severity, damage_class, congestion_level,
                                        vehicle_class_key, normalize_vehicle_counts)


def test_severity_is_0_to_100():
    assert damage_severity(0, 0.0, 0.0) == 0.0
    assert damage_severity(50, 1.0, 100.0) == 100.0


def test_severity_parts():
    # 2 potholes (20) + 5 % of the picture (15) + half the frames (10)
    assert damage_severity(2, 0.05, 50.0) == 45.0


def test_more_damage_never_scores_lower():
    assert damage_severity(6, 0.14, 95) > damage_severity(2, 0.02, 30) > damage_severity(1, 0.0, 5)


def test_damage_classes_reachable():
    assert damage_class(damage_severity(0, 0, 0)) == 'good'
    assert damage_class(damage_severity(2, 0.03, 40)) == 'moderate'
    assert damage_class(damage_severity(6, 0.14, 95)) == 'severe'


def test_congestion_by_speed_and_density():
    assert congestion_level(10, 2.0) == 'high'
    assert congestion_level(10, 0.5) == 'medium'      # slow but empty road is not a jam
    assert congestion_level(30, 2.0) == 'medium'
    assert congestion_level(60, 6.0) == 'medium'      # fast but crowded
    assert congestion_level(60, 2.0) == 'low'


def test_unknown_speed_uses_density_only():
    assert congestion_level(None, 0.2) == 'low'
    assert congestion_level(None, 2.0) == 'medium'
    assert congestion_level(None, 6.0) == 'high'


def test_vehicle_class_names():
    assert vehicle_class_key('Auto-Rickshaw') == 'auto_rickshaw'
    assert vehicle_class_key('cycle-rickshaw') == 'cycle_rickshaw'
    assert vehicle_class_key('E-Rickshaw') == 'e_rickshaw'
    assert normalize_vehicle_counts({'Car': 2, 'car': 1, 'Bicycle': 3}) == {'car': 3.0, 'bicycle': 3.0}


def _aggregator():
    from src.config.processing_config import ProcessingConfig
    from src.database.aggregator import MetricsAggregator
    return MetricsAggregator(ProcessingConfig())


def test_unknown_speed_is_not_averaged_in_as_zero():
    from src.database.dynamodb_manager import sanitize_for_dynamodb
    agg = _aggregator()
    first = sanitize_for_dynamodb(agg.create_new_congestion_item('h', {'velocity_avg': None, 'traffic_density': 0.2}))
    assert 'velocity_avg' not in first
    second = agg.aggregate_congestion_metrics(first, {'velocity_avg': 50.0, 'traffic_density': 0.2})
    assert float(second['velocity_avg']) == 50.0
    assert second['congestion_level'] == 'low'
    third = agg.aggregate_congestion_metrics(second, {'traffic_density': 0.2})
    assert float(third['velocity_avg']) == 50.0


def test_vehicle_breakdown_is_per_frame_with_one_spelling():
    from src.config.processing_config import ProcessingConfig
    from src.processing.metrics_calculator import MetricsCalculator
    mc = MetricsCalculator(ProcessingConfig())
    comp = mc.classify_vehicle_composition({'Car': 20, 'Auto-Rickshaw': 10, 'Bicycle': 10})
    assert comp['detailed'] == {'car': 20, 'auto_rickshaw': 10, 'bicycle': 10}
    per_frame = mc.vehicles_per_frame(comp['detailed'], 20)
    assert per_frame == {'car': 1.0, 'auto_rickshaw': 0.5, 'bicycle': 0.5}

    agg = _aggregator()
    old = {'hex_id': 'h', 'vehicle_detailed': {'Bicycle': 1.0, 'bicycle': 0.0}, 'event_count': 1}
    merged = agg.aggregate_congestion_metrics(old, {'vehicle_detailed': {'bicycle': 1.0}})
    assert 'Bicycle' not in merged['vehicle_detailed']
    assert float(merged['vehicle_detailed']['bicycle']) == 1.0
