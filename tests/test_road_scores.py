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


def test_traffic_comes_from_vehicles_seen_not_own_speed():
    assert congestion_level(10, 0.0, 0) == 'low'      # empty road, recording car slow
    assert congestion_level(None, 0.0, 0) == 'low'
    assert congestion_level(18, 1.5, 2) == 'low'      # one or two cars ahead
    assert congestion_level(18, 2.7, 3) == 'low'


def test_queues_and_crowded_roads():
    assert congestion_level(21, 2.4, 4) == 'medium'   # slow queue at a junction
    assert congestion_level(60, 2.4, 4) == 'low'      # same count, moving freely
    assert congestion_level(50, 3.2, 4) == 'medium'
    assert congestion_level(None, 1.0, 5) == 'medium'
    assert congestion_level(40, 6.5, 8) == 'high'
    assert congestion_level(10, 4.2, 7) == 'high'     # crowded and crawling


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
    assert second['congestion_level'] == 'low'   # 0.2 vehicles per frame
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


def test_hex_values_are_a_true_average_over_visits():
    agg = _aggregator()
    item = agg.create_new_damage_item('h', {'damage_severity_score': 90.0, 'total_potholes': 3})
    for score in (30.0, 0.0):
        item = agg.aggregate_damage_metrics(item, {'damage_severity_score': score, 'total_potholes': 1})
    assert round(float(item['damage_severity_score']), 6) == 40.0     # (90 + 30 + 0) / 3
    assert item['event_count'] == 3 and item['total_potholes'] == 5
    assert item['prophet_classification'] == 'moderate'


def test_peak_hour_needs_half_the_visits():
    agg = _aggregator()
    item = agg.create_new_congestion_item('h', {'velocity_avg': 30.0, 'peak_hour_flag': True})
    item = agg.aggregate_congestion_metrics(item, {'velocity_avg': 30.0, 'peak_hour_flag': False})
    assert item['peak_hour_flag'] is True          # 1 of 2
    item = agg.aggregate_congestion_metrics(item, {'velocity_avg': 30.0, 'peak_hour_flag': False})
    assert item['peak_hour_flag'] is False         # 1 of 3


def test_ride_comfort_follows_roughness_bands():
    from src.config.processing_config import ProcessingConfig
    from src.processing.sensor_analyzer import SensorAnalyzer
    sa = SensorAnalyzer(ProcessingConfig())
    typical = {'spike_index': 0.025, 'jerk_magnitude': 0.35}
    smooth = sa.calculate_ride_comfort_score({'roughness_index': 0.3, **typical})
    fair = sa.calculate_ride_comfort_score({'roughness_index': 0.6, **typical})
    rough = sa.calculate_ride_comfort_score({'roughness_index': 1.2, **typical})
    assert smooth >= 75 > fair >= 60 > rough
    # a huge (drifted) vertical displacement no longer changes the score
    assert sa.calculate_ride_comfort_score({'roughness_index': 0.3, 'vertical_displacement': 16.8, **typical}) == smooth


def test_bumpiness_is_relative_to_the_same_drive_and_speed():
    from src.processing.sensor_day import add_relative_bumpiness, bumpiness_level
    # a drive whose phone reads 0.4 at 20 km/h and 0.8 at 80 km/h on ordinary road
    hexes = [{'roughness_index': 0.4 + 0.4 * (v - 20) / 60, 'speed_avg_kmh': v} for v in range(20, 81, 6)]
    hexes.append({'roughness_index': 0.95, 'speed_avg_kmh': 26})   # much rougher than usual at this speed
    out = add_relative_bumpiness(hexes)
    assert bumpiness_level(out[-2]['bumpiness']) == 'normal'        # fast but ordinary road
    assert bumpiness_level(out[-1]['bumpiness']) == 'very_bumpy'
