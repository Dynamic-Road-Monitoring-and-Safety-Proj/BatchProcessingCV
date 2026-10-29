"""
Road scores shared by the legacy video path, AI Patrol and the hex aggregator, so a clip
and a hexagon are always scored and labelled by the same rules.

Scales (what the dashboard reads):
    damage_severity_score   0-100   (good < 30, moderate 30-69, severe >= 70)
    congestion_level        low | medium | high
"""

from typing import Dict, Optional

SEVERITY_MODERATE = 30.0
SEVERITY_SEVERE = 70.0

# Severity parts (points, total 100)
MAX_OBJECT_POINTS = 50.0      # 10 points per damage object visible at once, 5 or more = 50
POINTS_PER_OBJECT = 10.0
MAX_AREA_POINTS = 30.0        # 3 points per % of the picture covered by damage, 10 % or more = 30
POINTS_PER_AREA_PCT = 3.0
MAX_FREQUENCY_POINTS = 20.0   # share of frames with damage: 100 % = 20

VELOCITY_HIGH_BELOW = 20.0    # km/h
VELOCITY_MEDIUM_BELOW = 40.0  # km/h


def damage_severity(objects: float, area_fraction: float, frequency_pct: float) -> float:
    """
    0-100 damage severity of one clip/photo (or one hexagon's per-visit averages).

    Args:
        objects: damage objects (potholes, cracks, broken road) visible at the same time
        area_fraction: average share of the picture covered by damage boxes, 0-1
        frequency_pct: share of analysed frames that show any damage, 0-100
    """
    objects_pts = min(max(objects, 0.0) * POINTS_PER_OBJECT, MAX_OBJECT_POINTS)
    area_pts = min(max(area_fraction, 0.0) * 100.0 * POINTS_PER_AREA_PCT, MAX_AREA_POINTS)
    freq_pts = min(max(frequency_pct, 0.0), 100.0) / 100.0 * MAX_FREQUENCY_POINTS
    return round(objects_pts + area_pts + freq_pts, 2)


def damage_class(severity: float) -> str:
    """good / moderate / severe from a 0-100 severity (stored as prophet_classification)."""
    if severity >= SEVERITY_SEVERE:
        return 'severe'
    if severity >= SEVERITY_MODERATE:
        return 'moderate'
    return 'good'


def congestion_level(velocity_kmh: Optional[float], density: float = 0.0) -> str:
    """
    Traffic level from the recording vehicle's speed and vehicles per frame.

    velocity_kmh None means the speed is unknown (no GPS speed); then density alone decides.
    """
    if velocity_kmh is None:
        if density > 5.0:
            return 'high'
        return 'medium' if density >= 1.0 else 'low'

    if velocity_kmh < VELOCITY_HIGH_BELOW:
        level = 'high'
    elif velocity_kmh < VELOCITY_MEDIUM_BELOW:
        level = 'medium'
    else:
        level = 'low'
    if density <= 0:
        return level
    # A sparse road at low speed is not a jam; a crowded road at speed is busier than "low"
    if density < 1.0 and level == 'high':
        return 'medium'
    if density > 5.0 and level == 'low':
        return 'medium'
    return level


def vehicle_class_key(name: str) -> str:
    """Model class name -> dashboard key: 'Auto-Rickshaw' -> 'auto_rickshaw', 'Bus' -> 'bus'."""
    return str(name).strip().lower().replace('-', '_').replace(' ', '_')


def normalize_vehicle_counts(counts: Dict[str, float]) -> Dict[str, float]:
    """Merge counts whose class names differ only in case / separators."""
    out: Dict[str, float] = {}
    for name, value in (counts or {}).items():
        key = vehicle_class_key(name)
        out[key] = out.get(key, 0.0) + float(value or 0)
    return out
