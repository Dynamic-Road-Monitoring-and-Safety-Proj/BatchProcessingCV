"""
Road scores shared by the legacy video path, AI Patrol and the hex aggregator, so a clip
and a hexagon are always scored and labelled by the same rules.

Scales (what the dashboard reads):
    damage_severity_score   0-100   (good < 30, moderate 30-69, severe >= 70)
    congestion_level        low | medium | high (from vehicles visible, see congestion_level)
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

# Traffic levels, in vehicles visible per frame (average / most in one frame). Calibrated on the
# AI Patrol clips: 1-2 cars ahead is light traffic; a queue of ~5 at a junction is medium.
HIGH_DENSITY = 6.0
HIGH_PEAK = 10
MEDIUM_DENSITY = 3.0
MEDIUM_PEAK = 5
QUEUE_DENSITY = 2.0      # a slow queue: this many on average ...
QUEUE_PEAK = 4           # ... and this many at once ...
QUEUE_SPEED_KMH = 30.0   # ... while the recording car is below this speed
CRAWL_SPEED_KMH = 15.0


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


def congestion_level(velocity_kmh: Optional[float], density: float = 0.0, peak: float = 0.0) -> str:
    """
    Traffic level from the vehicles the camera sees, not from how fast the recording car drove
    (it slows for turns, signals and bad roads on an empty street, too).

    Args:
        velocity_kmh: recording vehicle's speed; None = unknown. Only used to tell a queue from
                      a road with a few cars on it.
        density: average vehicles visible per analysed frame
        peak: most vehicles visible in one frame
    """
    slow = velocity_kmh is not None and velocity_kmh < QUEUE_SPEED_KMH
    crawling = velocity_kmh is not None and velocity_kmh < CRAWL_SPEED_KMH
    if density >= HIGH_DENSITY or peak >= HIGH_PEAK or (density >= MEDIUM_DENSITY + 1 and crawling):
        return 'high'
    if density >= MEDIUM_DENSITY or peak >= MEDIUM_PEAK or (density >= QUEUE_DENSITY and peak >= QUEUE_PEAK and slow):
        return 'medium'
    return 'low'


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
