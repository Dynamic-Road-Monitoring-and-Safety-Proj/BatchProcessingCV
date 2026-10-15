"""
Parsing and validation of AI Patrol JSON sidecars (schema v1 and v2).

Clip sidecars have kind 'event_clip' (triggers + clip block); detection sidecars
have kind 'detection' (classes, confidences and normalized xywh boxes).
v1 sidecars lack device_id/app_version; the device then comes from the key.
"""

import json
from datetime import datetime, timedelta, timezone
from typing import Dict, Any, List, Optional

IST = timezone(timedelta(hours=5, minutes=30))

VOICE_CATEGORIES = ('ROAD_DAMAGE', 'GARBAGE_DUMP', 'TRAFFIC_VIOLATION')


class SidecarError(ValueError):
    """Raised when a sidecar cannot be used; the message is the quarantine reason."""


def ist_datetime(timestamp_ms: int) -> datetime:
    """Epoch ms -> timezone-aware IST datetime."""
    return datetime.fromtimestamp(timestamp_ms / 1000.0, tz=IST)


def _num(value) -> Optional[float]:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if v == v else None  # drop NaN


def _valid_gps(lat, lon) -> bool:
    lat, lon = _num(lat), _num(lon)
    if lat is None or lon is None:
        return False
    if lat == 0.0 and lon == 0.0:
        return False
    return -90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0


def dedupe_triggers(triggers: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Drop exact repeats of (source, class/category, t_ms); early v2 builds wrote CV triggers twice."""
    seen = set()
    out = []
    for t in triggers or []:
        if not isinstance(t, dict):
            continue
        key = (t.get('source'), t.get('class') or t.get('category'), t.get('t_ms'))
        if key in seen:
            continue
        seen.add(key)
        out.append(t)
    return out


def parse_sidecar(raw: bytes, dt: str, device_id: str, folder: str) -> Dict[str, Any]:
    """
    Validate a sidecar and return a normalized event dict.

    Args:
        raw: JSON bytes
        dt: Capture day from the key (yyyy-MM-dd, IST)
        device_id: Device id from the key
        folder: 'clips' or 'detections'

    Returns:
        Normalized event dict

    Raises:
        SidecarError: with a short reason when the sidecar is unusable
    """
    try:
        data = json.loads(raw.decode('utf-8'))
    except Exception:
        raise SidecarError('json_unreadable')
    if not isinstance(data, dict):
        raise SidecarError('json_not_object')

    expected_kind = 'event_clip' if folder == 'clips' else 'detection'
    if data.get('kind') != expected_kind:
        raise SidecarError(f"kind_mismatch:{data.get('kind')}")

    ts = data.get('timestamp_ms')
    if not isinstance(ts, (int, float)) or ts <= 0:
        raise SidecarError('timestamp_ms_missing')
    ts = int(ts)
    local = ist_datetime(ts)
    if local.strftime('%Y-%m-%d') != dt:
        # Filed under the wrong capture day: the key and the content disagree.
        raise SidecarError(f"wrong_day:{local.strftime('%Y-%m-%d')}")

    sidecar_device = data.get('device_id')
    if sidecar_device and sidecar_device != device_id:
        raise SidecarError('device_mismatch')

    lat, lon = data.get('lat'), data.get('lon')
    has_gps = _valid_gps(lat, lon)
    speed = _num(data.get('speed_mps'))

    event: Dict[str, Any] = {
        'kind': 'clip' if folder == 'clips' else 'detection',
        'schema_version': int(data.get('schema_version') or 1),
        'event_id': data.get('event_id') or '',
        'session_id': data.get('session_id') or '',
        'device_id': device_id,
        'app_version': data.get('app_version') or '',
        'timestamp_ms': ts,
        'time_ist': local.strftime('%Y-%m-%dT%H:%M:%S.%f')[:-3] + '+05:30',
        'hour_ist': local.hour,
        'lat': float(lat) if has_gps else None,
        'lon': float(lon) if has_gps else None,
        'speed_mps': speed if speed is not None and speed >= 0 else None,
        'triggers': [],
        'trigger_sources': [],
        'phone_classes': [],
        'phone_max_confidence': 0.0,
        'voice_categories': [],
        'sensor_trigger_rms': None,
        'phone_boxes': [],
        'clip': None,
        'image': None,
        'model': None,
    }

    if folder == 'clips':
        triggers = dedupe_triggers(data.get('triggers'))
        if not triggers:
            raise SidecarError('no_triggers')
        event['triggers'] = triggers
        event['trigger_sources'] = sorted({t.get('source') for t in triggers if t.get('source')})
        cv = [t for t in triggers if t.get('source') == 'cv']
        event['phone_classes'] = sorted({t.get('class') for t in cv if t.get('class')})
        event['phone_max_confidence'] = max((_num(t.get('confidence')) or 0.0 for t in cv), default=0.0)
        event['voice_categories'] = sorted({
            t.get('category') for t in triggers
            if t.get('source') == 'voice' and t.get('category') in VOICE_CATEGORIES
        })
        sensor = [t for t in triggers if t.get('source') == 'sensor']
        if sensor:
            event['sensor_trigger_rms'] = max(_num(t.get('rms')) or 0.0 for t in sensor)
            event['sensor_trigger_threshold'] = max(_num(t.get('threshold')) or 0.0 for t in sensor)
        clip = data.get('clip') or {}
        event['clip'] = {
            'file': clip.get('file'),
            'frame_count': clip.get('frame_count'),
            'duration_ms': clip.get('duration_ms'),
            'width': clip.get('width'),
            'height': clip.get('height'),
            'rotation_hint_deg': clip.get('rotation_hint_deg'),
            'pre_roll_ms': clip.get('pre_roll_ms'),
            'post_roll_ms': clip.get('post_roll_ms'),
        }
    else:
        boxes = []
        for b in data.get('boxes') or []:
            vals = [_num(b.get(k)) for k in ('x', 'y', 'w', 'h')]
            if any(v is None for v in vals):
                raise SidecarError('box_not_numeric')
            x, y, w, h = vals
            if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0
                    and x + w <= 1.0001 and y + h <= 1.0001):
                raise SidecarError('box_out_of_range')
            boxes.append({'class': b.get('class'), 'confidence': _num(b.get('confidence')) or 0.0,
                          'x': x, 'y': y, 'w': w, 'h': h})
        event['phone_boxes'] = boxes
        classes = data.get('classes') or [b['class'] for b in boxes]
        event['phone_classes'] = sorted({c for c in classes if c})
        confs = [_num(c) for c in (data.get('confidences') or [])] + [b['confidence'] for b in boxes]
        event['phone_max_confidence'] = max((c for c in confs if c is not None), default=0.0)
        event['trigger_sources'] = ['cv']
        event['image'] = data.get('image') or {}
        event['model'] = data.get('model') or {}

    return event
