"""
A clip and the photos the phone saved while it recorded are one pothole: only one of them
reaches the hex tables, and the day counts list it once.

    python -m pytest tests/test_patrol_same_pothole.py -q
"""

import io
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).parent.parent.resolve()))

from src.data.patrol_keys import PatrolEventKeys
from src.patrol_processor import PatrolProcessor, _unique_counts
from src.processing.clip_span import clip_span, covering_clip

DEV = '8431fdf30b7f4b31b6a6185ceb452736'
DT = '2026-10-01'
T = 1790863775179   # 2026-10-01 19:39:35.179 IST
NOW = datetime(2026, 10, 2, tzinfo=timezone.utc)
CV = {'aggregated': {'damage_severity_score': 40.0}, 'server_potholes': 1, 'server_manholes': 0,
      'knows_manholes': True, 'server_classes': ['pothole'], 'best_iou': 0.5, 'frames': 5}


def clip_json(ts=T, pre=4500, post=1500):
    return {"schema_version": 2, "kind": "event_clip", "event_id": f"evt_{ts}", "session_id": "s1", "device_id": DEV,
            "timestamp_ms": ts, "lat": 30.63, "lon": 76.72, "speed_mps": 5.0,
            "triggers": [{"source": "cv", "t_ms": 0, "class": "pothole", "confidence": 0.7}],
            "clip": {"file": "x.mp4", "duration_ms": pre + post, "pre_roll_ms": pre, "post_roll_ms": post}}


def photo_json(ts):
    return {"schema_version": 2, "kind": "detection", "session_id": "s1", "device_id": DEV, "timestamp_ms": ts,
            "lat": 30.63, "lon": 76.72, "classes": ["pothole"], "confidences": [0.6],
            "boxes": [{"class": "pothole", "confidence": 0.6, "x": 0.4, "y": 0.6, "w": 0.1, "h": 0.1}]}


def keys(folder, stem):
    ext = 'mp4' if folder == 'clips' else 'jpg'
    base = f'patrol/dt={DT}/device={DEV}/{folder}/{stem}'
    return PatrolEventKeys(dt=DT, device_id=DEV, folder=folder, stem=stem,
                           json_obj={'key': f'{base}.json', 'last_modified': NOW, 'name': f'{stem}.json'},
                           media_obj={'key': f'{base}.{ext}', 'last_modified': NOW, 'name': f'{stem}.{ext}'})


class FakeProcessor(PatrolProcessor):
    """PatrolProcessor with S3, DynamoDB, models and geocoding replaced by in-memory stand-ins."""

    def __init__(self, sidecars):
        self.sidecars = sidecars
        self.items, self.hex_updates, self.reports = {}, [], {}
        self.cfg = SimpleNamespace(event_window_ms=2000, gps_fallback_tolerance_ms=30000, h3_resolution_damage=9,
                                   h3_resolution_congestion=8, default_city='mohali')
        self.t_events, self.t_processed = 'events', 'processed'
        self.stats = Counter()
        get = lambda Bucket, Key: {'Body': io.BytesIO(json.dumps(self.sidecars[Key]).encode())}
        self.s3 = SimpleNamespace(bucket_name='b', s3_client=SimpleNamespace(get_object=get),
                                  download_file=lambda key, local: None, get_s3_uri=lambda key: f's3://b/{key}')
        self.db = SimpleNamespace(put_plain_item=lambda table, item: self.items.__setitem__(item['stem'], item),
                                  mark_video_processed=lambda t, d, dt, stem, status, report_data:
                                      self.reports.__setitem__(stem, report_data))
        self.bp = SimpleNamespace(location_utils=SimpleNamespace(lat_lon_to_h3=lambda lat, lon, resolution: 'hex'),
                                  metrics_calculator=SimpleNamespace(calculate_congestion_level=lambda *a, **k: 'low'))

    def _city_for(self, lat, lon, resolution=None):
        return 'mohali', 'Punjab'

    def _clip_cv(self, path, event, ev):
        return dict(CV)

    def _photo_cv(self, path, event, ev, session_hint):
        return dict(CV)

    def _update_hex_tables(self, ev, *args):
        self.hex_updates.append(ev.stem)

    def process(self, evs, cps):
        day = self._day_clip_state(DT, list(self.items.values()), cps)
        for ev in sorted(evs, key=lambda e: (e.folder != 'clips', e.stem)):
            self._process_event(ev, None, {}, '/tmp', cps, day)


def make(events):
    sidecars = {ev.json_obj['key']: body for ev, body in events}
    return FakeProcessor(sidecars), [ev for ev, _ in events]


def test_photo_taken_while_the_clip_recorded_is_not_counted_again():
    clip, photo = keys('clips', '2026-10-01_19-39-35-179'), keys('detections', '19-39-35-073')
    p, evs = make([(clip, clip_json()), (photo, photo_json(T - 106))])
    p.process(evs, {})
    assert p.hex_updates == [clip.stem]
    assert p.items[photo.stem]['in_clip'] == clip.stem
    assert p.reports[photo.stem]['counted_with'] == clip.stem and not p.reports[photo.stem].get('aggregated')
    assert (p.items[clip.stem]['clip_start_ms'], p.items[clip.stem]['clip_end_ms']) == (T - 4500, T + 1500)


def test_photo_after_the_clip_ended_is_its_own_pothole():
    clip, photo = keys('clips', '2026-10-01_19-39-35-179'), keys('detections', '19-39-40-179')
    p, evs = make([(clip, clip_json()), (photo, photo_json(T + 5000))])
    p.process(evs, {})
    assert p.hex_updates == [clip.stem, photo.stem]
    assert 'in_clip' not in p.items[photo.stem] or p.items[photo.stem]['in_clip'] is None


def test_clip_arriving_after_its_photo_was_counted_is_not_counted_again():
    clip, photo = keys('clips', '2026-10-01_19-39-35-179'), keys('detections', '19-39-35-073')
    p, _ = make([(clip, clip_json()), (photo, photo_json(T - 106))])
    cps = {}
    p.process([photo], cps)                     # first run: only the photo had been uploaded
    cps[photo.checkpoint_key] = {'aggregated': True}
    p.process([clip], cps)                      # next run: the clip arrives
    assert p.hex_updates == [photo.stem]
    assert p.reports[clip.stem]['counted_with'] == photo.stem


def test_day_counts_list_a_clip_and_its_photos_once():
    events = [
        {'kind': 'clip', 'stem': 'c', 'phone_classes': ['pothole']},
        {'kind': 'detection', 'stem': 'p1', 'phone_classes': ['pothole'], 'in_clip': 'c'},
        {'kind': 'detection', 'stem': 'p2', 'phone_classes': ['manhole'], 'in_clip': 'c'},
        {'kind': 'detection', 'stem': 'p3', 'phone_classes': ['pothole']},
    ]
    assert _unique_counts(events) == {'unique_events': 2, 'detections_in_clips': 2,
                                      'by_phone_class_unique': {'pothole': 2, 'manhole': 1}}


def test_old_rows_without_rolls_still_cover_the_photo_of_the_same_hit():
    start, end = clip_span(T, [{'t_ms': 0}], {'duration_ms': 966})
    assert covering_clip(T - 106, [(start, end, 'c')]) == 'c'
    assert covering_clip(T + 4000, [(start, end, 'c')]) is None
