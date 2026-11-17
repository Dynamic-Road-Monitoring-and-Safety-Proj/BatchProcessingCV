"""
One pothole saved as several clips / photos reaches the hex tables once, and the day counts list it once.

    python -m pytest tests/test_patrol_same_pothole.py -q
"""

import io
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(ROOT))

from src.data.patrol_keys import PatrolEventKeys
from src.patrol_processor import PatrolProcessor, _unique_counts

DEV = '8431fdf30b7f4b31b6a6185ceb452736'
DT = '2026-10-01'
T = 1790863775179   # 2026-10-01 19:39:35.179 IST
NOW = datetime(2026, 10, 2, tzinfo=timezone.utc)
CV = {'aggregated': {'damage_severity_score': 40.0}, 'server_potholes': 1, 'server_manholes': 0,
      'knows_manholes': True, 'server_classes': ['pothole'], 'best_iou': 0.5, 'frames': 5}


def clip_json(ts=T, pre=7366, post=1500):
    return {"schema_version": 2, "kind": "event_clip", "event_id": f"evt_{ts}", "session_id": "s1", "device_id": DEV,
            "timestamp_ms": ts, "lat": 30.63, "lon": 76.72, "speed_mps": 5.0,
            "triggers": [{"source": "cv", "t_ms": 0, "class": "pothole", "confidence": 0.7}],
            "clip": {"file": "x.mp4", "duration_ms": pre + post, "pre_roll_ms": pre, "post_roll_ms": post}}


def photo_json(ts, cls='pothole'):
    return {"schema_version": 2, "kind": "detection", "session_id": "s1", "device_id": DEV, "timestamp_ms": ts,
            "lat": 30.63, "lon": 76.72, "classes": [cls], "confidences": [0.6],
            "boxes": [{"class": cls, "confidence": 0.6, "x": 0.4, "y": 0.6, "w": 0.1, "h": 0.1}]}


def keys(folder, stem):
    ext = 'mp4' if folder == 'clips' else 'jpg'
    base = f'patrol/dt={DT}/device={DEV}/{folder}/{stem}'
    return PatrolEventKeys(dt=DT, device_id=DEV, folder=folder, stem=stem,
                           json_obj={'key': f'{base}.json', 'last_modified': NOW, 'name': f'{stem}.json'},
                           media_obj={'key': f'{base}.{ext}', 'last_modified': NOW, 'name': f'{stem}.{ext}'})


class FakeProcessor(PatrolProcessor):
    """PatrolProcessor with S3, DynamoDB, models and geocoding replaced by in-memory stand-ins (no media files)."""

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

    def process(self, todo, listed, cps, tmp):
        day = self._same_pothole_day(DT, listed, cps, str(tmp))
        for ev in sorted(todo, key=lambda e: (e.folder != 'clips', e.stem)):
            self._process_event(ev, None, {}, str(tmp), cps, day)


def make(events):
    return FakeProcessor({ev.json_obj['key']: body for ev, body in events}), [ev for ev, _ in events]


def test_photo_of_the_same_detection_moment_is_not_counted_again(tmp_path):
    clip, photo = keys('clips', '2026-10-01_19-39-35-179'), keys('detections', '19-39-35-073')
    p, evs = make([(clip, clip_json()), (photo, photo_json(T - 106))])
    p.process(evs, evs, {}, tmp_path)
    assert p.hex_updates == [clip.stem]
    assert p.items[photo.stem]['same_pothole_as'] == photo.stem or p.items[clip.stem]['same_pothole_as'] == photo.stem
    assert p.reports[photo.stem]['counted_with'] == clip.stem and not p.reports[photo.stem].get('aggregated')


def test_photo_in_the_clip_pre_roll_but_seconds_before_its_trigger_is_another_pothole(tmp_path):
    # The clip recorded 7.4 s before its trigger; a photo 3.9 s before the trigger shows road ~40 m back
    clip, photo = keys('clips', '2026-10-01_19-39-35-179'), keys('detections', '19-39-31-279')
    p, evs = make([(clip, clip_json()), (photo, photo_json(T - 3900))])
    p.process(evs, evs, {}, tmp_path)
    assert p.hex_updates == [clip.stem, photo.stem]
    assert p.items[photo.stem]['same_pothole_as'] is None and p.items[clip.stem]['same_pothole_as'] is None


def test_different_class_at_the_same_moment_is_its_own_find(tmp_path):
    clip, photo = keys('clips', '2026-10-01_19-39-35-179'), keys('detections', '19-39-35-073')
    p, evs = make([(clip, clip_json()), (photo, photo_json(T - 106, 'manhole'))])
    p.process(evs, evs, {}, tmp_path)
    assert p.items[photo.stem]['same_pothole_as'] is None


def test_clip_arriving_after_its_photo_was_counted_is_not_counted_again(tmp_path):
    clip, photo = keys('clips', '2026-10-01_19-39-35-179'), keys('detections', '19-39-35-073')
    p, _ = make([(clip, clip_json()), (photo, photo_json(T - 106))])
    cps = {}
    p.process([photo], [photo], cps, tmp_path)          # first run: only the photo had been uploaded
    cps[photo.checkpoint_key] = {'aggregated': True}
    p.process([clip], [clip, photo], cps, tmp_path)     # next run: the clip arrives
    assert p.hex_updates == [photo.stem]
    assert p.reports[clip.stem]['counted_with'] == photo.stem


def test_day_counts_list_each_pothole_once():
    events = [
        {'kind': 'clip', 'stem': 'c', 'phone_classes': ['pothole']},
        {'kind': 'detection', 'stem': 'p1', 'phone_classes': ['pothole'], 'same_pothole_as': 'c'},
        {'kind': 'detection', 'stem': 'p2', 'phone_classes': ['pothole']},
        {'kind': 'detection', 'stem': 'p3', 'phone_classes': ['pothole'], 'same_pothole_as': 'p2'},
        {'kind': 'detection', 'stem': 'p4', 'phone_classes': ['manhole']},
    ]
    assert _unique_counts(events) == {'unique_events': 3, 'repeat_detections': 2,
                                      'by_phone_class_unique': {'pothole': 2, 'manhole': 1}}


def test_both_pipelines_use_the_same_rule():
    assert (ROOT / 'patrol' / 'samepothole.py').read_bytes() == (ROOT / 'src' / 'processing' / 'same_pothole.py').read_bytes()
