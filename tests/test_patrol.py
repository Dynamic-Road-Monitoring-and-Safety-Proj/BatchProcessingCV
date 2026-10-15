"""
Offline unit tests for the AI Patrol / capture-day path (no AWS, no models).

    python -m pytest tests/test_patrol.py -q
"""

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent.resolve()))

from src.data.patrol_keys import group_objects
from src.processing.patrol_sidecar import parse_sidecar, SidecarError, dedupe_triggers
from src.processing import patrol_media as pm
from src.processing import sensor_day as sd
from src.processing.sensor_analyzer import SensorAnalyzer
from src.config.processing_config import ProcessingConfig

DEV = '8431fdf30b7f4b31b6a6185ceb452736'
NOW = datetime(2026, 10, 2, tzinfo=timezone.utc)


def obj(key, size=10):
    return {'key': key, 'size': size, 'last_modified': NOW, 'name': os.path.basename(key)}


# ---------------------------------------------------------------- keys

def test_group_objects_pairs_media_and_json_and_parts():
    objs = [
        obj(f'patrol/dt=2026-10-01/device={DEV}/clips/2026-10-01_19-39-35-179.mp4'),
        obj(f'patrol/dt=2026-10-01/device={DEV}/clips/2026-10-01_19-39-35-179.json'),
        obj(f'patrol/dt=2026-10-01/device={DEV}/detections/19-39-34-940.jpg'),
        obj(f'csv/dt=2026-10-01/device={DEV}/2026-10-01.part-000000000000.csv'),
        obj(f'csv/dt=2026-10-01/device={DEV}/2026-10-01.part-000000104783.csv'),
        obj('videos/01-10-2026/8431fdf3/x.mp4'),                      # legacy, ignored
        obj(f'_pipeline_test/run/patrol/dt=2026-10-01/device={DEV}/clips/a.json'),  # test area, ignored
        obj(f'patrol/dt=2026-10-01/device={DEV}/clips/bad.jpg'),       # wrong media type
    ]
    events, days, unrecognized = group_objects(objs)
    assert len(events) == 2
    clip = events[('2026-10-01', DEV, 'clips', '2026-10-01_19-39-35-179')]
    assert clip.json_obj and clip.media_obj and clip.kind == 'clip'
    photo = events[('2026-10-01', DEV, 'detections', '19-39-34-940')]
    assert photo.json_obj is None and photo.media_obj
    assert [o for o, _ in days[('2026-10-01', DEV)].parts] == [0, 104783]
    assert unrecognized == [f'patrol/dt=2026-10-01/device={DEV}/clips/bad.jpg']


def test_group_objects_with_test_root():
    objs = [obj(f'_pipeline_test/run/patrol/dt=2026-10-01/device={DEV}/clips/a.json')]
    events, _, _ = group_objects(objs, root='_pipeline_test/run/')
    assert len(events) == 1


# ---------------------------------------------------------------- sidecars

def clip_sidecar(**over):
    d = {"schema_version": 2, "kind": "event_clip", "event_id": "evt_1", "session_id": "s1", "device_id": DEV,
         "timestamp_iso": "2026-10-01T19:39:35.179+05:30", "timestamp_ms": 1790863775179,
         "lat": 30.6324882, "lon": 76.7254878, "speed_mps": None,
         "triggers": [{"source": "cv", "t_ms": 0, "class": "pothole", "confidence": 0.69},
                      {"source": "cv", "t_ms": 0, "class": "pothole", "confidence": 0.69},
                      {"source": "sensor", "t_ms": 300, "rms": 1.41, "threshold": 1.12},
                      {"source": "voice", "t_ms": 900, "category": "ROAD_DAMAGE"}],
         "clip": {"file": "x.mp4", "frame_count": 29, "duration_ms": 6849, "rotation_hint_deg": 90}}
    d.update(over)
    return json.dumps(d).encode()


def test_clip_sidecar_parsed_and_triggers_deduped():
    e = parse_sidecar(clip_sidecar(), '2026-10-01', DEV, 'clips')
    assert len(e['triggers']) == 3
    assert e['trigger_sources'] == ['cv', 'sensor', 'voice']
    assert e['phone_classes'] == ['pothole'] and e['voice_categories'] == ['ROAD_DAMAGE']
    assert e['hour_ist'] == 19 and e['lat'] == pytest.approx(30.6324882)


def test_wrong_day_rejected():
    with pytest.raises(SidecarError, match='wrong_day'):
        parse_sidecar(clip_sidecar(), '2026-10-02', DEV, 'clips')


def test_v1_without_device_and_null_gps():
    raw = clip_sidecar(schema_version=1, device_id=None, lat=None, lon=None)
    e = parse_sidecar(raw, '2026-10-01', DEV, 'clips')
    assert e['device_id'] == DEV and e['lat'] is None


def test_detection_box_out_of_range_rejected():
    d = {"kind": "detection", "timestamp_ms": 1790863775179, "classes": ["pothole"], "confidences": [0.5],
         "boxes": [{"class": "pothole", "confidence": 0.5, "x": 0.8, "y": 0.1, "w": 0.5, "h": 0.2}]}
    with pytest.raises(SidecarError, match='box_out_of_range'):
        parse_sidecar(json.dumps(d).encode(), '2026-10-01', DEV, 'detections')


def test_dedupe_keeps_distinct_times():
    t = [{"source": "cv", "class": "pothole", "t_ms": 0}, {"source": "cv", "class": "pothole", "t_ms": 351}]
    assert len(dedupe_triggers(t)) == 2


# ---------------------------------------------------------------- orientation

def test_clip_rotation_rule():
    assert pm.clip_upright_rotation(90) == 0      # 10-09 uploads: raw frame already upright
    assert pm.clip_upright_rotation(270) == 180   # 10-05/06 uploads: raw frame upside down
    assert pm.clip_upright_rotation(None) == 0


def test_box_rotation_round_trip():
    box = {'x': 0.32, 'y': 0.61, 'w': 0.68, 'h': 0.38, 'class': 'pothole'}
    for deg in (90, 180, 270):
        back = pm.rotate_norm_box(pm.rotate_norm_box(box, deg), 360 - deg)
        for k in ('x', 'y', 'w', 'h'):
            assert back[k] == pytest.approx(box[k])
    r = pm.rotate_norm_box(box, 270)
    assert (r['x'], r['w'], r['h']) == (pytest.approx(0.61), pytest.approx(0.38), pytest.approx(0.68))


def test_iou():
    a = {'x': 0.1, 'y': 0.1, 'w': 0.4, 'h': 0.4}
    assert pm.iou(a, a) == pytest.approx(1.0)
    assert pm.iou(a, {'x': 0.6, 'y': 0.6, 'w': 0.2, 'h': 0.2}) == 0.0


# ---------------------------------------------------------------- sensor day

HEADER = b'Time,SensorType,Value1,Value2,Value3,Latitude,Longitude,Speed,Pothole,BatteryTempC,ThermalStatus,TimestampMs\n'


def _row(t_ms, sensor='Accelerometer', z=9.8, lat='30.6', lon='76.7', speed='5.0', pothole=0):
    return f'12:00:00.000,{sensor},0.1,0.2,{z},{lat},{lon},{speed},{pothole},30.0,COOL,{t_ms}\n'.encode()


def test_assemble_parts_drops_repeated_header_and_finds_gaps(tmp_path):
    p0 = tmp_path / 'p0.csv'
    p0.write_bytes(HEADER + _row(1000))
    p1 = tmp_path / 'p1.csv'
    p1.write_bytes(HEADER + _row(2000))
    info = sd.assemble_parts([(len(p0.read_bytes()), str(p1)), (0, str(p0))], str(tmp_path / 'day.csv'))
    assert info['contiguous'] and info['parts'] == 2
    assert (tmp_path / 'day.csv').read_bytes().count(b'SensorType') == 1

    info = sd.assemble_parts([(0, str(p0)), (999999, str(p1))], str(tmp_path / 'day2.csv'))
    assert not info['contiguous'] and info['gaps'][0]['found'] == 999999


def test_load_day_old_format_uses_time_column(tmp_path):
    f = tmp_path / 'old.csv'
    f.write_bytes(b'Time,SensorType,Value1,Value2,Value3,Latitude,Longitude,Speed,Pothole\n'
                  b'10:00:00.000,Accelerometer,0,0,9.8,30.6,76.7,0.00,0\n')
    df = sd.load_day(str(f), '2026-03-09')
    # 2026-03-09 10:00 IST == 04:30 UTC
    assert int(df['t_ms'].iloc[0]) == int(datetime(2026, 3, 9, 4, 30, tzinfo=timezone.utc).timestamp() * 1000)


def test_window_gps_and_stats(tmp_path):
    f = tmp_path / 'day.csv'
    rows = [HEADER]
    for i in range(400):
        t = 1_790_000_000_000 + i * 50
        rows.append(_row(t, z=9.8 + (1.5 if i % 40 == 0 else 0.0), lat=f'{30.6 + i * 1e-5:.6f}', speed='8.0',
                         pothole=1 if i % 40 == 0 else 0))
    f.write_bytes(b''.join(rows))
    df = sd.load_day(str(f), '2026-09-22')
    w = sd.event_window(SensorAnalyzer(ProcessingConfig()), df, 1_790_000_010_000)
    assert w['rows'] == 81 and w['pothole_flag_rows'] == 3 and 0 <= w['ride_comfort_score'] <= 100
    assert sd.gps_at(df, 1_790_000_010_000) is not None
    assert sd.gps_at(df, 1_790_000_010_000 + 10 * 60_000) is None
    st = sd.day_stats(df)
    assert st['rows'] == 400 and st['pothole_flag_rows'] == 10 and st['distance_km'] > 0


# ---------------------------------------------------------------- city lookup

SAINI_MAJRA_EVENT = (30.6324882, 76.7254878)   # 2026-10-01 event; its res-7 cell centre is in Chao Majra


def _city_processor(monkeypatch):
    import h3
    from src import patrol_processor as pp
    from src.processing.city_location_utils import CityLocationUtils

    calls, sleeps = [], []
    utils = CityLocationUtils(provider='nominatim')

    def fake_geocode(lat, lon):
        calls.append((lat, lon))
        # Nominatim answer near the 2026-10-01 events: Saini Majra within ~300 m, Chao Majra further out
        near = h3.great_circle_distance((lat, lon), SAINI_MAJRA_EVENT, unit='m') < 300
        return ('Saini Majra', 'Punjab') if near else ('Chao Majra', 'Punjab')

    monkeypatch.setattr(utils, 'get_city_and_state', fake_geocode)
    monkeypatch.setattr(pp.time, 'sleep', sleeps.append)
    proc = pp.PatrolProcessor.__new__(pp.PatrolProcessor)
    proc.cfg = ProcessingConfig()
    proc.city_utils = utils
    proc._city_cache = {}
    proc._last_nominatim = 0.0
    return proc, calls, sleeps


def test_city_uses_event_point_not_cell_centre(monkeypatch):
    import h3
    proc, calls, sleeps = _city_processor(monkeypatch)
    centre = h3.cell_to_latlng(h3.latlng_to_cell(*SAINI_MAJRA_EVENT, 7))
    assert proc._city_for(*centre) == ('chao_majra', 'Punjab')       # same res-7 cell, other village
    assert proc._city_for(*SAINI_MAJRA_EVENT) == ('saini_majra', 'Punjab')
    assert calls[1] == SAINI_MAJRA_EVENT                              # geocoded at the event itself
    assert sleeps and sleeps[0] > 0.9                                 # back-to-back calls wait (1 request/s)

    # Another point of the same res-9 cell reuses the answer
    assert proc._city_for(30.6324852, 76.7255348) == ('saini_majra', 'Punjab')
    assert len(calls) == 2


def test_coverage_city_cache_is_coarser(monkeypatch):
    import h3
    proc, calls, _ = _city_processor(monkeypatch)
    res = proc.cfg.coverage_city_lookup_h3_resolution
    assert res < proc.cfg.city_lookup_h3_resolution
    cell = h3.latlng_to_cell(*SAINI_MAJRA_EVENT, res)
    points = [p for p in map(h3.cell_to_latlng, h3.cell_to_children(cell, 10)) if h3.latlng_to_cell(*p, res) == cell]
    assert len({h3.latlng_to_cell(*p, 9) for p in points}) > 1      # several res-9 cells ...
    for p in points:
        proc._city_for(*p, res)
    assert len(calls) == 1                                            # ... one lookup for the res-8 cell
    assert calls[0] == points[0]


# ---------------------------------------------------------------- damage model output (YOLO / RF-DETR)

def test_damage_boxes_keep_manholes_and_garbage_out_of_damage():
    from src.models.detection_model import DetectionModel, is_rfdetr_checkpoint
    dm = DetectionModel(ProcessingConfig())
    area = 1000 * 1000
    out = dm._parse_damage_boxes([
        ((0, 0, 100, 100), 'pothole', 0.9),
        ((200, 200, 300, 300), 'crack', 0.8),
        ((400, 400, 600, 600), 'manhole', 0.7),
        ((700, 700, 900, 900), 'garbage', 0.6),
    ], area, use_tracking=False)
    assert (out['potholes'], out['road_cracks'], out['manholes'], out['garbage'], out['bad_road']) == (1, 1, 1, 1, 0)
    assert out['bboxes'] == [[0, 0, 100, 100]]                      # pothole boxes only (phone-vs-server IoU)
    assert {o['label'] for o in out['other_boxes']} == {'crack', 'manhole', 'garbage'}
    # pothole + crack cover ~2% of the frame; with manhole + garbage it would be ~10%
    assert 0.01 < out['total_damage_area'] < 0.05
    assert is_rfdetr_checkpoint('weights/rfdetr_best.pth') and not is_rfdetr_checkpoint('weights/best_Pothole.pt')
