import json

import pytest

from patrol import issues as I
from patrol.keys import parse_key
from patrol.sidecar import SidecarError, parse_sidecar
from patrol.tests.factory import DAY, DEV, clip_sidecar, det_sidecar, ms_of


def key_for(kind, stem, dt=DAY, device=DEV):
    folder = "clips" if kind == "clip" else "detections"
    return parse_key(f"patrol/dt={dt}/device={device}/{folder}/{stem}.json")


def parse(meta, kind="clip", stem=None, dt=DAY):
    stem = stem or (meta["clip"]["file"][:-4] if kind == "clip" else meta["image"]["file"][:-4])
    return parse_sidecar(json.dumps(meta).encode(), key_for(kind, stem, dt))


def codes(issues):
    return sorted(i.code for i in issues)


def test_v2_clip_with_merged_triggers():
    _, meta = clip_sidecar(DAY, "14:03:22.123", ["sensor", "voice"])
    ev, warnings = parse(meta)
    assert warnings == []
    assert ev["event_id"] == f"evt_{ms_of(DAY, '14:03:22.123')}"
    assert (ev["kind"], ev["dt"], ev["device"], ev["ist_time"], ev["hour_ist"]) == ("clip", DAY, DEV, "14:03:22.123", 14)
    assert ev["trigger_sources"] == ["sensor", "voice"]
    assert (ev["lat"], ev["lon"], ev["speed_mps"]) == (12.9716, 77.5946, 4.2)
    assert ev["clip"] == {"file": "2026-10-01_14-03-22-123.mp4", "frame_count": 30, "duration_ms": 5980, "width": 1280, "height": 720}


def test_duplicate_cv_trigger_from_early_v2_build_counts_once():
    # exactly what the first real clip (2026-10-01_19-39-35-179) contains
    dup = {"source": "cv", "t_ms": 0, "class": "pothole", "confidence": 0.6982422}
    _, meta = clip_sidecar(DAY, "19:39:35.179", [], triggers=[dup, dict(dup)], rotation_hint_deg=90, camera_fps_range=[15, 15])
    meta["speed_mps"] = None
    ev, warnings = parse(meta)
    assert warnings == []
    assert len(ev["triggers"]) == 1 and ev["triggers_deduped"] == 1
    assert (ev["classes"], ev["max_confidence"], ev["speed_mps"]) == (["pothole"], 0.6982422, None)
    assert ev["clip"]["rotation_hint_deg"] == 90 and ev["clip"]["camera_fps_range"] == [15, 15]


def test_voice_category_and_unknown_values_warn():
    trig = [{"source": "voice", "t_ms": 0, "category": "TRAFFIC_VIOLATION"}, {"source": "radar", "t_ms": 5},
            {"source": "cv", "t_ms": 9, "class": "cow"}]
    _, meta = clip_sidecar(DAY, "19:39:44.696", [], triggers=trig)
    ev, warnings = parse(meta)
    assert ev["categories"] == ["TRAFFIC_VIOLATION"]
    assert codes(warnings) == [I.UNKNOWN_CLASS, I.UNKNOWN_TRIGGER]


def test_v1_detection_is_accepted_without_device_or_offset():
    stem, meta = det_sidecar(DAY, "14:18:45.989", version=1, lat=30.0, lon=76.0)
    assert "device_id" not in meta and not meta["timestamp_iso"].endswith("+05:30")
    ev, warnings = parse(meta, "detection", stem)
    assert warnings == []
    assert (ev["event_id"], ev["schema_version"], ev["app_version"]) == ("det_14-18-45-989", 1, None)
    assert (ev["classes"], ev["detection_count"], ev["max_confidence"]) == (["pothole"], 1, 0.61)
    assert ev["image"] == {"file": "14-18-45-989.jpg", "width": 1280, "height": 720}
    assert ev["model"]["input_size"] == 640


def test_v2_without_offset_is_a_warning_not_an_error():
    _, meta = clip_sidecar(DAY, "14:03:40.500", ["cv"])
    meta["timestamp_iso"] = meta["timestamp_iso"][:-6]
    _, warnings = parse(meta)
    assert codes(warnings) == [I.TIMESTAMP_ISO_NO_OFFSET]


def test_misfiled_partition_is_rejected():
    stem, meta = clip_sidecar("2026-09-30", "10:00:00.000", ["cv"])
    with pytest.raises(SidecarError) as e:
        parse(meta, stem=stem, dt=DAY)
    assert codes(e.value.issues) == [I.MISFILED_PARTITION]
    assert "IST 2026-09-30 but stored under dt=2026-10-01" in str(e.value)


def test_ist_midnight_pair():
    stem, meta = clip_sidecar("2026-10-01", "23:59:59.900", ["sensor"])
    assert parse(meta, stem=stem, dt="2026-10-01")[0]["dt"] == "2026-10-01"
    with pytest.raises(SidecarError):
        parse(meta, stem=stem, dt="2026-10-02")
    stem, meta = clip_sidecar("2026-10-02", "00:00:00.100", ["sensor"])
    assert parse(meta, stem=stem, dt="2026-10-02")[0]["ist_time"] == "00:00:00.100"


def test_missing_fields_depend_on_version():
    _, meta = clip_sidecar(DAY, "14:03:40.500", ["cv"])
    del meta["device_id"], meta["speed_mps"]
    with pytest.raises(SidecarError) as e:
        parse(meta)
    assert codes(e.value.issues) == [I.MISSING_FIELD]
    assert "speed_mps" in str(e.value) and "device_id" in str(e.value)
    meta["schema_version"], meta["speed_mps"] = 1, None  # v1 has no device_id
    assert parse(meta)[0]["schema_version"] == 1


def test_detection_json_in_clips_folder():
    stem, meta = det_sidecar(DAY, "14:03:41.000")
    with pytest.raises(SidecarError) as e:
        parse_sidecar(json.dumps(meta).encode(), key_for("clip", f"{DAY}_14-03-41-000"))
    assert I.KIND_MISMATCH in codes(e.value.issues)


@pytest.mark.parametrize("raw", [b"{not json", b"[1, 2]", b"\xff\xfe"])
def test_unreadable_json(raw):
    with pytest.raises(SidecarError) as e:
        parse_sidecar(raw, key_for("clip", f"{DAY}_14-03-40-500"))
    assert codes(e.value.issues) == [I.BAD_JSON]


@pytest.mark.parametrize("version", [3, True, None, "2"])
def test_unsupported_schema(version):
    _, meta = clip_sidecar(DAY, "14:03:40.500", ["cv"])
    meta["schema_version"] = version
    with pytest.raises(SidecarError) as e:
        parse(meta)
    assert codes(e.value.issues) == [I.UNSUPPORTED_SCHEMA]


def test_device_mismatch():
    _, meta = clip_sidecar(DAY, "14:03:40.500", ["cv"], device="f" * 32)
    with pytest.raises(SidecarError) as e:
        parse(meta)
    assert codes(e.value.issues) == [I.DEVICE_MISMATCH]


@pytest.mark.parametrize("ts", ["1790863775179", 1790863775.179, True, 12345, None])
def test_bad_timestamp(ts):
    _, meta = clip_sidecar(DAY, "14:03:40.500", ["cv"])
    meta["timestamp_ms"] = ts
    with pytest.raises(SidecarError) as e:
        parse(meta)
    assert codes(e.value.issues) == [I.BAD_TIMESTAMP]


@pytest.mark.parametrize(
    "lat,lon,warn",
    [(None, None, False), (30.63, None, False), (0, 0, True), (95.0, 76.0, True), ("30.6", 76.0, False)],
)
def test_gps_sanity(lat, lon, warn):
    _, meta = clip_sidecar(DAY, "14:03:40.500", ["cv"], lat=lat, lon=lon)
    ev, warnings = parse(meta)
    assert (ev["lat"], ev["lon"]) == (None, None)
    assert codes(warnings) == ([I.BAD_GPS] if warn else [])


def test_detection_box_problems_are_warnings():
    boxes = [
        {"class": "pothole", "class_id": 0, "confidence": 0.7, "x": 0.9, "y": 0.5, "w": 0.2, "h": 1.2},
        {"class": "manhole", "class_id": 1, "confidence": 0.8, "x": 0.1, "y": 0.1, "w": 0.1, "h": 0.1},
    ]
    stem, meta = det_sidecar(DAY, "19:39:34.940", boxes=boxes)
    meta["detection_count"] = 3
    ev, warnings = parse(meta, "detection", stem)
    assert codes(warnings) == [I.BOX_OUT_OF_RANGE, I.DETECTION_COUNT_MISMATCH]
    assert (ev["classes"], ev["max_confidence"], ev["detection_count"]) == (["manhole", "pothole"], 0.8, 3)
