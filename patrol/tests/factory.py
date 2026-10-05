"""Synthetic phone data in the exact formats the Android app writes.

phone_sim_objects() reproduces the dataset of Sensors_prod/aws/tools/phone_sim.py: identical
CSV parts (byte for byte, so offsets 17709/39709 match S3), the same sidecar fields, the
IST-midnight pair, an orphan clip and a mis-filed one. Media bytes are deterministic instead
of random so ETags are stable.
"""

import datetime as dt
import json

from patrol.timeutil import IST

DEV = "d0899a0abdcfbb23a1e9b3c0f505b365"
DAY = "2026-10-01"
LAT, LON = 12.9716, 77.5946
CSV_HEADER = "Time,SensorType,Value1,Value2,Value3,Latitude,Longitude,Speed,Pothole,BatteryTempC,ThermalStatus,TimestampMs\n"
FAKE_MP4 = b"\x00\x00\x00\x18ftypmp42" + bytes(2048)  # what phone_sim uploads: not a decodable video
FAKE_JPG = b"\xff\xd8\xff\xe0" + bytes(1500)


def ms_of(day: str, hms: str) -> int:
    """IST wall clock 'HH:MM:SS.mmm' on `day` -> epoch ms (integer arithmetic, no float rounding)."""
    d = dt.datetime.strptime(f"{day} {hms}", "%Y-%m-%d %H:%M:%S.%f").replace(tzinfo=IST)
    return int(d.replace(microsecond=0).timestamp()) * 1000 + d.microsecond // 1000


def _iso(ms: int) -> str:
    return dt.datetime.fromtimestamp(ms // 1000, IST).strftime("%Y-%m-%dT%H:%M:%S.") + f"{ms % 1000:03d}+05:30"


def clip_stem(day: str, hms: str) -> str:
    return f"{day}_{hms[:8].replace(':', '-')}-{hms[9:]}"


def det_stem(hms: str) -> str:
    return hms[:8].replace(":", "-") + "-" + hms[9:]


def clip_sidecar(day, hms, sources, device=DEV, version=2, lat=LAT, lon=LON, speed=4.2, triggers=None, **clip_extra):
    ms = ms_of(day, hms)
    stem = clip_stem(day, hms)
    meta = {
        "schema_version": version, "mode": "patrol", "kind": "event_clip", "event_id": f"evt_{ms}",
        "session_id": "patrol_1", "timestamp_iso": _iso(ms), "timezone": "Asia/Kolkata", "timestamp_ms": ms,
        "lat": lat, "lon": lon, "speed_mps": speed,
        "triggers": triggers if triggers is not None else [{"source": s, "t_ms": i * 300} for i, s in enumerate(sources)],
        "clip": {"file": stem + ".mp4", "frame_count": 30, "duration_ms": 5980, "width": 1280, "height": 720, **clip_extra},
    }
    if version == 2:
        meta.update(device_id=device, app_version="1.0-sim")
    else:
        meta["timestamp_iso"] = meta["timestamp_iso"][:-6]  # v1: no UTC offset
    return stem, meta


def det_sidecar(day, hms, device=DEV, version=2, lat=None, lon=None, boxes=None):
    ms = ms_of(day, hms)
    stem = det_stem(hms)
    boxes = boxes if boxes is not None else [
        {"class": "pothole", "class_id": 0, "confidence": 0.61, "x": 0.4, "y": 0.5, "w": 0.1, "h": 0.1}
    ]
    meta = {
        "schema_version": version, "mode": "patrol", "kind": "detection", "session_id": "patrol_1",
        "timestamp_iso": _iso(ms), "timezone": "Asia/Kolkata", "timestamp_ms": ms,
        "lat": lat, "lon": lon, "speed_mps": None,
        "detection_count": len(boxes), "classes": sorted({b["class"] for b in boxes}),
        "confidences": [b["confidence"] for b in boxes],
        "image": {"file": stem + ".jpg", "width": 1280, "height": 720},
        "box_format": "xywh_topleft_normalized", "boxes": boxes,
        "model": {"file": "pothole.tflite", "input_size": 640, "conf_threshold": 0.5, "iou_threshold": 0.45, "accelerator": "gpu"},
    }
    if version == 2:
        meta.update(device_id=device, app_version="1.0-sim")
    else:
        meta["timestamp_iso"] = meta["timestamp_iso"][:-6]
    return stem, meta


def csv_rows(day, start_hms, end_hms, step_ms=200, trig_hms=None, with_ts=True, gps=(LAT, LON)):
    """phone_sim's rows: Accelerometer + Gyroscope every `step_ms`, Pothole=1 for 1 s after the trigger."""
    trig = ms_of(day, trig_hms) if trig_hms else None
    rows, t, end = [], ms_of(day, start_hms), ms_of(day, end_hms)
    lat, lon = (f"{gps[0]:.6f}", f"{gps[1]:.6f}") if gps else ("", "")
    while t < end:
        flag = 1 if trig is not None and trig <= t < trig + 1000 else 0
        for name in ("Accelerometer", "Gyroscope"):
            hms = dt.datetime.fromtimestamp(t // 1000, IST).strftime("%H:%M:%S.") + f"{t % 1000:03d}"
            row = f"{hms},{name},0.1,0.2,9.8,{lat},{lon},4.20,{flag},31.0,COOL"
            rows.append(row + (f",{t}\n" if with_ts else "\n"))
        t += step_ms
    return rows


def csv_parts(rows, cut_after_rows, header=CSV_HEADER):
    """Split a day file into append-only parts the way the app does: part N>0 gets its own header copy.

    Returns [(start_offset, bytes)] where start_offset is the byte offset in the phone's day file.
    """
    full = (header + "".join(rows)).encode()
    cuts = [0] + [len(header.encode()) + sum(len(r.encode()) for r in rows[:n]) for n in cut_after_rows] + [len(full)]
    parts = []
    for start, end in zip(cuts, cuts[1:]):
        seg = full[start:end]
        parts.append((start, seg if start == 0 else header.encode() + seg))
    return parts


def phone_sim_objects(root: str = "", device: str = DEV) -> dict:
    """Every object phone_sim.py uploads, keyed by S3 key (18 objects)."""
    objs = {}
    patrol = f"{root}patrol/dt={DAY}/device={device}"
    rows = csv_rows(DAY, "14:03:00.000", "14:04:00.000", trig_hms="14:03:22.123")
    for start, data in csv_parts(rows, [200, 450]):
        objs[f"{root}csv/dt={DAY}/device={device}/{DAY}.part-{start:012d}.csv"] = data
    for hms, srcs in (("14:03:22.123", ["sensor", "voice"]), ("14:03:40.500", ["cv"]), ("14:03:50.250", ["voice"])):
        stem, meta = clip_sidecar(DAY, hms, srcs, device)
        objs[f"{patrol}/clips/{stem}.mp4"] = FAKE_MP4
        objs[f"{patrol}/clips/{stem}.json"] = json.dumps(meta).encode()
    stem, meta = det_sidecar(DAY, "14:03:41.000", device)
    objs[f"{patrol}/detections/{stem}.jpg"] = FAKE_JPG
    objs[f"{patrol}/detections/{stem}.json"] = json.dumps(meta).encode()
    for day, hms in (("2026-10-01", "23:59:59.900"), ("2026-10-02", "00:00:00.100")):
        stem, meta = clip_sidecar(day, hms, ["sensor"], device)
        folder = f"{root}patrol/dt={day}/device={device}/clips"
        objs[f"{folder}/{stem}.mp4"] = FAKE_MP4
        objs[f"{folder}/{stem}.json"] = json.dumps(meta).encode()
    # deliberate defects: orphan clip (media, no JSON) and a 2026-09-30 event filed under dt=2026-10-01
    objs[f"{patrol}/clips/{clip_stem(DAY, '14:03:55.000')}.mp4"] = FAKE_MP4
    stem, meta = clip_sidecar("2026-09-30", "10:00:00.000", ["cv"], device)
    objs[f"{patrol}/clips/{stem}.mp4"] = FAKE_MP4
    objs[f"{patrol}/clips/{stem}.json"] = json.dumps(meta).encode()
    return objs
