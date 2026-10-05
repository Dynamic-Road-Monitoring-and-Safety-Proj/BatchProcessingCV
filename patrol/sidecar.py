"""Clip and detection sidecar parsing and validation (schema v1 and v2).

The checks mirror Sensors_prod/aws/tools/process_s3.py (required fields, kind, IST day of
timestamp_ms == dt=, UTC offset in v2, boxes within 0-1) plus a few the dashboard relies on
(device id matches the key, GPS sanity, trigger de-duplication).
"""

import json
import math
import re
from typing import Any, Optional

from . import issues as I
from .issues import ERROR, Issue
from .keys import CLIP, DETECTION, ParsedKey
from .timeutil import ist_clock, ist_date, ist_hour

SOURCES = ("sensor", "cv", "voice")
CV_CLASSES = ("pothole", "manhole")
VOICE_CATEGORIES = ("ROAD_DAMAGE", "GARBAGE_DUMP", "TRAFFIC_VIOLATION")

_BASE_FIELDS = ("mode", "kind", "session_id", "timestamp_iso", "timezone", "timestamp_ms", "lat", "lon", "speed_mps")
_KIND_FIELDS = {CLIP: ("triggers", "clip", "event_id"), DETECTION: ("boxes", "image", "classes")}
_V2_FIELDS = ("device_id", "app_version")
_EXPECTED_KIND = {CLIP: "event_clip", DETECTION: "detection"}
_MIN_MS, _MAX_MS = 1_577_836_800_000, 4_102_444_800_000  # 2020-01-01 .. 2100-01-01 UTC
_ISO_OFFSET_RE = re.compile(r"([+-]\d\d:\d\d|Z)$")
_CLIP_INT_FIELDS = ("frame_count", "duration_ms", "width", "height", "rotation_hint_deg", "pre_roll_ms", "post_roll_ms")
_MODEL_FIELDS = ("file", "input_size", "conf_threshold", "iou_threshold", "accelerator")


class SidecarError(Exception):
    """The sidecar cannot be ingested; `issues` holds the error-level reasons."""

    def __init__(self, issues: list):
        super().__init__("; ".join(i.detail for i in issues))
        self.issues = issues


def _num(value: Any) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    f = float(value)
    return f if math.isfinite(f) else None


def _str(value: Any) -> Optional[str]:
    return value if isinstance(value, str) and value else None


def event_id_for(pk: ParsedKey, meta: dict) -> str:
    # clips carry an event_id; detections do not, so the file stem (unique per device-day) is used
    return str(meta["event_id"]) if pk.kind == CLIP else f"det_{pk.stem}"


def parse_sidecar(raw: bytes, pk: ParsedKey) -> tuple:
    """Validate a sidecar against its key.

    Returns (event fields, warnings). Raises SidecarError if it must not be ingested.
    """
    try:
        meta = json.loads(raw)
    except (ValueError, UnicodeDecodeError) as e:
        raise SidecarError([Issue(I.BAD_JSON, f"not valid JSON: {e}", ERROR)])
    if not isinstance(meta, dict):
        raise SidecarError([Issue(I.BAD_JSON, "JSON is not an object", ERROR)])

    version = meta.get("schema_version")
    if isinstance(version, bool) or version not in (1, 2):
        raise SidecarError([Issue(I.UNSUPPORTED_SCHEMA, f"unsupported schema_version {version!r}", ERROR)])

    errors = []
    need = _BASE_FIELDS + _KIND_FIELDS[pk.kind] + (_V2_FIELDS if version == 2 else ())
    missing = [f for f in need if f not in meta]
    if missing:
        errors.append(Issue(I.MISSING_FIELD, "missing field(s): " + ", ".join(missing), ERROR))
    if meta.get("kind") != _EXPECTED_KIND[pk.kind]:
        errors.append(Issue(I.KIND_MISMATCH, f"kind {meta.get('kind')!r} in a {pk.kind} folder", ERROR))
    ms = meta.get("timestamp_ms")
    if isinstance(ms, bool) or not isinstance(ms, int) or not _MIN_MS <= ms <= _MAX_MS:
        errors.append(Issue(I.BAD_TIMESTAMP, f"timestamp_ms {ms!r} is not a plausible epoch-ms integer", ERROR))
    elif ist_date(ms) != pk.dt:
        errors.append(Issue(I.MISFILED_PARTITION, f"timestamp_ms is IST {ist_date(ms)} but stored under dt={pk.dt}", ERROR))
    if version == 2 and "device_id" in meta and meta["device_id"] != pk.device:
        errors.append(Issue(I.DEVICE_MISMATCH, f"device_id {meta['device_id']!r} does not match key device {pk.device}", ERROR))
    if errors:
        raise SidecarError(errors)

    warnings = []
    event = {
        "kind": pk.kind,
        "event_id": event_id_for(pk, meta),
        "device": pk.device,
        "dt": pk.dt,
        "timestamp_ms": ms,
        "timestamp_iso": str(meta["timestamp_iso"]),
        "ist_time": ist_clock(ms),
        "hour_ist": ist_hour(ms),
        "session_id": str(meta["session_id"]),
        "mode": _str(meta.get("mode")),
        "schema_version": version,
        "app_version": _str(meta.get("app_version")),
    }
    if version == 2 and not _ISO_OFFSET_RE.search(event["timestamp_iso"]):
        warnings.append(Issue(I.TIMESTAMP_ISO_NO_OFFSET, "v2 timestamp_iso has no UTC offset"))
    event.update(_gps(meta, warnings))

    if pk.kind == CLIP:
        event.update(_clip_fields(meta, warnings))
    else:
        event.update(_detection_fields(meta, warnings))
    return event, warnings


def _gps(meta: dict, warnings: list) -> dict:
    lat, lon = _num(meta.get("lat")), _num(meta.get("lon"))
    if lat is None or lon is None:
        lat = lon = None
    elif not (-90 <= lat <= 90 and -180 <= lon <= 180) or (lat == 0 and lon == 0):
        warnings.append(Issue(I.BAD_GPS, f"implausible GPS fix ({lat}, {lon}) ignored"))
        lat = lon = None
    return {"lat": lat, "lon": lon, "speed_mps": _num(meta.get("speed_mps"))}


def _clip_fields(meta: dict, warnings: list) -> dict:
    triggers, seen, dropped = [], set(), 0
    raw = meta.get("triggers")
    if not isinstance(raw, list):
        warnings.append(Issue(I.UNKNOWN_TRIGGER, "triggers is not a list"))
        raw = []
    for t in raw:
        if not isinstance(t, dict):
            continue
        source = _str(t.get("source")) or "unknown"
        t_ms = _num(t.get("t_ms"))
        trig = {"source": source, "t_ms": int(t_ms) if t_ms is not None else None}
        for k in ("class", "category"):
            if _str(t.get(k)):
                trig[k] = t[k]
        for k in ("confidence", "rms", "threshold"):
            v = _num(t.get(k))
            if v is not None:
                trig[k] = v
        # early v2 builds wrote the same CV trigger twice; identical triggers count once
        ident = (source, trig.get("class"), trig.get("category"), trig["t_ms"])
        if ident in seen:
            dropped += 1
            continue
        seen.add(ident)
        if source not in SOURCES:
            warnings.append(Issue(I.UNKNOWN_TRIGGER, f"unknown trigger source {source!r}"))
        if "class" in trig and trig["class"] not in CV_CLASSES:
            warnings.append(Issue(I.UNKNOWN_CLASS, f"unknown CV class {trig['class']!r}"))
        if "category" in trig and trig["category"] not in VOICE_CATEGORIES:
            warnings.append(Issue(I.UNKNOWN_CLASS, f"unknown voice category {trig['category']!r}"))
        triggers.append(trig)

    confidences = [t["confidence"] for t in triggers if "confidence" in t]
    clip_raw = meta.get("clip") if isinstance(meta.get("clip"), dict) else {}
    clip = {"file": _str(clip_raw.get("file"))}
    for k in _CLIP_INT_FIELDS:
        v = _num(clip_raw.get(k))
        clip[k] = int(v) if v is not None else None
    fps = clip_raw.get("camera_fps_range")
    if isinstance(fps, list) and fps and all(_num(x) is not None for x in fps):
        clip["camera_fps_range"] = [int(x) for x in fps]
    return {
        "triggers": triggers,
        "triggers_deduped": dropped,
        "trigger_sources": sorted({t["source"] for t in triggers}),
        "classes": sorted({t["class"] for t in triggers if "class" in t}),
        "categories": sorted({t["category"] for t in triggers if "category" in t}),
        "max_confidence": max(confidences) if confidences else None,
        "clip": {k: v for k, v in clip.items() if v is not None},
    }


def _detection_fields(meta: dict, warnings: list) -> dict:
    boxes, out_of_range = [], 0
    for b in meta.get("boxes") if isinstance(meta.get("boxes"), list) else []:
        if not isinstance(b, dict):
            continue
        box = {"class": _str(b.get("class")), "class_id": _num(b.get("class_id")), "confidence": _num(b.get("confidence"))}
        for k in ("x", "y", "w", "h"):
            box[k] = _num(b.get(k))
        if any(box[k] is None or not 0.0 <= box[k] <= 1.0 for k in ("x", "y", "w", "h")):
            out_of_range += 1
        boxes.append({k: v for k, v in box.items() if v is not None})
    if out_of_range:
        warnings.append(Issue(I.BOX_OUT_OF_RANGE, f"{out_of_range} box(es) outside 0-1"))

    listed = [c for c in meta.get("classes") or [] if _str(c)] if isinstance(meta.get("classes"), list) else []
    classes = sorted(set(listed) | {b["class"] for b in boxes if "class" in b})
    for c in classes:
        if c not in CV_CLASSES:
            warnings.append(Issue(I.UNKNOWN_CLASS, f"unknown CV class {c!r}"))
    confidences = [c for c in (_num(x) for x in meta.get("confidences") or []) if c is not None] if isinstance(
        meta.get("confidences"), list
    ) else []
    confidences += [b["confidence"] for b in boxes if "confidence" in b]

    count = _num(meta.get("detection_count"))
    if count is not None and int(count) != len(boxes):
        warnings.append(Issue(I.DETECTION_COUNT_MISMATCH, f"detection_count {int(count)} but {len(boxes)} box(es)"))

    image_raw = meta.get("image") if isinstance(meta.get("image"), dict) else {}
    image = {"file": _str(image_raw.get("file"))}
    for k in ("width", "height"):
        v = _num(image_raw.get(k))
        image[k] = int(v) if v is not None else None
    model_raw = meta.get("model") if isinstance(meta.get("model"), dict) else {}
    model = {k: model_raw[k] for k in _MODEL_FIELDS if isinstance(model_raw.get(k), (str, int, float)) and not isinstance(model_raw.get(k), bool)}
    return {
        "boxes": boxes,
        "box_format": _str(meta.get("box_format")),
        "detection_count": int(count) if count is not None else len(boxes),
        "classes": classes,
        "max_confidence": max(confidences) if confidences else None,
        "image": {k: v for k, v in image.items() if v is not None},
        "model": model,
    }
