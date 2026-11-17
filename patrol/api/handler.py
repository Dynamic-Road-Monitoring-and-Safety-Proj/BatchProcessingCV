"""Read-only dashboard API for AI Patrol (Lambda Function URL, GET only).

    ?type=health                                        last ingest run (data freshness)
    ?type=devices                                       fleet: one row per device
    ?type=overview&from=YYYY-MM-DD&to=YYYY-MM-DD         per-day totals + device-day rows (<= 92 days)
    ?type=events&dt=YYYY-MM-DD[&device=][&kind=clip|detection][&limit=][&cursor=]
    ?type=event&pk=<device#dt>&sk=<sort key>             one event, including its sensor signal
    ?type=media&pk=<device#dt>&sk=<sort key>             10-minute link to that event's clip/photo
    ?type=quality[&status=open|resolved|all]             data-quality (quarantine) entries

Media links are only issued for the media key stored on an event in DynamoDB: the caller can never
choose an S3 key. CORS (allowed origins) is enforced by the Function URL configuration, not here.
"""

import base64
import datetime as dt
import json
import logging
import os
import re
from collections import Counter
from functools import lru_cache

import boto3
from boto3.dynamodb.conditions import Attr, Key
from botocore.config import Config

from patrol.schema import BY_DAY_INDEX, table_names
from patrol.store import from_ddb
from patrol.timeutil import IST

log = logging.getLogger(__name__)

MEDIA_TTL_S = 600
MAX_RANGE_DAYS = 92
DEFAULT_LIMIT, MAX_LIMIT = 200, 500

_DAY = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_DEVICE = re.compile(r"^[0-9a-f]{32}$")
_SK = re.compile(r"^\d{13}#[A-Za-z0-9_-]{1,64}$")
_MEDIA_KEY = re.compile(
    r"^(_pipeline_test/[^/]+/)?patrol/dt=\d{4}-\d{2}-\d{2}/device=[0-9a-f]{32}/(clips|detections)/[A-Za-z0-9_-]+\.(mp4|jpg)$"
)
_DAY_FIELDS = (
    "device", "dt", "events_total", "events_clip", "events_detection", "by_source", "clips_by_class",
    "detections_by_class", "by_category", "events_by_hour", "events_with_issues", "media_missing",
    "sensor_triggers", "sensor_triggers_corroborated", "first_event_ms", "last_event_ms", "events_last_upload_ms",
    "app_version_latest", "csv_parts", "csv_rows", "csv_rows_time_fallback", "csv_first_ms", "csv_last_ms",
    "csv_gaps", "csv_last_upload_ms", "pothole_flag_rows", "gps_coverage_pct", "distance_km", "active_minutes",
    "active_hours", "battery_temp_max_c", "unique_events", "detections_in_clips", "unique_by_class",
)
_SUMMED = ("events_total", "events_clip", "events_detection", "events_with_issues", "media_missing", "sensor_triggers",
           "sensor_triggers_corroborated", "csv_rows", "pothole_flag_rows", "distance_km", "active_minutes",
           "unique_events", "detections_in_clips")
_MERGED = ("by_source", "clips_by_class", "detections_by_class", "by_category", "events_by_hour", "unique_by_class")


class BadRequest(Exception):
    pass


class NotFound(Exception):
    pass


def _projection(fields) -> dict:
    names = {f"#f{i}": f for i, f in enumerate(fields)}
    return {"ProjectionExpression": ", ".join(names), "ExpressionAttributeNames": names}


def _day(params: dict, name: str) -> dt.date:
    value = params.get(name) or ""
    if not _DAY.match(value):
        raise BadRequest(f"{name} must be YYYY-MM-DD")
    try:
        return dt.date.fromisoformat(value)
    except ValueError:
        raise BadRequest(f"{name} is not a real date")


def _event_key(params: dict) -> dict:
    pk, sk = params.get("pk") or "", params.get("sk") or ""
    device, _, day = pk.partition("#")
    if not (_DEVICE.match(device) and _DAY.match(day) and _SK.match(sk)):
        raise BadRequest("pk must be <32-hex device>#<YYYY-MM-DD> and sk <13-digit ms>#<event id>")
    return {"pk": pk, "sk": sk}


def _today_ist() -> dt.date:
    return dt.datetime.now(IST).date()


class Api:
    def __init__(self, dynamodb, s3, stage: str, bucket: str):
        names = table_names(stage)
        self.tables = {k: dynamodb.Table(v) for k, v in names.items()}
        self.s3 = s3
        self.stage = stage
        self.bucket = bucket
        self.routes = {
            "health": self.health, "devices": self.devices, "overview": self.overview, "events": self.events,
            "event": self.event, "media": self.media, "quality": self.quality,
        }

    # ---------------------------------------------------------------- entry
    def handle(self, event: dict) -> dict:
        method = ((event.get("requestContext") or {}).get("http") or {}).get("method", "GET").upper()
        if method != "GET":
            return _response(405, {"error": "only GET is supported"})
        params = event.get("queryStringParameters") or {}
        route = self.routes.get(params.get("type", ""))
        if route is None:
            return _response(400, {"error": f"type must be one of {sorted(self.routes)}"})
        try:
            return _response(200, route(params), cache=params.get("type") != "media")
        except BadRequest as e:
            return _response(400, {"error": str(e)})
        except NotFound as e:
            return _response(404, {"error": str(e)})
        except Exception:  # noqa: BLE001
            log.exception("request failed: %s", params)
            return _response(500, {"error": "internal error"})

    def _paged(self, call, **kwargs) -> list:
        items = []
        while True:
            resp = call(**kwargs)
            items += resp.get("Items", [])
            if "LastEvaluatedKey" not in resp:
                return [from_ddb(i) for i in items]
            kwargs["ExclusiveStartKey"] = resp["LastEvaluatedKey"]

    # ---------------------------------------------------------------- routes
    def health(self, params: dict) -> dict:
        state = self.tables["state"]
        item = from_ddb(state.get_item(Key={"scope": "checkpoint"}).get("Item") or {})
        lease = from_ddb(state.get_item(Key={"scope": "lease"}).get("Item") or {})
        trigger = from_ddb(state.get_item(Key={"scope": "trigger"}).get("Item") or {})
        run = {k: item.get(k) for k in ("last_run_mode", "last_run_started_ms", "last_run_finished_ms", "last_run_status", "last_run_stats")}
        now_ms = int(dt.datetime.now(dt.timezone.utc).timestamp() * 1000)
        return {
            "stage": self.stage,
            "checkpoint_ms": item.get("checkpoint_ms"),
            "last_run": run,
            "running": (lease.get("until_ms") or 0) > now_ms,  # a run holds the lease right now
            "last_trigger_ms": trigger.get("last_trigger_ms"),
            "now_ms": now_ms,
        }

    def devices(self, params: dict) -> dict:
        rows = self._paged(self.tables["devices"].scan)
        rows.sort(key=lambda d: d.get("last_seen_ms") or 0, reverse=True)
        return {"devices": rows}

    def overview(self, params: dict) -> dict:
        start, end = _day(params, "from"), _day(params, "to")
        if end < start:
            raise BadRequest("to is before from")
        if (end - start).days >= MAX_RANGE_DAYS:
            raise BadRequest(f"at most {MAX_RANGE_DAYS} days per request")
        devices = [d["device"] for d in self._paged(self.tables["devices"].scan, **_projection(["device"]))]
        rows = []
        for device in devices:
            rows += self._paged(
                self.tables["device_day"].query,
                KeyConditionExpression=Key("device").eq(device) & Key("dt").between(start.isoformat(), end.isoformat()),
                **_projection(_DAY_FIELDS),
            )
        today = _today_ist().isoformat()
        for r in rows:
            # a day's CSV is complete once the IST day is over and no byte range is missing
            r["csv_complete"] = bool(r.get("csv_parts")) and r["dt"] < today and not r.get("csv_gaps")
        days = {}
        for r in sorted(rows, key=lambda r: r["dt"]):
            d = days.setdefault(r["dt"], {"dt": r["dt"], "devices_active": 0, **{k: 0 for k in _SUMMED}, **{k: Counter() for k in _MERGED}})
            d["devices_active"] += 1
            for k in _SUMMED:
                d[k] += r.get(k) or 0
            for k in _MERGED:
                d[k].update(r.get(k) or {})
        for d in days.values():
            d["distance_km"] = round(d["distance_km"], 3)
            for k in _MERGED:
                d[k] = dict(d[k])
        return {"from": start.isoformat(), "to": end.isoformat(), "days": list(days.values()),
                "device_days": sorted(rows, key=lambda r: (r["dt"], r["device"]))}

    def events(self, params: dict) -> dict:
        day = _day(params, "dt").isoformat()
        try:
            limit = min(max(int(params.get("limit", DEFAULT_LIMIT)), 1), MAX_LIMIT)
        except ValueError:
            raise BadRequest("limit must be a number")
        kwargs = {"IndexName": BY_DAY_INDEX, "KeyConditionExpression": Key("dt").eq(day), "Limit": limit}
        filters = []
        if params.get("device"):
            if not _DEVICE.match(params["device"]):
                raise BadRequest("device must be 32 lowercase hex characters")
            filters.append(Attr("device").eq(params["device"]))
        if params.get("kind"):
            if params["kind"] not in ("clip", "detection"):
                raise BadRequest("kind must be clip or detection")
            filters.append(Attr("kind").eq(params["kind"]))
        if filters:
            expr = filters[0]
            for f in filters[1:]:
                expr = expr & f
            kwargs["FilterExpression"] = expr
        if params.get("cursor"):
            kwargs["ExclusiveStartKey"] = _decode_cursor(params["cursor"], day)
        resp = self.tables["events"].query(**kwargs)
        events = [_summary(from_ddb(i)) for i in resp.get("Items", [])]
        nxt = resp.get("LastEvaluatedKey")
        return {"dt": day, "events": events, "cursor": _encode_cursor(from_ddb(nxt)) if nxt else None}

    def event(self, params: dict) -> dict:
        item = self.tables["events"].get_item(Key=_event_key(params)).get("Item")
        if not item:
            raise NotFound("no such event")
        return {"event": from_ddb(item)}

    def media(self, params: dict) -> dict:
        fields = ("kind", "s3_media_key", "media_status", "clip", "image")
        item = self.tables["events"].get_item(Key=_event_key(params), **_projection(fields)).get("Item")
        if not item:
            raise NotFound("no such event")
        item = from_ddb(item)
        key = item.get("s3_media_key") or ""
        if item.get("media_status") == "missing" or not _MEDIA_KEY.match(key):
            raise NotFound("this event has no media")
        url = self.s3.generate_presigned_url("get_object", Params={"Bucket": self.bucket, "Key": key}, ExpiresIn=MEDIA_TTL_S)
        return {
            "url": url,
            "expires_in_s": MEDIA_TTL_S,
            "kind": item.get("kind"),
            "content_type": "video/mp4" if key.endswith(".mp4") else "image/jpeg",
            "media_status": item.get("media_status"),
            "clip": item.get("clip"),
            "image": item.get("image"),
        }

    def quality(self, params: dict) -> dict:
        status = params.get("status", "open")
        if status not in ("open", "resolved", "all"):
            raise BadRequest("status must be open, resolved or all")
        kwargs = {} if status == "all" else {"FilterExpression": Attr("status").eq(status)}
        items = self._paged(self.tables["quarantine"].scan, **kwargs)
        items.sort(key=lambda q: q.get("last_seen_ms") or 0, reverse=True)
        return {
            "status": status,
            "total": len(items),
            "by_reason": dict(Counter(r for q in items for r in q.get("reasons") or [])),
            "by_severity": dict(Counter(q.get("severity") for q in items)),
            "items": items[:MAX_LIMIT],
        }


def _summary(event: dict) -> dict:
    """List view: everything except the per-event signal arrays (fetched with type=event)."""
    sensor = event.get("sensor")
    if sensor:
        event["sensor"] = {k: v for k, v in sensor.items() if k != "signal"}
    return event


def _encode_cursor(key: dict) -> str:
    return base64.urlsafe_b64encode(json.dumps(key, separators=(",", ":")).encode()).decode().rstrip("=")


def _decode_cursor(cursor: str, day: str) -> dict:
    try:
        key = json.loads(base64.urlsafe_b64decode(cursor + "=" * (-len(cursor) % 4)))
    except (ValueError, TypeError):
        raise BadRequest("invalid cursor")
    if not isinstance(key, dict) or set(key) != {"pk", "sk", "dt", "timestamp_ms"} or key["dt"] != day:
        raise BadRequest("invalid cursor")
    return key


def _response(code: int, body: dict, cache: bool = False) -> dict:
    return {
        "statusCode": code,
        "headers": {"Content-Type": "application/json", "Cache-Control": "max-age=30" if cache and code == 200 else "no-store"},
        "body": json.dumps(body, separators=(",", ":"), default=str),
    }


@lru_cache(maxsize=1)
def _default_api() -> Api:
    region = os.environ.get("AWS_REGION", "ap-south-1")
    s3 = boto3.client("s3", region_name=region, config=Config(signature_version="s3v4", s3={"addressing_style": "path"}))
    return Api(boto3.resource("dynamodb", region_name=region), s3, os.environ["PATROL_STAGE"], os.environ.get("PATROL_BUCKET", "rdcm.s3"))


def handler(event, context):
    return _default_api().handle(event)
