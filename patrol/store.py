"""DynamoDB access.

Every write is an idempotent upsert on a deterministic key. Each processing step owns a fixed
set of attributes and rewrites exactly those (SET present values, REMOVE absent ones), so
re-running a step never leaves stale values and never clobbers another step's attributes.
Summaries are recomputed from the underlying items, never incremented.
"""

import logging
import math
from decimal import Decimal
from typing import Iterable, Optional

from boto3.dynamodb.conditions import Key
from botocore.exceptions import ClientError

from .schema import BY_DAY_INDEX, QUARANTINE_TTL_ATTRIBUTE, table_names

log = logging.getLogger(__name__)

RESOLVED_TTL_S = 30 * 86_400  # resolved quarantine entries disappear after 30 days


def to_ddb(value):
    """Python -> DynamoDB-safe value: floats become Decimal, None/NaN map entries are dropped."""
    if value is None or isinstance(value, (bool, str, int, Decimal)):
        return value
    if isinstance(value, float):
        return Decimal(repr(value)) if math.isfinite(value) else None
    if isinstance(value, dict):
        out = {}
        for k, v in value.items():
            v = to_ddb(v)
            if v is not None:
                out[k] = v
        return out
    if isinstance(value, (list, tuple)):
        return [to_ddb(v) for v in value]  # None inside lists is kept (stored as NULL)
    raise TypeError(f"cannot store {type(value).__name__} in DynamoDB")


def from_ddb(value):
    """DynamoDB -> plain Python (Decimal -> int/float)."""
    if isinstance(value, Decimal):
        return int(value) if value == value.to_integral_value() else float(value)
    if isinstance(value, dict):
        return {k: from_ddb(v) for k, v in value.items()}
    if isinstance(value, list):
        return [from_ddb(v) for v in value]
    if isinstance(value, set):
        return {from_ddb(v) for v in value}
    return value


def _is_conditional_failure(e: ClientError) -> bool:
    return e.response.get("Error", {}).get("Code") == "ConditionalCheckFailedException"


def _projection(*attrs: str) -> dict:
    names = {f"#p{i}": a for i, a in enumerate(attrs)}
    return {"ProjectionExpression": ", ".join(names), "ExpressionAttributeNames": names}


class Store:
    def __init__(self, dynamodb, stage: str, dry_run: bool = False):
        names = table_names(stage)
        self.events = dynamodb.Table(names["events"])
        self.device_day = dynamodb.Table(names["device_day"])
        self.devices = dynamodb.Table(names["devices"])
        self.state = dynamodb.Table(names["state"])
        self.quarantine = dynamodb.Table(names["quarantine"])
        self.dry_run = dry_run
        self.writes = 0

    # ---------------------------------------------------------------- helpers
    def _update(self, table, key: dict, attrs: dict, owned: Iterable[str], *, condition: Optional[str] = None,
                extra_sets: tuple = (), extra_names: Optional[dict] = None, extra_values: Optional[dict] = None) -> bool:
        """SET owned attributes that have a value, REMOVE owned attributes that do not.

        Returns False only when `condition` is not met.
        """
        owned = list(owned)
        unknown = set(attrs) - set(owned)
        if unknown:
            raise ValueError(f"attributes not owned by this step: {sorted(unknown)}")
        sets, removes = list(extra_sets), []
        names, values = dict(extra_names or {}), dict(extra_values or {})
        for i, attr in enumerate(owned):
            names[f"#a{i}"] = attr
            v = to_ddb(attrs.get(attr))
            if v is None:
                removes.append(f"#a{i}")
            else:
                sets.append(f"#a{i} = :v{i}")
                values[f":v{i}"] = v
        parts = []
        if sets:
            parts.append("SET " + ", ".join(sets))
        if removes:
            parts.append("REMOVE " + ", ".join(removes))
        kwargs = {"Key": key, "UpdateExpression": " ".join(parts), "ExpressionAttributeNames": names}
        if values:
            kwargs["ExpressionAttributeValues"] = values
        if condition:
            kwargs["ConditionExpression"] = condition
        if self.dry_run:
            log.info("dry-run: would update %s %s", table.name, key)
            return True
        try:
            table.update_item(**kwargs)
        except ClientError as e:
            if condition and _is_conditional_failure(e):
                return False
            raise
        self.writes += 1
        return True

    @staticmethod
    def _paged(call, **kwargs) -> list:
        items = []
        while True:
            resp = call(**kwargs)
            items += resp.get("Items", [])
            if "LastEvaluatedKey" not in resp:
                return [from_ddb(i) for i in items]
            kwargs["ExclusiveStartKey"] = resp["LastEvaluatedKey"]

    # ---------------------------------------------------------------- events
    def get_event(self, pk: str, sk: str) -> Optional[dict]:
        item = self.events.get_item(Key={"pk": pk, "sk": sk}).get("Item")
        return from_ddb(item) if item else None

    def put_event(self, item: dict, owned: Iterable[str]) -> None:
        attrs = {k: v for k, v in item.items() if k not in ("pk", "sk")}
        self._update(self.events, {"pk": item["pk"], "sk": item["sk"]}, attrs, owned)

    def set_event_sensor(self, pk: str, sk: str, sensor: Optional[dict]) -> bool:
        """Sensor evidence is owned by the CSV step; only touch events that already exist."""
        return self._update(self.events, {"pk": pk, "sk": sk}, {"sensor": sensor}, ["sensor"],
                            condition="attribute_exists(#pk)", extra_names={"#pk": "pk"})

    def day_events(self, device: str, dt: str) -> list:
        return self._paged(self.events.query, KeyConditionExpression=Key("pk").eq(f"{device}#{dt}"))

    def events_on(self, dt: str) -> list:
        return self._paged(self.events.query, IndexName=BY_DAY_INDEX, KeyConditionExpression=Key("dt").eq(dt))

    def event_index(self) -> dict:
        """s3_json_key -> what the sweep needs to tell whether an event is up to date."""
        rows = self._paged(self.events.scan, **_projection("pk", "sk", "s3_json_key", "json_etag", "media_etag", "media_status"))
        return {r["s3_json_key"]: r for r in rows if "s3_json_key" in r}

    # ---------------------------------------------------------------- device-day / devices
    def update_device_day(self, device: str, dt: str, attrs: dict, owned: Iterable[str]) -> None:
        self._update(self.device_day, {"device": device, "dt": dt}, attrs, owned)

    def device_days(self, device: str) -> list:
        return self._paged(self.device_day.query, KeyConditionExpression=Key("device").eq(device))

    def csv_parts_of(self, device: str, dt: str) -> Optional[list]:
        item = self.device_day.get_item(Key={"device": device, "dt": dt}, **_projection("csv_part_list")).get("Item")
        return from_ddb(item).get("csv_part_list") if item else None

    def csv_part_index(self) -> dict:
        """(device, dt) -> stored csv_part_list, for the sweep."""
        rows = self._paged(self.device_day.scan, **_projection("device", "dt", "csv_part_list"))
        return {(r["device"], r["dt"]): r.get("csv_part_list") for r in rows}

    def update_device(self, device: str, attrs: dict, owned: Iterable[str]) -> None:
        self._update(self.devices, {"device": device}, attrs, owned)

    # ---------------------------------------------------------------- quarantine
    def quarantine_items(self) -> dict:
        return {r["s3_key"]: r for r in self._paged(self.quarantine.scan)}

    def quarantine_issues(self, s3_key: str, issues: list, now_ms: int, device: Optional[str] = None,
                          dt: Optional[str] = None, etag: Optional[str] = None) -> None:
        attrs = {
            "reasons": sorted({i.code for i in issues}),
            "details": [f"{i.code}: {i.detail}" for i in issues],
            "severity": "error" if any(i.severity == "error" for i in issues) else "warning",
            "status": "open",
            "device": device,
            "dt": dt,
            "etag": etag,
            "last_seen_ms": now_ms,
            "resolved_at_ms": None,
            QUARANTINE_TTL_ATTRIBUTE: None,
        }
        self._update(self.quarantine, {"s3_key": s3_key}, attrs, list(attrs),
                     extra_sets=("#fs = if_not_exists(#fs, :now)",),
                     extra_names={"#fs": "first_seen_ms"}, extra_values={":now": now_ms})

    def resolve_quarantine(self, s3_key: str, now_ms: int) -> bool:
        attrs = {"status": "resolved", "resolved_at_ms": now_ms, QUARANTINE_TTL_ATTRIBUTE: now_ms // 1000 + RESOLVED_TTL_S}
        return self._update(self.quarantine, {"s3_key": s3_key}, attrs, list(attrs),
                            condition="attribute_exists(#k) AND #st = :open",
                            extra_names={"#k": "s3_key", "#st": "status"}, extra_values={":open": "open"})

    # ---------------------------------------------------------------- ingest state
    # Each key root has its own watermark ("checkpoint" for production, "checkpoint:<root>" for a
    # test area), so processing test data can never move production's watermark past unprocessed uploads.
    def checkpoint_ms(self, scope: str = "checkpoint") -> int:
        item = self.state.get_item(Key={"scope": scope}).get("Item")
        return int(item["checkpoint_ms"]) if item and "checkpoint_ms" in item else 0

    def save_run(self, attrs: dict, scope: str = "checkpoint") -> None:
        self._update(self.state, {"scope": scope}, attrs, list(attrs))

    def acquire_lease(self, owner: str, now_ms: int, ttl_ms: int) -> bool:
        """At most one run at a time; an expired lease (crashed run) can be taken over."""
        attrs = {"owner": owner, "until_ms": now_ms + ttl_ms, "acquired_ms": now_ms}
        return self._update(self.state, {"scope": "lease"}, attrs, list(attrs),
                            condition="attribute_not_exists(#u) OR #u < :now OR #o = :me",
                            extra_names={"#u": "until_ms", "#o": "owner"},
                            extra_values={":now": now_ms, ":me": owner})

    def release_lease(self, owner: str) -> None:
        self._update(self.state, {"scope": "lease"}, {"until_ms": 0}, ["until_ms"],
                     condition="#o = :me", extra_names={"#o": "owner"}, extra_values={":me": owner})
