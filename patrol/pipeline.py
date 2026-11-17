"""One ingest run: discover what is new in S3, process it idempotently, upsert DynamoDB.

Modes
  incremental  objects with LastModified > checkpoint - overlap
  sweep        everything, diffed against what DynamoDB already holds (what the dashboard trigger runs)
  reprocess    unconditionally re-run the selected device and/or day (e.g. after a code change)

Order inside a run: events -> CSV days (which attach sensor evidence to those events) ->
per-day rollups -> per-device rollups -> checkpoint. Discovery is driven by S3 LastModified,
never by "today": a phone can upload a three-week-old day at any time.
"""

import logging
import os
import shutil
import socket
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Callable, Optional

import h3

from . import PIPELINE_VERSION
from . import issues as I
from .samepothole import detection, groups, unique_counts
from .csvday import PartRef, process_csv_day
from .issues import ERROR, Issue
from .keys import CLIP, CSV, CSV_PREFIX, PATROL_PREFIX, csv_day_prefix, media_key, parse_key
from .media import MediaError, ToolMissing, check_clip, check_image, jpeg_size, probe_clip
from .sidecar import SidecarError, parse_sidecar
from .store import Store, from_ddb, to_ddb
from .timeutil import datetime_to_ms, now_ms

log = logging.getLogger(__name__)

INCREMENTAL, SWEEP, REPROCESS = "incremental", "sweep", "reprocess"

EVENT_ATTRS = (
    "kind", "event_id", "device", "dt", "timestamp_ms", "timestamp_iso", "ist_time", "hour_ist",
    "session_id", "mode", "schema_version", "app_version", "lat", "lon", "speed_mps", "h3_r7", "h3_r9",
    "triggers", "triggers_deduped", "trigger_sources", "classes", "categories", "max_confidence", "clip",
    "boxes", "box_format", "detection_count", "image", "model",
    "s3_json_key", "json_etag", "s3_media_key", "media_etag", "media_size", "media_status", "media_check",
    "uploaded_at_ms", "upload_lag_s", "issues", "processed_at_ms", "pipeline_version",
)
CSV_ATTRS = (
    "csv_parts", "csv_bytes", "csv_part_list", "csv_header", "csv_rows", "csv_rows_by_sensor",
    "csv_rows_time_fallback", "csv_bad_rows", "csv_first_ms", "csv_last_ms", "csv_gaps", "csv_overlaps",
    "csv_last_upload_ms", "pothole_flag_rows", "gps_rows", "gps_coverage_pct", "distance_km",
    "active_minutes", "active_hours", "battery_temp_max_c", "csv_updated_at_ms",
)
DAY_EVENT_ATTRS = (
    "events_total", "events_clip", "events_detection", "by_source", "clips_by_class", "detections_by_class",
    "by_category", "events_by_hour", "first_event_ms", "last_event_ms", "events_with_issues",
    "media_missing", "sensor_triggers", "sensor_triggers_corroborated", "events_last_upload_ms",
    "app_version_latest", "events_updated_at_ms", "unique_events", "repeat_detections", "unique_by_class",
)
DEVICE_ATTRS = (
    "first_dt", "last_dt", "days_active", "events_total", "csv_rows_total", "distance_km_total",
    "last_event_ms", "last_csv_ms", "last_seen_ms", "last_upload_ms", "app_version", "updated_at_ms",
)
_MEDIA_ISSUE = {"missing": I.MEDIA_MISSING, "unreadable": I.MEDIA_UNREADABLE, "mismatch": I.MEDIA_MISMATCH}
# reported on every run (zeros included) so logs and metrics always have the same shape
STAT_KEYS = (
    "listed", "events_selected", "csv_days_selected", "events_written", "events_unchanged", "events_rejected",
    "media_checked", "csv_days", "csv_days_unchanged", "csv_rows", "quarantined", "resolved", "orphans",
    "unrecognized", "failed",
)


class LeaseLost(RuntimeError):
    """Another run took over the lease (this run stalled past its TTL): stop before writing more."""


@dataclass
class Config:
    stage: str
    bucket: str = "rdcm.s3"
    root: str = ""  # "" in production; "_pipeline_test/<run>/" to process a test area
    overlap_ms: int = 3_600_000
    orphan_age_ms: int = 86_400_000
    lease_ms: int = 1_800_000
    ffprobe: str = "ffprobe"
    tmp_dir: Optional[str] = None


@dataclass(frozen=True)
class Obj:
    key: str
    size: int
    etag: str
    last_modified_ms: int


@dataclass
class EventUnit:
    kind: str
    dt: str
    device: str
    stem: str
    json: Optional[Obj] = None
    media: Optional[Obj] = None

    @property
    def newest_ms(self) -> int:
        return max(o.last_modified_ms for o in (self.json, self.media) if o)


@dataclass
class _Listing:
    units: dict = field(default_factory=dict)  # (kind, dt, device, stem) -> EventUnit
    csv_days: dict = field(default_factory=lambda: defaultdict(list))  # (device, dt) -> [PartRef]
    unrecognized: list = field(default_factory=list)  # [Obj]
    max_ms: int = 0


class Pipeline:
    def __init__(self, s3, store: Store, config: Config, clock: Callable[[], int] = now_ms):
        self.s3 = s3
        self.store = store
        self.cfg = config
        self.clock = clock
        self.stats = Counter()
        self._quarantine = {}
        self._owner = None
        self._lease_renewed_ms = 0

    # ================================================================ run
    def run(self, mode: str = INCREMENTAL, device: Optional[str] = None, dt: Optional[str] = None) -> dict:
        if mode not in (INCREMENTAL, SWEEP, REPROCESS):
            raise ValueError(f"unknown mode {mode!r}")
        started = self.clock()
        self._owner = f"{socket.gethostname()}:{os.getpid()}:{started}"
        if not self.store.acquire_lease(self._owner, started, self.cfg.lease_ms):
            log.warning("another run holds the lease; exiting")
            return {"status": "skipped", "reason": "lease held by another run"}
        self._lease_renewed_ms = started
        try:
            return self._run(mode, device, dt, started)
        finally:
            self.store.release_lease(self._owner)

    def _heartbeat(self) -> None:
        """Renew the lease well before it expires so a long backfill keeps exclusive access."""
        now = self.clock()
        if now - self._lease_renewed_ms < self.cfg.lease_ms // 3:
            return
        if not self.store.acquire_lease(self._owner, now, self.cfg.lease_ms):
            raise LeaseLost("lease taken over by another run")
        self._lease_renewed_ms = now

    def _run(self, mode, device, dt, started) -> dict:
        self.stats = Counter(dict.fromkeys(STAT_KEYS, 0))
        scope = f"checkpoint:{self.cfg.root}" if self.cfg.root else "checkpoint"
        previous_cp = self.store.checkpoint_ms(scope)
        listing = self._list(device, dt)
        self._quarantine = self.store.quarantine_items()
        units, days = self._select(mode, listing, previous_cp)
        self.stats.update(listed=sum(1 for _ in self._all_objs(listing)), events_selected=len(units), csv_days_selected=len(days))
        log.info("mode=%s listed=%d events=%d csv_days=%d", mode, self.stats["listed"], len(units), len(days))

        failed_ms = []
        touched = set()
        for unit in sorted(units, key=lambda u: (u.device, u.dt, u.stem)):
            self._heartbeat()
            try:
                day = self._process_event(unit, force=mode == REPROCESS)
            except (ToolMissing, LeaseLost):
                raise  # a broken deployment or a lost lease, not a data problem: fail the run loudly
            except Exception:  # noqa: BLE001 - one bad unit must never stop the batch
                log.exception("event %s/%s/%s failed", unit.device, unit.dt, unit.stem)
                self.stats["failed"] += 1
                failed_ms.append(unit.newest_ms)
                continue
            if day:
                touched.add(day)

        self._report_orphans(listing)
        self._report_unrecognized(listing, mode, previous_cp)

        for day in sorted(days | {d for d in touched if d in listing.csv_days}):
            self._heartbeat()
            if mode != REPROCESS and day not in touched and self.store.csv_parts_of(*day) == _part_list(listing.csv_days[day]):
                self.stats["csv_days_unchanged"] += 1  # same parts as last time and no new events: nothing to redo
                continue
            try:
                self._process_csv_day(day, listing.csv_days[day])
            except LeaseLost:
                raise
            except Exception:  # noqa: BLE001
                log.exception("csv day %s/%s failed", *day)
                self.stats["failed"] += 1
                failed_ms.append(max(p.last_modified_ms for p in listing.csv_days[day]))
                continue
            touched.add(day)

        for day in sorted(touched):
            self._rollup_day(*day)
        for dev in sorted({d for d, _ in touched}):
            self._rollup_device(dev)

        finished = self.clock()
        run_attrs = {
            "last_run_mode": mode,
            "last_run_started_ms": started,
            "last_run_finished_ms": finished,
            "last_run_status": "partial" if failed_ms else "ok",
            "last_run_stats": dict(self.stats),
        }
        if mode != REPROCESS and not device and not dt:
            # never move the watermark past a unit that failed: it is picked up again next run
            candidate = listing.max_ms if not failed_ms else min(listing.max_ms, min(failed_ms) - 1)
            run_attrs["checkpoint_ms"] = max(previous_cp, candidate)
        self.store.save_run(run_attrs, scope)
        self.stats["store_writes"] = self.store.writes
        result = {"status": run_attrs["last_run_status"], "mode": mode, "duration_ms": finished - started, **self.stats}
        if "checkpoint_ms" in run_attrs:
            result["checkpoint_ms"] = run_attrs["checkpoint_ms"]
        return result

    # ================================================================ discovery
    def _list(self, device: Optional[str], dt: Optional[str]) -> _Listing:
        root = self.cfg.root
        prefixes = [root + PATROL_PREFIX, root + CSV_PREFIX]
        if dt:  # dt= comes first in the key, so a day filter narrows the listing
            prefixes = [f"{root}patrol/dt={dt}/", f"{root}csv/dt={dt}/"]
        listing = _Listing()
        paginator = self.s3.get_paginator("list_objects_v2")
        for prefix in prefixes:
            for page in paginator.paginate(Bucket=self.cfg.bucket, Prefix=prefix):
                for o in page.get("Contents", []):
                    obj = Obj(o["Key"], o["Size"], o["ETag"].strip('"'), datetime_to_ms(o["LastModified"]))
                    pk = parse_key(obj.key, root)
                    if device and (pk is None or pk.device != device):
                        continue
                    listing.max_ms = max(listing.max_ms, obj.last_modified_ms)
                    if pk is None:
                        listing.unrecognized.append(obj)
                    elif pk.kind == CSV:
                        listing.csv_days[(pk.device, pk.dt)].append(
                            PartRef(obj.key, pk.offset, obj.size, obj.etag, obj.last_modified_ms))
                    else:
                        unit = listing.units.setdefault((pk.kind, pk.dt, pk.device, pk.stem),
                                                        EventUnit(pk.kind, pk.dt, pk.device, pk.stem))
                        if pk.is_sidecar:
                            unit.json = obj
                        else:
                            unit.media = obj
        return listing

    @staticmethod
    def _all_objs(listing: _Listing):
        for u in listing.units.values():
            yield from (o for o in (u.json, u.media) if o)
        for parts in listing.csv_days.values():
            yield from parts
        yield from listing.unrecognized

    def _select(self, mode: str, listing: _Listing, checkpoint: int) -> tuple:
        units = [u for u in listing.units.values() if u.json]
        days = set(listing.csv_days)
        if mode == INCREMENTAL:
            since = checkpoint - self.cfg.overlap_ms
            units = [u for u in units if u.newest_ms > since]
            days = {d for d in days if any(p.last_modified_ms > since for p in listing.csv_days[d])}
        elif mode == SWEEP:
            index = self.store.event_index()
            units = [u for u in units if self._event_changed(u, index.get(u.json.key))]
            stored_parts = self.store.csv_part_index()
            days = {d for d in days if stored_parts.get(d) != _part_list(listing.csv_days[d])}
        return units, days

    def _event_changed(self, unit: EventUnit, stored: Optional[dict]) -> bool:
        if stored is None:
            return not _rejected_before(self._quarantine.get(unit.json.key), unit.json.etag)
        media_etag = unit.media.etag if unit.media else None
        return stored.get("json_etag") != unit.json.etag or stored.get("media_etag") != media_etag

    # ================================================================ events
    def _process_event(self, unit: EventUnit, force: bool = False) -> Optional[tuple]:
        """Upsert one event. Returns its (device, dt) if anything changed, else None."""
        now = self.clock()
        if not force and _rejected_before(self._quarantine.get(unit.json.key), unit.json.etag):
            self.stats["events_unchanged"] += 1  # same invalid JSON as last time: still in quarantine
            return None
        pk = parse_key(unit.json.key, self.cfg.root)
        try:
            event, issues = parse_sidecar(self._get(unit.json.key), pk)
        except SidecarError as e:
            self.store.quarantine_issues(unit.json.key, e.issues, now, unit.device, unit.dt, unit.json.etag)
            self.stats["events_rejected"] += 1
            return None

        key = {"pk": f"{unit.device}#{unit.dt}", "sk": f"{event['timestamp_ms']:013d}#{event['event_id']}"}
        stored = self.store.get_event(key["pk"], key["sk"])
        media_etag = unit.media.etag if unit.media else None
        if (not force and stored and stored.get("json_etag") == unit.json.etag and stored.get("media_etag") == media_etag
                and stored.get("pipeline_version") == PIPELINE_VERSION):
            # same bytes as last time (incremental runs revisit the 1 h overlap): no write, no CSV re-join
            self.stats["events_unchanged"] += 1
            return None

        item = {
            **key,
            **event,
            "s3_json_key": unit.json.key,
            "json_etag": unit.json.etag,
            "uploaded_at_ms": unit.json.last_modified_ms,
            "upload_lag_s": round((unit.json.last_modified_ms - event["timestamp_ms"]) / 1000),
            "processed_at_ms": now,
            "pipeline_version": PIPELINE_VERSION,
        }
        if event["lat"] is not None:
            item["h3_r7"] = h3.latlng_to_cell(event["lat"], event["lon"], 7)
            item["h3_r9"] = h3.latlng_to_cell(event["lat"], event["lon"], 9)

        expected_media = media_key(self.cfg.root, unit.kind, unit.dt, unit.device, unit.stem)
        item["s3_media_key"] = expected_media
        if unit.media is None:
            check = {"status": "missing", "detail": "the JSON arrived but its media did not (failed upload?)"}
        else:
            item.update(media_etag=unit.media.etag, media_size=unit.media.size)
            check = _reusable_media_check(stored, unit) or self._check_media(unit, event)
        item["media_status"] = check["status"]
        item["media_check"] = check
        if check["status"] in _MEDIA_ISSUE:
            issues.append(Issue(_MEDIA_ISSUE[check["status"]], check.get("detail") or check["status"]))
        item["issues"] = sorted({i.code for i in issues}) or None

        self.store.put_event(item, EVENT_ATTRS)
        self.stats["events_written"] += 1
        self._set_quarantine(unit.json.key, issues, unit.device, unit.dt, unit.json.etag)
        if unit.media:  # the media may have been reported as an orphan before its JSON arrived
            self._set_quarantine(unit.media.key, [], unit.device, unit.dt, unit.media.etag)
        return unit.device, unit.dt

    def _check_media(self, unit: EventUnit, event: dict) -> dict:
        self.stats["media_checked"] += 1
        if unit.kind == CLIP:
            with tempfile.NamedTemporaryFile(suffix=".mp4", dir=self.cfg.tmp_dir) as f:
                self.s3.download_fileobj(self.cfg.bucket, unit.media.key, f)
                f.flush()
                try:
                    probe = probe_clip(f.name, self.cfg.ffprobe)
                except MediaError as e:
                    return {"status": "unreadable", "detail": str(e)}
            problems = check_clip(probe, event.get("clip") or {})
        else:
            try:
                width, height = jpeg_size(self._get(unit.media.key))
            except MediaError as e:
                return {"status": "unreadable", "detail": str(e)}
            probe = {"width": width, "height": height}
            problems = check_image((width, height), event.get("image") or {})
        check = {"status": "mismatch" if problems else "ok", "probe": probe}
        if problems:
            check["detail"] = problems[0].detail
        return check

    def _report_orphans(self, listing: _Listing) -> None:
        """Media whose JSON never came: reported once it is older than orphan_age (not retried forever)."""
        cutoff = self.clock() - self.cfg.orphan_age_ms
        for u in listing.units.values():
            if u.json is None and u.media and u.media.last_modified_ms < cutoff:
                q = self._quarantine.get(u.media.key)
                if q and q.get("status") == "open" and q.get("etag") == u.media.etag:
                    continue
                issue = Issue(I.ORPHAN_MEDIA, "media without its JSON sidecar for more than 24 h")
                self.store.quarantine_issues(u.media.key, [issue], self.clock(), u.device, u.dt, u.media.etag)
                self.stats["orphans"] += 1

    def _report_unrecognized(self, listing: _Listing, mode: str, checkpoint: int) -> None:
        since = checkpoint - self.cfg.overlap_ms if mode == INCREMENTAL else -1
        for obj in listing.unrecognized:
            q = self._quarantine.get(obj.key)
            if obj.last_modified_ms <= since or (q and q.get("etag") == obj.etag):
                continue
            issue = Issue(I.UNRECOGNIZED_KEY, "key does not match the patrol/csv layout", ERROR)
            self.store.quarantine_issues(obj.key, [issue], self.clock(), etag=obj.etag)
            self.stats["unrecognized"] += 1

    # ================================================================ csv days
    def _process_csv_day(self, day: tuple, parts: list) -> None:
        device, dt = day
        events = self.store.day_events(device, dt)
        prefix = csv_day_prefix(self.cfg.root, dt, device)
        result = process_csv_day(device, dt, parts, self._stream, [(e["sk"], e["timestamp_ms"]) for e in events], prefix)
        self.store.update_device_day(device, dt, {**result.summary, "csv_updated_at_ms": self.clock()}, CSV_ATTRS)
        self.stats["csv_days"] += 1
        self.stats["csv_rows"] += result.summary["csv_rows"]
        for e in events:
            evidence = result.evidence.get(e["sk"])
            if from_ddb(to_ddb(evidence)) != e.get("sensor"):
                self.store.set_event_sensor(e["pk"], e["sk"], evidence)

        by_key = defaultdict(list)
        for key, issue in result.issues:
            by_key[key].append(issue)
        for key in {prefix, *(p.key for p in parts), *by_key}:
            etag = next((p.etag for p in parts if p.key == key), None)
            self._set_quarantine(key, by_key.get(key, []), device, dt, etag)

    # ================================================================ rollups
    def _rollup_day(self, device: str, dt: str) -> None:
        events = self.store.day_events(device, dt)
        clips = [e for e in events if e["kind"] == CLIP]
        dets = [e for e in events if e["kind"] != CLIP]
        sensor_clips = [e for e in clips if "sensor" in (e.get("trigger_sources") or [])]
        versions = [e for e in events if e.get("app_version")]
        attrs = {
            "events_total": len(events),
            "events_clip": len(clips),
            "events_detection": len(dets),
            "by_source": dict(Counter(s for e in clips for s in e.get("trigger_sources") or [])),
            "clips_by_class": dict(Counter(c for e in clips for c in e.get("classes") or [])),
            "detections_by_class": dict(Counter(c for e in dets for c in e.get("classes") or [])),
            "by_category": dict(Counter(c for e in clips for c in e.get("categories") or [])),
            "events_by_hour": dict(Counter(str(e["hour_ist"]) for e in events)),
            "first_event_ms": min((e["timestamp_ms"] for e in events), default=None),
            "last_event_ms": max((e["timestamp_ms"] for e in events), default=None),
            "events_with_issues": sum(1 for e in events if e.get("issues")),
            "media_missing": sum(1 for e in events if e.get("media_status") == "missing"),
            "sensor_triggers": len(sensor_clips),
            "sensor_triggers_corroborated": sum(1 for e in sensor_clips if (e.get("sensor") or {}).get("pothole_rows", 0) > 0),
            "events_last_upload_ms": max((e["uploaded_at_ms"] for e in events), default=None),
            "app_version_latest": max(versions, key=lambda e: e["timestamp_ms"])["app_version"] if versions else None,
            "events_updated_at_ms": self.clock(),
            **self._same_pothole_counts(events),
        }
        self.store.update_device_day(device, dt, attrs, DAY_EVENT_ATTRS)

    def _same_pothole_counts(self, events: list) -> dict:
        """Counts where one pothole saved as several clips / photos counts once (see samepothole.py)."""
        tmp = tempfile.mkdtemp(dir=self.cfg.tmp_dir)
        try:
            dets = [detection(e["sk"], "clip" if e["kind"] == CLIP else "photo", e["timestamp_ms"], e.get("classes") or [],
                              e.get("boxes") or [], e.get("triggers") or [], e.get("clip"), media=self._media_file(e, tmp))
                    for e in events]
            return unique_counts(dets, groups(dets))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def _media_file(self, event: dict, tmp: str) -> Callable[[], Optional[str]]:
        """Downloads the event's clip / photo only if the same-pothole check needs to look at it."""
        def fetch():
            key = event.get("s3_media_key")
            if not key or event.get("media_status") != "ok":
                return None
            local = os.path.join(tmp, f"{len(os.listdir(tmp))}{os.path.splitext(key)[1]}")
            try:
                self.s3.download_file(self.cfg.bucket, key, local)
                return local
            except Exception as e:  # a missing image only means no visual match
                log.warning("same-pothole check could not read %s: %s", key, e)
                return None
        return fetch

    def _rollup_device(self, device: str) -> None:
        days = self.store.device_days(device)
        if not days:
            return

        def latest(attr):
            return max((d[attr] for d in days if d.get(attr) is not None), default=None)

        dts = sorted(d["dt"] for d in days)
        versioned = [d for d in days if d.get("app_version_latest")]
        attrs = {
            "first_dt": dts[0],
            "last_dt": dts[-1],
            "days_active": len(dts),
            "events_total": sum(d.get("events_total", 0) for d in days),
            "csv_rows_total": sum(d.get("csv_rows", 0) for d in days),
            "distance_km_total": round(sum(d.get("distance_km", 0) for d in days), 3),
            "last_event_ms": latest("last_event_ms"),
            "last_csv_ms": latest("csv_last_ms"),
            "last_seen_ms": max([v for v in (latest("last_event_ms"), latest("csv_last_ms")) if v is not None], default=None),
            "last_upload_ms": max([v for v in (latest("events_last_upload_ms"), latest("csv_last_upload_ms")) if v is not None], default=None),
            "app_version": max(versioned, key=lambda d: d["dt"])["app_version_latest"] if versioned else None,
            "updated_at_ms": self.clock(),
        }
        self.store.update_device(device, attrs, DEVICE_ATTRS)

    # ================================================================ helpers
    def _set_quarantine(self, key: str, issues: list, device, dt, etag) -> None:
        """Record current issues for a key, or resolve its open entry once it is clean."""
        if issues:
            self.store.quarantine_issues(key, issues, self.clock(), device, dt, etag)
            self.stats["quarantined"] += 1
        elif (self._quarantine.get(key) or {}).get("status") == "open":
            if self.store.resolve_quarantine(key, self.clock()):
                self.stats["resolved"] += 1

    def _get(self, key: str) -> bytes:
        return self.s3.get_object(Bucket=self.cfg.bucket, Key=key)["Body"].read()

    def _stream(self, key: str):
        body = self.s3.get_object(Bucket=self.cfg.bucket, Key=key)["Body"]
        try:
            yield from body.iter_chunks(1 << 20)
        finally:
            body.close()


def _part_list(parts: list) -> list:
    return [{"offset": p.offset, "size": p.size, "etag": p.etag} for p in sorted(parts, key=lambda p: p.offset)]


def _rejected_before(q: Optional[dict], etag: str) -> bool:
    return bool(q and q.get("status") == "open" and q.get("severity") == ERROR and q.get("etag") == etag)


def _reusable_media_check(stored: Optional[dict], unit: EventUnit) -> Optional[dict]:
    """A media check done earlier for the same media ETag and pipeline version (avoids re-downloading clips)."""
    if (stored and stored.get("media_etag") == unit.media.etag and stored.get("pipeline_version") == PIPELINE_VERSION
            and stored.get("media_status") in ("ok", "mismatch", "unreadable") and stored.get("media_check")):
        return stored["media_check"]
    return None
