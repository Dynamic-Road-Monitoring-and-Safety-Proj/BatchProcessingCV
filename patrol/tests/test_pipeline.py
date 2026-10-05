import json
import time

import pytest

from patrol import issues as I
from patrol.pipeline import INCREMENTAL, REPROCESS, SWEEP, Config, LeaseLost, Pipeline
from patrol.schema import table_names
from patrol.store import Store, from_ddb
from patrol.tests.conftest import BUCKET, STAGE
from patrol.tests.factory import DAY, DEV, FAKE_MP4, clip_sidecar, csv_parts, csv_rows, det_sidecar, phone_sim_objects
from patrol.timeutil import now_ms

ROOT = "_pipeline_test/e2e-1/"
VOLATILE = {"processed_at_ms", "events_updated_at_ms", "csv_updated_at_ms", "updated_at_ms", "last_seen_ms"}


def upload(s3, objs: dict):
    for key, body in objs.items():
        s3.put_object(Bucket=BUCKET, Key=key, Body=body)


def make(s3, ddb, root=ROOT, clock=now_ms, dry_run=False, **cfg) -> Pipeline:
    return Pipeline(s3, Store(ddb, STAGE, dry_run=dry_run), Config(stage=STAGE, bucket=BUCKET, root=root, **cfg), clock=clock)


def dump(ddb, table: str) -> list:
    items = from_ddb(ddb.Table(table_names(STAGE)[table]).scan()["Items"])
    return sorted(({k: v for k, v in i.items() if k not in VOLATILE} for i in items), key=lambda i: json.dumps(i, sort_keys=True, default=str))


def events_by_stem(ddb) -> dict:
    return {e["s3_json_key"].rsplit("/", 1)[1][:-5]: e for e in dump(ddb, "events")}


def quarantine(ddb) -> dict:
    return {q["s3_key"].rsplit("/", 2)[-1] if q["s3_key"].endswith(("json", "mp4", "jpg", "csv")) else q["s3_key"]: q
            for q in dump(ddb, "quarantine")}


def test_phone_sim_dataset_end_to_end(s3, ddb):
    upload(s3, phone_sim_objects(ROOT))
    stats = make(s3, ddb).run()
    assert (stats["status"], stats["events_written"], stats["events_rejected"], stats["csv_days"], stats["csv_rows"]) == ("ok", 6, 1, 1, 600)

    ev = events_by_stem(ddb)
    assert sorted(ev) == ["14-03-41-000", "2026-10-01_14-03-22-123", "2026-10-01_14-03-40-500",
                          "2026-10-01_14-03-50-250", "2026-10-01_23-59-59-900", "2026-10-02_00-00-00-100"]
    a = ev["2026-10-01_14-03-22-123"]
    assert (a["pk"], a["kind"], a["trigger_sources"], a["dt"]) == (f"{DEV}#{DAY}", "clip", ["sensor", "voice"], DAY)
    assert a["sk"] == f"{a['timestamp_ms']:013d}#evt_{a['timestamp_ms']}"
    assert (a["sensor"]["rows"], a["sensor"]["pothole_rows"]) == (40, 10)  # same as process_s3.py
    assert ev["14-03-41-000"]["sensor"]["rows"] == 42
    assert ev["2026-10-01_23-59-59-900"]["sensor"]["rows"] == 0
    assert "sensor" not in ev["2026-10-02_00-00-00-100"]  # no CSV uploaded for that day
    # phone_sim uploads random bytes as media: flagged, but the events are still on the dashboard
    assert {e["media_status"] for e in ev.values()} == {"unreadable"}
    assert a["issues"] == [I.MEDIA_UNREADABLE]
    assert a["h3_r9"] and "h3_r9" not in ev["14-03-41-000"]  # the detection has no GPS

    q = quarantine(ddb)
    misfiled = q["2026-09-30_10-00-00-000.json"]
    assert (misfiled["reasons"], misfiled["severity"], misfiled["status"]) == ([I.MISFILED_PARTITION], "error", "open")
    assert "2026-10-01_14-03-55-000.mp4" not in q  # orphan is younger than 24 h: maybe still uploading

    days = {(d["device"], d["dt"]): d for d in dump(ddb, "device_day")}
    d1 = days[(DEV, DAY)]
    assert (d1["csv_rows"], d1["csv_parts"], d1["csv_gaps"], d1["pothole_flag_rows"]) == (600, 3, [], 10)
    assert (d1["events_total"], d1["events_clip"], d1["events_detection"]) == (5, 4, 1)
    assert d1["by_source"] == {"sensor": 2, "voice": 2, "cv": 1}
    assert (d1["sensor_triggers"], d1["sensor_triggers_corroborated"]) == (2, 1)
    assert d1["events_by_hour"] == {"14": 4, "23": 1}
    assert days[(DEV, "2026-10-02")]["events_total"] == 1 and "csv_rows" not in days[(DEV, "2026-10-02")]

    (device,) = dump(ddb, "devices")
    assert (device["first_dt"], device["last_dt"], device["days_active"], device["events_total"]) == (DAY, "2026-10-02", 2, 6)
    assert (device["csv_rows_total"], device["app_version"]) == (600, "1.0-sim")
    store = Store(ddb, STAGE)
    assert store.checkpoint_ms(f"checkpoint:{ROOT}") == stats["checkpoint_ms"] > 0
    assert store.checkpoint_ms() == 0  # a test-area run never moves the production watermark


def test_rerun_and_sweep_are_idempotent(s3, ddb):
    upload(s3, phone_sim_objects(ROOT))
    make(s3, ddb).run()
    before = {t: dump(ddb, t) for t in ("events", "device_day", "devices", "quarantine")}
    again = make(s3, ddb).run()  # everything is inside the 1 h overlap: revisited, nothing changed
    assert (again["events_selected"], again["events_unchanged"], again["events_written"]) == (7, 7, 0)
    assert (again["csv_days_unchanged"], again["csv_days"]) == (1, 0)
    assert {t: dump(ddb, t) for t in before} == before
    sweep = make(s3, ddb).run(SWEEP)
    assert (sweep["events_selected"], sweep["csv_days_selected"], sweep["events_written"]) == (0, 0, 0)
    assert {t: dump(ddb, t) for t in before} == before
    forced = make(s3, ddb).run(REPROCESS)  # rewrites everything, reusing the media checks by ETag
    assert (forced["events_written"], forced["events_rejected"], forced["media_checked"], forced["csv_days"]) == (6, 1, 0, 1)
    assert {t: dump(ddb, t) for t in before} == before


def test_production_run_ignores_test_area_legacy_and_other_modes(s3, ddb):
    upload(s3, phone_sim_objects(ROOT))
    stem, meta = det_sidecar(DAY, "10:00:00.000")
    prod = f"patrol/dt={DAY}/device={DEV}/detections/{stem}"
    upload(s3, {
        f"{prod}.json": json.dumps(meta).encode(), f"{prod}.jpg": b"jpeg",
        f"videos/dt={DAY}/device={DEV}/auto.mp4": FAKE_MP4,
        f"cv/csv/dt={DAY}/device={DEV}/{DAY}.part-000000000000.csv": b"x",
        f"manual/dt={DAY}/device={DEV}/ride=1/track.csv": b"x",
        "csv/01-10-2026/abcd1234/01-10-2026.csv": b"legacy",
        f"patrol/dt={DAY}/device={DEV}/clips/notes.txt": b"?",
    })
    stats = make(s3, ddb, root="").run()
    assert (stats["events_written"], stats["csv_days"], stats["unrecognized"]) == (1, 0, 1)
    assert [e["s3_json_key"] for e in dump(ddb, "events")] == [f"{prod}.json"]
    q = dump(ddb, "quarantine")
    assert {x["s3_key"] for x in q if I.UNRECOGNIZED_KEY in x["reasons"]} == {f"patrol/dt={DAY}/device={DEV}/clips/notes.txt"}


def test_late_csv_part_reaggregates_the_day_and_refreshes_evidence(s3, ddb):
    objs = phone_sim_objects(ROOT)
    last_part = next(k for k in objs if k.endswith("part-000000039709.csv"))
    upload(s3, {k: v for k, v in objs.items() if k != last_part})
    make(s3, ddb).run()
    ev = events_by_stem(ddb)["2026-10-01_14-03-50-250"]
    assert ev["sensor"]["rows"] == 0  # its rows are in the part that has not arrived yet
    assert dump(ddb, "device_day")[0]["csv_rows"] == 450

    upload(s3, {last_part: objs[last_part]})
    make(s3, ddb).run()
    assert events_by_stem(ddb)["2026-10-01_14-03-50-250"]["sensor"]["rows"] == 40
    day = next(d for d in dump(ddb, "device_day") if d["dt"] == DAY)
    assert (day["csv_rows"], day["csv_parts"], day["csv_gaps"]) == (600, 3, [])


def test_csv_gap_is_reported_and_resolved_when_the_part_arrives(s3, ddb):
    rows = csv_rows(DAY, "14:03:00.000", "14:04:00.000")
    (o0, p0), (o1, p1), (o2, p2) = csv_parts(rows, [200, 450])
    prefix = f"{ROOT}csv/dt={DAY}/device={DEV}/"
    upload(s3, {f"{prefix}{DAY}.part-{o0:012d}.csv": p0, f"{prefix}{DAY}.part-{o2:012d}.csv": p2})
    make(s3, ddb).run()
    (gap,) = [q for q in dump(ddb, "quarantine") if q["s3_key"] == prefix]
    assert (gap["reasons"], gap["status"]) == ([I.CSV_GAP], "open")
    upload(s3, {f"{prefix}{DAY}.part-{o1:012d}.csv": p1})
    make(s3, ddb).run()
    (gap,) = [q for q in dump(ddb, "quarantine") if q["s3_key"] == prefix]
    assert gap["status"] == "resolved" and dump(ddb, "device_day")[0]["csv_gaps"] == []


def test_json_before_media_then_real_media_arrives(s3, ddb, real_mp4):
    stem, meta = clip_sidecar(DAY, "19:39:35.179", ["cv"], frame_count=30, duration_ms=6000)
    folder = f"{ROOT}patrol/dt={DAY}/device={DEV}/clips/{stem}"
    upload(s3, {f"{folder}.json": json.dumps(meta).encode()})
    make(s3, ddb).run()
    (ev,) = dump(ddb, "events")
    assert (ev["media_status"], ev["issues"]) == ("missing", [I.MEDIA_MISSING])
    assert quarantine(ddb)[f"{stem}.json"]["status"] == "open"

    upload(s3, {f"{folder}.mp4": real_mp4})
    stats = make(s3, ddb).run()
    (ev,) = dump(ddb, "events")
    assert (ev["media_status"], ev["media_check"]["probe"]["frames"], ev["media_check"]["probe"]["codec"]) == ("ok", 30, "h264")
    assert "issues" not in ev and stats["resolved"] == 1
    assert quarantine(ddb)[f"{stem}.json"]["status"] == "resolved"


def test_real_detection_image(s3, ddb, real_jpg):
    stem, meta = det_sidecar(DAY, "19:39:34.940", lat=30.63, lon=76.72)
    folder = f"{ROOT}patrol/dt={DAY}/device={DEV}/detections/{stem}"
    upload(s3, {f"{folder}.json": json.dumps(meta).encode(), f"{folder}.jpg": real_jpg})
    make(s3, ddb).run()
    (ev,) = dump(ddb, "events")
    assert (ev["media_status"], ev["media_check"]["probe"]) == ("ok", {"width": 1280, "height": 720})


def test_orphan_media_reported_after_24h_and_resolved_when_json_arrives(s3, ddb):
    stem, meta = clip_sidecar(DAY, "14:03:55.000", ["cv"])
    folder = f"{ROOT}patrol/dt={DAY}/device={DEV}/clips/{stem}"
    upload(s3, {f"{folder}.mp4": FAKE_MP4})
    assert make(s3, ddb).run()["orphans"] == 0
    later = now_ms() + 25 * 3_600_000
    assert make(s3, ddb, clock=lambda: later).run()["orphans"] == 1
    assert make(s3, ddb, clock=lambda: later).run()["orphans"] == 0  # reported once, not every run
    assert quarantine(ddb)[f"{stem}.mp4"]["reasons"] == [I.ORPHAN_MEDIA]
    upload(s3, {f"{folder}.json": json.dumps(meta).encode()})
    make(s3, ddb, clock=lambda: later).run()
    assert quarantine(ddb)[f"{stem}.mp4"]["status"] == "resolved"


def test_incremental_only_picks_up_objects_newer_than_the_checkpoint(s3, ddb):
    upload(s3, phone_sim_objects(ROOT))
    make(s3, ddb, overlap_ms=0).run()
    time.sleep(1.1)  # S3 LastModified has 1 s resolution
    stem, meta = det_sidecar(DAY, "14:03:45.000")
    folder = f"{ROOT}patrol/dt={DAY}/device={DEV}/detections/{stem}"
    upload(s3, {f"{folder}.json": json.dumps(meta).encode(), f"{folder}.jpg": b"\xff\xd8"})
    stats = make(s3, ddb, overlap_ms=0).run()
    assert (stats["events_selected"], stats["csv_days_selected"]) == (1, 0)
    assert events_by_stem(ddb)[stem]["sensor"]["rows"] == 42  # its day's CSV is re-joined for it


def test_sweep_repairs_what_incremental_missed(s3, ddb):
    upload(s3, phone_sim_objects(ROOT))
    make(s3, ddb).run()
    table = ddb.Table(table_names(STAGE)["events"])
    victim = events_by_stem(ddb)["2026-10-01_14-03-40-500"]
    table.delete_item(Key={"pk": victim["pk"], "sk": victim["sk"]})
    Store(ddb, STAGE).save_run({"checkpoint_ms": now_ms() + 10 * 3_600_000}, f"checkpoint:{ROOT}")
    assert make(s3, ddb).run(INCREMENTAL)["events_selected"] == 0
    stats = make(s3, ddb).run(SWEEP)
    assert (stats["events_selected"], stats["events_written"]) == (1, 1)  # the rejected mis-filed JSON is not retried
    assert "2026-10-01_14-03-40-500" in events_by_stem(ddb)


def test_reprocess_one_day_keeps_the_checkpoint(s3, ddb):
    upload(s3, phone_sim_objects(ROOT))
    first = make(s3, ddb).run()
    stats = make(s3, ddb).run(REPROCESS, device=DEV, dt="2026-10-02")
    assert (stats["events_written"], stats["csv_days"]) == (1, 0) and "checkpoint_ms" not in stats
    assert Store(ddb, STAGE).checkpoint_ms(f"checkpoint:{ROOT}") == first["checkpoint_ms"]


def test_concurrent_run_is_skipped(s3, ddb):
    Store(ddb, STAGE).acquire_lease("someone-else", now_ms(), 600_000)
    assert make(s3, ddb).run()["status"] == "skipped"


def test_a_failing_object_does_not_stop_the_batch_and_is_retried(s3, ddb):
    upload(s3, phone_sim_objects(ROOT))
    p = make(s3, ddb)
    bad = f"{ROOT}patrol/dt={DAY}/device={DEV}/clips/2026-10-01_14-03-40-500.json"
    original = p._get

    def flaky(key):
        if key == bad:
            raise ConnectionError("S3 hiccup")
        return original(key)

    p._get = flaky
    stats = p.run()
    assert (stats["status"], stats["failed"], stats["events_written"]) == ("partial", 1, 5)
    bad_lm = next(o["LastModified"] for o in s3.list_objects_v2(Bucket=BUCKET, Prefix=bad)["Contents"])
    assert stats["checkpoint_ms"] < bad_lm.timestamp() * 1000  # held back so the next run retries it
    retry = make(s3, ddb).run()
    assert (retry["status"], retry["events_written"], retry["events_unchanged"]) == ("ok", 1, 6)


def test_long_run_renews_its_lease_and_stops_if_it_is_lost(s3, ddb):
    upload(s3, phone_sim_objects(ROOT))
    t = [now_ms()]

    def ticking():  # every clock read advances 1 s; the lease lasts 3 s
        t[0] += 1000
        return t[0]

    assert make(s3, ddb, clock=ticking, lease_ms=3000).run()["status"] == "ok"
    p = make(s3, ddb, clock=ticking, lease_ms=3000)
    real, calls = p.store.acquire_lease, []
    p.store.acquire_lease = lambda *a: (calls.append(a) or len(calls) == 1) and real(*a)
    with pytest.raises(LeaseLost):
        p.run(REPROCESS)


def test_dry_run_writes_nothing(s3, ddb):
    upload(s3, phone_sim_objects(ROOT))
    stats = make(s3, ddb, dry_run=True).run()
    assert stats["events_selected"] == 7 and stats["store_writes"] == 0
    assert all(dump(ddb, t) == [] for t in ("events", "device_day", "devices", "quarantine"))
