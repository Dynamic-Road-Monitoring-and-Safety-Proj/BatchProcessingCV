import json
from urllib.parse import parse_qs, unquote, urlparse

import pytest

from patrol.api.handler import MEDIA_TTL_S, Api
from patrol.pipeline import Config, Pipeline
from patrol.store import Store
from patrol.tests.conftest import BUCKET, STAGE
from patrol.tests.factory import DAY, DEV, clip_sidecar, phone_sim_objects

ROOT = "_pipeline_test/api/"


@pytest.fixture
def api(s3, ddb):
    objs = phone_sim_objects(ROOT)
    stem, meta = clip_sidecar(DAY, "15:00:00.000", ["voice"])  # its media never arrives
    objs[f"{ROOT}patrol/dt={DAY}/device={DEV}/clips/{stem}.json"] = json.dumps(meta).encode()
    for key, body in objs.items():
        s3.put_object(Bucket=BUCKET, Key=key, Body=body)
    Pipeline(s3, Store(ddb, STAGE), Config(stage=STAGE, bucket=BUCKET, root=ROOT)).run()
    return Api(ddb, s3, STAGE, BUCKET)


def get(api, method="GET", **params):
    r = api.handle({"requestContext": {"http": {"method": method}}, "queryStringParameters": params})
    return r["statusCode"], json.loads(r["body"]), r["headers"]


def all_events(api, **params):
    out, cursor = [], None
    while True:
        code, body, _ = get(api, type="events", dt=DAY, **params, **({"cursor": cursor} if cursor else {}))
        assert code == 200
        out += body["events"]
        cursor = body["cursor"]
        if not cursor:
            return out


def test_devices_and_health(api):
    code, body, headers = get(api, type="devices")
    assert code == 200 and headers["Cache-Control"] == "max-age=30"
    (device,) = body["devices"]
    assert (device["device"], device["events_total"], device["csv_rows_total"]) == (DEV, 7, 600)
    code, body, _ = get(api, type="health")
    assert code == 200 and body["stage"] == STAGE and set(body["last_run"]) >= {"last_run_status", "last_run_finished_ms"}
    assert body["running"] is False and body["last_trigger_ms"] is None  # the run released its lease


def test_overview_totals_per_day(api):
    code, body, _ = get(api, type="overview", **{"from": "2026-09-30", "to": "2026-10-02"})
    assert code == 200
    days = {d["dt"]: d for d in body["days"]}
    assert set(days) == {"2026-10-01", "2026-10-02"}
    d1 = days["2026-10-01"]
    assert (d1["devices_active"], d1["events_total"], d1["events_clip"], d1["events_detection"], d1["csv_rows"]) == (1, 6, 5, 1, 600)
    assert d1["by_source"] == {"sensor": 2, "voice": 3, "cv": 1}
    assert d1["media_missing"] == 1 and d1["events_by_hour"] == {"14": 4, "15": 1, "23": 1}
    rows = {r["dt"]: r for r in body["device_days"]}
    assert rows["2026-10-01"]["csv_complete"] is True  # IST day over, no gaps
    assert rows["2026-10-02"]["csv_complete"] is False  # no CSV at all


@pytest.mark.parametrize("params", [
    {"from": "2026-10-02", "to": "2026-10-01"},
    {"from": "2026-01-01", "to": "2026-10-01"},
    {"from": "2026-13-01", "to": "2026-10-01"},
    {"from": "yesterday", "to": "2026-10-01"},
    {"to": "2026-10-01"},
])
def test_overview_rejects_bad_ranges(api, params):
    assert get(api, type="overview", **params)[0] == 400


def test_events_list_filters_and_pagination(api):
    events = all_events(api)
    assert len(events) == 6 and [e["timestamp_ms"] for e in events] == sorted(e["timestamp_ms"] for e in events)
    assert all("signal" not in (e.get("sensor") or {}) for e in events)  # list view stays light
    assert len(all_events(api, limit="2")) == 6  # same events across pages
    assert [e["kind"] for e in all_events(api, kind="detection")] == ["detection"]
    assert all_events(api, device="f" * 32) == []


def test_event_detail_has_the_signal(api):
    clip = next(e for e in all_events(api) if e["ist_time"] == "14:03:22.123")
    code, body, _ = get(api, type="event", pk=clip["pk"], sk=clip["sk"])
    assert code == 200
    assert body["event"]["sensor"]["pothole_rows"] == 10 and len(body["event"]["sensor"]["signal"]["gyro"]) == 41


def test_media_links_only_for_stored_media(api):
    events = all_events(api)
    clip = next(e for e in events if e["ist_time"] == "14:03:22.123")
    code, body, headers = get(api, type="media", pk=clip["pk"], sk=clip["sk"])
    assert code == 200 and headers["Cache-Control"] == "no-store"
    url = urlparse(body["url"])
    assert unquote(url.path) == f"/{BUCKET}/{clip['s3_media_key']}"  # path-style: the bucket name has a dot
    assert parse_qs(url.query)["X-Amz-Expires"] == [str(MEDIA_TTL_S)]
    assert (body["content_type"], body["expires_in_s"]) == ("video/mp4", 600)
    det = next(e for e in events if e["kind"] == "detection")
    assert get(api, type="media", pk=det["pk"], sk=det["sk"])[1]["content_type"] == "image/jpeg"
    missing = next(e for e in events if e["media_status"] == "missing")
    assert get(api, type="media", pk=missing["pk"], sk=missing["sk"])[0] == 404


def test_quality(api):
    code, body, _ = get(api, type="quality")
    assert code == 200 and body["status"] == "open"
    assert body["by_reason"]["misfiled_partition"] == 1 and body["by_reason"]["media_missing"] == 1
    assert body["by_severity"]["error"] == 1
    assert get(api, type="quality", status="all")[1]["total"] >= body["total"]


@pytest.mark.parametrize("params,code", [
    ({"type": "nope"}, 400),
    ({}, 400),
    ({"type": "event", "pk": "x", "sk": "y"}, 400),
    ({"type": "event", "pk": f"{DEV}#{DAY}", "sk": "0000000000000#evt_1"}, 404),
    ({"type": "media", "pk": f"{DEV}#{DAY}", "sk": "1#../../etc"}, 400),
    ({"type": "events", "dt": DAY, "cursor": "not-a-cursor"}, 400),
    ({"type": "events", "dt": DAY, "limit": "abc"}, 400),
    ({"type": "events", "dt": DAY, "device": "ABC"}, 400),
    ({"type": "events", "dt": DAY, "kind": "video"}, 400),
    ({"type": "quality", "status": "everything"}, 400),
])
def test_bad_requests(api, params, code):
    assert get(api, **params)[0] == code


def test_only_get(api):
    assert get(api, method="POST", type="devices")[0] == 405
