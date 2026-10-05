from decimal import Decimal

import pytest

from patrol.issues import ERROR, Issue
from patrol.store import Store, from_ddb, to_ddb
from patrol.tests.conftest import STAGE

OWNED = ["kind", "lat", "clip", "issues"]


def test_to_ddb_and_back():
    value = {"a": 1.5, "b": None, "c": [0.1, None, 2], "d": {"e": float("nan"), "f": True}, "g": "x"}
    stored = to_ddb(value)
    assert stored == {"a": Decimal("1.5"), "c": [Decimal("0.1"), None, 2], "d": {"f": True}, "g": "x"}
    assert from_ddb(stored) == {"a": 1.5, "c": [0.1, None, 2], "d": {"f": True}, "g": "x"}
    with pytest.raises(TypeError):
        to_ddb({1, 2})


def test_owned_attributes_are_rewritten_and_others_kept(ddb):
    store = Store(ddb, STAGE)
    key = {"pk": "dev#2026-10-01", "sk": "0001#evt"}
    store.put_event({**key, "kind": "clip", "lat": 12.5, "clip": {"frame_count": 30}}, OWNED)
    assert store.set_event_sensor(key["pk"], key["sk"], {"rows": 40})
    store.put_event({**key, "kind": "clip", "lat": None, "issues": ["media_missing"]}, OWNED)
    item = store.get_event(key["pk"], key["sk"])
    assert item == {**key, "kind": "clip", "issues": ["media_missing"], "sensor": {"rows": 40}}
    with pytest.raises(ValueError):
        store.put_event({**key, "surprise": 1}, OWNED)


def test_sensor_evidence_never_creates_an_event(ddb):
    store = Store(ddb, STAGE)
    assert store.set_event_sensor("dev#2026-10-01", "missing", {"rows": 1}) is False
    assert store.get_event("dev#2026-10-01", "missing") is None


def test_queries(ddb):
    store = Store(ddb, STAGE)
    for i, (dev, dt) in enumerate([("a", "2026-10-01"), ("a", "2026-10-01"), ("b", "2026-10-01"), ("a", "2026-10-02")]):
        store.put_event({"pk": f"{dev}#{dt}", "sk": f"{i:013d}#e{i}", "dt": dt, "timestamp_ms": i, "s3_json_key": f"k{i}"},
                        ["dt", "timestamp_ms", "s3_json_key"])
    assert len(store.day_events("a", "2026-10-01")) == 2
    assert [e["timestamp_ms"] for e in store.events_on("2026-10-01")] == [0, 1, 2]
    assert set(store.event_index()) == {"k0", "k1", "k2", "k3"}


def test_quarantine_lifecycle(ddb):
    store = Store(ddb, STAGE)
    issue = Issue("misfiled_partition", "IST 2026-09-30 but stored under dt=2026-10-01", ERROR)
    store.quarantine_issues("k.json", [issue], 1000, device="d", dt="2026-10-01", etag="e1")
    store.quarantine_issues("k.json", [issue], 2000, device="d", dt="2026-10-01", etag="e1")
    q = store.quarantine_items()["k.json"]
    assert (q["first_seen_ms"], q["last_seen_ms"], q["status"], q["severity"]) == (1000, 2000, "open", "error")
    assert q["reasons"] == ["misfiled_partition"]
    assert store.resolve_quarantine("k.json", 3000)
    q = store.quarantine_items()["k.json"]
    assert (q["status"], q["resolved_at_ms"], q["expires_at"]) == ("resolved", 3000, 3 + 30 * 86400)
    assert store.resolve_quarantine("k.json", 4000) is False  # already resolved
    assert store.resolve_quarantine("never-seen", 4000) is False
    store.quarantine_issues("k.json", [issue], 5000)  # problem is back: reopened, TTL cleared
    q = store.quarantine_items()["k.json"]
    assert (q["status"], q["first_seen_ms"], "expires_at" in q) == ("open", 1000, False)


def test_lease(ddb):
    store = Store(ddb, STAGE)
    assert store.acquire_lease("run-1", now_ms=1000, ttl_ms=500)
    assert not store.acquire_lease("run-2", now_ms=1200, ttl_ms=500)  # still held
    assert store.acquire_lease("run-1", now_ms=1300, ttl_ms=500)  # renewal
    assert store.acquire_lease("run-2", now_ms=2000, ttl_ms=500)  # expired: crashed run taken over
    store.release_lease("run-1")  # not the owner any more: no effect
    assert not store.acquire_lease("run-3", now_ms=2100, ttl_ms=500)
    store.release_lease("run-2")
    assert store.acquire_lease("run-3", now_ms=2100, ttl_ms=500)


def test_checkpoint(ddb):
    store = Store(ddb, STAGE)
    assert store.checkpoint_ms() == 0
    store.save_run({"checkpoint_ms": 1234, "last_run_status": "ok"})
    assert store.checkpoint_ms() == 1234


def test_dry_run_writes_nothing(ddb):
    store = Store(ddb, STAGE, dry_run=True)
    store.put_event({"pk": "a#2026-10-01", "sk": "1", "kind": "clip"}, OWNED)
    store.quarantine_issues("k", [Issue("x", "y")], 1)
    store.save_run({"checkpoint_ms": 5})
    assert store.acquire_lease("r", 1, 1)
    real = Store(ddb, STAGE)
    assert real.get_event("a#2026-10-01", "1") is None and real.quarantine_items() == {} and real.checkpoint_ms() == 0
    assert store.writes == 0
