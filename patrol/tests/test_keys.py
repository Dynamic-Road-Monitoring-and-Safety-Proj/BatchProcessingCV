import pytest

from patrol.keys import CLIP, CSV, DETECTION, csv_day_prefix, media_key, parse_key, sidecar_key

DEV = "8431fdf30b7f4b31b6a6185ceb452736"


def test_clip_media_and_sidecar():
    p = parse_key(f"patrol/dt=2026-10-01/device={DEV}/clips/2026-10-01_19-39-35-179.json")
    assert (p.kind, p.dt, p.device, p.stem, p.ext) == (CLIP, "2026-10-01", DEV, "2026-10-01_19-39-35-179", "json")
    assert p.is_sidecar
    m = parse_key(f"patrol/dt=2026-10-01/device={DEV}/clips/2026-10-01_19-39-35-179.mp4")
    assert m.kind == CLIP and not m.is_sidecar


def test_detection():
    p = parse_key(f"patrol/dt=2026-10-01/device={DEV}/detections/14-18-45-989.jpg")
    assert (p.kind, p.stem, p.ext) == (DETECTION, "14-18-45-989", "jpg")


def test_csv_part():
    p = parse_key(f"csv/dt=2026-10-01/device={DEV}/2026-10-01.part-000000104783.csv")
    assert (p.kind, p.offset, p.dt) == (CSV, 104783, "2026-10-01")


def test_misfiled_clip_still_parses_so_validation_can_report_it():
    p = parse_key(f"patrol/dt=2026-10-01/device={DEV}/clips/2026-09-30_10-00-00-000.json")
    assert p.dt == "2026-10-01" and p.stem.startswith("2026-09-30")


def test_root_prefix():
    key = f"_pipeline_test/e2e-1/patrol/dt=2026-10-01/device={DEV}/detections/14-03-41-000.json"
    assert parse_key(key, root="_pipeline_test/e2e-1/").kind == DETECTION
    # a production run (empty root) never treats test data as real data
    assert parse_key(key) is None


@pytest.mark.parametrize(
    "key",
    [
        "csv/01-10-2026/abcd1234/2026-10-01.csv",  # legacy layout
        f"videos/dt=2026-10-01/device={DEV}/a.mp4",  # Auto mode, out of scope
        f"cv/csv/dt=2026-10-01/device={DEV}/2026-10-01.part-000000000000.csv",
        f"manual/dt=2026-10-01/device={DEV}/ride=1/track.csv",
        f"patrol/dt=2026-10-01/device={DEV.upper()}/detections/14-18-45-989.json",
        f"patrol/dt=2026-10-01/device={DEV[:-1]}/detections/14-18-45-989.json",
        "patrol/dt=2026-10-01/device=testdevice0000000000000000000000/clips/14-30-00-000.json",
        f"patrol/dt=2026-13-01/device={DEV}/detections/14-18-45-989.json",  # impossible date
        f"csv/dt=2026-10-01/device={DEV}/2026-10-02.part-000000000000.csv",  # file day != dt
        f"csv/dt=2026-10-01/device={DEV}/2026-10-01.part-00000000000.csv",  # 11-digit offset
        f"patrol/dt=2026-10-01/device={DEV}/clips/sub/2026-10-01_19-39-35-179.json",
        f"patrol/dt=2026-10-01/device={DEV}/clips/14-30-00-000.json",  # clip without date
        f"patrol/dt=2026-10-01/device={DEV}/clips/2026-10-01_19-39-35-179.jpg",
        f"patrol/dt=2026-10-01/device={DEV}/detections/14-18-45-989.mp4",
        f"patrol/dt=2026-10-01/device={DEV}/clips/md5test.txt",
    ],
)
def test_out_of_scope_or_malformed(key):
    assert parse_key(key) is None


def test_key_builders_roundtrip():
    root = "_pipeline_test/x/"
    sk = sidecar_key(root, CLIP, "2026-10-01", DEV, "2026-10-01_19-39-35-179")
    mk = media_key(root, DETECTION, "2026-10-01", DEV, "14-18-45-989")
    assert parse_key(sk, root).ext == "json"
    assert parse_key(mk, root).ext == "jpg"
    assert csv_day_prefix(root, "2026-10-01", DEV) == f"{root}csv/dt=2026-10-01/device={DEV}/"
