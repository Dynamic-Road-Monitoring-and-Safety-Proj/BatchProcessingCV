import pytest

from patrol import issues as I
from patrol.csvday import SIGNAL_BINS, PartRef, iter_lines, process_csv_day
from patrol.tests.factory import CSV_HEADER, DAY, DEV, csv_parts, csv_rows, ms_of

PREFIX = f"csv/dt={DAY}/device={DEV}/"


def run(parts, events=(), chunk=None):
    """parts: [(start offset, bytes)] -> CsvDayResult, streaming each part in `chunk`-byte pieces."""
    refs = [PartRef(f"{PREFIX}{DAY}.part-{off:012d}.csv", off, len(data), f"etag-{off}", 1000 + off) for off, data in parts]
    blobs = {r.key: data for r, (_, data) in zip(refs, parts)}

    def open_part(key):
        data = blobs[key]
        size = chunk or len(data) or 1
        return [data[i:i + size] for i in range(0, len(data), size)]

    return process_csv_day(DEV, DAY, refs, open_part, list(events), PREFIX)


def sim_parts():
    return csv_parts(csv_rows(DAY, "14:03:00.000", "14:04:00.000", trig_hms="14:03:22.123"), [200, 450])


def codes(result):
    return sorted(i.code for _, i in result.issues)


def test_factory_offsets_match_the_e2e_run_in_s3():
    assert [off for off, _ in sim_parts()] == [0, 17709, 39709]


def test_phone_sim_day_matches_reference():
    events = [("clip_a", ms_of(DAY, "14:03:22.123")), ("clip_b", ms_of(DAY, "14:03:40.500")),
              ("clip_c", ms_of(DAY, "14:03:50.250")), ("det_d", ms_of(DAY, "14:03:41.000")),
              ("clip_midnight", ms_of(DAY, "23:59:59.900"))]
    r = run(sim_parts(), events)
    s = r.summary
    assert r.issues == []
    assert (s["csv_parts"], s["csv_rows"], s["csv_gaps"], s["csv_bad_rows"]) == (3, 600, [], 0)
    assert s["csv_rows_by_sensor"] == {"Accelerometer": 300, "Gyroscope": 300}
    assert (s["csv_first_ms"], s["csv_last_ms"]) == (ms_of(DAY, "14:03:00.000"), ms_of(DAY, "14:03:59.800"))
    assert (s["pothole_flag_rows"], s["gps_rows"], s["gps_coverage_pct"], s["distance_km"]) == (10, 600, 100.0, 0.0)
    assert (s["active_minutes"], s["active_hours"], s["battery_temp_max_c"]) == (1, [14], 31.0)
    assert s["csv_last_upload_ms"] == 1000 + 39709
    # same numbers as process_s3.py on _pipeline_test/e2e-1790862971/
    rows = {sk: ev["rows"] for sk, ev in r.evidence.items()}
    assert rows == {"clip_a": 40, "clip_b": 40, "clip_c": 40, "det_d": 42, "clip_midnight": 0}
    a = r.evidence["clip_a"]
    assert (a["pothole_rows"], a["gyro_rows"], a["accel_rows"]) == (10, 20, 20)
    assert a["gyro_peak"] == pytest.approx(9.8026, abs=1e-4) and a["accel_dev_peak"] == pytest.approx(0.0041, abs=1e-4)
    assert (a["csv_lat"], a["csv_lon"]) == (12.9716, 77.5946) and a["csv_fix_dt_ms"] <= 100
    assert len(a["signal"]["gyro"]) == SIGNAL_BINS and a["signal"]["step_ms"] == 100
    assert "signal" not in r.evidence["clip_midnight"]


def test_streaming_in_tiny_chunks_gives_identical_results():
    events = [("e", ms_of(DAY, "14:03:22.123"))]
    assert run(sim_parts(), events, chunk=7).__dict__ == run(sim_parts(), events).__dict__


def test_missing_middle_part_is_a_gap():
    p0, _, p2 = sim_parts()
    r = run([p0, p2])
    assert codes(r) == [I.CSV_GAP]
    assert r.summary["csv_gaps"] == ["bytes 17709-39709 missing before 2026-10-01.part-000000039709.csv"]
    assert r.summary["csv_rows"] == 350


def test_missing_first_part_is_a_gap():
    _, p1, p2 = sim_parts()
    r = run([p1, p2])
    assert r.summary["csv_gaps"] == ["first part starts at byte 17709, bytes 0-17709 missing"]


def test_overlapping_parts():
    p0, p1, _ = sim_parts()
    r = run([p0, (p1[0] - 100, p1[1])])
    assert codes(r) == [I.CSV_OVERLAP]


def test_parts_may_arrive_in_any_order():
    parts = sim_parts()
    assert run(parts[::-1]).summary == run(parts).summary


def test_crlf_line_endings_keep_offsets_contiguous():
    rows = [r.replace("\n", "\r\n") for r in csv_rows(DAY, "14:03:00.000", "14:03:10.000")]
    r = run(csv_parts(rows, [20, 60], header=CSV_HEADER.replace("\n", "\r\n")))
    assert r.issues == [] and r.summary["csv_rows"] == 100


def test_rows_from_before_the_app_added_timestampms_fall_back_to_time():
    old = csv_rows(DAY, "14:03:00.000", "14:03:10.000", with_ts=False)
    new = csv_rows(DAY, "14:03:10.000", "14:03:20.000")
    r = run(csv_parts(old + new, [50]), [("e", ms_of(DAY, "14:03:09.000"))])
    assert r.issues == []
    assert (r.summary["csv_rows"], r.summary["csv_rows_time_fallback"]) == (200, 100)
    assert r.summary["csv_first_ms"] == ms_of(DAY, "14:03:00.000")
    assert r.evidence["e"]["rows"] == 42  # the window spans old and new rows


def test_old_header_without_timestampms_and_header_change_between_parts():
    old_header = "Time,SensorType,Value1,Value2,Value3,Latitude,Longitude,Speed,Pothole\n"
    old_rows = [",".join(r.split(",")[:9]) + "\n" for r in csv_rows(DAY, "09:00:00.000", "09:00:10.000")]
    part0 = (old_header + "".join(old_rows)).encode()
    part1 = CSV_HEADER.encode() + "".join(csv_rows(DAY, "09:00:10.000", "09:00:20.000")).encode()
    r = run([(0, part0), (len(part0), part1)])
    assert codes(r) == [I.CSV_HEADER_CHANGED]
    assert (r.summary["csv_rows"], r.summary["csv_rows_time_fallback"], r.summary["csv_gaps"]) == (200, 100, [])


def test_unsupported_format_is_an_error():
    data = b"timestamp,lat,lon,velocity,accelerometer_x\n2026-10-01 10:00:00,12.9,77.5,3.0,0.1\n"
    r = run([(0, data)])
    assert codes(r) == [I.CSV_UNSUPPORTED_FORMAT] and r.summary["csv_rows"] == 0
    assert r.issues[0][1].severity == I.ERROR


def test_bad_rows_and_repeated_headers():
    rows = csv_rows(DAY, "14:03:00.000", "14:03:01.000")
    far_future = rows[0].rsplit(",", 1)[0] + ",1900000000000\n"
    noise = ["garbage\n", "xx:yy,Gyroscope,1,2,3,,,0,0,,COOL,\n", far_future, CSV_HEADER]
    r = run([(0, (CSV_HEADER + "".join(rows[:4] + noise + rows[4:])).encode())])
    assert codes(r) == [I.CSV_BAD_ROWS]
    assert (r.summary["csv_rows"], r.summary["csv_bad_rows"]) == (10, 3)


def test_gps_coverage_and_distance():
    base = ms_of(DAY, "10:00:00.000")
    lines = []
    for i in range(12):
        t = base + i * 1000
        lat = 12.9 + 0.0001 * min(i, 10)  # ~11 m/s (40 km/h) for 10 s, then parked
        lines.append(f"10:00:{i:02d}.000,Accelerometer,0,0,9.8,{lat:.6f},77.500000,0,0,30,COOL,{t}\n")
    lines.append(f"10:00:12.000,Accelerometer,0,0,9.8,13.900000,77.500000,0,0,30,COOL,{base + 12000}\n")  # 111 km jump
    lines.append(f"10:00:13.000,Accelerometer,0,0,9.8,,,0,0,30,COOL,{base + 13000}\n")  # no fix yet / lost
    lines.append(f"10:00:14.000,Accelerometer,0,0,9.8,0.0,0.0,0,0,30,COOL,{base + 14000}\n")  # 0,0 is not a fix
    r = run([(0, (CSV_HEADER + "".join(lines)).encode())])
    s = r.summary
    assert s["distance_km"] == pytest.approx(0.111, abs=0.001)  # the 111 km jump is ignored
    assert (s["csv_rows"], s["gps_rows"], s["gps_coverage_pct"]) == (15, 13, 86.7)


def test_iter_lines_keeps_terminators_across_chunk_boundaries():
    data = b"a,b\r\nccc\n\nlast"
    assert list(iter_lines([data[i:i + 1] for i in range(len(data))])) == [b"a,b\r\n", b"ccc\n", b"\n", b"last"]


def test_empty_part():
    r = run([(0, b"")])
    assert r.summary["csv_rows"] == 0 and r.summary["csv_header"] is None
