from patrol.timeutil import clock_to_ms, day_start_ms, ist_clock, ist_date, ist_hour, utc_iso


def test_real_csv_row_time_matches_timestamp_ms():
    # Real sample row: Time=19:33:11.764 (IST) and TimestampMs=1790863391764 on dt=2026-10-01
    assert clock_to_ms(day_start_ms("2026-10-01"), "19:33:11.764") == 1790863391764


def test_real_sidecar_instant():
    ms = 1790863775179  # timestamp_iso 2026-10-01T19:39:35.179+05:30
    assert (ist_date(ms), ist_clock(ms), ist_hour(ms)) == ("2026-10-01", "19:39:35.179", 19)
    assert utc_iso(ms) == "2026-10-01T14:09:35.179Z"


def test_ist_midnight_boundary():
    start = day_start_ms("2026-10-02")
    assert utc_iso(start) == "2026-10-01T18:30:00.000Z"
    assert ist_date(start - 100) == "2026-10-01"  # 23:59:59.900 IST
    assert ist_date(start + 100) == "2026-10-02"  # 00:00:00.100 IST


def test_clock_variants():
    base = day_start_ms("2026-10-01")
    assert clock_to_ms(base, "00:00:00") == base
    assert clock_to_ms(base, "1:02:03.5") == base + 3723500
    assert clock_to_ms(base, "23:59:59:999") == base + 86_399_999
    for bad in ("", "24:00:00.000", "12:60:00", "noon", "12:00"):
        assert clock_to_ms(base, bad) is None
