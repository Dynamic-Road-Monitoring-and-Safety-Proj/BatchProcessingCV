"""Sensor CSV day: reassemble the append-only parts, aggregate the day, join rows to events.

A day arrives as <D>.part-<start byte>.csv objects; each part repeats the header. Parts are
streamed line by line (one day-file can be ~90 MB), so memory stays flat: only the aggregates
and the rows that fall inside an event's +/-2 s window are kept.
"""

import bisect
import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable, Iterable, Iterator, Optional

from . import issues as I
from .issues import ERROR, Issue
from .timeutil import DAY_MS, clock_to_ms, day_start_ms, ist_hour

JOIN_WINDOW_MS = 2000  # handoff: rows with |TimestampMs - event.timestamp_ms| <= 2000
SIGNAL_STEP_MS = 100
SIGNAL_BINS = 2 * JOIN_WINDOW_MS // SIGNAL_STEP_MS + 1
GRAVITY = 9.80665
MAX_PLAUSIBLE_SPEED_MPS = 60.0  # GPS jumps faster than this do not count towards distance
_EDGE_MS = 3_600_000  # rows more than 1 h outside their IST day are treated as bad


@dataclass(frozen=True)
class PartRef:
    key: str
    offset: int  # start byte in the phone's day file
    size: int
    etag: str
    last_modified_ms: int


@dataclass
class CsvDayResult:
    summary: dict  # device-day attributes owned by the CSV step
    evidence: dict  # event sort key -> sensor evidence
    issues: list  # [(s3 key or day prefix, Issue)]


def iter_lines(chunks: Iterable[bytes]) -> Iterator[bytes]:
    """Split a byte stream into lines, keeping each terminator (byte offsets depend on it)."""
    buf = b""
    for chunk in chunks:
        buf += chunk
        start = 0
        while True:
            nl = buf.find(b"\n", start)
            if nl < 0:
                break
            yield buf[start:nl + 1]
            start = nl + 1
        buf = buf[start:]
    if buf:
        yield buf


@dataclass(frozen=True)
class _Columns:
    sensor: int
    ts: Optional[int]
    time: Optional[int]
    values: tuple
    lat: Optional[int]
    lon: Optional[int]
    pothole: Optional[int]
    battery: Optional[int]


def _columns(header: str) -> Optional[_Columns]:
    """Map the header by name (Value1..ValueN varies by sensor set); None if not the sensor-CSV format."""
    idx = {name.strip(): i for i, name in enumerate(header.split(","))}
    if "SensorType" not in idx or ("TimestampMs" not in idx and "Time" not in idx):
        return None
    values = sorted((int(n[5:]), i) for n, i in idx.items() if n.startswith("Value") and n[5:].isdigit())
    return _Columns(
        sensor=idx["SensorType"],
        ts=idx.get("TimestampMs"),
        time=idx.get("Time"),
        values=tuple(i for _, i in values[:3]),
        lat=idx.get("Latitude"),
        lon=idx.get("Longitude"),
        pothole=idx.get("Pothole"),
        battery=idx.get("BatteryTempC"),
    )


def _float(fields: list, i: Optional[int]) -> Optional[float]:
    if i is None or i >= len(fields) or not fields[i]:
        return None
    try:
        v = float(fields[i])
    except ValueError:
        return None
    return v if math.isfinite(v) else None


def haversine_m(lat1, lon1, lat2, lon2) -> float:
    r = 6_371_000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


@dataclass
class _Window:
    sk: str
    center: int
    rows: int = 0
    gyro_rows: int = 0
    accel_rows: int = 0
    pothole_rows: int = 0
    gyro_sq_sum: float = 0.0
    gyro_peak: float = 0.0
    accel_dev_peak: float = 0.0
    gyro_bins: list = field(default_factory=lambda: [None] * SIGNAL_BINS)
    accel_bins: list = field(default_factory=lambda: [None] * SIGNAL_BINS)
    fix: Optional[tuple] = None  # (|dt| ms, lat, lon) of the closest GPS fix

    def evidence(self) -> dict:
        ev = {"window_ms": JOIN_WINDOW_MS, "rows": self.rows, "gyro_rows": self.gyro_rows,
              "accel_rows": self.accel_rows, "pothole_rows": self.pothole_rows}
        if self.gyro_rows:
            ev["gyro_rms"] = round(math.sqrt(self.gyro_sq_sum / self.gyro_rows), 4)
            ev["gyro_peak"] = round(self.gyro_peak, 4)
        if self.accel_rows:
            ev["accel_dev_peak"] = round(self.accel_dev_peak, 4)
        if self.rows:
            rnd = lambda xs: [None if x is None else round(x, 3) for x in xs]  # noqa: E731
            ev["signal"] = {"start_ms": -JOIN_WINDOW_MS, "step_ms": SIGNAL_STEP_MS,
                            "gyro": rnd(self.gyro_bins), "accel_dev": rnd(self.accel_bins)}
        if self.fix:
            ev["csv_fix_dt_ms"], ev["csv_lat"], ev["csv_lon"] = self.fix
        return ev


class _Day:
    """Running aggregates for one (device, dt) while its parts stream through."""

    def __init__(self, dt: str, events: list):
        self.day0 = day_start_ms(dt)
        self.rows = 0
        self.by_sensor = Counter()
        self.time_fallback = 0
        self.bad = 0
        self.first = self.last = None
        self.pothole = 0
        self.gps = 0
        self.distance = 0.0
        self.last_fix = None
        self.battery_max = None
        self.minutes = set()
        ordered = sorted(events, key=lambda e: e[1])
        self.windows = [_Window(sk, ms) for sk, ms in ordered]
        self.starts = [w.center - JOIN_WINDOW_MS for w in self.windows]
        self.ends = [w.center + JOIN_WINDOW_MS for w in self.windows]

    def add(self, line: str, c: _Columns) -> None:
        f = line.split(",")
        n = len(f)
        ts = None
        if c.ts is not None and c.ts < n and f[c.ts].isdigit():
            ts = int(f[c.ts])
        elif c.time is not None and c.time < n:
            # rows written before the app added TimestampMs: IST wall clock + partition day
            ts = clock_to_ms(self.day0, f[c.time])
            if ts is not None:
                self.time_fallback += 1
        if ts is None or not self.day0 - _EDGE_MS <= ts < self.day0 + DAY_MS + _EDGE_MS:
            self.bad += 1
            return

        sensor = f[c.sensor].strip() if c.sensor < n else ""
        self.rows += 1
        self.by_sensor[sensor or "unknown"] += 1
        self.first = ts if self.first is None else min(self.first, ts)
        self.last = ts if self.last is None else max(self.last, ts)
        self.minutes.add(ts // 60_000)
        pothole = c.pothole is not None and c.pothole < n and f[c.pothole].strip() == "1"
        self.pothole += pothole
        battery = _float(f, c.battery)
        if battery is not None:
            self.battery_max = battery if self.battery_max is None else max(self.battery_max, battery)

        lat, lon = _float(f, c.lat), _float(f, c.lon)
        fix = lat is not None and lon is not None and not (lat == 0 and lon == 0) and -90 <= lat <= 90 and -180 <= lon <= 180
        if fix:
            self.gps += 1
            # every row repeats the latest fix; distance only grows when the fix moves
            if self.last_fix and (lat, lon) != self.last_fix[:2]:
                d = haversine_m(self.last_fix[0], self.last_fix[1], lat, lon)
                elapsed = (ts - self.last_fix[2]) / 1000
                if elapsed > 0 and d / elapsed <= MAX_PLAUSIBLE_SPEED_MPS:
                    self.distance += d
            if not self.last_fix or (lat, lon) != self.last_fix[:2]:
                self.last_fix = (lat, lon, ts)

        if not self.windows:
            return
        lo, hi = bisect.bisect_left(self.ends, ts), bisect.bisect_right(self.starts, ts)
        if lo >= hi:
            return
        vals = [_float(f, i) for i in c.values]
        mag = math.sqrt(sum(v * v for v in vals)) if len(vals) == 3 and None not in vals else None
        for w in self.windows[lo:hi]:
            w.rows += 1
            w.pothole_rows += pothole
            b = round((ts - w.center + JOIN_WINDOW_MS) / SIGNAL_STEP_MS)
            if mag is not None and sensor == "Gyroscope":
                w.gyro_rows += 1
                w.gyro_sq_sum += mag * mag
                w.gyro_peak = max(w.gyro_peak, mag)
                w.gyro_bins[b] = mag if w.gyro_bins[b] is None else max(w.gyro_bins[b], mag)
            elif mag is not None and sensor == "Accelerometer":
                w.accel_rows += 1
                dev = abs(mag - GRAVITY)
                w.accel_dev_peak = max(w.accel_dev_peak, dev)
                w.accel_bins[b] = dev if w.accel_bins[b] is None else max(w.accel_bins[b], dev)
            if fix:
                gap = abs(ts - w.center)
                if w.fix is None or gap < w.fix[0]:
                    w.fix = (gap, lat, lon)


def process_csv_day(
    device: str,
    dt: str,
    parts: list,
    open_part: Callable[[str], Iterable[bytes]],
    events: list,
    day_prefix: str,
) -> CsvDayResult:
    """Rebuild one (device, dt) from its parts.

    `events` are (sort key, timestamp_ms) of the day's events to join; `open_part(key)` streams
    a part's bytes. Offsets follow process_s3.py: part N>0 carries one extra header copy, so the
    phone-file bytes it consumed are its size minus that header line.
    """
    day = _Day(dt, events)
    issues = []
    gaps, overlaps = [], []
    day_header = None
    expected = None
    for part in sorted(parts, key=lambda p: p.offset):
        lines = iter_lines(open_part(part.key))
        raw_header = next(lines, b"")
        header = raw_header.decode("utf-8", "replace").rstrip("\r\n")

        if expected is None:
            if part.offset != 0:
                gaps.append(f"first part starts at byte {part.offset}, bytes 0-{part.offset} missing")
        elif part.offset > expected:
            gaps.append(f"bytes {expected}-{part.offset} missing before {part.key.rsplit('/', 1)[-1]}")
        elif part.offset < expected:
            overlaps.append(f"{part.key.rsplit('/', 1)[-1]} starts at {part.offset}, previous part ended at {expected}")
        expected = part.offset + part.size - (len(raw_header) if part.offset > 0 else 0)

        if not header:
            continue
        if day_header is None:
            day_header = header
        elif header != day_header:
            issues.append((part.key, Issue(I.CSV_HEADER_CHANGED, f"header differs from the first part: {header[:120]}")))
        cols = _columns(header)
        if cols is None:
            issues.append((part.key, Issue(I.CSV_UNSUPPORTED_FORMAT, f"not the sensor CSV format: {header[:120]}", ERROR)))
            continue
        for raw in lines:
            line = raw.decode("utf-8", "replace").rstrip("\r\n")
            if line and line != header:  # repeated headers are dropped, as the handoff specifies
                day.add(line, cols)

    if gaps:
        issues.append((day_prefix, Issue(I.CSV_GAP, "; ".join(gaps))))
    if overlaps:
        issues.append((day_prefix, Issue(I.CSV_OVERLAP, "; ".join(overlaps))))
    if day.bad:
        issues.append((day_prefix, Issue(I.CSV_BAD_ROWS, f"{day.bad} row(s) without a usable timestamp skipped")))

    summary = {
        "csv_parts": len(parts),
        "csv_bytes": sum(p.size for p in parts),
        "csv_part_list": [{"offset": p.offset, "size": p.size, "etag": p.etag} for p in sorted(parts, key=lambda p: p.offset)],
        "csv_header": day_header,
        "csv_rows": day.rows,
        "csv_rows_by_sensor": dict(day.by_sensor),
        "csv_rows_time_fallback": day.time_fallback,
        "csv_bad_rows": day.bad,
        "csv_first_ms": day.first,
        "csv_last_ms": day.last,
        "csv_gaps": gaps,
        "csv_overlaps": overlaps,
        "csv_last_upload_ms": max((p.last_modified_ms for p in parts), default=None),
        "pothole_flag_rows": day.pothole,
        "gps_rows": day.gps,
        "gps_coverage_pct": round(100.0 * day.gps / day.rows, 1) if day.rows else 0.0,
        "distance_km": round(day.distance / 1000, 3),
        "active_minutes": len(day.minutes),
        "active_hours": sorted({ist_hour(m * 60_000) for m in day.minutes}),
        "battery_temp_max_c": day.battery_max,
    }
    evidence = {w.sk: w.evidence() for w in day.windows}
    return CsvDayResult(summary, evidence, issues)
