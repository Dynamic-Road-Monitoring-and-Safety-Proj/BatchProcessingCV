"""
Continuous sensor log (csv/dt=D/device=ID/<D>.part-<offset>.csv) for one capture day.

- Reassembles the append-only parts (sorted by start byte, repeated headers dropped)
  and checks that the offsets are contiguous.
- Reads the three CSV generations seen in S3:
    Time,SensorType,Value1..3,Latitude,Longitude,Speed,Pothole
    ... + BatteryTempC,ThermalStatus
    ... + TimestampMs           (current app)
  Rows without TimestampMs get their epoch time from the capture day + Time (IST).
- Day statistics (distance, active time, GPS coverage, Pothole=1 rate, thermal).
- Road coverage: ride quality per H3 hexagon for every road driven, using the
  same roughness / spike / jerk / comfort formulas as SensorAnalyzer.
- Sensor evidence around an event (+-2 s) and a GPS fix for events without one.
"""

import math
import os
import sys
from pathlib import Path as _Path
from typing import Dict, Any, List, Optional, Tuple

import h3
import numpy as np
import pandas as pd

_project_root = str(_Path(__file__).parent.parent.parent.resolve())
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from src.processing.sensor_analyzer import SensorAnalyzer
from src.utils.logger import get_logger

logger = get_logger(__name__)

IST_OFFSET_MS = int(5.5 * 3600 * 1000)

# Accelerometer rows are averaged into 100 ms buckets before computing ride metrics,
# so phones logging at 20 Hz and at 200 Hz give comparable roughness values.
RESAMPLE_MS = 100
# A hexagon needs at least this many 100 ms buckets (2 s of driving) to be scored.
MIN_BUCKETS_PER_HEX = 20
# Only score road while moving; idling at a signal says nothing about the surface.
MIN_SPEED_MPS = 1.5
# Ignore GPS jumps faster than this when summing distance.
MAX_PLAUSIBLE_SPEED_MPS = 45.0


def _haversine_m(lat1, lon1, lat2, lon2):
    r = 6371000.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi = p2 - p1
    dl = np.radians(lon2) - np.radians(lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(a))


def _f(v, default=0.0) -> float:
    try:
        v = float(v)
    except (TypeError, ValueError):
        return default
    return default if (math.isnan(v) or math.isinf(v)) else v


def assemble_parts(part_paths: List[Tuple[int, str]], out_path: str) -> Dict[str, Any]:
    """
    Concatenate downloaded CSV parts into one day file.

    Args:
        part_paths: (start byte, local path) per part
        out_path: Where to write the reassembled day

    Returns:
        {'parts': n, 'bytes': size, 'gaps': [{'expected': o, 'found': o}], 'contiguous': bool}
    """
    parts = sorted(part_paths, key=lambda p: p[0])
    gaps = []
    header: Optional[bytes] = None
    expected = 0
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, 'wb') as out:
        for offset, path in parts:
            with open(path, 'rb') as f:
                data = f.read()
            first_nl = data.find(b'\n')
            first_line = data[:first_nl + 1] if first_nl >= 0 else data
            if header is None:
                header = first_line
            consumed = len(data)
            if offset > 0 and first_line.strip() == header.strip():
                # Every later part re-sends the header; it was not part of the phone's file.
                data = data[len(first_line):]
                consumed = len(data)
            if offset != expected:
                gaps.append({'expected': expected, 'found': offset})
            expected = offset + consumed
            if data and not data.endswith(b'\n'):
                data += b'\n'
            out.write(data)
    return {
        'parts': len(parts),
        'bytes': os.path.getsize(out_path),
        'gaps': gaps,
        'contiguous': not gaps,
    }


def load_day(csv_path: str, dt: str) -> pd.DataFrame:
    """
    Read a reassembled day into one frame with columns:
    t_ms, sensor ('A'/'G'), x, y, z, lat, lon, speed, pothole, batt, thermal.

    lat/lon stay NaN where the phone had no fix (no interpolation), so callers can
    tell real fixes from gaps.
    """
    df = pd.read_csv(csv_path, dtype=str, on_bad_lines='skip', keep_default_na=False)
    df.columns = [c.strip() for c in df.columns]
    if 'SensorType' not in df.columns or 'Time' not in df.columns:
        raise ValueError(f"unexpected CSV header: {list(df.columns)[:6]}")
    df = df[df['SensorType'] != 'SensorType']  # stray header lines

    out = pd.DataFrame(index=df.index)
    st = df['SensorType'].str.lower()
    out['sensor'] = np.where(st.str.startswith('accel'), 'A', np.where(st.str.startswith('gyro'), 'G', ''))
    for src, dst in (('Value1', 'x'), ('Value2', 'y'), ('Value3', 'z')):
        out[dst] = pd.to_numeric(df[src], errors='coerce')
    out['lat'] = pd.to_numeric(df.get('Latitude'), errors='coerce') if 'Latitude' in df else np.nan
    out['lon'] = pd.to_numeric(df.get('Longitude'), errors='coerce') if 'Longitude' in df else np.nan
    out['speed'] = pd.to_numeric(df.get('Speed'), errors='coerce') if 'Speed' in df else np.nan
    out['pothole'] = pd.to_numeric(df.get('Pothole'), errors='coerce').fillna(0).astype(int) if 'Pothole' in df else 0
    out['batt'] = pd.to_numeric(df['BatteryTempC'], errors='coerce') if 'BatteryTempC' in df else np.nan
    out['thermal'] = df['ThermalStatus'].str.strip() if 'ThermalStatus' in df else ''

    t_ms = pd.to_numeric(df['TimestampMs'], errors='coerce') if 'TimestampMs' in df else pd.Series(np.nan, index=df.index)
    missing = t_ms.isna()
    if missing.any():
        # Older rows: capture day + IST wall clock -> UTC epoch ms
        local = pd.to_datetime(dt + ' ' + df.loc[missing, 'Time'].str.strip(), format='%Y-%m-%d %H:%M:%S.%f', errors='coerce')
        ok = local.notna()
        epoch_ms = (local[ok] - pd.Timestamp('1970-01-01')) // pd.Timedelta(milliseconds=1) - IST_OFFSET_MS
        t_ms.loc[ok[ok].index] = epoch_ms.astype('float64')
    out['t_ms'] = t_ms

    bad_gps = (out['lat'] == 0) & (out['lon'] == 0)
    out.loc[bad_gps, ['lat', 'lon']] = np.nan

    out = out[(out['sensor'] != '') & out['t_ms'].notna()].copy()
    out['t_ms'] = out['t_ms'].astype('int64')
    out = out.sort_values('t_ms', kind='stable').reset_index(drop=True)
    logger.info(f"Loaded sensor day {dt}: {len(out)} rows")
    return out


def _gps_fixes(df: pd.DataFrame) -> pd.DataFrame:
    """
    One row per distinct GPS fix (the log repeats the latest fix on every sensor row),
    with 'speed' in m/s. Older logs leave Speed at 0, so where the phone reported no
    speed it is derived from the distance to the previous fix.
    """
    fixes = df.loc[df['lat'].notna() & df['lon'].notna(), ['t_ms', 'lat', 'lon', 'speed']]
    changed = (fixes['lat'].diff() != 0) | (fixes['lon'].diff() != 0)
    fixes = fixes[changed].reset_index(drop=True)
    if len(fixes) > 1:
        d = _haversine_m(fixes['lat'].values[:-1], fixes['lon'].values[:-1], fixes['lat'].values[1:], fixes['lon'].values[1:])
        dt_s = np.diff(fixes['t_ms'].values) / 1000.0
        derived = np.where((dt_s > 0) & (dt_s <= 30), d / np.maximum(dt_s, 0.001), np.nan)
        derived = np.concatenate([[np.nan], derived])
        derived = np.where(derived <= MAX_PLAUSIBLE_SPEED_MPS, derived, np.nan)
        reported = fixes['speed'].values
        fixes['speed'] = np.where(np.nan_to_num(reported) > 0, reported, derived)
    return fixes


def _accel_buckets(df: pd.DataFrame) -> pd.DataFrame:
    acc = df.loc[df['sensor'] == 'A', ['t_ms', 'x', 'y', 'z', 'pothole']].dropna(subset=['x', 'y', 'z'])
    if acc.empty:
        return acc
    acc = acc.assign(bucket=acc['t_ms'] // RESAMPLE_MS)
    b = acc.groupby('bucket').agg(x=('x', 'mean'), y=('y', 'mean'), z=('z', 'mean'), pothole=('pothole', 'max'))
    b['t_ms'] = b.index * RESAMPLE_MS
    return b.reset_index(drop=True)


def _legacy_frame(buckets: pd.DataFrame) -> pd.DataFrame:
    """Shape expected by SensorAnalyzer.calculate_*: accelerometer_* + timestamp."""
    return pd.DataFrame({
        'accelerometer_x': buckets['x'].values,
        'accelerometer_y': buckets['y'].values,
        'accelerometer_z': buckets['z'].values,
        'timestamp': pd.to_datetime(buckets['t_ms'].values, unit='ms'),
    })


def ride_metrics(analyzer: SensorAnalyzer, buckets: pd.DataFrame) -> Dict[str, float]:
    """Roughness / spike / displacement / jerk / comfort via the legacy SensorAnalyzer formulas."""
    frame = _legacy_frame(buckets)
    m = {
        'roughness_index': analyzer.calculate_roughness_index(frame),
        'spike_index': analyzer.calculate_spike_index(frame),
        'vertical_displacement': analyzer.calculate_vertical_displacement(frame),
        'jerk_magnitude': analyzer.calculate_jerk_magnitude(frame),
    }
    m['ride_comfort_score'] = analyzer.calculate_ride_comfort_score(m)
    return m


def day_stats(df: pd.DataFrame) -> Dict[str, Any]:
    """Summary numbers for one device-day of sensor log."""
    if df.empty:
        return {'rows': 0}
    acc = df['sensor'] == 'A'
    gyro = df['sensor'] == 'G'
    span_s = max((df['t_ms'].iloc[-1] - df['t_ms'].iloc[0]) / 1000.0, 0.0)
    active_minutes = int((df['t_ms'] // 60000).nunique())

    fixes = _gps_fixes(df)
    distance_m = 0.0
    if len(fixes) > 1:
        d = _haversine_m(fixes['lat'].values[:-1], fixes['lon'].values[:-1], fixes['lat'].values[1:], fixes['lon'].values[1:])
        dt_s = np.maximum(np.diff(fixes['t_ms'].values) / 1000.0, 0.001)
        distance_m = float(d[(d / dt_s) <= MAX_PLAUSIBLE_SPEED_MPS].sum())
    distance_km = distance_m / 1000.0

    moving_fixes = fixes[fixes['speed'] >= MIN_SPEED_MPS]
    flags = int((df.loc[acc, 'pothole'] == 1).sum())
    batt = df['batt'].dropna()
    thermal = df.loc[df['thermal'] != '', 'thermal'].value_counts().to_dict()

    return {
        'rows': int(len(df)),
        'accel_rows': int(acc.sum()),
        'gyro_rows': int(gyro.sum()),
        'first_ms': int(df['t_ms'].iloc[0]),
        'last_ms': int(df['t_ms'].iloc[-1]),
        'span_minutes': round(float(span_s) / 60.0, 1),
        'active_minutes': active_minutes,
        'sample_rate_hz': round(len(df) / float(span_s), 1) if span_s > 0 else 0.0,
        'gps_coverage_pct': round(100.0 * float(df['lat'].notna().mean()), 1),
        'gps_fixes': int(len(fixes)),
        'distance_km': round(distance_km, 2),
        'moving_minutes': int((moving_fixes['t_ms'] // 60000).nunique()),
        'speed_avg_kmh': round(_f(moving_fixes['speed'].mean()) * 3.6, 1),
        'speed_p95_kmh': round(_f(moving_fixes['speed'].quantile(0.95)) * 3.6, 1),
        'pothole_flag_rows': flags,
        'pothole_flag_pct': round(100.0 * flags / max(int(acc.sum()), 1), 2),
        'pothole_flags_per_km': round(flags / distance_km, 1) if distance_km >= 0.5 else None,
        'battery_temp_max_c': round(_f(batt.max()), 1) if not batt.empty else None,
        'battery_temp_avg_c': round(_f(batt.mean()), 1) if not batt.empty else None,
        'thermal_status_rows': {str(k): int(v) for k, v in thermal.items()},
    }


def road_coverage(analyzer: SensorAnalyzer, df: pd.DataFrame, resolution: int = 10) -> List[Dict[str, Any]]:
    """
    Ride quality per H3 hexagon along the day's GPS track.

    Returns one dict per hexagon with at least MIN_BUCKETS_PER_HEX moving samples.
    """
    fixes = _gps_fixes(df)
    buckets = _accel_buckets(df)
    if fixes.empty or buckets.empty:
        return []

    # Attach the latest fix within 3 s to every 100 ms accelerometer bucket.
    joined = pd.merge_asof(
        buckets.sort_values('t_ms'), fixes.sort_values('t_ms'),
        on='t_ms', direction='backward', tolerance=3000,
    ).dropna(subset=['lat', 'lon'])
    joined = joined[joined['speed'].fillna(0) >= MIN_SPEED_MPS]
    if joined.empty:
        return []

    joined['hex_id'] = [h3.latlng_to_cell(la, lo, resolution) for la, lo in zip(joined['lat'].values, joined['lon'].values)]
    out = []
    for hex_id, g in joined.groupby('hex_id', sort=False):
        if len(g) < MIN_BUCKETS_PER_HEX:
            continue
        m = ride_metrics(analyzer, g)
        lat, lon = h3.cell_to_latlng(hex_id)
        out.append({
            'hex_id': hex_id,
            'lat': lat,
            'lon': lon,
            'samples': int(len(g)),
            'seconds': round(len(g) * RESAMPLE_MS / 1000.0, 1),
            'pothole_flags': int(g['pothole'].sum()),
            'speed_avg_kmh': round(_f(g['speed'].mean()) * 3.6, 1),
            'first_ms': int(g['t_ms'].min()),
            'last_ms': int(g['t_ms'].max()),
            **{k: round(v, 6) for k, v in m.items()},
        })
    logger.info(f"Road coverage: {len(out)} hexagons from {len(joined)} moving samples")
    return out


def add_relative_bumpiness(hexes: List[Dict[str, Any]], min_hexes: int = 8) -> List[Dict[str, Any]]:
    """
    Set 'bumpiness' on each hexagon of ONE drive (device-day): its roughness divided by what this
    drive typically reads at the same speed (straight-line fit of roughness on speed over the day's
    hexagons). 1.0 = as bumpy as usual for this drive. Comparing within a drive cancels the phone
    mount, vehicle and sample rate, which shift raw roughness from day to day by up to 2x.
    """
    if not hexes:
        return hexes
    rough = np.array([float(h['roughness_index']) for h in hexes])
    speed = np.array([float(h['speed_avg_kmh']) for h in hexes])
    typical = np.full(len(hexes), float(np.median(rough)) or 1.0)
    if len(hexes) >= min_hexes and np.ptp(speed) > 5:
        # Fit, then refit without the clearly bumpy stretches so they do not raise "typical"
        use = np.ones(len(hexes), dtype=bool)
        for _ in range(2):
            slope, intercept = np.polyfit(speed[use], rough[use], 1)
            fitted = slope * speed + intercept
            use = rough <= 1.5 * np.maximum(fitted, 1e-6)
            if use.sum() < min_hexes:
                break
        if slope >= 0 and np.all(fitted > 0):
            typical = fitted
    for h, r, t in zip(hexes, rough, typical):
        h['bumpiness'] = round(float(r / t) if t > 0 else 1.0, 4)
    return hexes


def bumpiness_level(bumpiness: float, bumpier: float = 1.3, very_bumpy: float = 1.8) -> str:
    """normal / bumpier / very_bumpy compared with the same drive at the same speed."""
    if bumpiness > very_bumpy:
        return 'very_bumpy'
    if bumpiness > bumpier:
        return 'bumpier'
    return 'normal'


def event_window(analyzer: SensorAnalyzer, df: pd.DataFrame, t_ms: int, half_ms: int = 2000) -> Optional[Dict[str, Any]]:
    """Sensor evidence for rows with |t - t_ms| <= half_ms; None when the log has no rows there."""
    lo, hi = t_ms - half_ms, t_ms + half_ms
    i0, i1 = np.searchsorted(df['t_ms'].values, [lo, hi + 1])
    w = df.iloc[i0:i1]
    if len(w) < 4:
        return None
    acc = w[w['sensor'] == 'A'].dropna(subset=['x', 'y', 'z'])
    gyr = w[w['sensor'] == 'G'].dropna(subset=['x', 'y', 'z'])
    result: Dict[str, Any] = {
        'rows': int(len(w)),
        'pothole_flag_rows': int((acc['pothole'] == 1).sum()),
        'accel_peak': None, 'gyro_peak': None, 'gyro_rms': None,
    }
    if not acc.empty:
        mag = np.sqrt(acc['x'] ** 2 + acc['y'] ** 2 + acc['z'] ** 2)
        result['accel_peak'] = round(_f(mag.max()), 3)
        buckets = _accel_buckets(w)
        if len(buckets) >= 2:
            result.update({k: round(v, 6) for k, v in ride_metrics(analyzer, buckets).items()})
            result['sensor_averages'] = {
                'acc_x_avg': _f(acc['x'].mean()), 'acc_y_avg': _f(acc['y'].mean()), 'acc_z_avg': _f(acc['z'].mean()),
                'gyro_x_avg': _f(gyr['x'].mean()) if not gyr.empty else 0.0,
                'gyro_y_avg': _f(gyr['y'].mean()) if not gyr.empty else 0.0,
                'gyro_z_avg': _f(gyr['z'].mean()) if not gyr.empty else 0.0,
            }
    if not gyr.empty:
        gmag = np.sqrt(gyr['x'] ** 2 + gyr['y'] ** 2 + gyr['z'] ** 2)
        result['gyro_peak'] = round(_f(gmag.max()), 3)
        result['gyro_rms'] = round(_f(np.sqrt((gmag ** 2).mean())), 3)
    spd = w['speed'].dropna()
    result['speed_kmh'] = round(_f(spd.mean()) * 3.6, 1) if not spd.empty else None
    return result


def gps_at(df: pd.DataFrame, t_ms: int, tolerance_ms: int = 30000) -> Optional[Tuple[float, float]]:
    """Nearest real GPS fix to t_ms within tolerance, else None."""
    fixes = df.loc[df['lat'].notna() & df['lon'].notna(), ['t_ms', 'lat', 'lon']]
    if fixes.empty:
        return None
    idx = np.searchsorted(fixes['t_ms'].values, t_ms)
    best = None
    for j in (idx - 1, idx):
        if 0 <= j < len(fixes):
            d = abs(int(fixes['t_ms'].values[j]) - t_ms)
            if d <= tolerance_ms and (best is None or d < best[0]):
                best = (d, float(fixes['lat'].values[j]), float(fixes['lon'].values[j]))
    return (best[1], best[2]) if best else None
