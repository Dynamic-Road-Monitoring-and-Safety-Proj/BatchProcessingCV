"""
Sensor data analysis from CSV files.
Robust handling of missing/corrupt sensor data with nearest-neighbor interpolation.
"""

import sys
import pandas as pd
import numpy as np
from pathlib import Path as _Path
from typing import Dict, Any, Optional, List, Tuple
from datetime import datetime

_project_root = str(_Path(__file__).parent.parent.parent.resolve())
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from src.config.processing_config import ProcessingConfig
from src.utils.logger import get_logger

logger = get_logger(__name__)

# GPS bounding box for India (loose) — reject clearly impossible coordinates
_GPS_LAT_MIN, _GPS_LAT_MAX = -10.0, 40.0
_GPS_LON_MIN, _GPS_LON_MAX = 60.0, 100.0


def _safe_float(value, default: float = 0.0) -> float:
    """Convert value to float safely, returning default on NaN/Inf/error."""
    try:
        v = float(value)
        if np.isnan(v) or np.isinf(v):
            return default
        return v
    except (TypeError, ValueError):
        return default


class SensorAnalyzer:
    """Analyzes sensor data from CSV files with robust fault handling."""

    def __init__(self, config: ProcessingConfig):
        self.config = config
        self.spike_threshold = config.acceleration_spike_threshold

    # ------------------------------------------------------------------
    # CSV Loading
    # ------------------------------------------------------------------

    def load_csv(self, csv_path: str) -> Optional[pd.DataFrame]:
        """
        Load and validate CSV file.  Supports:
          1. Old format: timestamp, lat, lon, velocity, accelerometer_x/y/z, gyroscope_x/y/z
          2. New format: Time, SensorType, Value1/2/3, Latitude, Longitude, Speed

        Missing columns are synthesized with zeros where feasible so that downstream
        code always gets a consistent DataFrame.
        """
        try:
            # Try comma separator first (expected format), fall back to auto-detect
            try:
                df = pd.read_csv(
                    csv_path,
                    sep=',',
                    on_bad_lines='skip',
                    na_values=['', 'NA', 'N/A', 'null', 'NULL', 'None', 'nan', 'NaN'],
                )
            except Exception:
                df = pd.read_csv(
                    csv_path,
                    sep=None,
                    engine='python',
                    on_bad_lines='skip',
                    na_values=['', 'NA', 'N/A', 'null', 'NULL', 'None', 'nan', 'NaN'],
                )

            if df.empty:
                logger.warning(f"CSV is empty: {csv_path}")
                return None

            # --- Normalise column names (strip whitespace) ---
            df.columns = [c.strip() for c in df.columns]

            # Detect new-format CSV
            sensor_type_col = self._detect_sensor_type_column(df)
            time_col = self._find_column(df, ['Time', 'time', 'TIME'])

            if sensor_type_col and time_col:
                logger.info(f"New CSV format detected (sensor_type_col='{sensor_type_col}'), transforming")
                df = self._transform_new_format(df, sensor_type_col)
                if df is None or df.empty:
                    return None
            else:
                # Old format — try to map common column name variations
                df = self._normalise_old_format_columns(df)

            # --- Repair missing columns with zeros ---
            required_columns = [
                'timestamp', 'lat', 'lon', 'velocity',
                'accelerometer_x', 'accelerometer_y', 'accelerometer_z',
                'gyroscope_x', 'gyroscope_y', 'gyroscope_z',
            ]
            for col in required_columns:
                if col not in df.columns:
                    if col == 'timestamp':
                        # Can't synthesize a timestamp — if truly missing, bail
                        logger.error(f"CSV has no timestamp column: {csv_path}")
                        return None
                    logger.warning(f"Missing column '{col}' — filling with 0.0")
                    df[col] = 0.0

            # Convert timestamp to datetime — use format='mixed' to suppress
            # pandas UserWarning when timestamps lack a consistent format string
            try:
                df['timestamp'] = pd.to_datetime(df['timestamp'], format='mixed', errors='coerce')
            except TypeError:
                # Older pandas (< 2.0) doesn't support format='mixed'
                df['timestamp'] = pd.to_datetime(df['timestamp'], infer_datetime_format=True, errors='coerce')
            df = df.dropna(subset=['timestamp'])

            if df.empty:
                logger.warning(f"No valid timestamps in CSV: {csv_path}")
                return None

            # --- Compute data quality BEFORE interpolation fills all NaNs ---
            _sensor_cols = ['accelerometer_x', 'accelerometer_y', 'accelerometer_z',
                            'gyroscope_x', 'gyroscope_y', 'gyroscope_z', 'velocity']
            _total_cells = len(df) * len(_sensor_cols)
            _nan_cells = sum(df[c].isna().sum() for c in _sensor_cols if c in df.columns)
            _nan_ratio = _nan_cells / _total_cells if _total_cells > 0 else 1.0
            df.attrs['raw_nan_ratio'] = _nan_ratio

            # --- Interpolate sensor gaps ---
            df = self._interpolate_sensor_gaps(df)

            # --- Validate & clamp GPS ---
            df = self._validate_gps(df)

            logger.info(f"Loaded CSV: {len(df)} rows from {_Path(csv_path).name}")
            return df

        except Exception as e:
            logger.error(f"Failed to load CSV {csv_path}: {e}", exc_info=True)
            return None

    # ------------------------------------------------------------------
    # Column detection helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _detect_sensor_type_column(df: pd.DataFrame) -> Optional[str]:
        for candidate in ('SensorType', 'SensorTyp', 'sensortype', 'sensor_type'):
            if candidate in df.columns:
                return candidate
        # Case-insensitive fallback
        lower_map = {c.lower(): c for c in df.columns}
        for key in ('sensortype', 'sensortyp', 'sensor_type'):
            if key in lower_map:
                return lower_map[key]
        return None

    @staticmethod
    def _find_column(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
        for c in candidates:
            if c in df.columns:
                return c
        lower_map = {c.lower(): c for c in df.columns}
        for c in candidates:
            if c.lower() in lower_map:
                return lower_map[c.lower()]
        return None

    def _normalise_old_format_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Map common column-name variations in old-format CSVs to canonical names."""
        alias_map = {
            'timestamp': ['timestamp', 'Timestamp', 'time', 'Time', 'datetime', 'DateTime'],
            'lat': ['lat', 'Lat', 'latitude', 'Latitude', 'LAT'],
            'lon': ['lon', 'Lon', 'lng', 'Lng', 'longitude', 'Longitude', 'LON'],
            'velocity': ['velocity', 'Velocity', 'speed', 'Speed', 'SPEED'],
            'accelerometer_x': ['accelerometer_x', 'accel_x', 'acc_x', 'Accelerometer_x'],
            'accelerometer_y': ['accelerometer_y', 'accel_y', 'acc_y', 'Accelerometer_y'],
            'accelerometer_z': ['accelerometer_z', 'accel_z', 'acc_z', 'Accelerometer_z'],
            'gyroscope_x': ['gyroscope_x', 'gyro_x', 'Gyroscope_x'],
            'gyroscope_y': ['gyroscope_y', 'gyro_y', 'Gyroscope_y'],
            'gyroscope_z': ['gyroscope_z', 'gyro_z', 'Gyroscope_z'],
        }
        rename = {}
        existing_lower = {c.lower(): c for c in df.columns}
        for canonical, aliases in alias_map.items():
            if canonical in df.columns:
                continue
            for alias in aliases:
                if alias in df.columns:
                    rename[alias] = canonical
                    break
                if alias.lower() in existing_lower:
                    rename[existing_lower[alias.lower()]] = canonical
                    break
        if rename:
            df = df.rename(columns=rename)
        return df

    # ------------------------------------------------------------------
    # New-format CSV transform
    # ------------------------------------------------------------------

    def _transform_new_format(self, df: pd.DataFrame, sensor_type_col: str) -> Optional[pd.DataFrame]:
        """Transform SensorType-row CSV into canonical column format."""
        try:
            accel_mask = df[sensor_type_col].astype(str).str.lower().str.startswith('accelero')
            gyro_mask = df[sensor_type_col].astype(str).str.lower().str.startswith('gyro')

            accel_df = df[accel_mask].copy()
            gyro_df = df[gyro_mask].copy()

            if accel_df.empty and gyro_df.empty:
                logger.warning("No accelerometer or gyroscope rows in new-format CSV")
                return None

            # Rename value columns
            accel_df = accel_df.rename(columns={
                'Value1': 'accelerometer_x', 'Value2': 'accelerometer_y', 'Value3': 'accelerometer_z',
                'Latitude': 'lat', 'Longitude': 'lon', 'Speed': 'velocity',
            })
            gyro_df = gyro_df.rename(columns={
                'Value1': 'gyroscope_x', 'Value2': 'gyroscope_y', 'Value3': 'gyroscope_z',
            })

            # Find time column
            time_col = self._find_column(df, ['Time', 'time', 'TIME']) or 'Time'

            accel_cols = [c for c in [time_col, 'accelerometer_x', 'accelerometer_y', 'accelerometer_z',
                                      'lat', 'lon', 'velocity'] if c in accel_df.columns]
            # Include Pothole column if present
            pothole_col = self._find_column(accel_df, ['Pothole', 'pothole', 'Pothole_flag'])
            if pothole_col and pothole_col in accel_df.columns:
                accel_cols.append(pothole_col)

            gyro_cols = [c for c in [time_col, 'gyroscope_x', 'gyroscope_y', 'gyroscope_z']
                         if c in gyro_df.columns]

            merged_df = pd.merge(
                accel_df[accel_cols], gyro_df[gyro_cols],
                on=time_col, how='outer',
            )

            # Interpolate gaps from staggered sensor readings
            sensor_cols = ['accelerometer_x', 'accelerometer_y', 'accelerometer_z',
                           'gyroscope_x', 'gyroscope_y', 'gyroscope_z']
            for col in sensor_cols:
                if col in merged_df.columns:
                    merged_df[col] = pd.to_numeric(merged_df[col], errors='coerce')
                    merged_df[col] = merged_df[col].interpolate(method='nearest').ffill().bfill()

            for col in ['lat', 'lon', 'velocity']:
                if col in merged_df.columns:
                    merged_df[col] = pd.to_numeric(merged_df[col], errors='coerce')
                    merged_df[col] = merged_df[col].interpolate(method='linear').ffill().bfill()

            # Pothole flag
            if pothole_col and pothole_col in merged_df.columns:
                merged_df['Pothole_flag'] = pd.to_numeric(merged_df[pothole_col], errors='coerce').fillna(0)
            elif 'Pothole' in merged_df.columns:
                merged_df['Pothole_flag'] = pd.to_numeric(merged_df['Pothole'], errors='coerce').fillna(0)

            merged_df['timestamp'] = merged_df[time_col]
            merged_df = merged_df.drop_duplicates(subset=[time_col], keep='first')

            # Keep canonical columns
            final_cols = ['timestamp', 'lat', 'lon', 'velocity',
                          'accelerometer_x', 'accelerometer_y', 'accelerometer_z',
                          'gyroscope_x', 'gyroscope_y', 'gyroscope_z', 'Pothole_flag']
            final_cols = [c for c in final_cols if c in merged_df.columns]
            result_df = merged_df[final_cols].copy()

            logger.info(f"Transformed new-format CSV: {len(result_df)} rows")
            return result_df

        except Exception as e:
            logger.error(f"Error transforming new-format CSV: {e}", exc_info=True)
            return None

    # ------------------------------------------------------------------
    # Sensor gap interpolation
    # ------------------------------------------------------------------

    @staticmethod
    def _interpolate_sensor_gaps(df: pd.DataFrame) -> pd.DataFrame:
        """
        Fill gaps in sensor data using nearest-neighbor or linear interpolation.
        GPS columns use linear interpolation; IMU columns use nearest.
        Falls back to ffill/bfill if scipy-based interpolation fails.
        """
        imu_cols = ['accelerometer_x', 'accelerometer_y', 'accelerometer_z',
                     'gyroscope_x', 'gyroscope_y', 'gyroscope_z']
        gps_cols = ['lat', 'lon', 'velocity']

        # Save original index and reset to numeric RangeIndex so scipy interp works
        orig_index = df.index
        df = df.reset_index(drop=True)

        for col in imu_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')
                nan_before = df[col].isna().sum()
                if nan_before > 0:
                    try:
                        df[col] = df[col].interpolate(method='nearest').ffill().bfill()
                    except (TypeError, ValueError):
                        df[col] = df[col].ffill().bfill()
                    filled = nan_before - df[col].isna().sum()
                    if filled > 0:
                        logger.debug(f"Interpolated {filled}/{nan_before} gaps in {col}")

        for col in gps_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')
                nan_before = df[col].isna().sum()
                if nan_before > 0:
                    try:
                        df[col] = df[col].interpolate(method='linear').ffill().bfill()
                    except (TypeError, ValueError):
                        df[col] = df[col].ffill().bfill()
                    filled = nan_before - df[col].isna().sum()
                    if filled > 0:
                        logger.debug(f"Interpolated {filled}/{nan_before} gaps in {col}")

        df.index = orig_index
        return df

    # ------------------------------------------------------------------
    # GPS validation
    # ------------------------------------------------------------------

    @staticmethod
    def _validate_gps(df: pd.DataFrame) -> pd.DataFrame:
        """
        Mark clearly invalid GPS coordinates as NaN, then re-fill with nearest valid.
        Coordinates at exactly (0, 0) or outside a generous India bounding box are invalid.
        """
        if 'lat' not in df.columns or 'lon' not in df.columns:
            return df

        invalid_mask = (
            (df['lat'] == 0.0) & (df['lon'] == 0.0)
        ) | (
            (df['lat'] < _GPS_LAT_MIN) | (df['lat'] > _GPS_LAT_MAX) |
            (df['lon'] < _GPS_LON_MIN) | (df['lon'] > _GPS_LON_MAX)
        )

        invalid_count = invalid_mask.sum()
        if invalid_count > 0 and invalid_count < len(df):
            df.loc[invalid_mask, 'lat'] = np.nan
            df.loc[invalid_mask, 'lon'] = np.nan
            df['lat'] = df['lat'].interpolate(method='nearest').ffill().bfill()
            df['lon'] = df['lon'].interpolate(method='nearest').ffill().bfill()
            logger.info(f"Repaired {invalid_count} invalid GPS entries via nearest-neighbor")
        elif invalid_count == len(df):
            logger.warning("All GPS coordinates are invalid — location will be unavailable")

        return df

    # ------------------------------------------------------------------
    # Metric calculations (NaN-safe)
    # ------------------------------------------------------------------

    def calculate_roughness_index(self, df: pd.DataFrame) -> float:
        try:
            ax = df['accelerometer_x'].dropna().values
            ay = df['accelerometer_y'].dropna().values
            az = df['accelerometer_z'].dropna().values
            n = min(len(ax), len(ay), len(az))
            if n < 2:
                return 0.0
            acc_magnitude = np.sqrt(ax[:n]**2 + ay[:n]**2 + az[:n]**2)
            deltas = np.diff(acc_magnitude)
            # True RMS: sqrt(mean(deltas^2)), not sqrt(sum)/len which under-counts for long recordings
            return _safe_float(np.sqrt(np.mean(deltas**2)))
        except Exception:
            return 0.0

    def calculate_spike_index(self, df: pd.DataFrame) -> float:
        try:
            ax = df['accelerometer_x'].dropna().values
            ay = df['accelerometer_y'].dropna().values
            az = df['accelerometer_z'].dropna().values
            n = min(len(ax), len(ay), len(az))
            if n < 2:
                return 0.0
            acc_magnitude = np.sqrt(ax[:n]**2 + ay[:n]**2 + az[:n]**2)
            std_dev = np.std(acc_magnitude)
            mean_acc = np.mean(acc_magnitude)
            if std_dev == 0:
                return 0.0
            threshold = mean_acc + (self.spike_threshold * std_dev)
            spike_count = np.sum(acc_magnitude > threshold)
            return _safe_float(spike_count / len(acc_magnitude))
        except Exception:
            return 0.0

    def calculate_vertical_displacement(self, df: pd.DataFrame) -> float:
        try:
            acc_z = df['accelerometer_z'].dropna().values
            if len(acc_z) < 2:
                return 0.0
            if 'timestamp' in df.columns:
                time_diffs = df['timestamp'].diff().dt.total_seconds().dropna()
                dt = time_diffs.median()
                if pd.isna(dt) or dt <= 0:
                    dt = 0.1
            else:
                dt = 0.1
            # Remove gravity bias: subtract mean (≈9.81 m/s² when phone is upright)
            # so only road-induced vertical acceleration remains
            acc_z_debiased = acc_z - np.mean(acc_z)
            velocity_z = np.cumsum(acc_z_debiased) * dt
            displacement = np.cumsum(velocity_z) * dt
            # Use peak-to-peak displacement rather than endpoint (more robust to drift)
            return _safe_float(np.max(np.abs(displacement)))
        except Exception:
            return 0.0

    def calculate_jerk_magnitude(self, df: pd.DataFrame) -> float:
        try:
            ax = df['accelerometer_x'].dropna().values
            ay = df['accelerometer_y'].dropna().values
            az = df['accelerometer_z'].dropna().values
            n = min(len(ax), len(ay), len(az))
            if n < 2:
                return 0.0
            acc_magnitude = np.sqrt(ax[:n]**2 + ay[:n]**2 + az[:n]**2)
            jerk = np.abs(np.diff(acc_magnitude))
            return _safe_float(np.mean(jerk))
        except Exception:
            return 0.0

    def calculate_ride_comfort_score(self, sensor_metrics: Dict[str, float]) -> float:
        try:
            weights = self.config.ride_comfort_weights
            # Normalization divisors calibrated to realistic ranges after gravity removal:
            #  roughness_index (RMS of accel-magnitude deltas): typical 0.1-5.0
            #  spike_index: already 0-1 ratio
            #  vertical_displacement (gravity-removed peak): typical 0.001-0.5 m
            #  jerk_magnitude (mean abs diff of accel magnitude): typical 0.1-3.0
            roughness_norm = min(sensor_metrics.get('roughness_index', 0) / 5.0, 1.0)
            spike_norm = sensor_metrics.get('spike_index', 0)
            displacement_norm = min(sensor_metrics.get('vertical_displacement', 0) / 0.5, 1.0)
            jerk_norm = min(sensor_metrics.get('jerk_magnitude', 0) / 3.0, 1.0)
            discomfort = (
                weights['roughness_index'] * roughness_norm +
                weights['spike_index'] * spike_norm +
                weights['vertical_displacement'] * displacement_norm +
                weights['jerk_magnitude'] * jerk_norm
            )
            return max(0.0, min(100.0, (1.0 - discomfort) * 100))
        except Exception:
            return 50.0

    # ------------------------------------------------------------------
    # Main analysis entry point — NEVER returns None
    # ------------------------------------------------------------------

    def analyze_sensor_data(self, csv_path: str) -> Dict[str, Any]:
        """
        Perform complete sensor data analysis.

        Returns a metrics dict with safe defaults — **never** returns None.
        Downstream code can always rely on this returning usable data.
        """
        SAFE_DEFAULTS: Dict[str, Any] = {
            'sensor_averages': {
                'acc_x_avg': 0.0, 'acc_y_avg': 0.0, 'acc_z_avg': 0.0,
                'gyro_x_avg': 0.0, 'gyro_y_avg': 0.0, 'gyro_z_avg': 0.0,
            },
            'derived_metrics': {
                'roughness_index': 0.0, 'spike_index': 0.0,
                'vertical_displacement': 0.0, 'jerk_magnitude': 0.0,
                'ride_comfort_score': 50.0,
            },
            'velocity_avg': 0.0,
            'location': {'lat': 0.0, 'lon': 0.0},
            'sample_count': 0,
            'data_quality': 'none',
        }

        df = self.load_csv(csv_path)
        if df is None or df.empty:
            logger.warning(f"Could not load CSV — returning safe defaults for {_Path(csv_path).name}")
            return SAFE_DEFAULTS

        try:
            # Use pre-interpolation NaN ratio stored during load_csv
            nan_ratio = df.attrs.get('raw_nan_ratio', 0.0)
            data_quality = 'good' if nan_ratio < 0.1 else ('partial' if nan_ratio < 0.5 else 'none')

            # Calculate basic statistics (NaN-safe)
            acc_x_avg = _safe_float(df['accelerometer_x'].mean())
            acc_y_avg = _safe_float(df['accelerometer_y'].mean())
            acc_z_avg = _safe_float(df['accelerometer_z'].mean())
            gyro_x_avg = _safe_float(df['gyroscope_x'].mean())
            gyro_y_avg = _safe_float(df['gyroscope_y'].mean())
            gyro_z_avg = _safe_float(df['gyroscope_z'].mean())
            velocity_avg = _safe_float(df['velocity'].mean())

            # Heuristic: if median velocity < 1.5 the CSV likely stores m/s not km/h
            if velocity_avg > 0 and velocity_avg < 1.5:
                velocity_avg *= 3.6  # m/s → km/h
                logger.info(f"Velocity appears to be m/s (avg={velocity_avg/3.6:.2f}), converted to km/h ({velocity_avg:.2f})")

            # Derived metrics
            roughness_index = self.calculate_roughness_index(df)
            spike_index = self.calculate_spike_index(df)
            vertical_displacement = self.calculate_vertical_displacement(df)
            jerk_magnitude = self.calculate_jerk_magnitude(df)
            ride_comfort_score = self.calculate_ride_comfort_score({
                'roughness_index': roughness_index,
                'spike_index': spike_index,
                'vertical_displacement': vertical_displacement,
                'jerk_magnitude': jerk_magnitude,
            })

            # Location — use median of valid GPS
            lat = _safe_float(df['lat'].median())
            lon = _safe_float(df['lon'].median())

            metrics = {
                'sensor_averages': {
                    'acc_x_avg': acc_x_avg, 'acc_y_avg': acc_y_avg, 'acc_z_avg': acc_z_avg,
                    'gyro_x_avg': gyro_x_avg, 'gyro_y_avg': gyro_y_avg, 'gyro_z_avg': gyro_z_avg,
                },
                'derived_metrics': {
                    'roughness_index': roughness_index,
                    'spike_index': spike_index,
                    'vertical_displacement': vertical_displacement,
                    'jerk_magnitude': jerk_magnitude,
                    'ride_comfort_score': ride_comfort_score,
                },
                'velocity_avg': velocity_avg,
                'location': {'lat': lat, 'lon': lon},
                'sample_count': len(df),
                'data_quality': data_quality,
            }

            logger.info(f"Sensor analysis: {len(df)} samples, quality={data_quality}")
            return metrics

        except Exception as e:
            logger.error(f"Error in sensor analysis — returning safe defaults: {e}")
            return SAFE_DEFAULTS

    # ------------------------------------------------------------------
    # Timestamp-based lookups
    # ------------------------------------------------------------------

    @staticmethod
    def _normalize_timestamps_to_date(df: pd.DataFrame, target_time: datetime) -> pd.DataFrame:
        """
        Normalize CSV timestamps to match the date of target_time.

        When the CSV contains time-only values (e.g. "19:01:17.636"),
        pd.to_datetime assigns *today's* date which may differ from the
        recording date embedded in the video filename.  This helper
        shifts all CSV timestamps so they share the same DATE as
        target_time, keeping the time-of-day unchanged.
        """
        if 'timestamp' not in df.columns or df['timestamp'].dropna().empty:
            return df
        first_ts = df['timestamp'].dropna().iloc[0]
        csv_date = pd.Timestamp(first_ts).normalize()          # midnight of CSV date
        target_date = pd.Timestamp(target_time).normalize()     # midnight of target
        if csv_date != target_date:
            shift = target_date - csv_date
            df = df.copy()
            df['timestamp'] = df['timestamp'] + shift
        return df

    def get_time_window_data(self, df: pd.DataFrame,
                             start_time: datetime, end_time: datetime) -> pd.DataFrame:
        """Return CSV rows within [start_time, end_time], auto-normalizing dates."""
        if df is None or df.empty or 'timestamp' not in df.columns:
            return pd.DataFrame()
        df_norm = self._normalize_timestamps_to_date(df, start_time)
        mask = (df_norm['timestamp'] >= start_time) & (df_norm['timestamp'] <= end_time)
        return df_norm[mask]

    def get_location_at_timestamp(
        self,
        df: pd.DataFrame,
        target_time: datetime,
        tolerance_seconds: float = 10.0,
    ) -> Tuple[float, float]:
        """
        Get GPS for a specific timestamp, with cascading fallbacks:
          1. Exact match within tolerance
          2. Nearest valid reading (any distance)
          3. Median of all valid readings
          4. (0.0, 0.0) — genuinely no GPS available

        Automatically normalizes the CSV date to match target_time so
        that time-only CSVs (where pd.to_datetime defaults to today)
        still match correctly against the video's recording date.
        """
        try:
            if df is None or df.empty:
                return (0.0, 0.0)

            df_filled = df.copy()
            df_filled['lat'] = pd.to_numeric(df_filled['lat'], errors='coerce')
            df_filled['lon'] = pd.to_numeric(df_filled['lon'], errors='coerce')
            df_filled['lat'] = df_filled['lat'].interpolate(method='nearest').ffill().bfill()
            df_filled['lon'] = df_filled['lon'].interpolate(method='nearest').ffill().bfill()

            if 'timestamp' not in df_filled.columns:
                lat = _safe_float(df_filled['lat'].median())
                lon = _safe_float(df_filled['lon'].median())
                return (lat, lon)

            # ── Normalize CSV timestamps to the same date as target_time ──
            df_filled = self._normalize_timestamps_to_date(df_filled, target_time)

            time_diffs = (df_filled['timestamp'] - target_time).abs()
            min_idx = time_diffs.idxmin()
            min_diff = time_diffs[min_idx].total_seconds()

            if min_diff <= tolerance_seconds:
                return (_safe_float(df_filled.loc[min_idx, 'lat']),
                        _safe_float(df_filled.loc[min_idx, 'lon']))

            # Fallback: nearest regardless of tolerance
            lat = _safe_float(df_filled.loc[min_idx, 'lat'])
            lon = _safe_float(df_filled.loc[min_idx, 'lon'])
            if lat != 0.0 or lon != 0.0:
                return (lat, lon)

            # Last resort: median
            return (_safe_float(df_filled['lat'].median()),
                    _safe_float(df_filled['lon'].median()))

        except Exception:
            return (0.0, 0.0)

    # ------------------------------------------------------------------
    # Per-video sensor analysis
    # ------------------------------------------------------------------

    def analyze_sensor_data_for_window(
        self,
        df: pd.DataFrame,
        video_start: datetime,
        duration_seconds: float,
        buffer_seconds: float = 2.0,
    ) -> Dict[str, Any]:
        """
        Compute sensor metrics for a specific video's time window.

        Returns the same structure as ``analyze_sensor_data`` but only
        considers CSV rows that fall within
        [video_start - buffer, video_start + duration + buffer].

        Falls back to whole-DF analysis when the time window is empty
        (e.g. no timestamp column or no rows match).
        """
        SAFE_DEFAULTS: Dict[str, Any] = {
            'sensor_averages': {
                'acc_x_avg': 0.0, 'acc_y_avg': 0.0, 'acc_z_avg': 0.0,
                'gyro_x_avg': 0.0, 'gyro_y_avg': 0.0, 'gyro_z_avg': 0.0,
            },
            'derived_metrics': {
                'roughness_index': 0.0, 'spike_index': 0.0,
                'vertical_displacement': 0.0, 'jerk_magnitude': 0.0,
                'ride_comfort_score': 50.0,
            },
            'velocity_avg': 0.0,
            'location': {'lat': 0.0, 'lon': 0.0},
            'sample_count': 0,
            'data_quality': 'none',
        }

        if df is None or df.empty:
            return SAFE_DEFAULTS

        try:
            from datetime import timedelta
            win_start = video_start - timedelta(seconds=buffer_seconds)
            win_end   = video_start + timedelta(seconds=duration_seconds + buffer_seconds)
            window_df = self.get_time_window_data(df, win_start, win_end)

            if window_df.empty or len(window_df) < 2:
                logger.debug(f"Window [{win_start} – {win_end}] yielded {len(window_df)} rows, using full DF")
                window_df = self._normalize_timestamps_to_date(df, video_start)

            # NaN ratio for quality
            _sensor_cols = ['accelerometer_x', 'accelerometer_y', 'accelerometer_z',
                            'gyroscope_x', 'gyroscope_y', 'gyroscope_z', 'velocity']
            _total_cells = len(window_df) * len(_sensor_cols)
            _nan_cells = sum(window_df[c].isna().sum() for c in _sensor_cols if c in window_df.columns)
            _nan_ratio = _nan_cells / _total_cells if _total_cells > 0 else 1.0
            data_quality = 'good' if _nan_ratio < 0.1 else ('partial' if _nan_ratio < 0.5 else 'none')

            acc_x_avg = _safe_float(window_df['accelerometer_x'].mean())
            acc_y_avg = _safe_float(window_df['accelerometer_y'].mean())
            acc_z_avg = _safe_float(window_df['accelerometer_z'].mean())
            gyro_x_avg = _safe_float(window_df['gyroscope_x'].mean())
            gyro_y_avg = _safe_float(window_df['gyroscope_y'].mean())
            gyro_z_avg = _safe_float(window_df['gyroscope_z'].mean())
            velocity_avg = _safe_float(window_df['velocity'].mean())

            if velocity_avg > 0 and velocity_avg < 1.5:
                velocity_avg *= 3.6

            roughness_index = self.calculate_roughness_index(window_df)
            spike_index = self.calculate_spike_index(window_df)
            vertical_displacement = self.calculate_vertical_displacement(window_df)
            jerk_magnitude = self.calculate_jerk_magnitude(window_df)
            ride_comfort_score = self.calculate_ride_comfort_score({
                'roughness_index': roughness_index,
                'spike_index': spike_index,
                'vertical_displacement': vertical_displacement,
                'jerk_magnitude': jerk_magnitude,
            })

            lat = _safe_float(window_df['lat'].median())
            lon = _safe_float(window_df['lon'].median())

            return {
                'sensor_averages': {
                    'acc_x_avg': acc_x_avg, 'acc_y_avg': acc_y_avg, 'acc_z_avg': acc_z_avg,
                    'gyro_x_avg': gyro_x_avg, 'gyro_y_avg': gyro_y_avg, 'gyro_z_avg': gyro_z_avg,
                },
                'derived_metrics': {
                    'roughness_index': roughness_index,
                    'spike_index': spike_index,
                    'vertical_displacement': vertical_displacement,
                    'jerk_magnitude': jerk_magnitude,
                    'ride_comfort_score': ride_comfort_score,
                },
                'velocity_avg': velocity_avg,
                'location': {'lat': lat, 'lon': lon},
                'sample_count': len(window_df),
                'data_quality': data_quality,
            }
        except Exception as e:
            logger.error(f"Error in per-window sensor analysis: {e}")
            return SAFE_DEFAULTS
