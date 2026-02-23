"""
Comprehensive tests for SensorAnalyzer.
Covers: load_csv, analyze_sensor_data, GPS validation, interpolation,
        column alias mapping, new-format CSVs, metric calculations,
        and get_location_at_timestamp.
"""

import os
import sys
import math
from pathlib import Path
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = str(Path(__file__).parent.parent.resolve())
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.config.processing_config import ProcessingConfig
from src.processing.sensor_analyzer import SensorAnalyzer, _safe_float


# ===========================================================================
# _safe_float unit tests
# ===========================================================================

class TestSafeFloat:
    def test_normal_value(self):
        assert _safe_float(3.14) == 3.14

    def test_nan_returns_default(self):
        assert _safe_float(float('nan')) == 0.0

    def test_inf_returns_default(self):
        assert _safe_float(float('inf')) == 0.0
        assert _safe_float(float('-inf')) == 0.0

    def test_string_number(self):
        assert _safe_float("42.5") == 42.5

    def test_nonparseable_string(self):
        assert _safe_float("hello", default=-1.0) == -1.0

    def test_none_returns_default(self):
        assert _safe_float(None) == 0.0

    def test_numpy_nan(self):
        assert _safe_float(np.nan) == 0.0

    def test_custom_default(self):
        assert _safe_float(float('nan'), default=99.0) == 99.0


# ===========================================================================
# SensorAnalyzer.load_csv
# ===========================================================================

class TestLoadCSV:
    @pytest.fixture(autouse=True)
    def _init(self, config):
        self.analyzer = SensorAnalyzer(config)

    def test_good_old_csv(self, good_old_csv):
        df = self.analyzer.load_csv(good_old_csv)
        assert df is not None
        assert len(df) == 10
        # All canonical columns present
        for col in ['timestamp', 'lat', 'lon', 'velocity',
                     'accelerometer_x', 'accelerometer_y', 'accelerometer_z',
                     'gyroscope_x', 'gyroscope_y', 'gyroscope_z']:
            assert col in df.columns, f"Missing column: {col}"

    def test_empty_csv_returns_none(self, empty_csv):
        df = self.analyzer.load_csv(empty_csv)
        assert df is None

    def test_corrupt_csv_returns_none(self, corrupt_csv):
        df = self.analyzer.load_csv(corrupt_csv)
        # corrupt data has no 'timestamp' column → should return None
        assert df is None

    def test_nonexistent_csv_returns_none(self, nonexistent_csv):
        df = self.analyzer.load_csv(nonexistent_csv)
        assert df is None

    def test_missing_gyro_columns_filled_with_zero(self, missing_columns_csv):
        df = self.analyzer.load_csv(missing_columns_csv)
        assert df is not None
        assert 'gyroscope_x' in df.columns
        assert (df['gyroscope_x'] == 0.0).all()

    def test_alias_columns_mapped(self, alias_columns_csv):
        df = self.analyzer.load_csv(alias_columns_csv)
        assert df is not None
        assert 'lat' in df.columns
        assert 'velocity' in df.columns
        assert df['lat'].iloc[0] == pytest.approx(28.6139, abs=0.001)

    def test_new_format_csv(self, new_format_csv):
        df = self.analyzer.load_csv(new_format_csv)
        assert df is not None
        assert len(df) > 0
        for col in ['accelerometer_x', 'gyroscope_x', 'lat']:
            assert col in df.columns

    def test_new_format_no_pothole(self, new_format_no_pothole_csv):
        df = self.analyzer.load_csv(new_format_no_pothole_csv)
        assert df is not None
        # Should not crash even without Pothole column


# ===========================================================================
# GPS Validation
# ===========================================================================

class TestGPSValidation:
    @pytest.fixture(autouse=True)
    def _init(self, config):
        self.analyzer = SensorAnalyzer(config)

    def test_zero_gps_all_rows(self, zero_gps_csv):
        """All GPS (0,0) — should still load, GPS stays 0."""
        df = self.analyzer.load_csv(zero_gps_csv)
        assert df is not None
        # When ALL are invalid, they remain as-is (no valid neighbours)
        assert (df['lat'] == 0.0).all()

    def test_mixed_gps_repaired_by_nearest(self, mixed_gps_csv):
        """Some GPS (0,0) with valid neighbours — NaN should be filled."""
        df = self.analyzer.load_csv(mixed_gps_csv)
        assert df is not None
        # Rows that were (0,0) should now be filled with a nearby valid value
        assert (df['lat'] != 0.0).all(), "Expected (0,0) GPS to be repaired"
        assert (df['lon'] != 0.0).all()

    def test_out_of_bounds_gps_repaired(self, tmp_dir):
        """GPS way outside India bbox → should be replaced by nearest valid."""
        rows = ["timestamp,lat,lon,velocity,accelerometer_x,accelerometer_y,accelerometer_z,gyroscope_x,gyroscope_y,gyroscope_z"]
        base = datetime(2025, 6, 15, 10, 0, 0)
        coords = [
            (28.6139, 77.2090),
            (200.0, 300.0),     # Out of bounds
            (-50.0, -180.0),    # Out of bounds
            (28.6200, 77.2100),
        ]
        for i, (lat, lon) in enumerate(coords):
            ts = (base + timedelta(seconds=i)).strftime("%Y-%m-%d %H:%M:%S")
            rows.append(f"{ts},{lat},{lon},30,0.1,0.2,9.8,0.01,0.02,0.03")
        path = os.path.join(tmp_dir, "oob_gps.csv")
        with open(path, "w") as f:
            f.write("\n".join(rows))

        df = self.analyzer.load_csv(path)
        assert df is not None
        # The out-of-bounds rows should have been repaired
        assert df['lat'].between(-10, 40).all()


# ===========================================================================
# Interpolation
# ===========================================================================

class TestInterpolation:
    @pytest.fixture(autouse=True)
    def _init(self, config):
        self.analyzer = SensorAnalyzer(config)

    def test_nan_heavy_csv_fills_gaps(self, nan_heavy_csv):
        """60% NaN sensor values should be interpolated where at least 1 valid value exists."""
        df = self.analyzer.load_csv(nan_heavy_csv)
        assert df is not None
        # After interpolation, columns that had at least one valid value should have no NaN
        for col in ['accelerometer_x', 'accelerometer_y', 'accelerometer_z',
                     'gyroscope_x', 'gyroscope_y', 'gyroscope_z']:
            non_nan_count = df[col].notna().sum()
            # If all values were NaN (no source to interpolate from), column stays NaN
            # If at least one valid value existed, everything should be filled
            if non_nan_count > 0:
                assert df[col].isna().sum() == 0, f"{col} still has NaN after interpolation"

    def test_single_valid_row_fills_all(self, tmp_dir):
        """Only one valid row among many NaN — ffill+bfill should fill all."""
        rows = ["timestamp,lat,lon,velocity,accelerometer_x,accelerometer_y,accelerometer_z,gyroscope_x,gyroscope_y,gyroscope_z"]
        base = datetime(2025, 6, 15, 10, 0, 0)
        for i in range(5):
            ts = (base + timedelta(seconds=i)).strftime("%Y-%m-%d %H:%M:%S")
            if i == 2:
                rows.append(f"{ts},28.6,77.2,30,1.0,2.0,9.8,0.1,0.2,0.3")
            else:
                rows.append(f"{ts},28.6,77.2,30,,,,,,,")
        path = os.path.join(tmp_dir, "one_valid.csv")
        with open(path, "w") as f:
            f.write("\n".join(rows))

        df = self.analyzer.load_csv(path)
        assert df is not None
        assert df['accelerometer_x'].isna().sum() == 0


# ===========================================================================
# analyze_sensor_data — never returns None
# ===========================================================================

class TestAnalyzeSensorData:
    @pytest.fixture(autouse=True)
    def _init(self, config):
        self.analyzer = SensorAnalyzer(config)

    def _check_shape(self, result):
        """Verify the returned dict has the required structure."""
        assert isinstance(result, dict)
        assert 'sensor_averages' in result
        assert 'derived_metrics' in result
        assert 'velocity_avg' in result
        assert 'location' in result
        assert 'sample_count' in result
        assert 'data_quality' in result
        # All float values should be finite
        for v in result['sensor_averages'].values():
            assert math.isfinite(v), f"Non-finite sensor average: {v}"
        for v in result['derived_metrics'].values():
            assert math.isfinite(v), f"Non-finite derived metric: {v}"

    def test_good_csv_returns_good_quality(self, good_old_csv):
        result = self.analyzer.analyze_sensor_data(good_old_csv)
        self._check_shape(result)
        assert result['data_quality'] == 'good'
        assert result['sample_count'] == 10

    def test_nan_heavy_csv_returns_partial(self, nan_heavy_csv):
        result = self.analyzer.analyze_sensor_data(nan_heavy_csv)
        self._check_shape(result)
        # Data quality should reflect the NaN ratio
        assert result['data_quality'] in ('partial', 'none')

    def test_empty_csv_returns_safe_defaults(self, empty_csv):
        result = self.analyzer.analyze_sensor_data(empty_csv)
        self._check_shape(result)
        assert result['data_quality'] == 'none'
        assert result['sample_count'] == 0

    def test_nonexistent_csv_returns_safe_defaults(self, nonexistent_csv):
        result = self.analyzer.analyze_sensor_data(nonexistent_csv)
        self._check_shape(result)
        assert result['data_quality'] == 'none'

    def test_corrupt_csv_returns_safe_defaults(self, corrupt_csv):
        result = self.analyzer.analyze_sensor_data(corrupt_csv)
        self._check_shape(result)
        assert result['data_quality'] == 'none'

    def test_missing_columns_still_works(self, missing_columns_csv):
        result = self.analyzer.analyze_sensor_data(missing_columns_csv)
        self._check_shape(result)
        # Gyroscope values should be zero (filled)
        assert result['sensor_averages']['gyro_x_avg'] == 0.0

    def test_location_has_valid_coords(self, good_old_csv):
        result = self.analyzer.analyze_sensor_data(good_old_csv)
        assert result['location']['lat'] != 0.0
        assert result['location']['lon'] != 0.0


# ===========================================================================
# Derived metric calculations
# ===========================================================================

class TestMetricCalculations:
    @pytest.fixture(autouse=True)
    def _init(self, config):
        self.analyzer = SensorAnalyzer(config)

    def test_roughness_index_nonneg(self, sample_sensor_df):
        ri = self.analyzer.calculate_roughness_index(sample_sensor_df)
        assert ri >= 0.0
        assert math.isfinite(ri)

    def test_spike_index_bounded(self, sample_sensor_df):
        si = self.analyzer.calculate_spike_index(sample_sensor_df)
        assert 0.0 <= si <= 1.0

    def test_vertical_displacement_nonneg(self, sample_sensor_df):
        vd = self.analyzer.calculate_vertical_displacement(sample_sensor_df)
        assert vd >= 0.0

    def test_jerk_magnitude_nonneg(self, sample_sensor_df):
        jm = self.analyzer.calculate_jerk_magnitude(sample_sensor_df)
        assert jm >= 0.0

    def test_ride_comfort_score_bounded(self):
        analyzer = SensorAnalyzer(ProcessingConfig())
        score = analyzer.calculate_ride_comfort_score({
            'roughness_index': 5.0,
            'spike_index': 0.5,
            'vertical_displacement': 0.3,
            'jerk_magnitude': 2.0,
        })
        assert 0.0 <= score <= 100.0

    def test_metrics_on_empty_df(self):
        """All metric calculators should return 0.0 on an empty DataFrame."""
        analyzer = SensorAnalyzer(ProcessingConfig())
        empty = pd.DataFrame(columns=[
            'timestamp', 'accelerometer_x', 'accelerometer_y', 'accelerometer_z',
            'gyroscope_x', 'gyroscope_y', 'gyroscope_z',
        ])
        assert analyzer.calculate_roughness_index(empty) == 0.0
        assert analyzer.calculate_spike_index(empty) == 0.0
        assert analyzer.calculate_vertical_displacement(empty) == 0.0
        assert analyzer.calculate_jerk_magnitude(empty) == 0.0


# ===========================================================================
# get_location_at_timestamp
# ===========================================================================

class TestGetLocationAtTimestamp:
    @pytest.fixture(autouse=True)
    def _init(self, config):
        self.analyzer = SensorAnalyzer(config)

    def test_exact_match(self, sample_sensor_df):
        target = sample_sensor_df['timestamp'].iloc[5]
        lat, lon = self.analyzer.get_location_at_timestamp(sample_sensor_df, target)
        assert lat != 0.0
        assert lon != 0.0

    def test_within_tolerance(self, sample_sensor_df):
        target = sample_sensor_df['timestamp'].iloc[5] + timedelta(seconds=3)
        lat, lon = self.analyzer.get_location_at_timestamp(sample_sensor_df, target, tolerance_seconds=10)
        assert lat != 0.0

    def test_beyond_tolerance_falls_back(self, sample_sensor_df):
        """Even beyond tolerance, should fall back to nearest."""
        target = sample_sensor_df['timestamp'].iloc[0] - timedelta(hours=1)
        lat, lon = self.analyzer.get_location_at_timestamp(sample_sensor_df, target, tolerance_seconds=5)
        # Should still return something (nearest fallback)
        assert isinstance(lat, float)
        assert isinstance(lon, float)

    def test_empty_df_returns_zero(self):
        analyzer = SensorAnalyzer(ProcessingConfig())
        lat, lon = analyzer.get_location_at_timestamp(pd.DataFrame(), datetime.now())
        assert lat == 0.0
        assert lon == 0.0

    def test_none_df_returns_zero(self):
        analyzer = SensorAnalyzer(ProcessingConfig())
        lat, lon = analyzer.get_location_at_timestamp(None, datetime.now())
        assert lat == 0.0
        assert lon == 0.0
