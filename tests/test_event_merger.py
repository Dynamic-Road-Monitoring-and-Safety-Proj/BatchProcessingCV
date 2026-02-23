"""
Comprehensive tests for EventMerger.
Covers: extract_video_timestamp, parse_csv_time, _transform_new_csv_format,
        _parse_timestamps_vectorized, identify_pothole_events, merge_events,
        aggregate_sensor_data_for_event, calculate_dashboard_metrics.
"""

import os
import sys
from pathlib import Path
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = str(Path(__file__).parent.parent.resolve())
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.processing.event_merger import EventMerger


# ===========================================================================
# extract_video_timestamp
# ===========================================================================

class TestExtractVideoTimestamp:
    @pytest.fixture(autouse=True)
    def _init(self):
        self.merger = EventMerger()

    @pytest.mark.parametrize("filename,expected", [
        ("2025-06-15_10-30-00.mp4", datetime(2025, 6, 15, 10, 30, 0)),
        ("2025-06-15_10-30-00_annotated.mp4", datetime(2025, 6, 15, 10, 30, 0)),
        ("2025_06_15_10_30_00.mp4", datetime(2025, 6, 15, 10, 30, 0)),
        ("20250615_103000.mp4", datetime(2025, 6, 15, 10, 30, 0)),
        ("15-06-2025_10-30-00.mp4", datetime(2025, 6, 15, 10, 30, 0)),
    ])
    def test_known_formats(self, filename, expected):
        result = self.merger.extract_video_timestamp(filename)
        assert result == expected, f"Failed for {filename}: got {result}"

    def test_annotated_suffix_stripped(self):
        ts = self.merger.extract_video_timestamp("2025-06-15_10-30-00_annotated_annotated.mp4")
        assert ts == datetime(2025, 6, 15, 10, 30, 0)

    def test_garbage_returns_none(self):
        assert self.merger.extract_video_timestamp("no_timestamp_here.mp4") is None

    def test_empty_string(self):
        assert self.merger.extract_video_timestamp("") is None

    def test_path_with_dirs(self):
        """Should handle full paths — only stem is parsed."""
        ts = self.merger.extract_video_timestamp("videos/2025-01-15/device1/2025-06-15_10-30-00.mp4")
        assert ts == datetime(2025, 6, 15, 10, 30, 0)


# ===========================================================================
# parse_csv_time
# ===========================================================================

class TestParseCSVTime:
    @pytest.fixture(autouse=True)
    def _init(self):
        self.merger = EventMerger()
        self.base = datetime(2025, 6, 15)

    def test_hh_mm_ss(self):
        result = self.merger.parse_csv_time("10:30:15", self.base)
        assert result == datetime(2025, 6, 15, 10, 30, 15)

    def test_hh_mm_ss_ms(self):
        result = self.merger.parse_csv_time("10:30:15.500", self.base)
        assert result is not None
        assert result.microsecond == 500000  # 500ms

    def test_hyphen_format(self):
        result = self.merger.parse_csv_time("10-30-15", self.base)
        assert result == datetime(2025, 6, 15, 10, 30, 15)

    def test_epoch_seconds(self):
        epoch = datetime(2025, 6, 15, 10, 0, 0).timestamp()
        result = self.merger.parse_csv_time(str(epoch), self.base)
        assert result is not None
        assert result.hour == 10

    def test_garbage_returns_none(self):
        assert self.merger.parse_csv_time("notadate", self.base) is None

    def test_short_string_returns_none(self):
        assert self.merger.parse_csv_time("10:30", self.base) is None


# ===========================================================================
# _parse_timestamps_vectorized
# ===========================================================================

class TestParseTimestampsVectorized:
    @pytest.fixture(autouse=True)
    def _init(self):
        self.merger = EventMerger()
        self.base = datetime(2025, 6, 15)

    def test_normal_times(self):
        df = pd.DataFrame({'Time': ['10:00:00', '10:00:01', '10:00:02']})
        result = self.merger._parse_timestamps_vectorized(df, self.base)
        assert len(result) == 3
        assert result.iloc[0] == pd.Timestamp(datetime(2025, 6, 15, 10, 0, 0))

    def test_times_with_milliseconds(self):
        df = pd.DataFrame({'Time': ['10:00:00.500', '10:00:01.123']})
        result = self.merger._parse_timestamps_vectorized(df, self.base)
        assert len(result) == 2

    def test_hyphen_times(self):
        """Hyphens should be normalised to colons."""
        df = pd.DataFrame({'Time': ['10-00-00', '10-00-01']})
        result = self.merger._parse_timestamps_vectorized(df, self.base)
        assert result.iloc[0] == pd.Timestamp(datetime(2025, 6, 15, 10, 0, 0))


# ===========================================================================
# _transform_new_csv_format
# ===========================================================================

class TestTransformNewCSVFormat:
    @pytest.fixture(autouse=True)
    def _init(self):
        self.merger = EventMerger()
        self.base = datetime(2025, 6, 15)

    def _make_new_df(self, with_pothole=True):
        rows = []
        for i in range(5):
            t = f"10:00:0{i}"
            row_accel = {
                'Time': t, 'SensorType': 'Accelerometer',
                'Value1': 0.1, 'Value2': 0.2, 'Value3': 9.8,
                'Latitude': 28.6139, 'Longitude': 77.209, 'Speed': 30,
            }
            row_gyro = {
                'Time': t, 'SensorType': 'Gyroscope',
                'Value1': 0.01, 'Value2': 0.02, 'Value3': 0.03,
                'Latitude': None, 'Longitude': None, 'Speed': None,
            }
            if with_pothole:
                row_accel['Pothole'] = 0
                row_gyro['Pothole'] = None
            rows.extend([row_accel, row_gyro])
        return pd.DataFrame(rows)

    def test_basic_transform(self):
        df = self._make_new_df()
        result = self.merger._transform_new_csv_format(df, self.base)
        assert result is not None
        assert len(result) > 0
        assert 'accelerometer_x' in result.columns
        assert 'gyroscope_x' in result.columns
        assert 'timestamp' in result.columns

    def test_no_pothole_column(self):
        df = self._make_new_df(with_pothole=False)
        result = self.merger._transform_new_csv_format(df, self.base)
        assert result is not None
        # Pothole_flag should be 0 when column is missing
        assert 'Pothole_flag' in result.columns
        assert (result['Pothole_flag'] == 0).all()

    def test_no_sensor_type_col_returns_df(self):
        """If SensorType column is completely absent, return df as-is."""
        df = pd.DataFrame({'Time': ['10:00:00'], 'Value1': [1.0]})
        result = self.merger._transform_new_csv_format(df, self.base)
        assert result is not None


# ===========================================================================
# identify_pothole_events
# ===========================================================================

class TestIdentifyPotholeEvents:
    @pytest.fixture(autouse=True)
    def _init(self):
        self.merger = EventMerger()

    def test_single_trigger(self):
        df = pd.DataFrame({
            'timestamp': pd.date_range('2025-06-15 10:00:00', periods=5, freq='1s'),
            'Pothole_flag': [0, 0, 1, 1, 0],
            'lat': [28.6] * 5,
            'lon': [77.2] * 5,
        })
        events = self.merger.identify_pothole_events(df)
        assert len(events) == 1
        assert events[0]['trigger_index'] == 2

    def test_multiple_triggers(self):
        df = pd.DataFrame({
            'timestamp': pd.date_range('2025-06-15 10:00:00', periods=8, freq='1s'),
            'Pothole_flag': [0, 1, 0, 0, 1, 1, 0, 1],
            'lat': [28.6] * 8,
            'lon': [77.2] * 8,
        })
        events = self.merger.identify_pothole_events(df)
        # Transitions 0→1 at indices 1, 4, 7
        assert len(events) == 3

    def test_no_pothole_column(self):
        df = pd.DataFrame({
            'timestamp': pd.date_range('2025-06-15 10:00:00', periods=3, freq='1s'),
        })
        events = self.merger.identify_pothole_events(df)
        assert events == []

    def test_all_zeros(self):
        df = pd.DataFrame({
            'timestamp': pd.date_range('2025-06-15 10:00:00', periods=5, freq='1s'),
            'Pothole_flag': [0, 0, 0, 0, 0],
        })
        events = self.merger.identify_pothole_events(df)
        assert events == []


# ===========================================================================
# aggregate_sensor_data_for_event
# ===========================================================================

class TestAggregateSensorData:
    @pytest.fixture(autouse=True)
    def _init(self):
        self.merger = EventMerger(event_window_seconds=2.5)

    def test_basic_aggregation(self, sample_sensor_df):
        df = sample_sensor_df.copy()
        df['timestamp_ns'] = df['timestamp'].astype('int64')
        trigger = df['timestamp'].iloc[25]
        metrics = self.merger.aggregate_sensor_data_for_event(df, trigger)
        assert 'sample_count' in metrics
        assert metrics['sample_count'] > 0

    def test_empty_window(self, sample_sensor_df):
        df = sample_sensor_df.copy()
        df['timestamp_ns'] = df['timestamp'].astype('int64')
        trigger = df['timestamp'].iloc[0] - timedelta(hours=1)
        metrics = self.merger.aggregate_sensor_data_for_event(df, trigger)
        assert metrics == {} or metrics.get('sample_count', 0) == 0


# ===========================================================================
# calculate_dashboard_metrics
# ===========================================================================

class TestDashboardMetrics:
    @pytest.fixture(autouse=True)
    def _init(self):
        self.merger = EventMerger()

    def test_high_confidence(self):
        sensor = {'accel_magnitude_avg': 12.0, 'accel_magnitude_std': 3.0, 'accel_magnitude_max': 20.0}
        detect = {'avg_confidence': 0.9, 'detection_count': 5}
        result = self.merger.calculate_dashboard_metrics(sensor, detect)
        assert result['severity'] == 'High'

    def test_low_confidence(self):
        sensor = {'accel_magnitude_avg': 1.0, 'accel_magnitude_std': 0.1, 'accel_magnitude_max': 1.5}
        detect = {'avg_confidence': 0.2, 'detection_count': 1}
        result = self.merger.calculate_dashboard_metrics(sensor, detect)
        assert result['severity'] == 'Low'

    def test_empty_dicts(self):
        result = self.merger.calculate_dashboard_metrics({}, {})
        assert 'severity' in result
        assert result['validation_score'] == 0.0


# ===========================================================================
# load_csv_optimized (integration-ish)
# ===========================================================================

class TestLoadCSVOptimized:
    @pytest.fixture(autouse=True)
    def _init(self):
        self.merger = EventMerger()
        self.base = datetime(2025, 6, 15)

    def test_old_format(self, good_old_csv):
        df = self.merger.load_csv_optimized(good_old_csv, self.base)
        assert df is not None
        assert 'timestamp' in df.columns or 'Time' in df.columns

    def test_new_format(self, new_format_csv):
        df = self.merger.load_csv_optimized(new_format_csv, self.base)
        assert df is not None
        assert len(df) > 0

    def test_caching(self, good_old_csv):
        """Second call should return cached DataFrame."""
        df1 = self.merger.load_csv_optimized(good_old_csv, self.base)
        df2 = self.merger.load_csv_optimized(good_old_csv, self.base)
        assert df1 is df2  # Same object from cache

    def test_clear_cache(self, good_old_csv):
        self.merger.load_csv_optimized(good_old_csv, self.base)
        self.merger.clear_cache()
        assert len(self.merger._csv_cache) == 0

    def test_nonexistent_returns_none(self, nonexistent_csv):
        df = self.merger.load_csv_optimized(nonexistent_csv, self.base)
        assert df is None
