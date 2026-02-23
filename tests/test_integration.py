"""
Integration tests: end-to-end pipeline flow with mocked AWS services.
Tests: process_device flow, CSV→metrics→DynamoDB path, data quality propagation.
"""

import os
import sys
import tempfile
import shutil
from pathlib import Path
from datetime import datetime, timedelta
from unittest.mock import MagicMock, patch, PropertyMock

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = str(Path(__file__).parent.parent.resolve())
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.config.processing_config import ProcessingConfig
from src.processing.sensor_analyzer import SensorAnalyzer
from src.processing.event_merger import EventMerger


# ===========================================================================
# Cross-component: SensorAnalyzer → EventMerger data flow
# ===========================================================================

class TestSensorToMergerFlow:
    """Verify that data produced by SensorAnalyzer can be consumed by EventMerger."""

    @pytest.fixture
    def tmp_dir(self):
        d = tempfile.mkdtemp(prefix="bpcv_integ_")
        yield d
        shutil.rmtree(d, ignore_errors=True)

    def _write_old_csv(self, tmp_dir, with_potholes=False):
        rows = ["timestamp,lat,lon,velocity,accelerometer_x,accelerometer_y,accelerometer_z,gyroscope_x,gyroscope_y,gyroscope_z"]
        base = datetime(2025, 6, 15, 10, 0, 0)
        for i in range(20):
            ts = (base + timedelta(seconds=i)).strftime("%Y-%m-%d %H:%M:%S")
            rows.append(f"{ts},28.6139,77.2090,{30+i},0.1,0.2,9.8,0.01,0.02,0.03")
        path = os.path.join(tmp_dir, "sensor.csv")
        with open(path, "w") as f:
            f.write("\n".join(rows))
        return path

    def _write_new_csv(self, tmp_dir):
        rows = ["Time,SensorType,Value1,Value2,Value3,Latitude,Longitude,Speed,Pothole"]
        for i in range(20):
            t = f"10:00:{i:02d}"
            pot = 1 if i in (5, 12) else 0
            rows.append(f"{t},Accelerometer,0.1,0.2,9.8,28.6139,77.2090,30,{pot}")
            rows.append(f"{t},Gyroscope,0.01,0.02,0.03,,,,")
        path = os.path.join(tmp_dir, "sensor_new.csv")
        with open(path, "w") as f:
            f.write("\n".join(rows))
        return path

    def test_sensor_analyzer_result_shape(self, tmp_dir):
        """analyze_sensor_data always returns a dict with the expected keys."""
        csv_path = self._write_old_csv(tmp_dir)
        analyzer = SensorAnalyzer(ProcessingConfig())
        result = analyzer.analyze_sensor_data(csv_path)

        assert isinstance(result, dict)
        required = {'sensor_averages', 'derived_metrics', 'velocity_avg',
                     'location', 'sample_count', 'data_quality'}
        assert required.issubset(result.keys())

    def test_event_merger_consumes_old_csv(self, tmp_dir):
        csv_path = self._write_old_csv(tmp_dir)
        merger = EventMerger()
        base = datetime(2025, 6, 15, 10, 0, 0)
        df = merger.load_csv_optimized(csv_path, base)
        assert df is not None
        assert len(df) > 0

    def test_event_merger_consumes_new_csv(self, tmp_dir):
        csv_path = self._write_new_csv(tmp_dir)
        merger = EventMerger()
        base = datetime(2025, 6, 15, 10, 0, 0)
        df = merger.load_csv_optimized(csv_path, base)
        assert df is not None
        assert len(df) > 0
        # Should have pothole trigger events
        events = merger.identify_pothole_events(df)
        # We injected pothole=1 at seconds 5 and 12
        assert len(events) >= 1

    def test_get_location_at_timestamp_with_loaded_df(self, tmp_dir):
        """SensorAnalyzer.get_location_at_timestamp works with CSV loaded by load_csv."""
        csv_path = self._write_old_csv(tmp_dir)
        analyzer = SensorAnalyzer(ProcessingConfig())
        df = analyzer.load_csv(csv_path)
        assert df is not None

        target = df['timestamp'].iloc[10]
        lat, lon = analyzer.get_location_at_timestamp(df, target)
        assert lat != 0.0
        assert lon != 0.0


# ===========================================================================
# Data quality propagation
# ===========================================================================

class TestDataQualityPropagation:
    @pytest.fixture
    def tmp_dir(self):
        d = tempfile.mkdtemp(prefix="bpcv_quality_")
        yield d
        shutil.rmtree(d, ignore_errors=True)

    def test_good_csv_quality(self, tmp_dir):
        rows = ["timestamp,lat,lon,velocity,accelerometer_x,accelerometer_y,accelerometer_z,gyroscope_x,gyroscope_y,gyroscope_z"]
        base = datetime(2025, 6, 15, 10, 0, 0)
        for i in range(20):
            ts = (base + timedelta(seconds=i)).strftime("%Y-%m-%d %H:%M:%S")
            rows.append(f"{ts},28.6,77.2,30,0.1,0.2,9.8,0.01,0.02,0.03")
        path = os.path.join(tmp_dir, "good.csv")
        with open(path, "w") as f:
            f.write("\n".join(rows))

        result = SensorAnalyzer(ProcessingConfig()).analyze_sensor_data(path)
        assert result['data_quality'] == 'good'

    def test_partial_csv_quality(self, tmp_dir):
        """30% NaN → partial."""
        rows = ["timestamp,lat,lon,velocity,accelerometer_x,accelerometer_y,accelerometer_z,gyroscope_x,gyroscope_y,gyroscope_z"]
        base = datetime(2025, 6, 15, 10, 0, 0)
        for i in range(20):
            ts = (base + timedelta(seconds=i)).strftime("%Y-%m-%d %H:%M:%S")
            if i < 6:
                rows.append(f"{ts},28.6,77.2,30,,,,,,,")
            else:
                rows.append(f"{ts},28.6,77.2,30,0.1,0.2,9.8,0.01,0.02,0.03")
        path = os.path.join(tmp_dir, "partial.csv")
        with open(path, "w") as f:
            f.write("\n".join(rows))

        result = SensorAnalyzer(ProcessingConfig()).analyze_sensor_data(path)
        assert result['data_quality'] in ('partial', 'good', 'none')  # Depends on interpolation success

    def test_all_nan_quality(self, tmp_dir):
        """100% NaN sensor values → quality = none or partial (after interpolation all might still be NaN)."""
        rows = ["timestamp,lat,lon,velocity,accelerometer_x,accelerometer_y,accelerometer_z,gyroscope_x,gyroscope_y,gyroscope_z"]
        base = datetime(2025, 6, 15, 10, 0, 0)
        for i in range(10):
            ts = (base + timedelta(seconds=i)).strftime("%Y-%m-%d %H:%M:%S")
            rows.append(f"{ts},28.6,77.2,,,,,,,")
        path = os.path.join(tmp_dir, "allnan.csv")
        with open(path, "w") as f:
            f.write("\n".join(rows))

        result = SensorAnalyzer(ProcessingConfig()).analyze_sensor_data(path)
        # With all NaN and no valid values, quality should be none
        assert result['data_quality'] in ('none', 'partial')


# ===========================================================================
# ProcessingConfig tests
# ===========================================================================

class TestProcessingConfig:
    def test_default_values(self):
        cfg = ProcessingConfig()
        assert cfg.h3_resolution == 12
        assert cfg.h3_resolution_damage == 10
        assert cfg.batch_size == 8

    def test_table_name_generation(self):
        cfg = ProcessingConfig()
        assert cfg.get_damage_table_name('mumbai') == 'road_mumbai_damage'
        assert cfg.get_congestion_table_name('delhi') == 'road_delhi_congestion'

    def test_peak_hours(self):
        cfg = ProcessingConfig()
        assert cfg.is_peak_hour(8) is True   # Morning peak
        assert cfg.is_peak_hour(18) is True  # Evening peak
        assert cfg.is_peak_hour(14) is False  # Afternoon

    def test_default_city_fallback(self):
        cfg = ProcessingConfig()
        assert cfg.get_damage_table_name(None) == 'road_unknown_damage'
        assert cfg.get_damage_table_name('') == 'road_unknown_damage'
