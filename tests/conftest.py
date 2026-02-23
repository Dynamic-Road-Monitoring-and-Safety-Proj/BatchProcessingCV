"""
Shared pytest fixtures for BatchProcessingCV tests.
All tests run offline — no AWS credentials or GPU required.
"""

import os
import sys
import tempfile
import shutil
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import pytest

# Ensure project root is on sys.path
PROJECT_ROOT = str(Path(__file__).parent.parent.resolve())
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.config.processing_config import ProcessingConfig


# ---------------------------------------------------------------------------
# Config fixture
# ---------------------------------------------------------------------------

@pytest.fixture
def config():
    """Return a default ProcessingConfig (no env overrides)."""
    cfg = ProcessingConfig()
    cfg.vehicle_model_path = "weights/best_Congestion.pt"
    cfg.damage_model_path = "weights/best_Pothole.pt"
    return cfg


# ---------------------------------------------------------------------------
# Temp directory fixture
# ---------------------------------------------------------------------------

@pytest.fixture
def tmp_dir():
    """Create a temporary directory that is cleaned up after the test."""
    d = tempfile.mkdtemp(prefix="bpcv_test_")
    yield d
    shutil.rmtree(d, ignore_errors=True)


# ---------------------------------------------------------------------------
# CSV helpers — write CSV strings to temp files
# ---------------------------------------------------------------------------

def _write_csv(tmp_dir: str, name: str, content: str) -> str:
    path = os.path.join(tmp_dir, name)
    with open(path, "w", newline="") as f:
        f.write(content)
    return path


@pytest.fixture
def good_old_csv(tmp_dir):
    """Old-format CSV with clean data (10 rows)."""
    rows = ["timestamp,lat,lon,velocity,accelerometer_x,accelerometer_y,accelerometer_z,gyroscope_x,gyroscope_y,gyroscope_z"]
    base = datetime(2025, 6, 15, 10, 0, 0)
    for i in range(10):
        ts = (base + pd.Timedelta(seconds=i)).strftime("%Y-%m-%d %H:%M:%S")
        rows.append(f"{ts},28.6139,77.2090,{30+i},0.1,0.2,9.8,0.01,0.02,0.03")
    return _write_csv(tmp_dir, "good_old.csv", "\n".join(rows))


@pytest.fixture
def nan_heavy_csv(tmp_dir):
    """Old-format CSV where 60% of sensor values are NaN."""
    rows = ["timestamp,lat,lon,velocity,accelerometer_x,accelerometer_y,accelerometer_z,gyroscope_x,gyroscope_y,gyroscope_z"]
    base = datetime(2025, 6, 15, 10, 0, 0)
    for i in range(10):
        ts = (base + pd.Timedelta(seconds=i)).strftime("%Y-%m-%d %H:%M:%S")
        if i < 6:
            rows.append(f"{ts},28.6139,77.2090,30,,,,,,,")
        else:
            rows.append(f"{ts},28.6139,77.2090,30,0.1,0.2,9.8,0.01,0.02,0.03")
    return _write_csv(tmp_dir, "nan_heavy.csv", "\n".join(rows))


@pytest.fixture
def zero_gps_csv(tmp_dir):
    """Old-format CSV where GPS is (0,0) for all rows."""
    rows = ["timestamp,lat,lon,velocity,accelerometer_x,accelerometer_y,accelerometer_z,gyroscope_x,gyroscope_y,gyroscope_z"]
    base = datetime(2025, 6, 15, 10, 0, 0)
    for i in range(5):
        ts = (base + pd.Timedelta(seconds=i)).strftime("%Y-%m-%d %H:%M:%S")
        rows.append(f"{ts},0.0,0.0,30,0.1,0.2,9.8,0.01,0.02,0.03")
    return _write_csv(tmp_dir, "zero_gps.csv", "\n".join(rows))


@pytest.fixture
def mixed_gps_csv(tmp_dir):
    """Old-format CSV where some GPS rows are (0,0) with valid ones interspersed."""
    rows = ["timestamp,lat,lon,velocity,accelerometer_x,accelerometer_y,accelerometer_z,gyroscope_x,gyroscope_y,gyroscope_z"]
    base = datetime(2025, 6, 15, 10, 0, 0)
    coords = [
        (28.6139, 77.2090),
        (0.0, 0.0),
        (0.0, 0.0),
        (28.6200, 77.2100),
        (28.6250, 77.2120),
    ]
    for i, (lat, lon) in enumerate(coords):
        ts = (base + pd.Timedelta(seconds=i)).strftime("%Y-%m-%d %H:%M:%S")
        rows.append(f"{ts},{lat},{lon},30,0.1,0.2,9.8,0.01,0.02,0.03")
    return _write_csv(tmp_dir, "mixed_gps.csv", "\n".join(rows))


@pytest.fixture
def empty_csv(tmp_dir):
    """CSV with only headers — no data rows."""
    return _write_csv(tmp_dir, "empty.csv",
                      "timestamp,lat,lon,velocity,accelerometer_x,accelerometer_y,accelerometer_z,gyroscope_x,gyroscope_y,gyroscope_z\n")


@pytest.fixture
def missing_columns_csv(tmp_dir):
    """Old-format CSV missing gyroscope columns entirely."""
    rows = ["timestamp,lat,lon,velocity,accelerometer_x,accelerometer_y,accelerometer_z"]
    base = datetime(2025, 6, 15, 10, 0, 0)
    for i in range(5):
        ts = (base + pd.Timedelta(seconds=i)).strftime("%Y-%m-%d %H:%M:%S")
        rows.append(f"{ts},28.6139,77.2090,30,0.1,0.2,9.8")
    return _write_csv(tmp_dir, "missing_cols.csv", "\n".join(rows))


@pytest.fixture
def alias_columns_csv(tmp_dir):
    """Old-format CSV using alternative column names (Latitude, Speed, accel_x, gyro_x…)."""
    rows = ["Timestamp,Latitude,Longitude,Speed,accel_x,accel_y,accel_z,gyro_x,gyro_y,gyro_z"]
    base = datetime(2025, 6, 15, 10, 0, 0)
    for i in range(5):
        ts = (base + pd.Timedelta(seconds=i)).strftime("%Y-%m-%d %H:%M:%S")
        rows.append(f"{ts},28.6139,77.2090,30,0.1,0.2,9.8,0.01,0.02,0.03")
    return _write_csv(tmp_dir, "alias_cols.csv", "\n".join(rows))


@pytest.fixture
def new_format_csv(tmp_dir):
    """New-format CSV with SensorType rows (Accelerometer + Gyroscope)."""
    rows = ["Time,SensorType,Value1,Value2,Value3,Latitude,Longitude,Speed,Pothole"]
    base_time = "10:00:00"
    for i in range(5):
        t = f"10:00:0{i}"
        rows.append(f"{t},Accelerometer,0.1,0.2,9.8,28.6139,77.2090,30,0")
        rows.append(f"{t},Gyroscope,0.01,0.02,0.03,,,0,")
    return _write_csv(tmp_dir, "new_format.csv", "\n".join(rows))


@pytest.fixture
def new_format_no_pothole_csv(tmp_dir):
    """New-format CSV WITHOUT Pothole column."""
    rows = ["Time,SensorType,Value1,Value2,Value3,Latitude,Longitude,Speed"]
    for i in range(5):
        t = f"10:00:0{i}"
        rows.append(f"{t},Accelerometer,0.1,0.2,9.8,28.6139,77.2090,30")
        rows.append(f"{t},Gyroscope,0.01,0.02,0.03,,,0")
    return _write_csv(tmp_dir, "new_no_pot.csv", "\n".join(rows))


@pytest.fixture
def corrupt_csv(tmp_dir):
    """Completely garbled file."""
    return _write_csv(tmp_dir, "corrupt.csv", "this is not,a csv\nfoo,bar\n!!!")


@pytest.fixture
def nonexistent_csv():
    """Path that does not exist."""
    return r"C:\nonexistent\path\does_not_exist.csv"


# ---------------------------------------------------------------------------
# DataFrame helpers
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_sensor_df():
    """Pre-built DataFrame with old-format sensor data (50 rows)."""
    base = datetime(2025, 6, 15, 10, 0, 0)
    n = 50
    df = pd.DataFrame({
        'timestamp': pd.date_range(base, periods=n, freq='1s'),
        'lat': np.linspace(28.60, 28.65, n),
        'lon': np.linspace(77.20, 77.25, n),
        'velocity': np.random.uniform(20, 40, n),
        'accelerometer_x': np.random.normal(0, 0.5, n),
        'accelerometer_y': np.random.normal(0, 0.5, n),
        'accelerometer_z': np.random.normal(9.8, 0.5, n),
        'gyroscope_x': np.random.normal(0, 0.1, n),
        'gyroscope_y': np.random.normal(0, 0.1, n),
        'gyroscope_z': np.random.normal(0, 0.1, n),
    })
    return df
