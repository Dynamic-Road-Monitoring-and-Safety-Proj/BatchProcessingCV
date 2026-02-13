#!/usr/bin/env python3
"""
Test script to verify the batch processing 404 fix.

Simulates the exact scenario from the production logs:
  - A device has N videos listed on S3
  - Some videos get deleted mid-batch (simulating stale listing / prior partial run)
  - Verifies that:
    1. Missing videos are skipped gracefully (not crash the device batch)
    2. 404 errors are NOT retried (instant fail-fast)
    3. Remaining videos continue processing after a 404 skip
    4. Stats correctly reflect processed/failed counts

Uses videos from 2026-02-04/ and dummy CSV sensor data.

Run: python tests/test_batch_processing_fix.py
"""

import os
import sys
import csv
import shutil
import random
import tempfile
from pathlib import Path
from datetime import datetime, timedelta
from unittest.mock import MagicMock, patch, PropertyMock
from typing import List, Dict, Any, Optional

# Add project root to path
project_root = str(Path(__file__).parent.parent.resolve())
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from botocore.exceptions import ClientError

# Pre-mock heavy optional deps that src.main tries to import transitively,
# so tests can run without prophet / ultralytics / cuda / etc.
import types

for _mod_name in ('prophet', 'prophet.Prophet'):
    if _mod_name not in sys.modules:
        sys.modules[_mod_name] = types.ModuleType(_mod_name)
        if _mod_name == 'prophet':
            sys.modules[_mod_name].Prophet = type('Prophet', (), {})


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

DATE_STR = "04-02-2026"
DEVICE_ID = "542aab7d"
VIDEO_DIR = Path(project_root) / "2026-02-04"

# Use first 5 real video filenames from 2026-02-04 (matches production scenario)
VIDEO_NAMES = sorted([
    f for f in os.listdir(VIDEO_DIR) if f.endswith('.mp4')
])[:5] if VIDEO_DIR.exists() else [
    "2026-02-04_10-49-28.mp4",
    "2026-02-04_10-49-40.mp4",
    "2026-02-04_10-49-55.mp4",
    "2026-02-04_10-50-00.mp4",
    "2026-02-04_10-50-15.mp4",
]


class TestResult:
    """Track test results."""
    def __init__(self):
        self.passed = 0
        self.failed = 0
        self.errors = []

    def ok(self, msg):
        self.passed += 1
        print(f"  [PASS] {msg}")

    def fail(self, msg, error=None):
        self.failed += 1
        self.errors.append((msg, error))
        print(f"  [FAIL] {msg}")
        if error:
            print(f"         {error}")

    def summary(self):
        total = self.passed + self.failed
        print(f"\n{'='*60}")
        print(f"Results: {self.passed}/{total} passed, {self.failed} failed")
        if self.errors:
            print("\nFailed tests:")
            for msg, err in self.errors:
                print(f"  - {msg}: {err}")
        print(f"{'='*60}")
        return self.failed == 0


# ---------------------------------------------------------------------------
# Dummy CSV generation (new format matching SensorAnalyzer expectations)
# ---------------------------------------------------------------------------

def generate_dummy_csv(output_path: str, video_names: List[str]) -> str:
    """
    Generate a dummy CSV in the NEW format (Time, SensorType, Value1-3, Lat, Lon, Speed, Pothole)
    with timestamps spanning all provided video filenames.
    
    Nabha, Punjab GPS coordinates are used to match the production logs.
    """
    # Nabha, Punjab coordinates (from production logs)
    base_lat = 30.3783
    base_lon = 76.1535

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    with open(output_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Time', 'SensorType', 'Value1', 'Value2', 'Value3',
                         'Latitude', 'Longitude', 'Speed', 'Pothole'])

        for vname in video_names:
            # Parse video timestamp  (YYYY-MM-DD_HH-MM-SS.mp4)
            stem = Path(vname).stem
            parts = stem.split('_')
            date_parts = parts[0].split('-')
            time_parts = parts[1].split('-')
            base_dt = datetime(
                int(date_parts[0]), int(date_parts[1]), int(date_parts[2]),
                int(time_parts[0]), int(time_parts[1]), int(time_parts[2])
            )

            # Generate ~10 seconds of sensor data at 10 Hz
            for i in range(100):
                t = base_dt + timedelta(milliseconds=i * 100)
                time_str = t.strftime('%H:%M:%S') + f".{t.microsecond // 1000:03d}"
                lat = base_lat + random.uniform(-0.0001, 0.0001)
                lon = base_lon + random.uniform(-0.0001, 0.0001)
                speed = random.uniform(10, 40)
                pothole = 1 if random.random() < 0.05 else 0

                # Accelerometer row
                writer.writerow([
                    time_str, 'Accelerometer',
                    round(random.gauss(0, 2), 4),
                    round(random.gauss(0, 2), 4),
                    round(random.gauss(9.8, 2), 4),
                    round(lat, 6), round(lon, 6),
                    round(speed, 2), pothole
                ])
                # Gyroscope row
                writer.writerow([
                    time_str, 'Gyroscope',
                    round(random.gauss(0, 0.5), 4),
                    round(random.gauss(0, 0.5), 4),
                    round(random.gauss(0, 0.5), 4),
                    round(lat, 6), round(lon, 6),
                    round(speed, 2), pothole
                ])

    print(f"  Generated dummy CSV: {output_path} ({os.path.getsize(output_path) / 1024:.1f} KB)")
    return output_path


# ---------------------------------------------------------------------------
# Mock S3Manager that serves local files + can simulate missing files
# ---------------------------------------------------------------------------

class MockS3Manager:
    """
    S3Manager replacement backed by local files.
    
    `missing_keys` – set of S3 keys that should return 404 (simulates deleted files).
    `video_names` – restrict listing to only these filenames (simulates S3 listing).
    """

    def __init__(self, local_video_dir: str, local_csv_path: str,
                 date_str: str, device_id: str,
                 missing_keys: set = None,
                 video_names: list = None):
        self.local_video_dir = Path(local_video_dir)
        self.local_csv_path = Path(local_csv_path)
        self.date_str = date_str
        self.device_id = device_id
        self.missing_keys = missing_keys or set()
        self.video_names = video_names  # If None, list all .mp4 in dir
        self.bucket_name = "test-bucket"
        self.uploaded = {}
        self.deleted = set()

    # -- listing ------------------------------------------------------------

    def list_dates(self):
        return [self.date_str]

    def list_devices(self, date_str, videos_prefix='videos/', csv_prefix='csv/'):
        return [self.device_id]

    def list_prefixes(self, prefix, delimiter='/'):
        if 'videos/' in prefix and self.date_str in prefix and self.device_id not in prefix:
            return [f"videos/{self.date_str}/{self.device_id}/"]
        if 'csv/' in prefix and self.date_str in prefix and self.device_id not in prefix:
            return [f"csv/{self.date_str}/{self.device_id}/"]
        if 'videos/' in prefix and self.device_id in prefix:
            return []
        if 'csv/' in prefix and self.device_id in prefix:
            return []
        # top-level
        if prefix == 'videos/':
            return [f"videos/{self.date_str}/"]
        if prefix == 'csv/':
            return [f"csv/{self.date_str}/"]
        return []

    def list_objects(self, prefix, extension=None):
        if 'csv/' in prefix:
            key = f"csv/{self.date_str}/{self.device_id}/sensor_data.csv"
            return [{
                'key': key,
                'size': os.path.getsize(self.local_csv_path),
                'last_modified': datetime.utcnow(),
                'name': 'sensor_data.csv'
            }]
        if 'videos/' in prefix:
            objects = []
            # If video_names specified, only list those; otherwise list all .mp4
            if self.video_names is not None:
                filenames = self.video_names
            else:
                filenames = sorted(f.name for f in self.local_video_dir.glob('*.mp4'))
            for name in filenames:
                mp4 = self.local_video_dir / name
                key = f"videos/{self.date_str}/{self.device_id}/{name}"
                objects.append({
                    'key': key,
                    'size': os.path.getsize(mp4) if mp4.exists() else 0,
                    'last_modified': datetime.utcnow(),
                    'name': name
                })
            return objects
        return []

    # -- object operations --------------------------------------------------

    def object_exists(self, key):
        if key in self.missing_keys or key in self.deleted:
            return False
        name = os.path.basename(key)
        if name.endswith('.csv'):
            return self.local_csv_path.exists()
        return (self.local_video_dir / name).exists()

    def download_file(self, key, local_path):
        if key in self.missing_keys or key in self.deleted:
            raise ClientError(
                {'Error': {'Code': '404', 'Message': 'Not Found'}},
                'HeadObject'
            )
        name = os.path.basename(key)
        if name.endswith('.csv'):
            src = self.local_csv_path
        else:
            src = self.local_video_dir / name
        os.makedirs(os.path.dirname(local_path), exist_ok=True)
        shutil.copy2(str(src), local_path)
        return local_path

    def upload_file(self, local_path, key):
        self.uploaded[key] = local_path
        return f"s3://{self.bucket_name}/{key}"

    def upload_json(self, data, key):
        self.uploaded[key] = data
        return f"s3://{self.bucket_name}/{key}"

    def download_json(self, key):
        return None

    def delete_object(self, key):
        self.deleted.add(key)
        return True

    def get_s3_uri(self, key):
        return f"s3://{self.bucket_name}/{key}"


# ---------------------------------------------------------------------------
# Mock DynamoDB
# ---------------------------------------------------------------------------

class MockDynamoDBManager:
    """Minimal DynamoDB mock that tracks processed/skipped videos."""

    def __init__(self):
        self.processed = {}  # {(device, date): set(video_names)}
        self.skipped = {}
        self.tables_created = set()
        self.items = {}

    def create_table_if_not_exists(self, table_name, table_type=None):
        self.tables_created.add(table_name)

    def get_processed_videos_for_device(self, table_name, device_id, date_str):
        return self.processed.get((device_id, date_str), set())

    def mark_video_processed(self, table_name, device_id, date_str, video_name):
        key = (device_id, date_str)
        self.processed.setdefault(key, set()).add(video_name)

    def mark_video_skipped(self, table_name, device_id, date_str, video_name, reason=''):
        key = (device_id, date_str)
        self.skipped.setdefault(key, set()).add(video_name)

    def get_item(self, table_name, hex_id):
        return self.items.get((table_name, hex_id))

    def update_damage_metrics(self, table_name, hex_id, metrics, ttl_days=None):
        self.items[(table_name, hex_id)] = metrics

    def update_congestion_metrics(self, table_name, hex_id, metrics, ttl_days=None):
        self.items[(table_name, hex_id)] = metrics


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_retry_skips_404(results: TestResult):
    """Test that the retry decorator does NOT retry 404 errors."""
    print("\n" + "="*60)
    print("TEST 1: Retry decorator skips 404 errors")
    print("="*60)

    from src.utils.retry import retry_with_backoff
    import time

    call_count = 0

    @retry_with_backoff(max_retries=3, initial_delay=0.01, backoff_factor=2)
    def fake_download():
        nonlocal call_count
        call_count += 1
        raise ClientError(
            {'Error': {'Code': '404', 'Message': 'Not Found'}},
            'HeadObject'
        )

    try:
        fake_download()
        results.fail("Expected ClientError was not raised")
    except ClientError as e:
        if call_count == 1:
            results.ok(f"404 raised immediately, no retries (call_count={call_count})")
        else:
            results.fail(f"404 was retried {call_count - 1} times instead of 0")

    # Also test that transient errors ARE still retried
    call_count = 0

    @retry_with_backoff(max_retries=3, initial_delay=0.01, backoff_factor=2)
    def transient_fail():
        nonlocal call_count
        call_count += 1
        if call_count < 3:
            raise ClientError(
                {'Error': {'Code': '500', 'Message': 'Internal Server Error'}},
                'GetObject'
            )
        return "success"

    result = transient_fail()
    if result == "success" and call_count == 3:
        results.ok(f"Transient 500 retried correctly (succeeded on attempt {call_count})")
    else:
        results.fail(f"Transient retry misbehaved: result={result}, calls={call_count}")


def test_object_exists_check(results: TestResult):
    """Test that object_exists returns False for missing S3 keys."""
    print("\n" + "="*60)
    print("TEST 2: object_exists check for missing files")
    print("="*60)

    # Create a temp dir with a real file
    with tempfile.TemporaryDirectory() as tmpdir:
        real_file = os.path.join(tmpdir, "real.mp4")
        with open(real_file, 'w') as f:
            f.write("fake video data")

        csv_file = os.path.join(tmpdir, "data.csv")
        with open(csv_file, 'w') as f:
            f.write("fake csv")

        mock_s3 = MockS3Manager(
            tmpdir, csv_file, DATE_STR, DEVICE_ID,
            missing_keys={f"videos/{DATE_STR}/{DEVICE_ID}/gone.mp4"}
        )

        key_exists = f"videos/{DATE_STR}/{DEVICE_ID}/real.mp4"
        key_missing = f"videos/{DATE_STR}/{DEVICE_ID}/gone.mp4"

        if mock_s3.object_exists(key_exists):
            results.ok("object_exists=True for existing file")
        else:
            results.fail("object_exists returned False for existing file")

        if not mock_s3.object_exists(key_missing):
            results.ok("object_exists=False for missing file")
        else:
            results.fail("object_exists returned True for missing file")


def test_process_device_handles_missing_video(results: TestResult):
    """
    Core test: Simulates the production 404 scenario.
    
    - 5 videos are listed
    - 1 video is marked as missing (simulates deleted/stale listing)
    - Verifies that:
      a) The pipeline does NOT crash
      b) Missing video is counted as failed
      c) Other videos continue processing
    """
    print("\n" + "="*60)
    print("TEST 3: process_device handles missing video gracefully")
    print("="*60)

    if not VIDEO_DIR.exists():
        results.fail("Video directory 2026-02-04/ not found", str(VIDEO_DIR))
        return

    videos = sorted([f for f in os.listdir(VIDEO_DIR) if f.endswith('.mp4')])[:5]
    if len(videos) < 3:
        results.fail(f"Need at least 3 videos, found {len(videos)}")
        return

    print(f"  Using {len(videos)} videos: {videos}")

    # Pick one video to be "missing" on S3 (4th video, matching production failure pattern)
    missing_video = videos[3] if len(videos) > 3 else videos[-1]
    missing_key = f"videos/{DATE_STR}/{DEVICE_ID}/{missing_video}"
    print(f"  Simulating 404 for: {missing_video}")

    # Create temp workspace & CSV
    with tempfile.TemporaryDirectory() as tmpdir:
        csv_path = os.path.join(tmpdir, "sensor_data.csv")
        generate_dummy_csv(csv_path, videos)

        # Create mock S3 with one missing video
        mock_s3 = MockS3Manager(
            str(VIDEO_DIR), csv_path, DATE_STR, DEVICE_ID,
            missing_keys={missing_key},
            video_names=videos
        )

        mock_db = MockDynamoDBManager()

        # Build a minimal BatchProcessor-like object to test process_device
        # We mock just enough of the pipeline to test the download/skip logic
        from src.config.processing_config import ProcessingConfig

        proc_config = ProcessingConfig()
        proc_config.local_tmp_base = os.path.join(tmpdir, 'work')
        proc_config.vehicle_model_path = ''
        proc_config.damage_model_path = ''

        from src.data.local_storage import LocalStorageManager
        storage = LocalStorageManager(proc_config)

        # Import process_device logic inline to test with mocks
        # We'll call the actual method on a partially-mocked BatchProcessor

        # Since BatchProcessor.__init__ has heavy deps, we mock the whole class
        # and only test process_device with our mocks
        from src.main import BatchProcessor

        # Create a mock processor without calling __init__
        processor = object.__new__(BatchProcessor)
        processor.s3 = mock_s3
        processor.db = mock_db
        processor.storage = storage
        processor.proc_config = proc_config
        processor.processed_videos_table = "test_processed_videos"

        # Mock sensor_analyzer
        mock_sensor = MagicMock()
        mock_sensor.analyze_sensor_data.return_value = {
            'sensor_averages': {
                'acc_x_avg': 0.1, 'acc_y_avg': 0.2, 'acc_z_avg': 9.8,
                'gyro_x_avg': 0.0, 'gyro_y_avg': 0.0, 'gyro_z_avg': 0.0
            },
            'derived_metrics': {
                'roughness_index': 1.5, 'spike_index': 0.1,
                'vertical_displacement': 0.05, 'jerk_magnitude': 0.8,
                'ride_comfort_score': 72.0
            },
            'velocity_avg': 25.0,
            'location': {'lat': 30.3783, 'lon': 76.1535},
            'sample_count': 500
        }
        processor.sensor_analyzer = mock_sensor

        # Mock process_video to return a dummy success result
        def fake_process_video(video_path, csv_path, csv_data, date_str, device_id):
            video_name = os.path.basename(video_path)
            return ({
                'event_id': f'{device_id}_{video_name}',
                'device_id': device_id,
                'timestamp': datetime.utcnow().isoformat(),
                'date': date_str,
                'video_name': video_name,
                'video_url': f's3://test/{video_name}',
                'annotated_video_url': None,
                'location': {'lat': 30.3783, 'lon': 76.1535, 'hex_id': '8a3d10d14d2ffff'},
                'aggregated_metrics': {
                    'total_vehicle_count': 10,
                    'road_damage_counts': {'potholes': 3},
                    'road_damage_area_avg': 0.05,
                    'total_vehicle_count_avg': 5.0,
                    'vehicle_coverage_avg': 0.15,
                    'damage_severity_score': 12.5,
                    'traffic_density': 5.0,
                },
                'sensor_data': csv_data,
                'pothole_events': [{'id': 1}],
            }, 'success', None)

        processor.process_video = fake_process_video

        # Mock upload_to_dynamodb
        processor.upload_to_dynamodb = MagicMock(return_value=True)

        # Run process_device
        try:
            stats = processor.process_device(DATE_STR, DEVICE_ID)
        except Exception as e:
            results.fail(f"process_device crashed (the bug is NOT fixed!): {e}")
            import traceback
            traceback.print_exc()
            return

        print(f"  Stats: {stats}")

        expected_processed = len(videos) - 1  # all except missing
        expected_failed = 1  # the missing one

        if stats.get('processed', 0) == expected_processed:
            results.ok(f"Processed {expected_processed} videos (correct)")
        else:
            results.fail(
                f"Expected {expected_processed} processed, got {stats.get('processed', 0)}")

        if stats.get('failed', 0) == expected_failed:
            results.ok(f"Failed {expected_failed} video (correct — the missing one)")
        else:
            results.fail(
                f"Expected {expected_failed} failed, got {stats.get('failed', 0)}")

        # Verify the missing video was NOT marked as processed
        processed_set = mock_db.processed.get((DEVICE_ID, DATE_STR), set())
        if missing_video not in processed_set:
            results.ok(f"Missing video '{missing_video}' correctly NOT marked as processed")
        else:
            results.fail(f"Missing video was incorrectly marked as processed")

        # Verify OTHER videos were marked as processed
        for v in videos:
            if v == missing_video:
                continue
            if v in processed_set:
                results.ok(f"Video '{v}' correctly marked as processed")
            else:
                results.fail(f"Video '{v}' was NOT marked as processed")


def test_csv_data_generation(results: TestResult):
    """Test that generated CSV data can be parsed by SensorAnalyzer."""
    print("\n" + "="*60)
    print("TEST 4: Dummy CSV data is valid for SensorAnalyzer")
    print("="*60)

    with tempfile.TemporaryDirectory() as tmpdir:
        csv_path = os.path.join(tmpdir, "test_sensor.csv")
        generate_dummy_csv(csv_path, VIDEO_NAMES[:2])

        try:
            from src.processing.sensor_analyzer import SensorAnalyzer
            from src.config.processing_config import ProcessingConfig

            config = ProcessingConfig()
            analyzer = SensorAnalyzer(config)
            result = analyzer.analyze_sensor_data(csv_path)

            if result is None:
                results.fail("analyze_sensor_data returned None")
                return

            results.ok(f"CSV parsed: {result['sample_count']} samples")

            loc = result.get('location', {})
            lat, lon = loc.get('lat', 0), loc.get('lon', 0)
            if 30.0 < lat < 31.0 and 76.0 < lon < 77.0:
                results.ok(f"Location correct: ({lat:.4f}, {lon:.4f}) — Nabha, Punjab")
            else:
                results.fail(f"Location unexpected: ({lat}, {lon})")

            vel = result.get('velocity_avg', -1)
            if 5 < vel < 50:
                results.ok(f"Velocity average reasonable: {vel:.1f} km/h")
            else:
                results.fail(f"Velocity unexpected: {vel}")

            derived = result.get('derived_metrics', {})
            if 'roughness_index' in derived and 'ride_comfort_score' in derived:
                results.ok(f"Derived metrics present (roughness={derived['roughness_index']:.3f}, comfort={derived['ride_comfort_score']:.1f})")
            else:
                results.fail("Missing derived metrics")

        except Exception as e:
            results.fail(f"SensorAnalyzer failed: {e}")
            import traceback
            traceback.print_exc()


def test_all_videos_missing(results: TestResult):
    """Test that process_device handles ALL videos being missing gracefully."""
    print("\n" + "="*60)
    print("TEST 5: All videos missing — no crash")
    print("="*60)

    if not VIDEO_DIR.exists():
        results.fail("Video directory 2026-02-04/ not found")
        return

    videos = sorted([f for f in os.listdir(VIDEO_DIR) if f.endswith('.mp4')])[:3]

    # ALL videos are missing
    missing_keys = {
        f"videos/{DATE_STR}/{DEVICE_ID}/{v}" for v in videos
    }

    with tempfile.TemporaryDirectory() as tmpdir:
        csv_path = os.path.join(tmpdir, "sensor_data.csv")
        generate_dummy_csv(csv_path, videos)

        mock_s3 = MockS3Manager(
            str(VIDEO_DIR), csv_path, DATE_STR, DEVICE_ID,
            missing_keys=missing_keys,
            video_names=videos
        )
        mock_db = MockDynamoDBManager()

        from src.config.processing_config import ProcessingConfig
        from src.data.local_storage import LocalStorageManager
        from src.main import BatchProcessor

        proc_config = ProcessingConfig()
        proc_config.local_tmp_base = os.path.join(tmpdir, 'work')

        processor = object.__new__(BatchProcessor)
        processor.s3 = mock_s3
        processor.db = mock_db
        processor.storage = LocalStorageManager(proc_config)
        processor.proc_config = proc_config
        processor.processed_videos_table = "test_processed_videos"
        processor.sensor_analyzer = MagicMock()
        processor.sensor_analyzer.analyze_sensor_data.return_value = {
            'sensor_averages': {}, 'derived_metrics': {},
            'velocity_avg': 0, 'location': {'lat': 30.3783, 'lon': 76.1535},
            'sample_count': 100
        }
        processor.process_video = MagicMock(return_value=(None, 'error', 'not reached'))
        processor.upload_to_dynamodb = MagicMock(return_value=True)

        try:
            stats = processor.process_device(DATE_STR, DEVICE_ID)
            if stats['failed'] == len(videos):
                results.ok(f"All {len(videos)} videos correctly failed (no crash)")
            else:
                results.fail(f"Expected {len(videos)} failed, got {stats}")
            if stats['processed'] == 0:
                results.ok("0 processed (correct)")
            else:
                results.fail(f"Expected 0 processed, got {stats['processed']}")
        except Exception as e:
            results.fail(f"Crashed on all-missing scenario: {e}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("="*60)
    print("BATCH PROCESSING 404 FIX — TEST SUITE")
    print(f"Date: {datetime.now().isoformat()}")
    print(f"Video dir: {VIDEO_DIR} (exists={VIDEO_DIR.exists()})")
    print("="*60)

    results = TestResult()

    test_retry_skips_404(results)
    test_object_exists_check(results)
    test_csv_data_generation(results)
    test_process_device_handles_missing_video(results)
    test_all_videos_missing(results)

    success = results.summary()
    return 0 if success else 1


if __name__ == '__main__':
    sys.exit(main())
