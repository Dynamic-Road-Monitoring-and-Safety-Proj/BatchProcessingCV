#!/usr/bin/env python3
"""
Local pipeline runner — simulates the EC2 batch processing pipeline locally.

Uses:
  - Real video files from 2026-02-04/
  - Dummy CSV sensor data from test_data/csv/
  - Mock YOLO models (returns random detections — no GPU / model weights needed)
  - Mock S3 (serves from local filesystem)
  - Mock DynamoDB (in-memory)
  - Real: SensorAnalyzer, EventMerger, MetricsCalculator, VideoProcessor (OpenCV)

Usage:
  python tests/run_local_pipeline.py                     # process first 5 videos
  python tests/run_local_pipeline.py --videos 10         # process 10 videos
  python tests/run_local_pipeline.py --videos all        # process all 24 videos
  python tests/run_local_pipeline.py --no-frames         # skip frame extraction (fast)
"""

import os
import sys
import json
import time
import shutil
import random
import argparse
import tempfile
import warnings
from pathlib import Path
from datetime import datetime, timedelta
from unittest.mock import MagicMock
from typing import Dict, Any, List, Optional

# ---------------------------------------------------------------------------
# Project bootstrap
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))

# Pre-mock heavy deps
import types
for _mod in ('prophet', 'prophet.Prophet'):
    if _mod not in sys.modules:
        sys.modules[_mod] = types.ModuleType(_mod)
        if _mod == 'prophet':
            sys.modules[_mod].Prophet = type('Prophet', (), {})

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DATE_STR = "04-02-2026"
DEVICE_ID = "542aab7d"
VIDEO_DIR = PROJECT_ROOT / "2026-02-04"
CSV_DIR = PROJECT_ROOT / "test_data" / "csv" / DATE_STR / DEVICE_ID

# Suppress numpy warnings
warnings.filterwarnings('ignore', category=RuntimeWarning, module='numpy')


# ---------------------------------------------------------------------------
# Mock S3 backed by local files
# ---------------------------------------------------------------------------

class LocalS3Manager:
    """S3Manager replacement that reads/writes from local filesystem."""

    def __init__(self, video_dir: Path, csv_dir: Path, output_dir: Path,
                 date_str: str, device_id: str, video_filter: list = None):
        self.video_dir = video_dir
        self.csv_dir = csv_dir
        self.output_dir = output_dir
        self.date_str = date_str
        self.device_id = device_id
        self.video_filter = video_filter  # Only list these videos if set
        self.bucket_name = "local-test"
        self.uploaded = {}
        self.deleted = set()

    def list_dates(self):
        return [self.date_str]

    def list_devices(self, date_str, videos_prefix='videos/', csv_prefix='csv/'):
        return [self.device_id]

    def list_objects(self, prefix, extension=None):
        if 'csv/' in prefix:
            # Return the combined sensor_data.csv
            csv_path = self.csv_dir / "sensor_data.csv"
            if csv_path.exists():
                return [{
                    'key': f"csv/{self.date_str}/{self.device_id}/sensor_data.csv",
                    'size': csv_path.stat().st_size,
                    'last_modified': datetime.utcnow(),
                    'name': 'sensor_data.csv'
                }]
            return []
        if 'videos/' in prefix:
            objects = []
            if self.video_filter:
                names = self.video_filter
            else:
                names = sorted(f.name for f in self.video_dir.glob('*.mp4'))
            for name in names:
                mp4 = self.video_dir / name
                key = f"videos/{self.date_str}/{self.device_id}/{name}"
                if key not in self.deleted:
                    objects.append({
                        'key': key,
                        'size': mp4.stat().st_size if mp4.exists() else 0,
                        'last_modified': datetime.utcnow(),
                        'name': name
                    })
            return objects
        return []

    def object_exists(self, key):
        if key in self.deleted:
            return False
        name = os.path.basename(key)
        if name.endswith('.csv'):
            return (self.csv_dir / name).exists() or (self.csv_dir / "sensor_data.csv").exists()
        return (self.video_dir / name).exists()

    def download_file(self, key, local_path):
        name = os.path.basename(key)
        if name.endswith('.csv'):
            src = self.csv_dir / name
            if not src.exists():
                src = self.csv_dir / "sensor_data.csv"
        else:
            src = self.video_dir / name
        os.makedirs(os.path.dirname(local_path), exist_ok=True)
        # Use symlink for videos (avoid copying large files)
        if name.endswith('.mp4') and not os.path.exists(local_path):
            os.symlink(str(src), local_path)
        else:
            shutil.copy2(str(src), local_path)
        return local_path

    def upload_file(self, local_path, key):
        dest = self.output_dir / key
        os.makedirs(dest.parent, exist_ok=True)
        if os.path.exists(local_path):
            shutil.copy2(local_path, str(dest))
        self.uploaded[key] = str(dest)
        return f"s3://{self.bucket_name}/{key}"

    def upload_json(self, data, key):
        dest = self.output_dir / key
        os.makedirs(dest.parent, exist_ok=True)
        with open(dest, 'w') as f:
            json.dump(data, f, indent=2, default=str)
        self.uploaded[key] = str(dest)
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

class LocalDynamoDBManager:
    """In-memory DynamoDB mock that saves results to JSON."""

    def __init__(self, output_dir: Path):
        self.output_dir = output_dir
        self.processed = {}
        self.skipped = {}
        self.tables = {}
        self.items = {}

    def create_table_if_not_exists(self, table_name, table_type=None):
        if table_name not in self.tables:
            self.tables[table_name] = table_type
            print(f"  [DynamoDB] Created table: {table_name} ({table_type})")

    def get_processed_videos_for_device(self, table_name, device_id, date_str):
        return self.processed.get((device_id, date_str), set())

    def mark_video_processed(self, table_name, device_id, date_str, video_name):
        key = (device_id, date_str)
        self.processed.setdefault(key, set()).add(video_name)
        print(f"  [DynamoDB] Marked processed: {video_name}")

    def mark_video_skipped(self, table_name, device_id, date_str, video_name, reason=''):
        key = (device_id, date_str)
        self.skipped.setdefault(key, set()).add(video_name)
        print(f"  [DynamoDB] Marked skipped: {video_name} ({reason})")

    def get_item(self, table_name, hex_id):
        return self.items.get((table_name, hex_id))

    def update_damage_metrics(self, table_name, hex_id, metrics, ttl_days=None):
        self.items[(table_name, hex_id)] = metrics
        n_potholes = metrics.get('total_potholes', 0)
        severity = metrics.get('damage_severity_score', 0)
        print(f"  [DynamoDB] Damage → {table_name} hex={hex_id[:12]}... "
              f"potholes={n_potholes} severity={severity:.1f}")

    def update_congestion_metrics(self, table_name, hex_id, metrics, ttl_days=None):
        self.items[(table_name, hex_id)] = metrics
        speed = metrics.get('velocity_avg', 0)
        vehicles = metrics.get('vehicle_count_avg', 0)
        print(f"  [DynamoDB] Congestion → {table_name} hex={hex_id[:12]}... "
              f"speed={speed:.1f}km/h vehicles={vehicles:.1f}")

    def save_summary(self, filepath: str):
        """Save all DynamoDB data to JSON for inspection."""
        summary = {
            'tables_created': list(self.tables.keys()),
            'processed_videos': {
                f"{k[0]}_{k[1]}": list(v) for k, v in self.processed.items()
            },
            'skipped_videos': {
                f"{k[0]}_{k[1]}": list(v) for k, v in self.skipped.items()
            },
            'items_count': len(self.items),
            'damage_items': {},
            'congestion_items': {},
        }
        for (table, hex_id), data in self.items.items():
            if 'damage' in table:
                summary['damage_items'][hex_id] = data
            else:
                summary['congestion_items'][hex_id] = data

        with open(filepath, 'w') as f:
            json.dump(summary, f, indent=2, default=str)
        print(f"\n  DynamoDB summary saved to: {filepath}")


# ---------------------------------------------------------------------------
# Mock Detection Model
# ---------------------------------------------------------------------------

class MockDetectionModel:
    """
    Returns random but structurally correct detections.
    No YOLO, no GPU, no model weights needed.
    """

    VEHICLE_CLASSES = ['car', 'truck', 'bus', 'motorcycle', 'auto_rickshaw', 'bicycle']
    DAMAGE_CLASSES = ['pothole', 'road_crack', 'barricade']

    def __init__(self):
        random.seed(42)

    def reset_trackers(self):
        pass

    def detect_batch_parallel(self, frames, frame_area, use_tracking=True):
        vehicle_results = []
        damage_results = []

        for frame in frames:
            # Random vehicles (2-8 per frame)
            n_vehicles = random.randint(2, 8)
            vehicles = {}
            for _ in range(n_vehicles):
                cls = random.choice(self.VEHICLE_CLASSES)
                vehicles[cls] = vehicles.get(cls, 0) + 1
            vehicles['total_vehicle_count'] = n_vehicles
            vehicles['total_vehicle_coverage'] = random.uniform(0.05, 0.35)
            vehicle_results.append(vehicles)

            # Random damage (0-3 per frame, ~30% chance of pothole)
            n_damage = random.randint(0, 3)
            damage = {
                'potholes': 0, 'road_cracks': 0, 'barricades': 0, 'bad_road': 0,
                'total_damage_area': 0.0,
                'bboxes': [], 'confidences': [], 'labels': []
            }
            for _ in range(n_damage):
                cls = random.choice(self.DAMAGE_CLASSES)
                conf = random.uniform(0.3, 0.95)
                x1, y1 = random.randint(50, 400), random.randint(200, 600)
                w, h = random.randint(30, 150), random.randint(20, 100)
                if cls == 'pothole':
                    damage['potholes'] += 1
                    damage['bboxes'].append([x1, y1, x1+w, y1+h])
                    damage['confidences'].append(conf)
                    damage['labels'].append(cls)
                elif cls == 'road_crack':
                    damage['road_cracks'] += 1
                elif cls == 'barricade':
                    damage['barricades'] += 1
            damage['total_damage_area'] = random.uniform(0, 0.05) if n_damage > 0 else 0
            damage_results.append(damage)

        return vehicle_results, damage_results

    def unload_models(self):
        pass


# ---------------------------------------------------------------------------
# Build and run the pipeline
# ---------------------------------------------------------------------------

def run_pipeline(num_videos: int = 5, extract_frames: bool = True):
    """
    Run the batch processing pipeline locally.
    
    Args:
        num_videos: Number of videos to process (0 = all)
        extract_frames: Whether to actually extract frames via OpenCV
    """
    print("=" * 70)
    print("LOCAL PIPELINE RUNNER — Simulating EC2 Batch Processing")
    print(f"Date: {datetime.now().isoformat()}")
    print(f"Videos: {VIDEO_DIR}")
    print(f"CSVs:   {CSV_DIR}")
    print("=" * 70)

    if not VIDEO_DIR.exists():
        print(f"ERROR: Video directory not found: {VIDEO_DIR}")
        return False

    if not CSV_DIR.exists() or not (CSV_DIR / "sensor_data.csv").exists():
        print(f"ERROR: CSV data not found. Run test_data/generate_dummy_csv.py first.")
        return False

    # List available videos
    all_videos = sorted(f.name for f in VIDEO_DIR.glob('*.mp4'))
    if num_videos > 0:
        videos_to_process = all_videos[:num_videos]
    else:
        videos_to_process = all_videos
    print(f"\nProcessing {len(videos_to_process)}/{len(all_videos)} videos")

    # Setup output directory
    output_dir = PROJECT_ROOT / "test_data" / "output" / DATE_STR
    output_dir.mkdir(parents=True, exist_ok=True)

    # Setup temp working directory
    work_dir = PROJECT_ROOT / "test_data" / "work"
    work_dir.mkdir(parents=True, exist_ok=True)

    # Initialize components
    from src.config.processing_config import ProcessingConfig
    from src.data.local_storage import LocalStorageManager
    from src.processing.sensor_analyzer import SensorAnalyzer
    from src.processing.event_merger import EventMerger
    from src.processing.metrics_calculator import MetricsCalculator
    from src.processing.location_utils import LocationUtils
    from src.processing.video_processor import VideoProcessor
    from src.main import BatchProcessor

    proc_config = ProcessingConfig()
    proc_config.local_tmp_base = str(work_dir)
    proc_config.vehicle_model_path = ''
    proc_config.damage_model_path = ''
    proc_config.default_city = 'nabha'

    # Create processor without calling __init__
    processor = object.__new__(BatchProcessor)
    processor.s3 = LocalS3Manager(VIDEO_DIR, CSV_DIR, output_dir, DATE_STR, DEVICE_ID,
                                   video_filter=videos_to_process)
    processor.db = LocalDynamoDBManager(output_dir)
    processor.storage = LocalStorageManager(proc_config)
    processor.proc_config = proc_config
    processor.processed_videos_table = "test_processed_videos"
    processor.sensor_analyzer = SensorAnalyzer(proc_config)
    processor.event_merger = EventMerger(event_window_seconds=2.5)
    processor.metrics_calculator = MetricsCalculator(proc_config)
    processor.location_utils = LocationUtils(proc_config)
    processor.detection_model = MockDetectionModel()
    processor.video_annotator = None  # Skip annotation for local test
    processor.aggregator = MagicMock()

    # Mock city utils
    from src.processing.city_location_utils import CityLocationUtils
    processor.city_utils = MagicMock(spec=CityLocationUtils)
    processor.city_utils.get_city_and_state.return_value = ('nabha', 'punjab')
    processor.city_utils.get_sanitized_city_name.side_effect = lambda c: (c or 'unknown').lower().replace(' ', '_')

    # Mock prophet model
    processor.prophet_model = MagicMock()

    if extract_frames:
        processor.video_processor = VideoProcessor(proc_config)
    else:
        # Mock video processor for fast testing
        mock_vp = MagicMock()
        mock_vp.get_video_metadata.return_value = {
            'width': 1920, 'height': 1080, 'fps': 30, 'frame_count': 300
        }
        import numpy as np
        # Return 10 dummy frames per video
        dummy_frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        mock_vp.extract_frames_batched.return_value = [
            [(i*4, dummy_frame) for i in range(8)]  # 1 batch of 8 frames
        ]
        mock_vp.calculate_frame_area.return_value = 1920 * 1080
        processor.video_processor = mock_vp

    # Create processed videos tracking table
    processor.db.create_table_if_not_exists(processor.processed_videos_table, 'processed_videos')

    # --------------- Run the pipeline ---------------

    print(f"\n{'─'*70}")
    print(f"Starting pipeline for device {DEVICE_ID}, date {DATE_STR}")
    print(f"{'─'*70}")

    t_start = time.time()

    try:
        stats = processor.process_device(DATE_STR, DEVICE_ID)
    except Exception as e:
        print(f"\nFATAL ERROR: {e}")
        import traceback
        traceback.print_exc()
        return False

    elapsed = time.time() - t_start

    # --------------- Results ---------------

    print(f"\n{'='*70}")
    print(f"PIPELINE COMPLETE — {elapsed:.1f}s")
    print(f"{'='*70}")
    print(f"  Processed: {stats.get('processed', 0)} videos")
    print(f"  Skipped:   {stats.get('skipped', 0)} videos")
    print(f"  Failed:    {stats.get('failed', 0)} videos")

    # Save DynamoDB summary
    db_summary_path = str(output_dir / "dynamodb_summary.json")
    processor.db.save_summary(db_summary_path)

    # Show uploaded files
    if processor.s3.uploaded:
        print(f"\n  Uploaded files:")
        for key, path in processor.s3.uploaded.items():
            print(f"    {key}")

    # Show deleted files (originals)
    if processor.s3.deleted:
        print(f"\n  Deleted from S3 (originals):")
        for key in sorted(processor.s3.deleted):
            print(f"    {key}")

    # Show processed videos
    processed_set = processor.db.processed.get((DEVICE_ID, DATE_STR), set())
    if processed_set:
        print(f"\n  Processed videos ({len(processed_set)}):")
        for v in sorted(processed_set):
            print(f"    ✓ {v}")

    print(f"\n  Output directory: {output_dir}")
    print(f"  DynamoDB summary: {db_summary_path}")

    # Cleanup work directory
    if work_dir.exists():
        shutil.rmtree(str(work_dir), ignore_errors=True)

    return stats.get('failed', 0) == 0


def main():
    parser = argparse.ArgumentParser(description='Run batch processing pipeline locally')
    parser.add_argument('--videos', default='5',
                        help='Number of videos to process (default: 5, use "all" for all)')
    parser.add_argument('--no-frames', action='store_true',
                        help='Skip real frame extraction (use dummy frames for speed)')
    args = parser.parse_args()

    num_videos = 0 if args.videos.lower() == 'all' else int(args.videos)
    success = run_pipeline(num_videos=num_videos, extract_frames=not args.no_frames)
    sys.exit(0 if success else 1)


if __name__ == '__main__':
    main()
