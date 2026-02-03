#!/usr/bin/env python3
"""
Test script for processing specific videos.
Useful for debugging and testing individual video files.

Usage:
    python tests/test_specific_videos.py --date 31-01-2026 --device 542aab7d --video 2026-01-26_22-06-05.mp4
    python tests/test_specific_videos.py --date 31-01-2026 --device 542aab7d  # Process all videos for device
    python tests/test_specific_videos.py --list-skipped  # List all skipped videos
    python tests/test_specific_videos.py --retry-skipped  # Retry all skipped videos
"""

import argparse
import sys
import os
from pathlib import Path

# Add project root to path
project_root = str(Path(__file__).parent.parent.resolve())
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.config.aws_config import AWSConfig
from src.config.processing_config import ProcessingConfig
from src.config.preferences import UserPreferences
from src.data.s3_manager import S3Manager
from src.data.local_storage import LocalStorage
from src.database.dynamodb_manager import DynamoDBManager
from src.database.aggregator import MetricsAggregator
from src.processing.sensor_analyzer import SensorAnalyzer
from src.processing.event_merger import EventMerger
from src.utils.logger import get_logger

logger = get_logger(__name__)


def list_skipped_videos(db: DynamoDBManager, table_name: str):
    """List all skipped videos that can be retried."""
    try:
        table = db.dynamodb.Table(table_name)
        response = table.scan(
            FilterExpression='#status = :skipped',
            ExpressionAttributeNames={'#status': 'status'},
            ExpressionAttributeValues={':skipped': 'skipped'}
        )
        
        items = response.get('Items', [])
        if not items:
            print("No skipped videos found.")
            return []
        
        print(f"\n{'='*80}")
        print(f"Found {len(items)} skipped videos:")
        print(f"{'='*80}")
        
        for item in items:
            print(f"  Device: {item.get('device_id')}")
            print(f"  Video:  {item.get('video_name')}")
            print(f"  Date:   {item.get('date')}")
            print(f"  Reason: {item.get('skip_reason', 'unknown')}")
            print(f"  Skipped at: {item.get('skipped_at')}")
            print("-" * 40)
        
        return items
    except Exception as e:
        logger.error(f"Error listing skipped videos: {e}")
        return []


def clear_skipped_status(db: DynamoDBManager, table_name: str, device_id: str, video_name: str):
    """Clear skipped status for a video so it can be reprocessed."""
    try:
        video_key = f"{device_id}#{video_name}"
        table = db.dynamodb.Table(table_name)
        
        # Delete the skipped record so it will be picked up again
        table.delete_item(
            Key={
                'device_id': device_id,
                'video_key': video_key
            }
        )
        print(f"Cleared skipped status for: {video_name}")
        return True
    except Exception as e:
        logger.error(f"Error clearing skipped status: {e}")
        return False


def test_csv_parsing(csv_path: str, video_filename: str):
    """Test CSV parsing and timestamp alignment for a video."""
    from src.processing.event_merger import EventMerger
    
    merger = EventMerger()
    
    # Extract video timestamp
    video_ts = merger.extract_video_timestamp(video_filename)
    print(f"\nVideo filename: {video_filename}")
    print(f"Parsed video timestamp: {video_ts}")
    
    if not os.path.exists(csv_path):
        print(f"CSV file not found: {csv_path}")
        return
    
    # Load CSV
    import pandas as pd
    df = pd.read_csv(csv_path, sep=None, engine='python', on_bad_lines='skip')
    
    print(f"\nCSV Columns: {list(df.columns)}")
    print(f"CSV Rows: {len(df)}")
    
    # Check for Time column
    if 'Time' in df.columns:
        print(f"\nFirst 5 Time values:")
        print(df['Time'].head())
        print(f"\nLast 5 Time values:")
        print(df['Time'].tail())
    
    # Check for timestamp column
    if 'timestamp' in df.columns:
        print(f"\nFirst 5 timestamps:")
        print(df['timestamp'].head())
        
        # Parse first timestamp
        try:
            first_ts = pd.to_datetime(df['timestamp'].iloc[0])
            last_ts = pd.to_datetime(df['timestamp'].iloc[-1])
            print(f"\nCSV time range: {first_ts} to {last_ts}")
            
            if video_ts:
                print(f"\nVideo start time: {video_ts}")
                print(f"Time difference (video - csv_start): {video_ts - first_ts}")
        except Exception as e:
            print(f"Error parsing timestamps: {e}")
    
    # Check for Pothole_flag
    if 'Pothole_flag' in df.columns or 'Pothole' in df.columns:
        pothole_col = 'Pothole_flag' if 'Pothole_flag' in df.columns else 'Pothole'
        pothole_count = (df[pothole_col] == 1).sum()
        print(f"\nPothole triggers in CSV: {pothole_count}")
    
    return df


def main():
    parser = argparse.ArgumentParser(description='Test specific video processing')
    parser.add_argument('--date', type=str, help='Date string (dd-mm-yyyy)')
    parser.add_argument('--device', type=str, help='Device ID')
    parser.add_argument('--video', type=str, help='Video filename')
    parser.add_argument('--list-skipped', action='store_true', help='List all skipped videos')
    parser.add_argument('--retry-skipped', action='store_true', help='Clear skipped status to retry')
    parser.add_argument('--test-csv', type=str, help='Test CSV parsing for a local CSV file')
    parser.add_argument('--local-video', type=str, help='Path to local video file for testing')
    
    args = parser.parse_args()
    
    # Initialize configs
    aws_config = AWSConfig()
    proc_config = ProcessingConfig()
    preferences = UserPreferences()
    
    # Initialize managers
    s3 = S3Manager(aws_config)
    aggregator = MetricsAggregator(proc_config)
    db = DynamoDBManager(aws_config, aggregator)
    
    processed_videos_table = proc_config.processed_videos_table
    
    if args.list_skipped:
        list_skipped_videos(db, processed_videos_table)
        return
    
    if args.retry_skipped:
        skipped = list_skipped_videos(db, processed_videos_table)
        if skipped:
            confirm = input("\nClear skipped status for all videos? (y/n): ")
            if confirm.lower() == 'y':
                for item in skipped:
                    clear_skipped_status(
                        db, processed_videos_table,
                        item['device_id'], item['video_name']
                    )
                print("\nDone! Run the batch processor to retry these videos.")
        return
    
    if args.test_csv:
        video_file = args.video or "2026-01-26_22-06-05.mp4"
        test_csv_parsing(args.test_csv, video_file)
        return
    
    if not args.date or not args.device:
        parser.print_help()
        print("\nError: --date and --device are required for video testing")
        return
    
    # List videos for the device
    video_prefix = f"videos/{args.date}/{args.device}/"
    print(f"\nListing videos in: s3://{aws_config.s3_bucket_name}/{video_prefix}")
    
    video_objects = s3.list_objects(video_prefix, extension='.mp4')
    
    if not video_objects:
        print("No videos found!")
        return
    
    # Filter original videos (not annotated)
    original_videos = [
        v for v in video_objects 
        if '_annotated' not in v['name'] 
        and not v['name'].startswith('.trashed-')
        and not v['name'].startswith('.')
    ]
    
    print(f"\nFound {len(original_videos)} original videos:")
    for v in original_videos[:10]:
        print(f"  - {v['name']} ({v.get('size', 0) / 1024:.1f} KB)")
    if len(original_videos) > 10:
        print(f"  ... and {len(original_videos) - 10} more")
    
    # Check processing status
    processed = db.get_processed_videos_for_device(processed_videos_table, args.device, args.date)
    processed_with_skipped = db.get_processed_videos_for_device(
        processed_videos_table, args.device, args.date, include_skipped=True
    )
    
    skipped_videos = set(processed_with_skipped) - set(processed)
    
    print(f"\nProcessing status:")
    print(f"  Processed: {len(processed)}")
    print(f"  Skipped:   {len(skipped_videos)}")
    print(f"  Pending:   {len(original_videos) - len(processed_with_skipped)}")
    
    if skipped_videos:
        print(f"\nSkipped videos:")
        for v in skipped_videos:
            print(f"  - {v}")
    
    # If specific video requested, show details
    if args.video:
        print(f"\n{'='*60}")
        print(f"Video details: {args.video}")
        print(f"{'='*60}")
        
        video_obj = next((v for v in video_objects if v['name'] == args.video), None)
        if video_obj:
            print(f"  Key: {video_obj['key']}")
            print(f"  Size: {video_obj.get('size', 0) / 1024:.1f} KB")
            print(f"  Last modified: {video_obj.get('last_modified', 'unknown')}")
            
            is_processed = args.video in processed
            is_skipped = args.video in skipped_videos
            print(f"  Status: {'PROCESSED' if is_processed else 'SKIPPED' if is_skipped else 'PENDING'}")
            
            # Parse timestamp from filename
            from src.processing.event_merger import EventMerger
            merger = EventMerger()
            video_ts = merger.extract_video_timestamp(args.video)
            print(f"  Parsed timestamp: {video_ts}")
        else:
            print(f"  Video not found in S3!")
    
    # List CSV files
    csv_prefix = f"csv/{args.date}/{args.device}/"
    csv_objects = s3.list_objects(csv_prefix, extension='.csv')
    
    print(f"\nCSV files:")
    for c in csv_objects:
        print(f"  - {c['name']} ({c.get('size', 0) / 1024:.1f} KB)")


if __name__ == '__main__':
    main()
