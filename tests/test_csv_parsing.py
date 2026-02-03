#!/usr/bin/env python3
"""
Test script to verify CSV parsing and event merging works correctly.
Tests both old and new CSV formats.
"""

import sys
from pathlib import Path
from datetime import datetime

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import pandas as pd


def test_csv_parsing():
    """Test the new CSV format parsing."""
    
    csv_path = project_root / "src" / "logs_ref" / "2026-01-31.csv"
    
    if not csv_path.exists():
        print(f"CSV file not found: {csv_path}")
        return
    
    print("=" * 60)
    print("Testing CSV Parsing")
    print("=" * 60)
    
    # Load raw CSV
    df = pd.read_csv(csv_path)
    print(f"\n1. Raw CSV loaded: {len(df)} rows")
    print(f"   Columns: {list(df.columns)}")
    
    # Check format
    is_new_format = 'SensorType' in df.columns or 'SensorTyp' in df.columns
    print(f"\n2. CSV Format: {'NEW' if is_new_format else 'OLD'}")
    
    if is_new_format:
        sensor_col = 'SensorType' if 'SensorType' in df.columns else 'SensorTyp'
        print(f"   Sensor types found: {df[sensor_col].unique()}")
        
        # Count sensor types
        accel_count = df[df[sensor_col].str.startswith('Accelero', na=False)].shape[0]
        gyro_count = df[df[sensor_col].str.startswith('Gyro', na=False)].shape[0]
        print(f"   Accelerometer rows: {accel_count}")
        print(f"   Gyroscope rows: {gyro_count}")
    
    # Time range
    print(f"\n3. Time range in CSV:")
    print(f"   First: {df['Time'].iloc[0]}")
    print(f"   Last:  {df['Time'].iloc[-1]}")
    
    # Pothole triggers
    if 'Pothole' in df.columns:
        pothole_triggers = df[df['Pothole'] == 1]
        print(f"\n4. Pothole triggers: {len(pothole_triggers)}")
        if len(pothole_triggers) > 0:
            print(f"   First trigger: {pothole_triggers['Time'].iloc[0]}")
            print(f"   Last trigger:  {pothole_triggers['Time'].iloc[-1]}")
    
    # Test transformation
    print("\n5. Testing EventMerger transformation...")
    try:
        from src.processing.event_merger import EventMerger
        
        merger = EventMerger()
        base_date = datetime(2026, 1, 31)
        
        # Test loading
        result_df = merger.load_csv_optimized(str(csv_path), base_date)
        
        if result_df is not None:
            print(f"   Transformed rows: {len(result_df)}")
            print(f"   Columns: {list(result_df.columns)}")
            
            # Check for required columns
            required = ['gyroscope_x', 'gyroscope_y', 'gyroscope_z', 
                       'accelerometer_x', 'accelerometer_y', 'accelerometer_z']
            missing = [c for c in required if c not in result_df.columns]
            if missing:
                print(f"   [WARNING] Missing columns: {missing}")
            else:
                print(f"   [OK] All sensor columns present!")
            
            # Sample data
            print(f"\n   Sample row:")
            print(result_df.iloc[0].to_dict())
            
            # Test event identification
            events = merger.identify_pothole_events(result_df)
            print(f"\n   Pothole events identified: {len(events)}")
            if events:
                print(f"   First event trigger: {events[0]['trigger_time']}")
        else:
            print("   [ERROR] Transformation returned None")
            
    except Exception as e:
        print(f"   [ERROR] {e}")
        import traceback
        traceback.print_exc()
    
    print("\n" + "=" * 60)


def test_video_csv_matching():
    """Test which videos have matching CSV data."""
    
    videos_dir = project_root / "src" / "logs_ref" / "videos"
    csv_path = project_root / "src" / "logs_ref" / "2026-01-31.csv"
    
    if not videos_dir.exists():
        print(f"Videos directory not found: {videos_dir}")
        return
    
    print("\n" + "=" * 60)
    print("Testing Video-CSV Time Matching")
    print("=" * 60)
    
    # Get video timestamps
    videos = sorted(videos_dir.glob("*.mp4"))
    print(f"\nFound {len(videos)} videos")
    
    video_times = []
    for v in videos:
        name = v.stem  # e.g., "2026-01-31_13-13-51"
        parts = name.split('_')
        if len(parts) >= 2:
            time_str = parts[1]  # "13-13-51"
            try:
                h, m, s = map(int, time_str.split('-'))
                video_times.append((v.name, f"{h:02d}:{m:02d}:{s:02d}"))
            except:
                pass
    
    print(f"\nVideo time range:")
    if video_times:
        print(f"   First: {video_times[0]}")
        print(f"   Last:  {video_times[-1]}")
    
    # Load CSV time range
    df = pd.read_csv(csv_path)
    csv_start = df['Time'].iloc[0]
    csv_end = df['Time'].iloc[-1]
    
    print(f"\nCSV time range:")
    print(f"   Start: {csv_start}")
    print(f"   End:   {csv_end}")
    
    # Find matching videos
    csv_start_parts = csv_start.split(':')
    csv_start_seconds = int(csv_start_parts[0]) * 3600 + int(csv_start_parts[1]) * 60 + float(csv_start_parts[2])
    csv_end_parts = csv_end.split(':')
    csv_end_seconds = int(csv_end_parts[0]) * 3600 + int(csv_end_parts[1]) * 60 + float(csv_end_parts[2])
    
    matching = []
    not_matching = []
    
    for name, time_str in video_times:
        t_parts = time_str.split(':')
        t_seconds = int(t_parts[0]) * 3600 + int(t_parts[1]) * 60 + int(t_parts[2])
        
        # Video typically covers ~5-10 seconds, so check if video start is within CSV range
        if csv_start_seconds - 10 <= t_seconds <= csv_end_seconds + 10:
            matching.append(name)
        else:
            not_matching.append(name)
    
    print(f"\n[CRITICAL] Videos with matching CSV data: {len(matching)}")
    for v in matching:
        print(f"   ✓ {v}")
    
    print(f"\n[WARNING] Videos WITHOUT matching CSV data: {len(not_matching)}")
    for v in not_matching[:5]:  # Show first 5
        print(f"   ✗ {v}")
    if len(not_matching) > 5:
        print(f"   ... and {len(not_matching) - 5} more")
    
    print("\n" + "=" * 60)
    print("DIAGNOSIS:")
    print("=" * 60)
    
    if len(matching) < len(videos) / 2:
        print("\n[ISSUE] Most videos don't have matching sensor data!")
        print("The CSV file only contains data from 14:36:10 to 14:36:28")
        print("But most videos are from 13:13:51 to 13:53:28")
        print("\nPossible causes:")
        print("1. The CSV file is incomplete or from a different recording session")
        print("2. The mobile app didn't record sensor data for those videos")
        print("3. There should be a different CSV file for those videos")
    
    return matching, not_matching


if __name__ == "__main__":
    test_csv_parsing()
    matching, not_matching = test_video_csv_matching()
