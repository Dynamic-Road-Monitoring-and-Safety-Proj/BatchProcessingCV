#!/usr/bin/env python3
"""Diagnostic: trace the timestamp mismatch in EventMerger."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.resolve()))

import pandas as pd
from datetime import datetime
from src.processing.event_merger import EventMerger

em = EventMerger()

# Simulate what merge_events does for video 10-49-28
video_start_time = em.extract_video_timestamp('2026-02-04_10-49-28.mp4')
print(f'video_start_time (base_date): {video_start_time}')
print(f'  includes TIME: hour={video_start_time.hour} min={video_start_time.minute} sec={video_start_time.second}')

# _parse_timestamps_vectorized adds CSV HH:MM:SS on TOP of base_date (which already has HH:MM:SS)
print(f'\n--- BUG TRACE ---')
print(f'  base_datetime = pd.Timestamp({video_start_time}) = {pd.Timestamp(video_start_time)}')
print(f'  CSV time "10:48:48" → timedelta = 10h48m48s')
print(f'  Result: {pd.Timestamp(video_start_time)} + 10h48m48s = {pd.Timestamp(video_start_time) + pd.Timedelta(hours=10, minutes=48, seconds=48)}')
print(f'  Should be: 2026-02-04 10:48:48 (just the CSV time with the DATE)')

# Load CSV and check actual values
csv_path = 'test_data/csv/04-02-2026/542aab7d/sensor_data.csv'
df = em.load_csv_optimized(csv_path, video_start_time)

print(f'\nDataFrame shape: {df.shape}')
print(f'timestamp dtype: {df["timestamp"].dtype}')
print(f'timestamp_ns dtype: {df["timestamp_ns"].dtype}')

print(f'\nFirst 3 timestamps:')
for i in range(min(3, len(df))):
    ts = df.iloc[i]["timestamp"]
    ts_ns = df.iloc[i]["timestamp_ns"]
    print(f'  [{i}] timestamp={ts}  timestamp_ns={ts_ns}')

# Check trigger events
events = em.identify_pothole_events(df)
print(f'\nPothole triggers: {len(events)}')

if events:
    trigger = events[0]
    tt = trigger['trigger_time']
    trigger_ns = pd.Timestamp(tt).value
    
    print(f'\nFirst trigger:')
    print(f'  trigger_time:        {tt}')
    print(f'  type:                {type(tt).__name__}')
    print(f'  pd.Timestamp.value:  {trigger_ns}')
    
    # Compare with timestamp_ns column
    sample_ts_ns = df.iloc[0]["timestamp_ns"]
    print(f'\n  Sample timestamp_ns: {sample_ts_ns}')
    print(f'  Ratio trigger/data:  {trigger_ns / sample_ts_ns:.4f}x')
    
    if abs(trigger_ns / sample_ts_ns - 1000.0) < 10:
        print(f'\n  >>> PRECISION BUG: timestamp_ns uses MICROSECONDS, trigger uses NANOSECONDS (1000x mismatch)')
    elif abs(trigger_ns / sample_ts_ns - 1.0) < 0.01:
        print(f'\n  >>> Same precision — timestamps consistent')
    else:
        print(f'\n  >>> Unknown mismatch')
    
    # Try the actual window lookup
    window_ns = int(2.5 * 1e9)
    start_ns = trigger_ns - window_ns
    end_ns = trigger_ns + window_ns
    mask = (df['timestamp_ns'] >= start_ns) & (df['timestamp_ns'] <= end_ns)
    window_count = mask.sum()
    print(f'\n  Window lookup (±2.5s):')
    print(f'    start_ns={start_ns}  end_ns={end_ns}')
    print(f'    data min_ns={df["timestamp_ns"].min()}  max_ns={df["timestamp_ns"].max()}')
    print(f'    rows found: {window_count}')
    if window_count == 0:
        print(f'    >>> CONFIRMED: Window lookup finds ZERO rows — this is the "No sensor data" bug')
