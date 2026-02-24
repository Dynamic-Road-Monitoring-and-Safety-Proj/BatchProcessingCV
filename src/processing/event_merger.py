"""
Event merger for combining video detections with sensor data.
Implements logic to correlate pothole detections with sensor readings.
Optimized with vectorized pandas operations and efficient CSV parsing.
"""
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any
import pandas as pd
import numpy as np
from pathlib import Path

logger = logging.getLogger(__name__)

# Define dtype mapping for CSV columns to reduce memory and speed parsing
# Use float types for columns that might have NA values (integers can't have NaN in pandas)
CSV_DTYPES = {
    'gyroscope_x': 'float32',
    'gyroscope_y': 'float32',
    'gyroscope_z': 'float32',
    'accelerometer_x': 'float32',
    'accelerometer_y': 'float32',
    'accelerometer_z': 'float32',
    'lat': 'float64',
    'lon': 'float64',
    'velocity': 'float32',
    'Pothole_flag': 'float32',  # Use float to handle NA values
    'Pothole': 'float32',  # Use float to handle NA values
}


class EventMerger:
    """Merges video detections with CSV sensor data based on timestamps."""
    
    def __init__(self, event_window_seconds: float = 2.5):
        """
        Initialize event merger.
        
        Args:
            event_window_seconds: Half-window size for event aggregation (default 2.5s for 5s total window)
        """
        self.event_window_seconds = event_window_seconds
        self._csv_cache: Dict[str, pd.DataFrame] = {}  # Cache parsed CSVs
        logger.info(f"EventMerger initialized with {event_window_seconds * 2}s event window")
    
    @staticmethod
    def get_base_video_name(video_filename: str) -> str:
        """
        Get the base video filename without any _annotated suffixes.
        
        Args:
            video_filename: Video filename (may contain _annotated suffixes)
            
        Returns:
            Base filename without _annotated suffixes
        """
        name = video_filename
        while '_annotated' in name:
            name = name.replace('_annotated', '')
        return name
    
    def extract_video_timestamp(self, video_filename: str) -> Optional[datetime]:
        """
        Extract timestamp from video filename.
        Handles multiple formats:
          - YYYY-MM-DD_HH-MM-SS.mp4
          - YYYY-MM-DD_HH-MM-SS_annotated.mp4
          - YYYY_MM_DD_HH_MM_SS.mp4
          - YYYYMMDD_HHMMSS.mp4
          - DD-MM-YYYY_HH-MM-SS.mp4
        
        Args:
            video_filename: Name of video file
            
        Returns:
            datetime object or None if parsing fails
        """
        import re
        try:
            name = Path(video_filename).stem
            # Strip _annotated suffixes
            while '_annotated' in name:
                name = name.replace('_annotated', '')
            
            # Pattern 1: YYYY-MM-DD_HH-MM-SS
            m = re.match(r'(\d{4})-(\d{2})-(\d{2})_(\d{2})-(\d{2})-(\d{2})', name)
            if m:
                return datetime(*map(int, m.groups()))
            
            # Pattern 2: YYYY_MM_DD_HH_MM_SS  (all underscores)
            m = re.match(r'(\d{4})_(\d{2})_(\d{2})_(\d{2})_(\d{2})_(\d{2})', name)
            if m:
                return datetime(*map(int, m.groups()))
            
            # Pattern 3: YYYYMMDD_HHMMSS
            m = re.match(r'(\d{4})(\d{2})(\d{2})_(\d{2})(\d{2})(\d{2})', name)
            if m:
                return datetime(*map(int, m.groups()))
            
            # Pattern 4: DD-MM-YYYY_HH-MM-SS  (Indian date format)
            m = re.match(r'(\d{2})-(\d{2})-(\d{4})_(\d{2})-(\d{2})-(\d{2})', name)
            if m:
                d, mo, y, h, mi, s = map(int, m.groups())
                return datetime(y, mo, d, h, mi, s)
            
            # Pattern 5: Just try pandas general parsing as last resort
            # Extract first 19 chars that look like a date-time
            m = re.search(r'(\d{4}[\-_]\d{2}[\-_]\d{2}[\-_T]\d{2}[\-_:]\d{2}[\-_:]\d{2})', name)
            if m:
                clean = m.group(1).replace('_', '-').replace('T', '-')
                parts = list(map(int, re.split(r'[\-:]', clean)))
                if len(parts) == 6:
                    return datetime(*parts)
            
            logger.warning(f"Could not parse timestamp from filename: {video_filename}")
            return None
            
        except Exception as e:
            logger.warning(f"Failed to parse video timestamp from {video_filename}: {e}")
            return None
    
    def parse_csv_time(self, time_str: str, base_date: datetime) -> Optional[datetime]:
        """
        Parse time string from CSV and combine with base date.
        Handles formats: HH:MM:SS.mmm, HH:MM:SS, HH-MM-SS, epoch seconds
        
        Args:
            time_str: Time string from CSV
            base_date: Base date from video filename
            
        Returns:
            datetime object or None if parsing fails
        """
        try:
            time_str = str(time_str).strip()
            
            # Try epoch-seconds check (if it's a large number)
            try:
                val = float(time_str)
                if val > 1e9:  # Looks like epoch seconds
                    return datetime.fromtimestamp(val)
            except (ValueError, TypeError, OSError):
                pass
            
            # Normalise separators
            time_clean = time_str.replace('-', ':')
            
            # Split time and milliseconds
            time_parts = time_clean.split('.')
            time_component = time_parts[0]
            milliseconds = 0
            if len(time_parts) > 1:
                ms_str = time_parts[1][:3].ljust(3, '0')  # Pad to 3 digits
                try:
                    milliseconds = int(ms_str)
                except ValueError:
                    milliseconds = 0
            
            # Parse HH:MM:SS
            hms_parts = time_component.split(':')
            if len(hms_parts) < 3:
                return None
            hour, minute, second = int(hms_parts[0]), int(hms_parts[1]), int(hms_parts[2])
            
            dt = datetime(
                base_date.year, base_date.month, base_date.day,
                hour, minute, second,
            )
            dt += timedelta(milliseconds=milliseconds)
            return dt
            
        except Exception:
            return None
    
    def _parse_timestamps_vectorized(self, df: pd.DataFrame, base_date: datetime) -> pd.Series:
        """
        Vectorized timestamp parsing — much faster than row-by-row apply.
        Handles HH:MM:SS.mmm as well as HH-MM-SS and other minor variations.
        
        Args:
            df: DataFrame with 'Time' column
            base_date: Base date from video filename
            
        Returns:
            Series of datetime objects
        """
        try:
            time_col = df['Time'].astype(str).str.strip()
            # Normalise hyphens to colons
            time_col = time_col.str.replace('-', ':', regex=False)
            
            # Split on '.' to separate time and milliseconds
            time_parts = time_col.str.split('.', expand=True)
            time_main = time_parts[0]
            milliseconds = pd.Series(0, index=df.index, dtype='int64')
            if time_parts.shape[1] > 1:
                # Pad millisecond portion to 3 digits
                ms_raw = time_parts[1].fillna('0').str[:3].str.ljust(3, '0')
                milliseconds = pd.to_numeric(ms_raw, errors='coerce').fillna(0).astype('int64')
            
            # Split HH:MM:SS
            hms = time_main.str.split(':', expand=True)
            if hms.shape[1] < 3:
                # Can't parse — fall back
                raise ValueError(f"Time column has <3 components after split")
            
            hours = pd.to_numeric(hms[0], errors='coerce').fillna(0).astype('int64')
            minutes = pd.to_numeric(hms[1], errors='coerce').fillna(0).astype('int64')
            seconds = pd.to_numeric(hms[2], errors='coerce').fillna(0).astype('int64')
            
            time_deltas = pd.to_timedelta(hours, unit='h') + \
                          pd.to_timedelta(minutes, unit='m') + \
                          pd.to_timedelta(seconds, unit='s') + \
                          pd.to_timedelta(milliseconds, unit='ms')
            
            # Use DATE-ONLY from base_date.  CSV "Time" column already contains
            # the absolute time-of-day (HH:MM:SS) represented as a timedelta,
            # so adding it to a base that also carries a time component would
            # double-count the hours and shift every timestamp ~19 h forward.
            base_datetime = pd.Timestamp(year=base_date.year, month=base_date.month, day=base_date.day)
            timestamps = base_datetime + time_deltas
            
            return timestamps
            
        except Exception as e:
            logger.warning(f"Vectorized parsing failed ({e}), falling back to row-by-row")
            return df['Time'].apply(lambda x: self.parse_csv_time(x, base_date))
    
    def _transform_new_csv_format(self, df: pd.DataFrame, base_date: datetime) -> pd.DataFrame:
        """
        Transform new CSV format (SensorType rows) to expected format.
        Robust: handles missing Pothole column, column name variations, numeric coercion.
        """
        logger.info(f"Transforming new CSV format with {len(df)} rows")
        
        # Detect sensor type column name
        sensor_type_col = None
        for candidate in ('SensorType', 'SensorTyp', 'sensortype', 'sensor_type'):
            if candidate in df.columns:
                sensor_type_col = candidate
                break
        if sensor_type_col is None:
            lower_map = {c.lower(): c for c in df.columns}
            for key in ('sensortype', 'sensortyp'):
                if key in lower_map:
                    sensor_type_col = lower_map[key]
                    break
        
        if sensor_type_col is None:
            logger.warning("No SensorType column found, returning as-is")
            return df
        
        accel_mask = df[sensor_type_col].astype(str).str.lower().str.startswith('accelero')
        gyro_mask = df[sensor_type_col].astype(str).str.lower().str.startswith('gyro')
        
        accel_df = df[accel_mask].copy()
        gyro_df = df[gyro_mask].copy()
        
        logger.info(f"Found {len(accel_df)} accelerometer rows, {len(gyro_df)} gyroscope rows")
        
        # Rename columns for accelerometer data
        accel_df = accel_df.rename(columns={
            'Value1': 'accelerometer_x', 'Value2': 'accelerometer_y', 'Value3': 'accelerometer_z',
            'Latitude': 'lat', 'Longitude': 'lon', 'Speed': 'velocity',
        })
        gyro_df = gyro_df.rename(columns={
            'Value1': 'gyroscope_x', 'Value2': 'gyroscope_y', 'Value3': 'gyroscope_z',
        })
        
        # Build merge column lists safely
        accel_merge_cols = ['Time']
        for c in ['accelerometer_x', 'accelerometer_y', 'accelerometer_z', 'lat', 'lon', 'velocity']:
            if c in accel_df.columns:
                accel_merge_cols.append(c)
        # Pothole column (optional)
        for pothole_name in ('Pothole', 'pothole', 'Pothole_flag'):
            if pothole_name in accel_df.columns:
                accel_merge_cols.append(pothole_name)
                break
        
        gyro_merge_cols = ['Time']
        for c in ['gyroscope_x', 'gyroscope_y', 'gyroscope_z']:
            if c in gyro_df.columns:
                gyro_merge_cols.append(c)
        
        merged_df = pd.merge(
            accel_df[[c for c in accel_merge_cols if c in accel_df.columns]],
            gyro_df[[c for c in gyro_merge_cols if c in gyro_df.columns]],
            on='Time', how='outer',
        )
        
        # Interpolate gaps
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
        
        # Pothole flag — handle gracefully if missing
        pot_col = None
        for name in ('Pothole', 'pothole', 'Pothole_flag'):
            if name in merged_df.columns:
                pot_col = name
                break
        if pot_col:
            merged_df['Pothole_flag'] = pd.to_numeric(merged_df[pot_col], errors='coerce').fillna(0)
        else:
            merged_df['Pothole_flag'] = 0
        
        # Parse timestamps
        merged_df['timestamp'] = self._parse_timestamps_vectorized(merged_df, base_date)
        merged_df = merged_df.dropna(subset=['timestamp'])
        merged_df = merged_df.sort_values('timestamp').reset_index(drop=True)
        merged_df['timestamp_ns'] = merged_df['timestamp'].astype('int64')
        merged_df = merged_df.drop_duplicates(subset=['Time'], keep='first')
        
        logger.info(f"Transformed to {len(merged_df)} rows")
        return merged_df
    
    def load_csv_optimized(self, csv_path: str, base_date: datetime) -> Optional[pd.DataFrame]:
        """
        Load and parse CSV with optimized settings.
        Handles both old format (gyroscope_x/y/z columns) and new format (SensorType rows).
        
        Args:
            csv_path: Path to CSV file
            base_date: Base date for timestamp parsing
            
        Returns:
            DataFrame with parsed timestamps or None on error
        """
        cache_key = f"{csv_path}_{base_date.isoformat()}"
        
        if cache_key in self._csv_cache:
            return self._csv_cache[cache_key]
        
        try:
            # Read CSV with optimized dtypes
            # First read to get column names
            cols = pd.read_csv(csv_path, nrows=0).columns.tolist()
            
            # Check if this is new format (has SensorType column)
            is_new_format = 'SensorType' in cols or 'SensorTyp' in cols
            
            # Build dtype dict for columns that exist
            use_dtypes = {k: v for k, v in CSV_DTYPES.items() if k in cols}
            
            # Read full CSV with dtypes, handle NA values gracefully
            df = pd.read_csv(
                csv_path,
                dtype=use_dtypes,
                low_memory=True,
                na_values=['', 'NA', 'N/A', 'null', 'NULL', 'None'],
                on_bad_lines='skip' if pd.__version__ >= '1.3.0' else None
            )
            
            logger.info(f"Loaded CSV with {len(df)} rows, new_format={is_new_format}")
            
            # Handle new format - transform to expected columns
            if is_new_format:
                df = self._transform_new_csv_format(df, base_date)
            else:
                # Old format - parse timestamps normally
                # Fill missing lat/lon with forward-fill then backward-fill (nearest valid value)
                if 'lat' in df.columns and 'lon' in df.columns:
                    df['lat'] = df['lat'].ffill().bfill()
                    df['lon'] = df['lon'].ffill().bfill()
                
                # Parse timestamps vectorized
                if 'Time' in df.columns:
                    df['timestamp'] = self._parse_timestamps_vectorized(df, base_date)
                    df = df.dropna(subset=['timestamp'])
                    df = df.sort_values('timestamp').reset_index(drop=True)
                    
                    # Convert timestamp to numeric for fast comparisons
                    df['timestamp_ns'] = df['timestamp'].astype('int64')
            
            # Cache the result
            self._csv_cache[cache_key] = df
            
            return df
            
        except Exception as e:
            logger.error(f"Error loading CSV {csv_path}: {e}")
            return None
    
    def clear_cache(self):
        """Clear the CSV cache to free memory."""
        self._csv_cache.clear()
    
    def identify_pothole_events(self, df: pd.DataFrame) -> List[Dict[str, Any]]:
        """
        Identify pothole trigger events from CSV data.
        A trigger is when Pothole_flag changes from 0 to 1.
        Optimized with vectorized operations.
        
        Args:
            df: DataFrame with Pothole_flag and timestamp columns
            
        Returns:
            List of event dictionaries with trigger info
        """
        events = []
        
        try:
            # Check for pothole column (support both naming conventions)
            pothole_col = None
            if 'Pothole_flag' in df.columns:
                pothole_col = 'Pothole_flag'
            elif 'Pothole' in df.columns:
                pothole_col = 'Pothole'
            else:
                logger.warning("Pothole_flag column not found in CSV")
                return events
            
            # Vectorized transition detection (0 -> 1)
            # Fill NaN with 0 for comparison, convert to int-like comparison
            flag_values = df[pothole_col].fillna(0).values
            prev_flag = np.roll(flag_values, 1)
            prev_flag[0] = 0  # First element has no previous
            
            # Find transitions using numpy boolean indexing (treat >= 0.5 as 1)
            transition_mask = (prev_flag < 0.5) & (flag_values >= 0.5)
            trigger_indices = np.where(transition_mask)[0]
            
            # Extract event data
            for idx in trigger_indices:
                row = df.iloc[idx]
                events.append({
                    'trigger_time': row['timestamp'],
                    'trigger_index': idx,
                    'lat': row.get('lat', None),
                    'lon': row.get('lon', None)
                })
            
            logger.info(f"Identified {len(events)} pothole trigger events")
            
        except Exception as e:
            logger.error(f"Error identifying pothole events: {e}")
        
        return events
    
    def aggregate_sensor_data_for_event(
        self,
        df: pd.DataFrame,
        trigger_time: datetime
    ) -> Dict[str, float]:
        """
        Aggregate sensor data within event window.
        Optimized with precomputed timestamp comparisons.
        
        Args:
            df: DataFrame with sensor data (must have timestamp_ns column)
            trigger_time: Timestamp of pothole trigger
            
        Returns:
            Dictionary with aggregated sensor metrics
        """
        try:
            # Define time window using nanosecond timestamps for speed
            window_ns = int(self.event_window_seconds * 1e9)
            trigger_ns = pd.Timestamp(trigger_time).value
            
            start_ns = trigger_ns - window_ns
            end_ns = trigger_ns + window_ns
            
            # Fast boolean mask using precomputed numeric timestamps
            if 'timestamp_ns' in df.columns:
                window_mask = (df['timestamp_ns'] >= start_ns) & (df['timestamp_ns'] <= end_ns)
            else:
                # Fallback to datetime comparison
                start_time = trigger_time - timedelta(seconds=self.event_window_seconds)
                end_time = trigger_time + timedelta(seconds=self.event_window_seconds)
                window_mask = (df['timestamp'] >= start_time) & (df['timestamp'] <= end_time)
            
            window_df = df.loc[window_mask]
            
            if len(window_df) == 0:
                logger.warning(f"No sensor data found in window for trigger at {trigger_time}")
                return {}
            
            # Check which sensor columns exist - use whatever is available
            gyro_cols = ['gyroscope_x', 'gyroscope_y', 'gyroscope_z']
            accel_cols = ['accelerometer_x', 'accelerometer_y', 'accelerometer_z']
            
            available_gyro = [col for col in gyro_cols if col in window_df.columns]
            available_accel = [col for col in accel_cols if col in window_df.columns]
            
            aggregated_metrics = {'sample_count': len(window_df)}
            
            # Aggregate gyroscope data if available
            if len(available_gyro) == 3:
                gyro_x = window_df['gyroscope_x'].values
                gyro_y = window_df['gyroscope_y'].values
                gyro_z = window_df['gyroscope_z'].values
                aggregated_metrics.update({
                    'gyro_x_avg': float(np.nanmean(gyro_x)),
                    'gyro_y_avg': float(np.nanmean(gyro_y)),
                    'gyro_z_avg': float(np.nanmean(gyro_z)),
                    'gyro_x_std': float(np.nanstd(gyro_x)),
                    'gyro_y_std': float(np.nanstd(gyro_y)),
                    'gyro_z_std': float(np.nanstd(gyro_z))
                })
            
            # Aggregate accelerometer data if available
            if len(available_accel) == 3:
                accel_x = window_df['accelerometer_x'].values
                accel_y = window_df['accelerometer_y'].values
                accel_z = window_df['accelerometer_z'].values
                aggregated_metrics.update({
                    'accel_x_avg': float(np.nanmean(accel_x)),
                    'accel_y_avg': float(np.nanmean(accel_y)),
                    'accel_z_avg': float(np.nanmean(accel_z)),
                    'accel_x_std': float(np.nanstd(accel_x)),
                    'accel_y_std': float(np.nanstd(accel_y)),
                    'accel_z_std': float(np.nanstd(accel_z))
                })
                
                # Calculate acceleration magnitude (vectorized)
                accel_magnitude = np.sqrt(accel_x**2 + accel_y**2 + accel_z**2)
                aggregated_metrics.update({
                    'accel_magnitude_avg': float(np.nanmean(accel_magnitude)),
                    'accel_magnitude_max': float(np.nanmax(accel_magnitude)),
                    'accel_magnitude_std': float(np.nanstd(accel_magnitude))
                })
            
            # GPS and velocity - handle NaN values with fallback
            if 'lat' in window_df.columns:
                lat_values = window_df['lat'].dropna()
                aggregated_metrics['lat_avg'] = float(lat_values.mean()) if len(lat_values) > 0 else 0.0
            
            if 'lon' in window_df.columns:
                lon_values = window_df['lon'].dropna()
                aggregated_metrics['lon_avg'] = float(lon_values.mean()) if len(lon_values) > 0 else 0.0
            
            if 'velocity' in window_df.columns:
                velocity_values = window_df['velocity'].dropna()
                aggregated_metrics['velocity_avg'] = float(velocity_values.mean()) if len(velocity_values) > 0 else 0.0
            
            return aggregated_metrics
            
        except Exception as e:
            logger.error(f"Error aggregating sensor data for event: {e}")
            return {}
    
    def aggregate_detection_data_for_event(
        self,
        detections: List[Dict[str, Any]],
        trigger_time: datetime,
        video_start_time: datetime,
        fps: float
    ) -> Dict[str, Any]:
        """
        Aggregate video detection data within event window.
        
        Args:
            detections: List of detection dictionaries with frame_number, bboxes, confidences
            trigger_time: Timestamp of pothole trigger
            video_start_time: Start time of video (from filename)
            fps: Frames per second of video
            
        Returns:
            Dictionary with aggregated detection metrics
        """
        try:
            # Define time window
            start_time = trigger_time - timedelta(seconds=self.event_window_seconds)
            end_time = trigger_time + timedelta(seconds=self.event_window_seconds)
            
            # Filter detections within window
            window_detections = []
            for det in detections:
                frame_number = det['frame_number']
                frame_time = video_start_time + timedelta(seconds=frame_number / fps)
                
                if start_time <= frame_time <= end_time:
                    window_detections.append({
                        **det,
                        'frame_time': frame_time
                    })
            
            if len(window_detections) == 0:
                logger.debug(f"No detections found in window for trigger at {trigger_time}")
                return {
                    'detection_count': 0,
                    'avg_confidence': 0.0,
                    'max_confidence': 0.0,
                    'detection_frames': []
                }
            
            # Aggregate detection metrics
            all_confidences = []
            detection_frames = []
            
            for det in window_detections:
                confidences = det.get('confidences', [])
                all_confidences.extend(confidences)
                detection_frames.append(det['frame_number'])
            
            metrics = {
                'detection_count': len(window_detections),
                # Count unique physical potholes, not per-frame bbox repetitions.
                # Each detection frame likely sees the SAME pothole; use frame count
                # as a proxy for unique potholes (1 pothole per trigger event window).
                'total_potholes_detected': 1 if window_detections else 0,
                'detection_frame_count': len(window_detections),
                'avg_confidence': float(np.mean(all_confidences)) if all_confidences else 0.0,
                'max_confidence': float(np.max(all_confidences)) if all_confidences else 0.0,
                'min_confidence': float(np.min(all_confidences)) if all_confidences else 0.0,
                'detection_frames': detection_frames
            }
            
            return metrics
            
        except Exception as e:
            logger.error(f"Error aggregating detection data for event: {e}")
            return {
                'detection_count': 0,
                'avg_confidence': 0.0,
                'max_confidence': 0.0,
                'detection_frames': []
            }
    
    def calculate_dashboard_metrics(
        self,
        sensor_metrics: Dict[str, float],
        detection_metrics: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Calculate derived metrics for dashboard display.
        
        Args:
            sensor_metrics: Aggregated sensor data
            detection_metrics: Aggregated detection data
            
        Returns:
            Dictionary with dashboard metrics
        """
        try:
            # Validation score (0-100): Higher confidence and more sensor activity = higher score
            confidence_score = detection_metrics.get('avg_confidence', 0.0) * 100
            
            # Sensor activity score based on acceleration magnitude
            # Subtract gravity (~9.81 m/s²) so a phone at rest scores ~0, not ~98
            accel_magnitude = sensor_metrics.get('accel_magnitude_avg', 0.0)
            accel_above_gravity = max(0.0, accel_magnitude - 9.81)
            sensor_activity_score = min(accel_above_gravity * 20, 100)  # Scale: 5 m/s² above gravity = 100
            
            validation_score = (confidence_score * 0.6 + sensor_activity_score * 0.4)
            
            # Roughness index from acceleration standard deviation
            accel_std = sensor_metrics.get('accel_magnitude_std', 0.0)
            roughness_index = min(accel_std * 100, 100)  # Scale to 0-100
            
            # Impact intensity from max acceleration
            impact_intensity = sensor_metrics.get('accel_magnitude_max', 0.0)
            
            # Severity classification
            if validation_score > 75:
                severity = "High"
            elif validation_score > 50:
                severity = "Medium"
            else:
                severity = "Low"
            
            dashboard_metrics = {
                'validation_score': round(validation_score, 2),
                'roughness_index': round(roughness_index, 2),
                'impact_intensity': round(impact_intensity, 2),
                'severity': severity,
                'confidence_score': round(confidence_score, 2),
                'sensor_activity_score': round(sensor_activity_score, 2)
            }
            
            return dashboard_metrics
            
        except Exception as e:
            logger.error(f"Error calculating dashboard metrics: {e}")
            return {
                'validation_score': 0.0,
                'roughness_index': 0.0,
                'impact_intensity': 0.0,
                'severity': "Unknown",
                'confidence_score': 0.0,
                'sensor_activity_score': 0.0
            }
    
    def merge_events(
        self,
        csv_path: str,
        video_filename: str,
        pothole_detections: List[Dict[str, Any]],
        fps: float = 4.0,
        total_frames: int = 0
    ) -> List[Dict[str, Any]]:
        """
        Main method to merge video detections with CSV sensor data.
        Optimized with vectorized operations and caching.
        
        Args:
            csv_path: Path to CSV file
            video_filename: Name of video file (for timestamp extraction)
            pothole_detections: List of pothole detection dictionaries
            fps: Video frames per second
            total_frames: Total frames processed (used to compute video duration for filtering)
            
        Returns:
            List of merged event dictionaries
        """
        try:
            # Extract video start time from filename
            video_start_time = self.extract_video_timestamp(video_filename)
            if video_start_time is None:
                logger.error("Could not extract timestamp from video filename")
                return []
            
            logger.info(f"Video start time: {video_start_time}")
            
            # Load CSV data with optimized parsing
            df = self.load_csv_optimized(csv_path, video_start_time)
            if df is None or len(df) == 0:
                logger.error("Failed to load CSV or CSV is empty")
                return []

            # --- Filter CSV to this video's time window only ---
            # Without this, every video in a session reports every trigger across
            # the entire recording (thousands of false events).
            if 'timestamp' in df.columns:
                video_duration_s = (total_frames / fps) if (total_frames > 0 and fps > 0) else 30.0
                buffer_s = 2.0  # small buffer to catch edge events
                video_end_time = video_start_time + timedelta(seconds=video_duration_s + buffer_s)
                window_start = video_start_time - timedelta(seconds=buffer_s)
                df = df[(df['timestamp'] >= window_start) & (df['timestamp'] <= video_end_time)].copy()
                if len(df) == 0:
                    logger.info(f"No CSV rows in video time window [{window_start} – {video_end_time}]")
                    return []
                logger.info(f"CSV filtered to {len(df)} rows for video window ({video_duration_s:.1f}s)")

            # Identify pothole trigger events
            events = self.identify_pothole_events(df)
            
            if len(events) == 0:
                logger.info("No pothole trigger events found in CSV")
                return []
            
            # Process each event
            merged_events = []
            for event in events:
                trigger_time = event['trigger_time']
                
                # Aggregate sensor data
                sensor_metrics = self.aggregate_sensor_data_for_event(df, trigger_time)
                
                # Aggregate detection data
                detection_metrics = self.aggregate_detection_data_for_event(
                    pothole_detections,
                    trigger_time,
                    video_start_time,
                    fps
                )
                
                # Calculate dashboard metrics
                dashboard_metrics = self.calculate_dashboard_metrics(
                    sensor_metrics,
                    detection_metrics
                )
                
                # Combine all data
                merged_event = {
                    'event_id': f"{video_filename}_{trigger_time.strftime('%H-%M-%S')}",
                    'trigger_time': trigger_time.isoformat(),
                    'location': {
                        'lat': event.get('lat') or sensor_metrics.get('lat_avg', 0.0),
                        'lon': event.get('lon') or sensor_metrics.get('lon_avg', 0.0)
                    },
                    'sensor_metrics': sensor_metrics,
                    'detection_metrics': detection_metrics,
                    'dashboard_metrics': dashboard_metrics
                }
                
                merged_events.append(merged_event)
            
            logger.info(f"Merged {len(merged_events)} pothole events")
            return merged_events
            
        except Exception as e:
            logger.error(f"Error merging events: {e}")
            return []
