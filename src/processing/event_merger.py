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
        Expected format: YYYY-MM-DD_HH-MM-SS.mp4 (or with _annotated suffix)
        
        Args:
            video_filename: Name of video file
            
        Returns:
            datetime object or None if parsing fails
        """
        try:
            # Extract the date and time part (remove extension)
            name_without_ext = Path(video_filename).stem
            
            # Strip any _annotated suffixes (handle multiple)
            while '_annotated' in name_without_ext:
                name_without_ext = name_without_ext.replace('_annotated', '')
            
            # Format: YYYY-MM-DD_HH-MM-SS
            parts = name_without_ext.split('_')
            if len(parts) < 2:
                logger.error(f"Invalid filename format: {video_filename}")
                return None
            
            date_str = parts[0]
            time_str = parts[1]
            
            # Parse date
            year, month, day = map(int, date_str.split('-'))
            
            # Parse time
            hour, minute, second = map(int, time_str.split('-'))
            
            return datetime(year, month, day, hour, minute, second)
            
        except Exception as e:
            logger.error(f"Failed to parse video timestamp from {video_filename}: {e}")
            return None
    
    def parse_csv_time(self, time_str: str, base_date: datetime) -> Optional[datetime]:
        """
        Parse time string from CSV and combine with base date.
        Expected format: HH:MM:SS.mmm
        
        Args:
            time_str: Time string from CSV
            base_date: Base date from video filename
            
        Returns:
            datetime object or None if parsing fails
        """
        try:
            # Split time and milliseconds
            time_parts = time_str.split('.')
            time_component = time_parts[0]
            milliseconds = int(time_parts[1]) if len(time_parts) > 1 else 0
            
            # Parse HH:MM:SS
            hour, minute, second = map(int, time_component.split(':'))
            
            # Combine with base date
            dt = datetime(
                base_date.year,
                base_date.month,
                base_date.day,
                hour,
                minute,
                second
            )
            
            # Add milliseconds
            dt += timedelta(milliseconds=milliseconds)
            
            return dt
            
        except Exception as e:
            logger.error(f"Failed to parse CSV time {time_str}: {e}")
            return None
    
    def _parse_timestamps_vectorized(self, df: pd.DataFrame, base_date: datetime) -> pd.Series:
        """
        Vectorized timestamp parsing - much faster than row-by-row apply.
        
        Args:
            df: DataFrame with 'Time' column
            base_date: Base date from video filename
            
        Returns:
            Series of datetime objects
        """
        try:
            # Extract time components using vectorized string operations
            time_col = df['Time'].astype(str)
            
            # Split on '.' to separate time and milliseconds
            time_parts = time_col.str.split('.', expand=True)
            time_main = time_parts[0]
            milliseconds = time_parts[1].fillna('0').astype(int) if time_parts.shape[1] > 1 else pd.Series(0, index=df.index)
            
            # Split HH:MM:SS
            hms = time_main.str.split(':', expand=True).astype(int)
            hours = hms[0]
            minutes = hms[1]
            seconds = hms[2]
            
            # Create timedeltas for time components
            time_deltas = pd.to_timedelta(hours, unit='h') + \
                          pd.to_timedelta(minutes, unit='m') + \
                          pd.to_timedelta(seconds, unit='s') + \
                          pd.to_timedelta(milliseconds, unit='ms')
            
            # Combine with base date (use only the DATE portion to avoid
            # double-counting the video's HH:MM:SS on top of the CSV time)
            base_datetime = pd.Timestamp(year=base_date.year, month=base_date.month, day=base_date.day)
            timestamps = base_datetime + time_deltas
            
            return timestamps
            
        except Exception as e:
            logger.warning(f"Vectorized parsing failed, falling back to row-by-row: {e}")
            # Fallback to row-by-row parsing
            return df['Time'].apply(lambda x: self.parse_csv_time(x, base_date))
    
    def _transform_new_csv_format(self, df: pd.DataFrame, base_date: datetime) -> pd.DataFrame:
        """
        Transform new CSV format (SensorType rows) to expected format (gyroscope_x/y/z, accelerometer_x/y/z columns).
        
        Args:
            df: DataFrame with new format (Time, SensorType, Value1, Value2, Value3, ...)
            base_date: Base date for timestamp parsing
            
        Returns:
            Transformed DataFrame with proper columns
        """
        logger.info(f"Transforming new CSV format with {len(df)} rows")
        
        # Detect sensor type column name
        sensor_type_col = None
        if 'SensorType' in df.columns:
            sensor_type_col = 'SensorType'
        elif 'SensorTyp' in df.columns:
            sensor_type_col = 'SensorTyp'
        
        if sensor_type_col is None:
            logger.warning("No SensorType column found, returning as-is")
            return df
        
        # Create separate dataframes for accelerometer and gyroscope
        accel_mask = df[sensor_type_col].str.startswith('Accelero', na=False)
        gyro_mask = df[sensor_type_col].str.startswith('Gyro', na=False)
        
        accel_df = df[accel_mask].copy()
        gyro_df = df[gyro_mask].copy()
        
        logger.info(f"Found {len(accel_df)} accelerometer rows, {len(gyro_df)} gyroscope rows")
        
        # Rename columns for accelerometer data
        accel_df = accel_df.rename(columns={
            'Value1': 'accelerometer_x',
            'Value2': 'accelerometer_y', 
            'Value3': 'accelerometer_z',
            'Latitude': 'lat',
            'Longitude': 'lon',
            'Speed': 'velocity'
        })
        
        # Rename columns for gyroscope data  
        gyro_df = gyro_df.rename(columns={
            'Value1': 'gyroscope_x',
            'Value2': 'gyroscope_y',
            'Value3': 'gyroscope_z'
        })
        
        # Merge on Time to get complete rows
        merged_df = pd.merge(
            accel_df[['Time', 'accelerometer_x', 'accelerometer_y', 'accelerometer_z', 'lat', 'lon', 'velocity', 'Pothole']],
            gyro_df[['Time', 'gyroscope_x', 'gyroscope_y', 'gyroscope_z']],
            on='Time',
            how='outer'
        )
        
        # Forward fill missing sensor values
        sensor_cols = ['accelerometer_x', 'accelerometer_y', 'accelerometer_z', 
                      'gyroscope_x', 'gyroscope_y', 'gyroscope_z']
        for col in sensor_cols:
            if col in merged_df.columns:
                merged_df[col] = merged_df[col].ffill().bfill()
        
        # Forward fill location and velocity
        for col in ['lat', 'lon', 'velocity']:
            if col in merged_df.columns:
                merged_df[col] = merged_df[col].ffill().bfill()
        
        # Rename Pothole to Pothole_flag
        if 'Pothole' in merged_df.columns:
            merged_df['Pothole_flag'] = merged_df['Pothole'].fillna(0)
        
        # Parse timestamps with date context
        merged_df['timestamp'] = self._parse_timestamps_vectorized(merged_df, base_date)
        merged_df = merged_df.dropna(subset=['timestamp'])
        merged_df = merged_df.sort_values('timestamp').reset_index(drop=True)
        
        # Convert timestamp to numeric (nanoseconds) for fast comparisons
        # Explicitly convert to datetime64[ns] first — pandas 2.x may use [us] precision,
        # causing astype('int64') to return microseconds instead of nanoseconds
        merged_df['timestamp_ns'] = merged_df['timestamp'].astype('datetime64[ns]').astype('int64')
        
        # Remove duplicates
        merged_df = merged_df.drop_duplicates(subset=['Time'], keep='first')
        
        logger.info(f"Transformed to {len(merged_df)} rows with columns: {list(merged_df.columns)}")
        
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
                    
                    # Convert timestamp to numeric (nanoseconds) for fast comparisons
                    df['timestamp_ns'] = df['timestamp'].astype('datetime64[ns]').astype('int64')
            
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
                'total_potholes_detected': len(all_confidences),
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
            accel_magnitude = sensor_metrics.get('accel_magnitude_avg', 0.0)
            sensor_activity_score = min(accel_magnitude * 10, 100)  # Scale to 0-100
            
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
        fps: float = 4.0
    ) -> List[Dict[str, Any]]:
        """
        Main method to merge video detections with CSV sensor data.
        Optimized with vectorized operations and caching.
        
        Args:
            csv_path: Path to CSV file
            video_filename: Name of video file (for timestamp extraction)
            pothole_detections: List of pothole detection dictionaries
            fps: Video frames per second
            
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
