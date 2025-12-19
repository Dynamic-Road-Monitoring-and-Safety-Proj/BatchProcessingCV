"""
Event merger for combining video detections with sensor data.
Implements logic to correlate pothole detections with sensor readings.
"""
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any
import pandas as pd
import numpy as np
from pathlib import Path

logger = logging.getLogger(__name__)


class EventMerger:
    """Merges video detections with CSV sensor data based on timestamps."""
    
    def __init__(self, event_window_seconds: float = 2.5):
        """
        Initialize event merger.
        
        Args:
            event_window_seconds: Half-window size for event aggregation (default 2.5s for 5s total window)
        """
        self.event_window_seconds = event_window_seconds
        logger.info(f"EventMerger initialized with {event_window_seconds * 2}s event window")
    
    def extract_video_timestamp(self, video_filename: str) -> Optional[datetime]:
        """
        Extract timestamp from video filename.
        Expected format: YYYY-MM-DD_HH-MM-SS.mp4
        
        Args:
            video_filename: Name of video file
            
        Returns:
            datetime object or None if parsing fails
        """
        try:
            # Extract the date and time part (remove extension)
            name_without_ext = Path(video_filename).stem
            
            # Format: YYYY-MM-DD_HH-MM-SS
            date_str, time_str = name_without_ext.split('_')
            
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
    
    def identify_pothole_events(self, df: pd.DataFrame) -> List[Dict[str, Any]]:
        """
        Identify pothole trigger events from CSV data.
        A trigger is when Pothole_flag changes from 0 to 1.
        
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
            
            # Find transitions from 0 to 1
            df = df.sort_values('timestamp')
            df['prev_flag'] = df[pothole_col].shift(1, fill_value=0)
            
            # Identify trigger points
            triggers = df[(df['prev_flag'] == 0) & (df[pothole_col] == 1)]
            
            for idx, row in triggers.iterrows():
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
        
        Args:
            df: DataFrame with sensor data
            trigger_time: Timestamp of pothole trigger
            
        Returns:
            Dictionary with aggregated sensor metrics
        """
        try:
            # Define time window
            start_time = trigger_time - timedelta(seconds=self.event_window_seconds)
            end_time = trigger_time + timedelta(seconds=self.event_window_seconds)
            
            # Filter data within window
            window_mask = (df['timestamp'] >= start_time) & (df['timestamp'] <= end_time)
            window_df = df[window_mask]
            
            if len(window_df) == 0:
                logger.warning(f"No sensor data found in window for trigger at {trigger_time}")
                return {}
            
            # Check if required columns exist
            required_cols = ['gyroscope_x', 'gyroscope_y', 'gyroscope_z', 
                           'accelerometer_x', 'accelerometer_y', 'accelerometer_z']
            missing_cols = [col for col in required_cols if col not in window_df.columns]
            if missing_cols:
                logger.warning(f"Missing sensor columns: {missing_cols}. Returning empty metrics.")
                return {}
            
            # Aggregate gyroscope data
            gyro_metrics = {
                'gyro_x_avg': float(window_df['gyroscope_x'].mean()),
                'gyro_y_avg': float(window_df['gyroscope_y'].mean()),
                'gyro_z_avg': float(window_df['gyroscope_z'].mean()),
                'gyro_x_std': float(window_df['gyroscope_x'].std()),
                'gyro_y_std': float(window_df['gyroscope_y'].std()),
                'gyro_z_std': float(window_df['gyroscope_z'].std())
            }
            
            # Aggregate accelerometer data
            accel_metrics = {
                'accel_x_avg': float(window_df['accelerometer_x'].mean()),
                'accel_y_avg': float(window_df['accelerometer_y'].mean()),
                'accel_z_avg': float(window_df['accelerometer_z'].mean()),
                'accel_x_std': float(window_df['accelerometer_x'].std()),
                'accel_y_std': float(window_df['accelerometer_y'].std()),
                'accel_z_std': float(window_df['accelerometer_z'].std())
            }
            
            # Calculate acceleration magnitude
            accel_magnitude = np.sqrt(
                window_df['accelerometer_x']**2 +
                window_df['accelerometer_y']**2 +
                window_df['accelerometer_z']**2
            )
            
            magnitude_metrics = {
                'accel_magnitude_avg': float(accel_magnitude.mean()),
                'accel_magnitude_max': float(accel_magnitude.max()),
                'accel_magnitude_std': float(accel_magnitude.std())
            }
            
            # GPS and velocity
            location_metrics = {
                'lat_avg': float(window_df['lat'].mean()),
                'lon_avg': float(window_df['lon'].mean()),
                'velocity_avg': float(window_df['velocity'].mean())
            }
            
            # Combine all metrics
            aggregated_metrics = {
                **gyro_metrics,
                **accel_metrics,
                **magnitude_metrics,
                **location_metrics,
                'sample_count': len(window_df)
            }
            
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
                logger.warning(f"No detections found in window for trigger at {trigger_time}")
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
            
            # Load CSV data
            df = pd.read_csv(csv_path)
            logger.info(f"Loaded CSV with {len(df)} rows")
            
            # Parse timestamps in CSV
            if 'Time' not in df.columns:
                logger.error("CSV missing 'Time' column")
                return []
            
            df['timestamp'] = df['Time'].apply(lambda x: self.parse_csv_time(x, video_start_time))
            df = df.dropna(subset=['timestamp'])
            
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
