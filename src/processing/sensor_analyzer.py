"""
Sensor data analysis from CSV files.
"""

import sys
import pandas as pd
import numpy as np
from pathlib import Path as _Path
from typing import Dict, Any, Optional, List, Tuple
from datetime import datetime

_project_root = str(_Path(__file__).parent.parent.parent.resolve())
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from src.config.processing_config import ProcessingConfig
from src.utils.logger import get_logger

logger = get_logger(__name__)


class SensorAnalyzer:
    """Analyzes sensor data from CSV files."""
    
    def __init__(self, config: ProcessingConfig):
        """
        Initialize SensorAnalyzer.
        
        Args:
            config: Processing configuration
        """
        self.config = config
        self.spike_threshold = config.acceleration_spike_threshold
        logger.info("SensorAnalyzer initialized")
    
    def load_csv(self, csv_path: str) -> Optional[pd.DataFrame]:
        """
        Load and validate CSV file. Supports two formats:
        1. Old format: timestamp, lat, lon, velocity, accelerometer_x/y/z, gyroscope_x/y/z
        2. New format: Time, SensorType, Value1/2/3, Latitude, Longitude, Speed
        
        Args:
            csv_path: Path to CSV file
            
        Returns:
            DataFrame or None if error
        """
        try:
            # Use python engine with sep=None to auto-detect separators and tolerate stray whitespace.
            # Skip bad lines instead of failing the whole pipeline on noisy CSVs.
            # Use na_values to handle common NA representations
            df = pd.read_csv(
                csv_path, 
                sep=None, 
                engine='python', 
                on_bad_lines='skip',
                na_values=['', 'NA', 'N/A', 'null', 'NULL', 'None']
            )
            
            # Check if this is the new format (Time, SensorType/SensorTyp, Value1, etc.)
            # Handle both full and truncated column names
            sensor_type_col = None
            if 'SensorType' in df.columns:
                sensor_type_col = 'SensorType'
            elif 'SensorTyp' in df.columns:
                sensor_type_col = 'SensorTyp'
            
            if sensor_type_col and 'Time' in df.columns:
                logger.info(f"Detected new CSV format (using '{sensor_type_col}' column), transforming...")
                df = self._transform_new_format(df, sensor_type_col)
                if df is None:
                    return None
            
            # Validate required columns
            required_columns = [
                'timestamp', 'lat', 'lon', 'velocity',
                'accelerometer_x', 'accelerometer_y', 'accelerometer_z',
                'gyroscope_x', 'gyroscope_y', 'gyroscope_z'
            ]
            
            missing_columns = [col for col in required_columns if col not in df.columns]
            if missing_columns:
                logger.error(f"Missing columns in CSV: {missing_columns}")
                return None
            
            # Convert timestamp to datetime if not already
            if df['timestamp'].dtype == 'object':
                df['timestamp'] = pd.to_datetime(df['timestamp'])
            
            logger.info(f"Loaded CSV with {len(df)} rows")
            return df
            
        except Exception as e:
            logger.error(f"Error loading CSV {csv_path}: {e}")
            return None
    
    def _transform_new_format(self, df: pd.DataFrame, sensor_type_col: str = 'SensorType') -> Optional[pd.DataFrame]:
        """
        Transform new CSV format to expected format.
        New format: Time, SensorType, Value1, Value2, Value3, Latitude, Longitude, Speed, Pothole
        Expected: timestamp, lat, lon, velocity, accelerometer_x/y/z, gyroscope_x/y/z, Pothole_flag
        
        Args:
            df: DataFrame with new format columns
            sensor_type_col: Name of the sensor type column (SensorType or SensorTyp)
            
        Returns:
            Transformed DataFrame or None if error
        """
        try:
            logger.info(f"Transforming new CSV format with {len(df)} rows, sensor_type_col={sensor_type_col}")
            
            # Create separate dataframes for accelerometer and gyroscope
            accel_mask = df[sensor_type_col].str.startswith('Accelero', na=False)
            gyro_mask = df[sensor_type_col].str.startswith('Gyro', na=False)
            
            accel_df = df[accel_mask].copy()
            gyro_df = df[gyro_mask].copy()
            
            logger.info(f"Found {len(accel_df)} accelerometer rows, {len(gyro_df)} gyroscope rows")
            
            if len(accel_df) == 0 and len(gyro_df) == 0:
                logger.warning("No accelerometer or gyroscope data found")
                return None
            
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
            
            # Parse timestamps - format is HH:MM:SS.mmm
            # We'll keep as string for now and convert later with date context
            accel_df['Time_str'] = accel_df['Time'].astype(str)
            gyro_df['Time_str'] = gyro_df['Time'].astype(str)
            
            # Merge on Time to get complete rows with both sensor types
            # Use outer join to keep all data, then forward/backward fill missing values
            merged_df = pd.merge(
                accel_df[['Time', 'Time_str', 'accelerometer_x', 'accelerometer_y', 'accelerometer_z', 'lat', 'lon', 'velocity', 'Pothole']],
                gyro_df[['Time', 'gyroscope_x', 'gyroscope_y', 'gyroscope_z']],
                on='Time',
                how='outer'
            )
            
            # Forward fill missing sensor values (gyro and accel readings come at slightly different times)
            sensor_cols = ['accelerometer_x', 'accelerometer_y', 'accelerometer_z', 
                          'gyroscope_x', 'gyroscope_y', 'gyroscope_z']
            for col in sensor_cols:
                if col in merged_df.columns:
                    merged_df[col] = merged_df[col].ffill().bfill()
            
            # Forward fill location and velocity
            for col in ['lat', 'lon', 'velocity']:
                if col in merged_df.columns:
                    merged_df[col] = merged_df[col].ffill().bfill()
            
            # Rename Pothole to Pothole_flag for consistency
            if 'Pothole' in merged_df.columns:
                merged_df['Pothole_flag'] = merged_df['Pothole'].fillna(0)
            
            # Keep Time column as 'timestamp' string (will be converted with date later)
            merged_df['timestamp'] = merged_df['Time']
            
            # Drop rows with missing critical sensor data
            required_cols = ['accelerometer_x', 'gyroscope_x']
            merged_df = merged_df.dropna(subset=[c for c in required_cols if c in merged_df.columns])
            
            # Remove duplicates based on Time
            merged_df = merged_df.drop_duplicates(subset=['Time'], keep='first')
            
            # Select and reorder final columns
            final_cols = ['timestamp', 'lat', 'lon', 'velocity', 
                         'accelerometer_x', 'accelerometer_y', 'accelerometer_z',
                         'gyroscope_x', 'gyroscope_y', 'gyroscope_z', 'Pothole_flag']
            final_cols = [c for c in final_cols if c in merged_df.columns]
            
            result_df = merged_df[final_cols].copy()
            
            logger.info(f"Transformed to {len(result_df)} complete sensor readings")
            logger.info(f"Final columns: {list(result_df.columns)}")
            
            return result_df
            
        except Exception as e:
            logger.error(f"Error transforming new format CSV: {e}", exc_info=True)
            return None
    
    def calculate_roughness_index(self, df: pd.DataFrame) -> float:
        """
        Calculate roughness index from acceleration data.
        Formula: sqrt(sum of squared acceleration deltas) / number of samples
        
        Args:
            df: DataFrame with accelerometer data
            
        Returns:
            Roughness index value
        """
        try:
            # Calculate magnitude of acceleration vector
            acc_magnitude = np.sqrt(
                df['accelerometer_x']**2 +
                df['accelerometer_y']**2 +
                df['accelerometer_z']**2
            )
            
            # Calculate deltas
            deltas = np.diff(acc_magnitude)
            
            # Calculate roughness index
            roughness = np.sqrt(np.sum(deltas**2)) / len(deltas) if len(deltas) > 0 else 0.0
            
            return float(roughness)
            
        except Exception as e:
            logger.error(f"Error calculating roughness index: {e}")
            return 0.0
    
    def calculate_spike_index(self, df: pd.DataFrame) -> float:
        """
        Calculate spike index - ratio of acceleration spikes above threshold.
        
        Args:
            df: DataFrame with accelerometer data
            
        Returns:
            Spike index (0-1)
        """
        try:
            # Calculate acceleration magnitude
            acc_magnitude = np.sqrt(
                df['accelerometer_x']**2 +
                df['accelerometer_y']**2 +
                df['accelerometer_z']**2
            )
            
            # Calculate standard deviation
            std_dev = np.std(acc_magnitude)
            mean_acc = np.mean(acc_magnitude)
            
            # Count spikes above threshold
            threshold = mean_acc + (self.spike_threshold * std_dev)
            spike_count = np.sum(acc_magnitude > threshold)
            
            # Calculate spike index
            spike_index = spike_count / len(acc_magnitude) if len(acc_magnitude) > 0 else 0.0
            
            return float(spike_index)
            
        except Exception as e:
            logger.error(f"Error calculating spike index: {e}")
            return 0.0
    
    def calculate_vertical_displacement(self, df: pd.DataFrame) -> float:
        """
        Calculate vertical displacement by double integration of vertical acceleration.
        
        Args:
            df: DataFrame with accelerometer data
            
        Returns:
            Vertical displacement in meters
        """
        try:
            # Get vertical acceleration (z-axis)
            acc_z = df['accelerometer_z'].values
            
            # Estimate time intervals (assuming regular sampling)
            if 'timestamp' in df.columns:
                time_diffs = df['timestamp'].diff().dt.total_seconds()
                dt = time_diffs.median()
            else:
                dt = 0.1  # Default 100ms sampling
            
            # First integration to get velocity
            velocity_z = np.cumsum(acc_z) * dt
            
            # Second integration to get displacement
            displacement = np.cumsum(velocity_z) * dt
            
            # Return total displacement (absolute)
            total_displacement = np.abs(displacement[-1]) if len(displacement) > 0 else 0.0
            
            return float(total_displacement)
            
        except Exception as e:
            logger.error(f"Error calculating vertical displacement: {e}")
            return 0.0
    
    def calculate_jerk_magnitude(self, df: pd.DataFrame) -> float:
        """
        Calculate average jerk magnitude (rate of change of acceleration).
        
        Args:
            df: DataFrame with accelerometer data
            
        Returns:
            Average jerk magnitude
        """
        try:
            # Calculate acceleration magnitude
            acc_magnitude = np.sqrt(
                df['accelerometer_x']**2 +
                df['accelerometer_y']**2 +
                df['accelerometer_z']**2
            )
            
            # Calculate jerk (derivative of acceleration)
            jerk = np.abs(np.diff(acc_magnitude))
            
            # Return average jerk
            avg_jerk = np.mean(jerk) if len(jerk) > 0 else 0.0
            
            return float(avg_jerk)
            
        except Exception as e:
            logger.error(f"Error calculating jerk magnitude: {e}")
            return 0.0
    
    def calculate_ride_comfort_score(self, sensor_metrics: Dict[str, float]) -> float:
        """
        Calculate ride comfort score using weighted combination of metrics.
        Score range: 0-100 (higher is better comfort)
        
        Args:
            sensor_metrics: Dictionary with roughness_index, spike_index, etc.
            
        Returns:
            Ride comfort score (0-100)
        """
        try:
            weights = self.config.ride_comfort_weights
            
            # Normalize each metric to 0-1 range (higher = worse)
            # These normalization factors are approximate and may need tuning
            roughness_norm = min(sensor_metrics.get('roughness_index', 0) / 10.0, 1.0)
            spike_norm = sensor_metrics.get('spike_index', 0)  # Already 0-1
            displacement_norm = min(sensor_metrics.get('vertical_displacement', 0) / 1.0, 1.0)
            jerk_norm = min(sensor_metrics.get('jerk_magnitude', 0) / 5.0, 1.0)
            
            # Calculate weighted discomfort score (0-1, higher = worse)
            discomfort = (
                weights['roughness_index'] * roughness_norm +
                weights['spike_index'] * spike_norm +
                weights['vertical_displacement'] * displacement_norm +
                weights['jerk_magnitude'] * jerk_norm
            )
            
            # Convert to comfort score (0-100, higher = better)
            comfort_score = (1.0 - discomfort) * 100
            
            return max(0.0, min(100.0, comfort_score))
            
        except Exception as e:
            logger.error(f"Error calculating ride comfort score: {e}")
            return 50.0  # Default middle score
    
    def analyze_sensor_data(self, csv_path: str) -> Optional[Dict[str, Any]]:
        """
        Perform complete sensor data analysis.
        
        Args:
            csv_path: Path to CSV file
            
        Returns:
            Dictionary with all sensor metrics
        """
        df = self.load_csv(csv_path)
        if df is None:
            return None
        
        try:
            # Calculate basic statistics
            acc_x_avg = df['accelerometer_x'].mean()
            acc_y_avg = df['accelerometer_y'].mean()
            acc_z_avg = df['accelerometer_z'].mean()
            gyro_x_avg = df['gyroscope_x'].mean()
            gyro_y_avg = df['gyroscope_y'].mean()
            gyro_z_avg = df['gyroscope_z'].mean()
            velocity_avg = df['velocity'].mean()
            
            # Calculate derived metrics
            roughness_index = self.calculate_roughness_index(df)
            spike_index = self.calculate_spike_index(df)
            vertical_displacement = self.calculate_vertical_displacement(df)
            jerk_magnitude = self.calculate_jerk_magnitude(df)
            
            # Calculate ride comfort score
            sensor_metrics_dict = {
                'roughness_index': roughness_index,
                'spike_index': spike_index,
                'vertical_displacement': vertical_displacement,
                'jerk_magnitude': jerk_magnitude
            }
            ride_comfort_score = self.calculate_ride_comfort_score(sensor_metrics_dict)
            
            # Get location data (use median for representative location)
            # Fill missing lat/lon with nearest valid values first
            df['lat'] = df['lat'].ffill().bfill()
            df['lon'] = df['lon'].ffill().bfill()
            
            lat = df['lat'].median()
            lon = df['lon'].median()
            
            # Handle case where all lat/lon are NaN
            if pd.isna(lat) or pd.isna(lon):
                logger.warning("All lat/lon values are missing, using 0.0")
                lat = 0.0
                lon = 0.0
            
            metrics = {
                'sensor_averages': {
                    'acc_x_avg': float(acc_x_avg),
                    'acc_y_avg': float(acc_y_avg),
                    'acc_z_avg': float(acc_z_avg),
                    'gyro_x_avg': float(gyro_x_avg),
                    'gyro_y_avg': float(gyro_y_avg),
                    'gyro_z_avg': float(gyro_z_avg)
                },
                'derived_metrics': {
                    'roughness_index': float(roughness_index),
                    'spike_index': float(spike_index),
                    'vertical_displacement': float(vertical_displacement),
                    'jerk_magnitude': float(jerk_magnitude),
                    'ride_comfort_score': float(ride_comfort_score)
                },
                'velocity_avg': float(velocity_avg),
                'location': {
                    'lat': float(lat),
                    'lon': float(lon)
                },
                'sample_count': len(df)
            }
            
            logger.info(f"Sensor analysis complete: {metrics['sample_count']} samples")
            return metrics
            
        except Exception as e:
            logger.error(f"Error analyzing sensor data: {e}")
            return None
    
    def get_time_window_data(
        self,
        df: pd.DataFrame,
        start_time: datetime,
        end_time: datetime
    ) -> pd.DataFrame:
        """
        Extract data for a specific time window.
        
        Args:
            df: DataFrame with timestamp column
            start_time: Start timestamp
            end_time: End timestamp
            
        Returns:
            Filtered DataFrame
        """
        mask = (df['timestamp'] >= start_time) & (df['timestamp'] <= end_time)
        return df[mask]
    
    def get_location_at_timestamp(
        self,
        df: pd.DataFrame,
        target_time: datetime,
        tolerance_seconds: float = 5.0
    ) -> Tuple[float, float]:
        """
        Get lat/lon for a specific timestamp with fallback to nearest valid value.
        
        Args:
            df: DataFrame with timestamp, lat, lon columns
            target_time: Target timestamp to find location for
            tolerance_seconds: Max time difference to search for valid location
            
        Returns:
            Tuple of (lat, lon), returns (0.0, 0.0) if not found
        """
        try:
            if df is None or len(df) == 0:
                return (0.0, 0.0)
            
            # Ensure lat/lon have no NaN by forward/backward fill
            df_filled = df.copy()
            df_filled['lat'] = df_filled['lat'].ffill().bfill()
            df_filled['lon'] = df_filled['lon'].ffill().bfill()
            
            # Find the closest timestamp
            if 'timestamp' not in df_filled.columns:
                # Use median if no timestamp
                return (float(df_filled['lat'].median()), float(df_filled['lon'].median()))
            
            # Calculate time differences
            time_diffs = (df_filled['timestamp'] - target_time).abs()
            min_idx = time_diffs.idxmin()
            min_diff = time_diffs[min_idx].total_seconds()
            
            if min_diff <= tolerance_seconds:
                lat = df_filled.loc[min_idx, 'lat']
                lon = df_filled.loc[min_idx, 'lon']
                return (float(lat), float(lon))
            else:
                # Fallback to median if no close timestamp found
                logger.warning(f"No location within {tolerance_seconds}s of {target_time}, using median")
                return (float(df_filled['lat'].median()), float(df_filled['lon'].median()))
                
        except Exception as e:
            logger.error(f"Error getting location at timestamp: {e}")
            return (0.0, 0.0)
