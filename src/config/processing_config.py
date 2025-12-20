"""
Processing configuration and parameters.
"""

import os
from pathlib import Path
from dataclasses import dataclass, field
from typing import Dict, Tuple

# Auto-load .env file if it exists
try:
    from dotenv import load_dotenv
    # Load from project root (2 levels up from this file)
    env_path = Path(__file__).parent.parent.parent / '.env'
    if env_path.exists():
        load_dotenv(env_path)
except ImportError:
    pass  # python-dotenv not installed, skip


@dataclass
class ProcessingConfig:
    """Configuration for video and data processing."""
    
    # Local storage
    local_tmp_base: str = '/tmp/batch_processing'
    cleanup_on_success: bool = True
    cleanup_on_failure: bool = False
    
    # Video processing
    frame_skip: int = 5  # Process every Nth frame
    target_frame_width: int = 1280
    target_frame_height: int = 720
    use_gpu: bool = True
    batch_size: int = 8
    
    # Detection thresholds (matching notebook)
    congestion_confidence: float = 0.40
    pothole_confidence: float = 0.35
    
    # Model paths (REQUIRED)
    vehicle_model_path: str = ''
    damage_model_path: str = ''
    
    # Vehicle classification (all 9 classes from congestion YOLO model)
    # Model classes: Auto-Rickshaw, Bicycle, Bus, Car, E-Rickshaw, Tractor, Truck, cycle-rickshaw, motorcycle
    vehicle_classes: Dict[str, list] = field(default_factory=lambda: {
        'light': ['car', 'motorcycle', 'bicycle', 'cycle-rickshaw'],
        'medium': ['auto-rickshaw', 'e-rickshaw', 'bus'],
        'heavy': ['truck', 'tractor']
    })
    
    # Metrics calculation
    damage_area_min_confidence: float = 0.6
    coverage_calculation_method: str = 'bbox'  # 'bbox' or 'segmentation'
    
    # Sensor data analysis
    acceleration_spike_threshold: float = 2.0  # Standard deviations
    velocity_low_threshold: float = 20.0  # km/h
    velocity_medium_threshold: float = 40.0  # km/h
    
    # Peak hours (24-hour format)
    peak_hours_morning: Tuple[int, int] = (7, 10)  # 7 AM to 10 AM
    peak_hours_evening: Tuple[int, int] = (17, 20)  # 5 PM to 8 PM
    
    # Location processing
    h3_resolution: int = 9  # ~100m hexagon tiles
    
    # Aggregation weights
    aggregation_weight_new: float = 0.7
    aggregation_weight_existing: float = 0.3
    max_videos_per_hex: int = 5
    
    # Prophet model parameters
    prophet_changepoint_prior_scale: float = 0.05
    prophet_seasonality_prior_scale: float = 10.0
    prophet_damage_threshold_severe: float = 15.0  # percentage
    prophet_damage_threshold_moderate: float = 5.0  # percentage
    
    # Google Maps API
    google_maps_api_key: str = ''
    enable_geocoding: bool = True
    
    # Parallelism
    max_workers: int = 4
    max_concurrent_videos: int = 2
    
    # DynamoDB
    table_prefix: str = 'road_'
    damage_table_suffix: str = 'damage'
    congestion_table_suffix: str = 'congestion'
    
    # Ride comfort scoring weights
    ride_comfort_weights: Dict[str, float] = field(default_factory=lambda: {
        'roughness_index': 0.3,
        'spike_index': 0.25,
        'vertical_displacement': 0.2,
        'jerk_magnitude': 0.25
    })
    
    @classmethod
    def from_environment(cls) -> 'ProcessingConfig':
        """
        Create configuration from environment variables.
        
        Returns:
            ProcessingConfig instance
        """
        config = cls()
        
        # Override with environment variables if present
        config.local_tmp_base = os.environ.get('LOCAL_TMP_BASE', config.local_tmp_base)
        config.cleanup_on_success = os.environ.get('CLEANUP_ON_SUCCESS', 'true').lower() == 'true'
        config.use_gpu = os.environ.get('USE_GPU', 'true').lower() == 'true'
        config.batch_size = int(os.environ.get('BATCH_SIZE', str(config.batch_size)))
        config.frame_skip = int(os.environ.get('FRAME_SKIP', str(config.frame_skip)))
        config.h3_resolution = int(os.environ.get('H3_RESOLUTION', str(config.h3_resolution)))
        config.max_workers = int(os.environ.get('MAX_WORKERS', str(config.max_workers)))
        
        # Detection thresholds
        config.congestion_confidence = float(os.environ.get('CONGESTION_CONFIDENCE', str(config.congestion_confidence)))
        config.pothole_confidence = float(os.environ.get('POTHOLE_CONFIDENCE', str(config.pothole_confidence)))
        
        # Model paths: default to repo weights/ folder
        project_root = Path(__file__).parent.parent.parent.resolve()
        default_weights_dir = project_root / 'weights'
        config.vehicle_model_path = os.environ.get('VEHICLE_MODEL_PATH', str(default_weights_dir / 'best_Congestion.pt'))
        config.damage_model_path = os.environ.get('DAMAGE_MODEL_PATH', str(default_weights_dir / 'best_Pothole.pt'))
        
        # Google Maps API key
        config.google_maps_api_key = os.environ.get('GOOGLE_MAPS_API_KEY', '')
        config.enable_geocoding = bool(config.google_maps_api_key) and \
                                  os.environ.get('ENABLE_GEOCODING', 'true').lower() == 'true'
        
        # DynamoDB table prefix
        config.table_prefix = os.environ.get('DYNAMODB_TABLE_PREFIX', config.table_prefix)
        
        return config
    
    def get_damage_table_name(self, date_str: str) -> str:
        """
        Get DynamoDB table name for damage metrics.
        
        Args:
            date_str: Date string in YYYYMMDD format
            
        Returns:
            Table name
        """
        return f"{self.table_prefix}{self.damage_table_suffix}_{date_str}"
    
    def get_congestion_table_name(self, date_str: str) -> str:
        """
        Get DynamoDB table name for congestion metrics.
        
        Args:
            date_str: Date string in YYYYMMDD format
            
        Returns:
            Table name
        """
        return f"{self.table_prefix}{self.congestion_table_suffix}_{date_str}"
    
    def is_peak_hour(self, hour: int) -> bool:
        """
        Check if hour is within peak hours.
        
        Args:
            hour: Hour in 24-hour format (0-23)
            
        Returns:
            True if peak hour
        """
        morning_start, morning_end = self.peak_hours_morning
        evening_start, evening_end = self.peak_hours_evening
        
        return (morning_start <= hour < morning_end) or \
               (evening_start <= hour < evening_end)
