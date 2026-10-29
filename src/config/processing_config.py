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
    
    # Location processing - Different resolutions for different metrics
    # H3 Resolution reference:
    # Resolution 9: ~174m edge, ~0.105 km² area
    # Resolution 10: ~66m edge, ~0.015 km² area (congestion)
    # Resolution 11: ~25m edge, ~0.002 km² area
    # Resolution 12: ~9m edge, ~0.0003 km² area (precise congestion)
    h3_resolution: int = 12  # General default H3 resolution
    h3_resolution_congestion: int = 12  # ~10m radius for precise traffic monitoring
    h3_resolution_damage: int = 10  # ~50m radius for road damage aggregation
    
    # Hex aggregation: values are averaged over all visits; links to the last N videos kept
    max_videos_per_hex: int = 5
    
    # Prophet model parameters
    prophet_changepoint_prior_scale: float = 0.05
    prophet_seasonality_prior_scale: float = 10.0
    prophet_damage_threshold_severe: float = 15.0  # percentage
    prophet_damage_threshold_moderate: float = 5.0  # percentage
    
    # Geocoding API (supports multiple providers)
    geocoding_provider: str = 'opencage'  # 'opencage', 'nominatim', or 'google'
    geocoding_api_key: str = ''  # Required for opencage and google
    google_maps_api_key: str = ''  # Legacy support
    enable_geocoding: bool = True
    enable_city_detection: bool = True  # Detect city for table naming
    
    # Parallelism
    max_workers: int = 4
    max_concurrent_videos: int = 2
    
    # DynamoDB - City-based single tables (no date suffix)
    table_prefix: str = 'road_'
    damage_table_name: str = 'damage'  # Will become: road_{city}_damage
    congestion_table_name: str = 'congestion'  # Will become: road_{city}_congestion
    default_city: str = 'unknown'  # Fallback if city detection fails
    
    # Which parts of the pipeline run: 'legacy' (videos/<dd-MM-yyyy>/ + csv/<dd-MM-yyyy>/)
    # and/or 'patrol' (patrol/dt=.../ + csv/dt=.../). Comma separated.
    pipeline_modes: str = 'patrol'

    # AI Patrol / capture-day processing
    patrol_key_root: str = ''               # '' in production; '_pipeline_test/<run>/' for test uploads
    processed_prefix: str = 'processed/'    # the ONLY prefix this pipeline writes to in S3
    patrol_annotate: bool = True            # write annotated (upright, boxed) copies of clips/photos
    patrol_only_dates: str = ''             # optional comma list of yyyy-MM-dd to limit a run
    patrol_max_events: int = 0              # 0 = no limit (useful for a first trial run)
    coverage_h3_resolution: int = 10        # ride-quality hexagons from the sensor log
    # City lookup geocodes the point itself and reuses the answer within its H3 cell (Nominatim: 1 request/s)
    city_lookup_h3_resolution: int = 9      # events: one call per ~0.1 km2 cell
    coverage_city_lookup_h3_resolution: int = 8  # ride-quality cells: one call per ~0.7 km2 (many cells per drive)
    event_window_ms: int = 2000             # sensor rows joined to an event: |t - event| <= this
    gps_fallback_tolerance_ms: int = 30000  # use a CSV fix this close in time when the sidecar has no GPS
    # Road quality classes from roughness_index (RMS of 10 Hz accel-magnitude deltas, m/s^2)
    roughness_smooth_max: float = 0.45
    roughness_fair_max: float = 0.80

    # Ride comfort = 100 x (1 - sum(weight x min(value / scale, 1))). Scales are set to where a
    # road feels very rough on real phone data (roughness: smooth <= 0.45, rough > 0.80), so a
    # smooth road scores about 75-90 and a rough one under about 65. Vertical displacement is
    # not used: integrating the accelerometer twice drifts to metres on a few seconds of data.
    ride_comfort_weights: Dict[str, float] = field(default_factory=lambda: {
        'roughness_index': 0.7,
        'spike_index': 0.15,
        'jerk_magnitude': 0.15
    })
    ride_comfort_scales: Dict[str, float] = field(default_factory=lambda: {
        'roughness_index': 2.0,   # m/s^2
        'spike_index': 0.1,       # share of samples
        'jerk_magnitude': 1.5     # m/s^2 per sample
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
        config.h3_resolution_congestion = int(os.environ.get('H3_RESOLUTION_CONGESTION', str(config.h3_resolution_congestion)))
        config.h3_resolution_damage = int(os.environ.get('H3_RESOLUTION_DAMAGE', str(config.h3_resolution_damage)))
        config.max_workers = int(os.environ.get('MAX_WORKERS', str(config.max_workers)))
        
        # Detection thresholds
        config.congestion_confidence = float(os.environ.get('CONGESTION_CONFIDENCE', str(config.congestion_confidence)))
        config.pothole_confidence = float(os.environ.get('POTHOLE_CONFIDENCE', str(config.pothole_confidence)))
        
        # Model paths: default to repo weights/ folder
        project_root = Path(__file__).parent.parent.parent.resolve()
        default_weights_dir = project_root / 'weights'
        config.vehicle_model_path = os.environ.get('VEHICLE_MODEL_PATH', str(default_weights_dir / 'best_Congestion.pt'))
        config.damage_model_path = os.environ.get('DAMAGE_MODEL_PATH', str(default_weights_dir / 'best_Pothole.pt'))
        
        # Geocoding configuration
        config.geocoding_provider = os.environ.get('GEOCODING_PROVIDER', config.geocoding_provider)
        config.geocoding_api_key = os.environ.get('GEOCODING_API_KEY', '')
        config.google_maps_api_key = os.environ.get('GOOGLE_MAPS_API_KEY', config.geocoding_api_key)  # Legacy support
        config.enable_geocoding = bool(config.geocoding_api_key or config.google_maps_api_key) and \
                                  os.environ.get('ENABLE_GEOCODING', 'true').lower() == 'true'
        config.enable_city_detection = os.environ.get('ENABLE_CITY_DETECTION', 'true').lower() == 'true'
        
        # DynamoDB table configuration
        config.table_prefix = os.environ.get('DYNAMODB_TABLE_PREFIX', config.table_prefix)
        config.default_city = os.environ.get('DEFAULT_CITY', config.default_city)

        # Pipeline modes and AI Patrol settings
        config.pipeline_modes = os.environ.get('PIPELINE_MODES', config.pipeline_modes)
        config.patrol_key_root = os.environ.get('PATROL_KEY_ROOT', config.patrol_key_root)
        config.processed_prefix = os.environ.get('PROCESSED_PREFIX', config.processed_prefix)
        config.patrol_annotate = os.environ.get('PATROL_ANNOTATE', 'true').lower() == 'true'
        config.patrol_only_dates = os.environ.get('PATROL_ONLY_DATES', config.patrol_only_dates)
        config.patrol_max_events = int(os.environ.get('PATROL_MAX_EVENTS', str(config.patrol_max_events)))
        config.coverage_h3_resolution = int(os.environ.get('COVERAGE_H3_RESOLUTION', str(config.coverage_h3_resolution)))
        config.city_lookup_h3_resolution = int(os.environ.get('CITY_LOOKUP_H3_RESOLUTION',
                                                              str(config.city_lookup_h3_resolution)))
        config.coverage_city_lookup_h3_resolution = int(os.environ.get(
            'COVERAGE_CITY_LOOKUP_H3_RESOLUTION', str(config.coverage_city_lookup_h3_resolution)))
        
        return config
    
    def get_damage_table_name(self, city: str) -> str:
        """
        Get DynamoDB table name for damage metrics.
        
        Args:
            city: Sanitized city name (lowercase, underscores)
            
        Returns:
            Table name (e.g., 'road_mumbai_damage')
        """
        city = city or self.default_city
        return f"{self.table_prefix}{city}_{self.damage_table_name}"
    
    def get_congestion_table_name(self, city: str) -> str:
        """
        Get DynamoDB table name for congestion metrics.
        
        Args:
            city: Sanitized city name (lowercase, underscores)
            
        Returns:
            Table name (e.g., 'road_mumbai_congestion')
        """
        city = city or self.default_city
        return f"{self.table_prefix}{city}_{self.congestion_table_name}"
    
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

    @property
    def modes(self) -> set:
        """Enabled pipeline modes as a set ('legacy', 'patrol')."""
        return {m.strip().lower() for m in self.pipeline_modes.split(',') if m.strip()}

    def patrol_table_name(self, kind: str) -> str:
        """Table names for the capture-day data: road_patrol_events, road_device_days, road_coverage."""
        return {
            'patrol_events': f"{self.table_prefix}patrol_events",
            'device_days': f"{self.table_prefix}device_days",
            'coverage': f"{self.table_prefix}coverage",
        }[kind]
