"""
DynamoDB weighted aggregation logic.
"""

import sys
from pathlib import Path as _Path
from typing import Dict, Any, List
from datetime import datetime
from decimal import Decimal

_project_root = str(_Path(__file__).parent.parent.parent.resolve())
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from src.config.processing_config import ProcessingConfig
from src.processing.road_scores import damage_class, congestion_level, normalize_vehicle_counts
from src.utils.logger import get_logger

logger = get_logger(__name__)


def convert_floats_to_decimal(obj: Any) -> Any:
    """
    Recursively convert all float values to Decimal for DynamoDB compatibility.
    
    Args:
        obj: Object to convert (dict, list, or primitive)
        
    Returns:
        Object with floats converted to Decimal
    """
    if isinstance(obj, dict):
        return {k: convert_floats_to_decimal(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_floats_to_decimal(item) for item in obj]
    elif isinstance(obj, float):
        return Decimal(str(obj))
    else:
        return obj


class MetricsAggregator:
    """Merges a new clip/photo into a hexagon: averages over all visits, counts added up."""
    
    def __init__(self, config: ProcessingConfig):
        """
        Initialize MetricsAggregator.
        
        Args:
            config: Processing configuration
        """
        self.config = config
        self.max_videos = config.max_videos_per_hex
        logger.info("MetricsAggregator initialized (running mean over all visits)")
    
    @staticmethod
    def running_mean(existing_value: float, new_value: float, existing_count: int) -> float:
        """
        Mean of existing_count earlier values (summarised by existing_value) plus one new value.
        Handles both float and Decimal types from DynamoDB.
        """
        n = max(int(existing_count or 0), 0)
        return (float(existing_value) * n + float(new_value)) / (n + 1)
    
    def aggregate_damage_metrics(
        self,
        existing_item: Dict[str, Any],
        new_data: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Aggregate damage metrics with weighted averaging.
        
        Args:
            existing_item: Existing DynamoDB item
            new_data: New data to aggregate
            
        Returns:
            Updated item
        """
        n = int(existing_item.get('event_count', 0) or 0)   # visits already in this cell

        # Aggregate sensor metrics
        existing_sensor = existing_item.get('sensor_metrics', {})
        new_sensor = new_data.get('sensor_metrics', {})
        
        aggregated_sensor = {}
        for key in ['acc_x_avg', 'acc_y_avg', 'acc_z_avg', 
                    'gyro_x_avg', 'gyro_y_avg', 'gyro_z_avg']:
            existing_val = existing_sensor.get(key, 0.0)
            new_val = new_sensor.get(key, 0.0)
            aggregated_sensor[key] = self.running_mean(existing_val, new_val, n)
        
        # Aggregate derived metrics
        existing_derived = existing_item.get('derived_metrics', {})
        new_derived = new_data.get('derived_metrics', {})
        
        aggregated_derived = {}
        for key in ['roughness_index', 'spike_index', 'vertical_displacement',
                    'jerk_magnitude', 'ride_comfort_score']:
            existing_val = existing_derived.get(key, 0.0)
            new_val = new_derived.get(key, 0.0)
            aggregated_derived[key] = self.running_mean(existing_val, new_val, n)
        
        # Aggregate road damage area
        existing_damage = existing_item.get('road_damage_area_avg', 0.0)
        new_damage = new_data.get('road_damage_area_avg', 0.0)
        aggregated_damage = self.running_mean(existing_damage, new_damage, n)
        
        # Aggregate damage severity score
        existing_severity = existing_item.get('damage_severity_score', 0.0)
        new_severity = new_data.get('damage_severity_score', 0.0)
        aggregated_severity = self.running_mean(existing_severity, new_severity, n)
        
        # Aggregate damage frequency
        existing_frequency = existing_item.get('damage_frequency', 0.0)
        new_frequency = new_data.get('damage_frequency', 0.0)
        aggregated_frequency = self.running_mean(existing_frequency, new_frequency, n)
        
        # Accumulate pothole and crack counts (sum, not average)
        total_potholes = existing_item.get('total_potholes', 0) + new_data.get('total_potholes', 0)
        total_cracks = existing_item.get('total_cracks', 0) + new_data.get('total_cracks', 0)
        pothole_events_count = existing_item.get('pothole_events_count', 0) + new_data.get('pothole_events_count', 0)
        
        # Update videos list (keep last N)
        existing_videos = existing_item.get('last_5_videos', [])
        new_videos = new_data.get('videos', [])
        updated_videos = (existing_videos + new_videos)[-self.max_videos:]
        
        # Increment event count
        event_count = existing_item.get('event_count', 0) + 1
        
        # Re-evaluate prophet_classification from aggregated severity score
        # rather than blindly taking the most-recent video's classification
        prophet_class = damage_class(aggregated_severity)
        
        # Create updated item
        updated_item = {
            'hex_id': existing_item['hex_id'],
            'sensor_metrics': aggregated_sensor,
            'derived_metrics': aggregated_derived,
            'road_damage_area_avg': aggregated_damage,
            'damage_severity_score': aggregated_severity,
            'damage_frequency': aggregated_frequency,
            'total_potholes': total_potholes,
            'total_cracks': total_cracks,
            'pothole_events_count': pothole_events_count,
            'prophet_classification': prophet_class,
            'event_count': event_count,
            'last_5_videos': updated_videos,
            'last_corporation_visit': existing_item.get('last_corporation_visit'),
            'last_updated': datetime.utcnow().isoformat(),
            'location': new_data.get('location', existing_item.get('location', {}))
        }
        
        logger.debug(f"Aggregated damage metrics for hex {existing_item['hex_id']}")
        return convert_floats_to_decimal(updated_item)
    
    def aggregate_congestion_metrics(
        self,
        existing_item: Dict[str, Any],
        new_data: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Aggregate congestion metrics with weighted averaging.
        
        Args:
            existing_item: Existing DynamoDB item
            new_data: New data to aggregate
            
        Returns:
            Updated item
        """
        # Aggregate velocity
        n = int(existing_item.get('event_count', 0) or 0)   # visits already in this cell

        # Missing velocity = speed unknown: averaged over the visits that had a speed only
        existing_velocity = existing_item.get('velocity_avg')
        new_velocity = new_data.get('velocity_avg')
        velocity_n = int(existing_item.get('velocity_events', n if existing_velocity is not None else 0) or 0)
        if existing_velocity is None or new_velocity is None:
            aggregated_velocity = new_velocity if existing_velocity is None else existing_velocity
        else:
            aggregated_velocity = self.running_mean(existing_velocity, new_velocity, velocity_n)
        velocity_events = velocity_n + (1 if new_velocity is not None else 0)
        
        # Aggregate vehicle count
        existing_count = existing_item.get('vehicle_count_avg', 0.0)
        new_count = new_data.get('vehicle_count_avg', 0.0)
        aggregated_count = self.running_mean(existing_count, new_count, n)
        
        # Aggregate vehicle composition
        existing_comp = existing_item.get('vehicle_composition', {})
        new_comp = new_data.get('vehicle_composition', {})
        
        aggregated_comp = {}
        for key in ['light', 'medium', 'heavy']:
            existing_val = existing_comp.get(key, 0.0)
            new_val = new_comp.get(key, 0.0)
            aggregated_comp[key] = self.running_mean(existing_val, new_val, n)
        
        # Handle detailed vehicle composition - all 9 classes from CV model
        # Classes: car, motorcycle, bicycle, cycle_rickshaw, auto_rickshaw, e_rickshaw, bus, truck, tractor
        # Vehicles of each class per frame; older rows used the model's spelling ('Auto-Rickshaw')
        existing_detailed = normalize_vehicle_counts(existing_item.get('vehicle_detailed', {}))
        new_detailed = normalize_vehicle_counts(new_data.get('vehicle_detailed', {}))
        
        # Define all possible vehicle classes (normalize names)
        all_vehicle_classes = [
            'car', 'motorcycle', 'bicycle', 'cycle_rickshaw',
            'auto_rickshaw', 'e_rickshaw', 'bus', 'truck', 'tractor'
        ]
        
        aggregated_detailed = {}
        # First, include all standard classes
        for vehicle_type in all_vehicle_classes:
            existing_val = existing_detailed.get(vehicle_type, 0)
            new_val = new_detailed.get(vehicle_type, 0)
            aggregated_detailed[vehicle_type] = self.running_mean(existing_val, new_val, n)
        
        # Also include any other class the model reports
        all_vehicle_types = set(existing_detailed.keys()) | set(new_detailed.keys())
        for vehicle_type in all_vehicle_types:
            if vehicle_type not in aggregated_detailed:
                existing_val = existing_detailed.get(vehicle_type, 0)
                new_val = new_detailed.get(vehicle_type, 0)
                aggregated_detailed[vehicle_type] = self.running_mean(existing_val, new_val, n)
        
        # Aggregate traffic density
        existing_density = existing_item.get('traffic_density', 0.0)
        new_density = new_data.get('traffic_density', 0.0)
        aggregated_density = self.running_mean(existing_density, new_density, n)
        
        # Keep peak vehicle count as max
        existing_peak = existing_item.get('peak_vehicle_count', 0)
        new_peak = new_data.get('peak_vehicle_count', 0)
        # Convert Decimal to int if needed
        if isinstance(existing_peak, Decimal):
            existing_peak = int(existing_peak)
        if isinstance(new_peak, Decimal):
            new_peak = int(new_peak)
        peak_vehicle_count = max(existing_peak, new_peak)
        
        # Update videos list
        existing_videos = existing_item.get('last_5_videos', [])
        new_videos = new_data.get('videos', [])
        updated_videos = (existing_videos + new_videos)[-self.max_videos:]
        
        # Increment event count
        event_count = existing_item.get('event_count', 0) + 1

        # Peak hour: older rows only kept a flag for their latest clip
        existing_peak_events = existing_item.get('peak_hour_events')
        if existing_peak_events is None:
            existing_peak_events = n if existing_item.get('peak_hour_flag') else 0
        peak_hour_events = int(existing_peak_events) + (1 if new_data.get('peak_hour_flag') else 0)
        
        # Re-evaluate congestion_level from the merged vehicle counts (and speed), with the same
        # rule a single clip is labelled by (src/processing/road_scores.py)
        recalc_congestion = congestion_level(
            float(aggregated_velocity) if aggregated_velocity is not None else None,
            float(aggregated_density), float(peak_vehicle_count))
        
        # Create updated item
        updated_item = {
            'hex_id': existing_item['hex_id'],
            'velocity_avg': aggregated_velocity,
            'vehicle_count_avg': aggregated_count,
            'vehicle_composition': aggregated_comp,
            'vehicle_detailed': aggregated_detailed,
            'traffic_density': aggregated_density,
            'peak_vehicle_count': peak_vehicle_count,
            'road_name': new_data.get('road_name', existing_item.get('road_name', '')),
            'peak_hour_flag': peak_hour_events * 2 >= event_count,   # at least half the visits at peak hour
            'peak_hour_events': peak_hour_events,
            'velocity_events': velocity_events,
            'congestion_level': recalc_congestion,
            'event_count': event_count,
            'last_5_videos': updated_videos,
            'last_updated': datetime.utcnow().isoformat(),
            'location': new_data.get('location', existing_item.get('location', {}))
        }
        
        logger.debug(f"Aggregated congestion metrics for hex {existing_item['hex_id']}")
        return convert_floats_to_decimal(updated_item)
    
    def create_new_damage_item(
        self,
        hex_id: str,
        data: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Create a new damage metrics item.
        
        Args:
            hex_id: H3 hexagon ID
            data: Data for the new item
            
        Returns:
            New item
        """
        from .schema import TableSchema
        
        item = TableSchema.get_damage_item_template()
        item['hex_id'] = hex_id
        item['sensor_metrics'] = data.get('sensor_metrics', {})
        item['derived_metrics'] = data.get('derived_metrics', {})
        item['road_damage_area_avg'] = data.get('road_damage_area_avg', 0.0)
        item['damage_severity_score'] = data.get('damage_severity_score', 0.0)
        item['damage_frequency'] = data.get('damage_frequency', 0.0)
        item['total_potholes'] = data.get('total_potholes', 0)
        item['total_cracks'] = data.get('total_cracks', 0)
        item['pothole_events_count'] = data.get('pothole_events_count', 0)
        item['prophet_classification'] = data.get('prophet_classification', 'moderate')
        item['event_count'] = 1
        item['last_5_videos'] = data.get('videos', [])[:self.max_videos]
        item['last_updated'] = datetime.utcnow().isoformat()
        item['location'] = data.get('location', {})
        
        return convert_floats_to_decimal(item)
    
    def create_new_congestion_item(
        self,
        hex_id: str,
        data: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Create a new congestion metrics item.
        
        Args:
            hex_id: H3 hexagon ID
            data: Data for the new item
            
        Returns:
            New item
        """
        from .schema import TableSchema
        
        item = TableSchema.get_congestion_item_template()
        item['hex_id'] = hex_id
        item['velocity_avg'] = data.get('velocity_avg')   # None = unknown, dropped on write
        item['vehicle_count_avg'] = data.get('vehicle_count_avg', 0.0)
        item['vehicle_composition'] = data.get('vehicle_composition', {})
        item['vehicle_detailed'] = normalize_vehicle_counts(data.get('vehicle_detailed', {}))
        item['traffic_density'] = data.get('traffic_density', 0.0)
        item['peak_vehicle_count'] = data.get('peak_vehicle_count', 0)
        item['road_name'] = data.get('road_name', '')
        item['peak_hour_flag'] = data.get('peak_hour_flag', False)
        item['peak_hour_events'] = 1 if item['peak_hour_flag'] else 0
        item['velocity_events'] = 1 if item['velocity_avg'] is not None else 0
        item['congestion_level'] = data.get('congestion_level', 'low')
        item['event_count'] = 1
        item['last_5_videos'] = data.get('videos', [])[:self.max_videos]
        item['last_updated'] = datetime.utcnow().isoformat()
        item['location'] = data.get('location', {})
        
        return convert_floats_to_decimal(item)
