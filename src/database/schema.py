"""
DynamoDB table schema definitions.
"""

from typing import Dict, Any


class TableSchema:
    """DynamoDB table schema definitions."""
    
    @staticmethod
    def get_damage_table_schema(table_name: str) -> Dict[str, Any]:
        """
        Get schema for road damage metrics table.
        
        Args:
            table_name: Table name
            
        Returns:
            DynamoDB table schema
        """
        return {
            'TableName': table_name,
            'KeySchema': [
                {
                    'AttributeName': 'hex_id',
                    'KeyType': 'HASH'  # Partition key
                }
            ],
            'AttributeDefinitions': [
                {
                    'AttributeName': 'hex_id',
                    'AttributeType': 'S'
                }
            ],
            'BillingMode': 'PAY_PER_REQUEST',  # On-demand billing
            'Tags': [
                {
                    'Key': 'Type',
                    'Value': 'RoadDamage'
                }
            ]
        }
    
    @staticmethod
    def get_congestion_table_schema(table_name: str) -> Dict[str, Any]:
        """
        Get schema for road congestion metrics table.
        
        Args:
            table_name: Table name
            
        Returns:
            DynamoDB table schema
        """
        return {
            'TableName': table_name,
            'KeySchema': [
                {
                    'AttributeName': 'hex_id',
                    'KeyType': 'HASH'  # Partition key
                }
            ],
            'AttributeDefinitions': [
                {
                    'AttributeName': 'hex_id',
                    'AttributeType': 'S'
                }
            ],
            'BillingMode': 'PAY_PER_REQUEST',
            'Tags': [
                {
                    'Key': 'Type',
                    'Value': 'RoadCongestion'
                }
            ]
        }
    
    @staticmethod
    def get_damage_item_template() -> Dict[str, Any]:
        """
        Get template for damage metrics item.
        
        Returns:
            Item template
        """
        return {
            'hex_id': '',  # H3 hexagon ID (partition key)
            'sensor_metrics': {
                'acc_x_avg': 0.0,
                'acc_y_avg': 0.0,
                'acc_z_avg': 0.0,
                'gyro_x_avg': 0.0,
                'gyro_y_avg': 0.0,
                'gyro_z_avg': 0.0
            },
            'derived_metrics': {
                'roughness_index': 0.0,
                'spike_index': 0.0,
                'vertical_displacement': 0.0,
                'jerk_magnitude': 0.0,
                'ride_comfort_score': 0.0
            },
            'road_damage_area_avg': 0.0,
            'damage_severity_score': 0.0,   # 0-100 scale
            'damage_frequency': 0.0,        # % of frames with damage
            'total_potholes': 0,
            'total_cracks': 0,
            'pothole_events_count': 0,       # Events merged from sensor data
            'prophet_classification': '',    # "severe" | "moderate" | "good"
            'event_count': 0,
            'last_5_videos': [],  # List of S3 URIs
            'last_corporation_visit': None,
            'last_updated': '',  # ISO timestamp
            'location': {
                'lat': 0.0,
                'lon': 0.0,
                'city': '',
                'state': ''
            }
        }
    
    @staticmethod
    def get_congestion_item_template() -> Dict[str, Any]:
        """
        Get template for congestion metrics item.
        
        Returns:
            Item template
        """
        return {
            'hex_id': '',  # H3 hexagon ID (partition key)
            'velocity_avg': 0.0,
            'vehicle_count_avg': 0.0,
            'vehicle_composition': {
                'light': 0.0,  # Percentage
                'medium': 0.0,
                'heavy': 0.0
            },
            'vehicle_detailed': {  # All 9 classes from CV model: vehicles of that class per frame
                'car': 0,
                'motorcycle': 0,
                'bicycle': 0,
                'cycle_rickshaw': 0,
                'auto_rickshaw': 0,
                'e_rickshaw': 0,
                'bus': 0,
                'truck': 0,
                'tractor': 0
            },
            'traffic_density': 0.0,       # Vehicles per frame
            'peak_vehicle_count': 0,       # Max vehicles in single frame
            'road_name': '',
            'peak_hour_flag': False,
            'congestion_level': '',  # "high" | "medium" | "low"
            'event_count': 0,
            'last_5_videos': [],  # List of S3 URIs
            'last_updated': '',  # ISO timestamp
            'location': {
                'lat': 0.0,
                'lon': 0.0,
                'city': '',
                'state': ''
            }
        }
    
    @staticmethod
    def get_processed_videos_table_schema(table_name: str) -> Dict[str, Any]:
        """
        Get schema for processed videos tracking table.
        
        Args:
            table_name: Table name
            
        Returns:
            DynamoDB table schema
        """
        return {
            'TableName': table_name,
            'KeySchema': [
                {
                    'AttributeName': 'device_id',
                    'KeyType': 'HASH'  # Partition key
                },
                {
                    'AttributeName': 'video_key',
                    'KeyType': 'RANGE'  # Sort key: date#video_name
                }
            ],
            'AttributeDefinitions': [
                {
                    'AttributeName': 'device_id',
                    'AttributeType': 'S'
                },
                {
                    'AttributeName': 'video_key',
                    'AttributeType': 'S'
                }
            ],
            'BillingMode': 'PAY_PER_REQUEST',
            'Tags': [
                {
                    'Key': 'Type',
                    'Value': 'ProcessedVideos'
                }
            ]
        }

    @staticmethod
    def _keyed_table(table_name: str, hash_key: str, range_key: str = None, type_tag: str = '') -> Dict[str, Any]:
        keys = [{'AttributeName': hash_key, 'KeyType': 'HASH'}]
        attrs = [{'AttributeName': hash_key, 'AttributeType': 'S'}]
        if range_key:
            keys.append({'AttributeName': range_key, 'KeyType': 'RANGE'})
            attrs.append({'AttributeName': range_key, 'AttributeType': 'S'})
        return {
            'TableName': table_name,
            'KeySchema': keys,
            'AttributeDefinitions': attrs,
            'BillingMode': 'PAY_PER_REQUEST',
            'Tags': [{'Key': 'Type', 'Value': type_tag}],
        }

    @staticmethod
    def get_patrol_events_table_schema(table_name: str) -> Dict[str, Any]:
        """
        One item per AI Patrol event (clip or detection photo).
        PK device_day = '<device>#<yyyy-MM-dd>', SK event_sk = '<timestamp_ms>#<kind>#<stem>'.
        """
        return TableSchema._keyed_table(table_name, 'device_day', 'event_sk', 'PatrolEvents')

    @staticmethod
    def get_device_days_table_schema(table_name: str) -> Dict[str, Any]:
        """One item per (device, capture day): sensor-log stats, event counts, device health."""
        return TableSchema._keyed_table(table_name, 'device_id', 'date', 'DeviceDays')

    @staticmethod
    def get_coverage_table_schema(table_name: str) -> Dict[str, Any]:
        """Ride quality per H3 hexagon from the continuous sensor log (every road driven)."""
        return TableSchema._keyed_table(table_name, 'hex_id', None, 'RoadCoverage')
