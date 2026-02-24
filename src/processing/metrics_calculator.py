"""
Metrics calculation for vehicle detection and road damage.
"""

import sys
import numpy as np
from pathlib import Path as _Path
from typing import Dict, List, Any, Tuple

_project_root = str(_Path(__file__).parent.parent.parent.resolve())
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from src.config.processing_config import ProcessingConfig
from src.utils.logger import get_logger

logger = get_logger(__name__)


class MetricsCalculator:
    """Calculates metrics from detection results."""
    
    def __init__(self, config: ProcessingConfig):
        """
        Initialize MetricsCalculator.
        
        Args:
            config: Processing configuration
        """
        self.config = config
        self.vehicle_classes = config.vehicle_classes
        logger.info("MetricsCalculator initialized")
    
    def calculate_total_vehicle_count(self, detections: Dict[str, int]) -> int:
        """
        Calculate total vehicle count across all classes.
        
        Args:
            detections: Dictionary of {class_name: count}
            
        Returns:
            Total vehicle count
        """
        total = sum(detections.values())
        return total
    
    def calculate_vehicle_coverage(
        self,
        detections: List[Dict[str, Any]],
        frame_area: int
    ) -> float:
        """
        Calculate percentage of frame covered by vehicles.
        
        Args:
            detections: List of detection dictionaries with bounding boxes
            frame_area: Total frame area in pixels
            
        Returns:
            Coverage percentage (0-100)
        """
        if frame_area == 0:
            return 0.0
        
        total_vehicle_area = 0
        
        for detection in detections:
            if 'bbox' in detection:
                # bbox format: [x1, y1, x2, y2]
                bbox = detection['bbox']
                width = bbox[2] - bbox[0]
                height = bbox[3] - bbox[1]
                area = width * height
                total_vehicle_area += area
        
        coverage = (total_vehicle_area / frame_area) * 100
        return min(coverage, 100.0)  # Cap at 100%
    
    def calculate_road_damage_area(
        self,
        damage_detections: List[Dict[str, Any]],
        frame_area: int
    ) -> float:
        """
        Calculate percentage of frame showing road damage.
        
        Args:
            damage_detections: List of damage detection dictionaries
            frame_area: Total frame area in pixels
            
        Returns:
            Damage area percentage (0-100)
        """
        if frame_area == 0:
            return 0.0
        
        total_damage_area = 0
        
        for detection in damage_detections:
            if 'bbox' in detection and detection.get('confidence', 0) >= \
                    self.config.damage_area_min_confidence:
                bbox = detection['bbox']
                width = bbox[2] - bbox[0]
                height = bbox[3] - bbox[1]
                area = width * height
                total_damage_area += area
        
        damage_percentage = (total_damage_area / frame_area) * 100
        return min(damage_percentage, 100.0)
    
    def classify_vehicle_composition(
        self,
        detections: Dict[str, int]
    ) -> Dict[str, Any]:
        """
        Classify vehicles into light/medium/heavy categories and provide detailed breakdown.
        Handles all 9 congestion model classes: Auto-Rickshaw, Bicycle, Bus, Car, 
        E-Rickshaw, Tractor, Truck, cycle-rickshaw, motorcycle
        
        Args:
            detections: Dictionary of {class_name: count}
            
        Returns:
            Dictionary with composition percentages and detailed counts
        """
        total = sum(detections.values())
        if total == 0:
            return {
                'light': 0.0, 
                'medium': 0.0, 
                'heavy': 0.0,
                'other': 0.0,
                'detailed': {},
                'total_count': 0
            }
        
        counts = {'light': 0, 'medium': 0, 'heavy': 0, 'other': 0}
        detailed_counts = {}
        
        for class_name, count in detections.items():
            # Normalize class name (handle hyphens and spaces)
            class_normalized = class_name.lower().replace('-', ' ').replace('_', ' ')
            
            # Store detailed count
            detailed_counts[class_name] = count
            
            # Classify into categories
            classified = False
            for category in ['light', 'medium', 'heavy']:
                for vehicle_type in self.vehicle_classes[category]:
                    vehicle_normalized = vehicle_type.lower().replace('-', ' ').replace('_', ' ')
                    if vehicle_normalized in class_normalized or class_normalized in vehicle_normalized:
                        counts[category] += count
                        classified = True
                        break
                if classified:
                    break
            
            # Catch-all for unclassified vehicles so percentages always sum to 100%
            if not classified:
                counts['other'] += count
        
        # Calculate percentages
        composition = {
            'light': round((counts['light'] / total) * 100, 2),
            'medium': round((counts['medium'] / total) * 100, 2),
            'heavy': round((counts['heavy'] / total) * 100, 2),
            'other': round((counts['other'] / total) * 100, 2),
            'detailed': detailed_counts,
            'total_count': total
        }
        
        return composition
    
    def calculate_congestion_level(
        self,
        velocity: float,
        vehicle_density: float = 0.0
    ) -> str:
        """
        Classify congestion level based on velocity AND vehicle density.
        A single car moving slowly is not "congestion" — we need density context.
        
        Args:
            velocity: Velocity in km/h
            vehicle_density: Vehicles per frame (0 = unknown, use velocity-only)
            
        Returns:
            Congestion level: "high", "medium", or "low"
        """
        # Pure velocity-based classification
        if velocity < self.config.velocity_low_threshold:
            vel_level = "high"
        elif velocity < self.config.velocity_medium_threshold:
            vel_level = "medium"
        else:
            vel_level = "low"
        
        # If we have no density data, fall back to velocity-only
        if vehicle_density <= 0:
            return vel_level
        
        # With density: a sparse road at low speed is NOT high congestion
        # density < 1 vehicle/frame → downgrade by one level
        if vehicle_density < 1.0 and vel_level == "high":
            return "medium"
        
        # density > 5 vehicles/frame → upgrade by one level
        if vehicle_density > 5.0 and vel_level == "low":
            return "medium"
        
        return vel_level
    
    def aggregate_frame_metrics(
        self,
        frame_results: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Aggregate metrics across multiple frames.
        
        Args:
            frame_results: List of per-frame metric dictionaries
            
        Returns:
            Aggregated metrics
        """
        if not frame_results:
            return {}
        
        # Initialize accumulators
        total_vehicle_counts = []
        vehicle_coverages = []
        road_damage_areas = []
        all_detections = {}
        
        for frame in frame_results:
            metrics = frame.get('metrics', {})
            total_vehicle_counts.append(metrics.get('total_vehicle_count', 0))
            vehicle_coverages.append(metrics.get('vehicle_coverage', 0.0))
            road_damage_areas.append(metrics.get('road_damage_area', 0.0))
            
            # Aggregate detections
            detections = frame.get('detection', {})
            for class_name, count in detections.items():
                all_detections[class_name] = all_detections.get(class_name, 0) + count
        
        # Calculate averages
        aggregated = {
            'total_vehicle_count_avg': np.mean(total_vehicle_counts) if total_vehicle_counts else 0,
            'total_vehicle_count_max': max(total_vehicle_counts) if total_vehicle_counts else 0,
            'vehicle_coverage_avg': np.mean(vehicle_coverages) if vehicle_coverages else 0.0,
            'road_damage_area_avg': np.mean(road_damage_areas) if road_damage_areas else 0.0,
            'road_damage_area_max': max(road_damage_areas) if road_damage_areas else 0.0,
            'total_detections': all_detections,
            'total_frames': len(frame_results)
        }
        
        return aggregated
    
    def calculate_frame_metrics(
        self,
        detections: Dict[str, Any],
        damage_detections: List[Dict[str, Any]],
        frame_area: int
    ) -> Dict[str, Any]:
        """
        Calculate all metrics for a single frame.
        
        Args:
            detections: Vehicle detection results
            damage_detections: Road damage detection results
            frame_area: Frame area in pixels
            
        Returns:
            Dictionary with all calculated metrics
        """
        # Count detections by class
        detection_counts = {}
        if 'detections' in detections:
            for det in detections['detections']:
                class_name = det.get('class', 'unknown')
                detection_counts[class_name] = detection_counts.get(class_name, 0) + 1
        
        # Calculate metrics
        total_vehicle_count = self.calculate_total_vehicle_count(detection_counts)
        vehicle_coverage = self.calculate_vehicle_coverage(
            detections.get('detections', []),
            frame_area
        )
        road_damage_area = self.calculate_road_damage_area(
            damage_detections,
            frame_area
        )
        
        metrics = {
            'detection': detection_counts,
            'metrics': {
                'total_vehicle_count': total_vehicle_count,
                'vehicle_coverage': round(vehicle_coverage, 2),
                'road_damage_area': round(road_damage_area, 2)
            }
        }
        
        return metrics
