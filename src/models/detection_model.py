"""
Vehicle detection model using deep learning.
"""

import torch
import numpy as np
from typing import List, Dict, Any, Optional
from pathlib import Path

from config.processing_config import ProcessingConfig
from utils.logger import get_logger

logger = get_logger(__name__)

# Try to import YOLO
try:
    from ultralytics import YOLO
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False
    logger.warning("ultralytics or shapely not installed. Install with: pip install ultralytics shapely")


class DetectionModel:
    """Handles vehicle and road damage detection using YOLO models."""
    
    def __init__(self, config: ProcessingConfig):
        """
        Initialize DetectionModel.
        
        Args:
            config: Processing configuration
        """
        self.config = config
        self.use_gpu = config.use_gpu and torch.cuda.is_available()
        self.device = 0 if self.use_gpu else 'cpu'
        
        # Confidence thresholds from config or defaults (matching notebook)
        self.congestion_confidence = getattr(config, 'congestion_confidence', 0.40)
        self.pothole_confidence = getattr(config, 'pothole_confidence', 0.35)
        
        # Model will be loaded lazily
        self.vehicle_model = None
        self.damage_model = None
        
        logger.info(f"DetectionModel initialized on device: {self.device}")
        logger.info(f"CUDA available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
    
    def load_vehicle_detection_model(self, model_path: Optional[str] = None):
        """
        Load vehicle/congestion detection model (YOLO).
        
        Args:
            model_path: Path to YOLO model weights (required)
        """
        try:
            if not YOLO_AVAILABLE:
                raise ImportError("ultralytics package required. Install with: pip install ultralytics")
            
            if not model_path or not Path(model_path).exists():
                raise ValueError(f"Vehicle model path required and must exist: {model_path}")
            
            logger.info(f"Loading congestion/vehicle YOLO model from {model_path}")
            self.vehicle_model = YOLO(str(model_path))
            logger.info("Vehicle detection model loaded successfully")
            
        except Exception as e:
            logger.error(f"Error loading vehicle detection model: {e}")
            raise
    
    def load_damage_detection_model(self, model_path: Optional[str] = None):
        """
        Load road damage/pothole detection model (YOLO).
        
        Args:
            model_path: Path to YOLO model weights (required)
        """
        try:
            if not YOLO_AVAILABLE:
                raise ImportError("ultralytics package required. Install with: pip install ultralytics")
            
            if not model_path or not Path(model_path).exists():
                raise ValueError(f"Damage model path required and must exist: {model_path}")
            
            logger.info(f"Loading pothole/damage YOLO model from {model_path}")
            self.damage_model = YOLO(str(model_path))
            logger.info("Damage detection model loaded successfully")
            
        except Exception as e:
            logger.error(f"Error loading damage detection model: {e}")
            raise
    
    def detect_vehicles(self, frame: np.ndarray, frame_area: int) -> Dict[str, Any]:
        """
        Detect vehicles in a frame using YOLO and calculate coverage with Shapely.
        
        Args:
            frame: Frame array (BGR format from OpenCV)
            frame_area: Total frame area in pixels (height * width)
            
        Returns:
            Dictionary with vehicle counts and coverage metrics
        """
        if self.vehicle_model is None:
            raise RuntimeError("Vehicle model not loaded. Call load_vehicle_detection_model() first.")
        
        try:
            # Run YOLO inference
            results = self.vehicle_model(frame, device=self.device, conf=self.congestion_confidence, verbose=False)
            
            detections = {}
            vehicle_polys = {}  # Store polygons by class name
            all_vehicle_polys = []  # Store all vehicle polygons for cumulative total
            
            for result in results:
                for box in result.boxes:
                    class_id = int(box.cls[0].item())
                    class_name = result.names[class_id]
                    x1, y1, x2, y2 = map(float, box.xyxy[0])
                    
                    # Create polygon for bounding box
                    poly = Polygon([(x1, y1), (x2, y1), (x2, y2), (x1, y2)])
                    
                    # Count detections
                    if class_name in detections:
                        detections[class_name] += 1
                    else:
                        detections[class_name] = 1
                    
                    # Store polygons by class for per-class coverage
                    if class_name not in vehicle_polys:
                        vehicle_polys[class_name] = []
                    vehicle_polys[class_name].append(poly)
                    
                    # Store in all vehicles list for cumulative coverage
                    all_vehicle_polys.append(poly)
            
            # Calculate screen coverage for each vehicle class
            for class_name, polys in vehicle_polys.items():
                if polys:
                    union = unary_union(polys)
                    coverage_key = f"{class_name}_coverage"
                    detections[coverage_key] = round(union.area / frame_area, 6)
            
            # Calculate total cumulative coverage across all vehicles
            if all_vehicle_polys:
                total_union = unary_union(all_vehicle_polys)
                detections["total_vehicle_coverage"] = round(total_union.area / frame_area, 6)
            else:
                detections["total_vehicle_coverage"] = 0.0
            
            # Calculate total vehicle count
            total_count = sum(v for k, v in detections.items() if not k.endswith('_coverage'))
            detections["total_vehicle_count"] = total_count
            
            return detections
            
        except Exception as e:
            logger.error(f"Error detecting vehicles: {e}")
            return {}
    
    def detect_road_damage(self, frame: np.ndarray, frame_area: int) -> Dict[str, Any]:
        """
        Detect road damage (potholes, cracks, etc.) using YOLO.
        
        Args:
            frame: Frame array (BGR format from OpenCV)
            frame_area: Total frame area in pixels (height * width)
            
        Returns:
            Dictionary with damage counts, area metrics, and raw detection data
        """
        if self.damage_model is None:
            raise RuntimeError("Damage model not loaded. Call load_damage_detection_model() first.")
        
        try:
            # Run YOLO inference
            results = self.damage_model(frame, device=self.device, conf=self.pothole_confidence, verbose=False)
            
            output = {
                "potholes": 0,
                "road_cracks": 0,
                "barricades": 0,
                "bad_road": 0,
                "total_damage_area": 0.0,
                "bboxes": [],  # For event merger
                "confidences": []  # For event merger
            }
            
            damage_polys = []  # Collect all damage polygons
            
            for result in results:
                for box in result.boxes:
                    class_id = int(box.cls[0].item())
                    class_name = result.names[class_id]
                    confidence = float(box.conf[0].item())
                    x1, y1, x2, y2 = map(float, box.xyxy[0])
                    
                    # Create polygon for damage area
                    poly = Polygon([(x1, y1), (x2, y1), (x2, y2), (x1, y2)])
                    damage_polys.append(poly)
                    
                    # Count by class (map class names to expected keys)
                    if 'pothole' in class_name.lower():
                        output["potholes"] += 1
                        # Store bbox and confidence for event merger
                        output["bboxes"].append([x1, y1, x2, y2])
                        output["confidences"].append(confidence)
                    elif 'crack' in class_name.lower():
                        output["road_cracks"] += 1
                    elif 'barricade' in class_name.lower():
                        output["barricades"] += 1
                    else:
                        output["bad_road"] += 1
            
            # Calculate total damage area using Shapely polygon union
            if damage_polys:
                union = unary_union(damage_polys)
                output["total_damage_area"] = round(union.area / frame_area, 6)
            
            return output
            
        except Exception as e:
            logger.error(f"Error detecting road damage: {e}")
            return {
                "potholes": 0,
                "road_cracks": 0,
                "barricades": 0,
                "bad_road": 0,
                "total_damage_area": 0.0,
                "bboxes": [],
                "confidences": []
            }
    
    def unload_models(self):
        """Unload models from memory."""
        self.vehicle_model = None
        self.damage_model = None
        if self.use_gpu and torch.cuda.is_available():
            torch.cuda.empty_cache()
        logger.info("Models unloaded")
