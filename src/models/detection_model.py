"""
Vehicle detection model using deep learning.
Optimized with batch inference, parallel model execution, and temporal tracking.
"""

import torch
import sys
import numpy as np
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict

_project_root = str(Path(__file__).parent.parent.parent.resolve())
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from src.config.processing_config import ProcessingConfig
from src.utils.logger import get_logger

logger = get_logger(__name__)

# Try to import YOLO
try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False
    logger.warning("ultralytics not installed. Install with: pip install ultralytics")

# Classes the damage model may report that are road features or litter, not road damage:
# counted separately and left out of the damage area / severity.
NON_DAMAGE_CLASSES = {'manhole': 'manholes', 'garbage': 'garbage'}

# False detections seen on the AI Patrol clips (dash-mounted phone), as fractions of frame height:
# - boxes ending above HORIZON_MAX_BOTTOM are in the sky / on buildings (signboards read as potholes)
# - tall AND wide boxes resting on the bottom edge are the dashboard or its reflection in the
#   windscreen (narrow tall ones there are real lengthwise cracks, so they stay)
# - cracks below CRACK_MIN_CONFIDENCE were mostly road texture, shadows and lane paint
HORIZON_MAX_BOTTOM = 0.45
BOTTOM_EDGE_MIN = 0.95
BOTTOM_EDGE_MAX_HEIGHT = 0.12
BOTTOM_EDGE_MAX_WIDTH = 0.15
CRACK_MIN_CONFIDENCE = 0.50


def filter_damage_boxes(boxes: List[Tuple], frame_h: int, frame_w: int = 0) -> List[Tuple]:
    """Drop (xyxy, class_name, confidence) boxes that cannot be road damage (see constants above)."""
    if not frame_h:
        return list(boxes)
    kept = []
    for bbox, class_name, confidence in boxes:
        x1, y1, x2, y2 = bbox
        top, bottom = y1 / frame_h, y2 / frame_h
        wide = not frame_w or (x2 - x1) / frame_w > BOTTOM_EDGE_MAX_WIDTH
        name = str(class_name).lower()
        if bottom < HORIZON_MAX_BOTTOM:
            continue
        if name not in NON_DAMAGE_CLASSES:
            if bottom >= BOTTOM_EDGE_MIN and bottom - top > BOTTOM_EDGE_MAX_HEIGHT and wide:
                continue
            if 'crack' in name and confidence < CRACK_MIN_CONFIDENCE:
                continue
        kept.append((bbox, class_name, confidence))
    return kept


def is_rfdetr_checkpoint(model_path: str) -> bool:
    """RF-DETR checkpoints are .pth files; YOLO (ultralytics) weights are .pt."""
    return str(model_path).lower().endswith('.pth')


class RFDETRDamageModel:
    """
    Thin wrapper so an RF-DETR checkpoint can stand in for the YOLO damage model.

    predict(frames_bgr) -> one list of (xyxy, class_name, confidence) per frame.
    """

    def __init__(self, model_path: str, device: str):
        import rfdetr  # needs Python >= 3.10 (pip install rfdetr)
        meta = torch.load(model_path, map_location='cpu', weights_only=True, mmap=True)
        model_name = meta.get('model_name') or 'RFDETRMedium'
        del meta
        model_cls = getattr(rfdetr, model_name, None) or rfdetr.RFDETRMedium
        # pretrain_weights must be absolute, otherwise rfdetr looks in its own model cache
        self.model = model_cls(pretrain_weights=str(Path(model_path).resolve()),
                               device='cuda' if device.startswith('cuda') else 'cpu')
        self.class_names = list(self.model.class_names)
        self.model_name = model_name
        logger.info(f"RF-DETR {model_name} loaded, classes: {self.class_names}")

    def predict(self, frames_bgr: List[np.ndarray], threshold: float) -> List[List[Tuple]]:
        import cv2
        rgb = [cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in frames_bgr]
        dets = self.model.predict(rgb, threshold=threshold)
        if not isinstance(dets, list):
            dets = [dets]
        out = []
        for d in dets:
            out.append([
                (tuple(float(v) for v in xyxy), self.class_names[int(c)] if int(c) < len(self.class_names) else str(int(c)), float(conf))
                for xyxy, c, conf in zip(d.xyxy, d.class_id, d.confidence)
            ])
        return out


def compute_coverage_fast(bboxes: List[Tuple[float, float, float, float]], frame_area: int) -> float:
    """
    Fast coverage computation using numpy rasterization instead of Shapely.
    Downsamples to a small grid for speed while maintaining reasonable accuracy.
    
    Args:
        bboxes: List of (x1, y1, x2, y2) bounding boxes
        frame_area: Total frame area (height * width)
        
    Returns:
        Coverage ratio (0.0 to 1.0)
    """
    if not bboxes:
        return 0.0
    
    # Estimate frame dimensions from area (assume ~16:9 aspect ratio)
    # This is used for downsampling - exact ratio not critical
    frame_h = int(np.sqrt(frame_area * 9 / 16))
    frame_w = int(frame_area / frame_h) if frame_h > 0 else 1920
    
    # Downsample factor for speed (64x64 grid is usually sufficient)
    grid_size = 64
    scale_x = grid_size / frame_w
    scale_y = grid_size / frame_h
    
    # Create binary mask
    mask = np.zeros((grid_size, grid_size), dtype=np.uint8)
    
    for x1, y1, x2, y2 in bboxes:
        # Scale and clip to grid
        gx1 = max(0, int(x1 * scale_x))
        gy1 = max(0, int(y1 * scale_y))
        gx2 = min(grid_size, int(x2 * scale_x) + 1)
        gy2 = min(grid_size, int(y2 * scale_y) + 1)
        mask[gy1:gy2, gx1:gx2] = 1
    
    # Coverage = filled pixels / total pixels, scaled back to frame
    coverage = mask.sum() / (grid_size * grid_size)
    return round(coverage, 6)


class TemporalTracker:
    """
    Simple temporal tracker for smoothing detections across frames.
    Uses IoU-based matching to track objects across consecutive frames.
    """
    
    def __init__(self, iou_threshold: float = 0.3, max_age: int = 3):
        """
        Args:
            iou_threshold: Minimum IoU to consider same object
            max_age: Frames to keep track alive without detection
        """
        self.iou_threshold = iou_threshold
        self.max_age = max_age
        self.tracks: Dict[int, Dict] = {}  # track_id -> {bbox, class, age, confidence_history}
        self.next_track_id = 0
        self.frame_count = 0
    
    def _compute_iou(self, box1: Tuple, box2: Tuple) -> float:
        """Compute IoU between two boxes (x1, y1, x2, y2)."""
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])
        
        inter_area = max(0, x2 - x1) * max(0, y2 - y1)
        box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
        box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union_area = box1_area + box2_area - inter_area
        
        return inter_area / union_area if union_area > 0 else 0.0
    
    def update(self, detections: List[Dict]) -> List[Dict]:
        """
        Update tracks with new detections and return smoothed results.
        
        Args:
            detections: List of {bbox: (x1,y1,x2,y2), class: str, confidence: float}
            
        Returns:
            Smoothed detections with track IDs
        """
        self.frame_count += 1
        
        # Match detections to existing tracks
        matched_tracks = set()
        matched_dets = set()
        results = []
        
        for det_idx, det in enumerate(detections):
            best_iou = 0
            best_track_id = None
            
            for track_id, track in self.tracks.items():
                if track_id in matched_tracks:
                    continue
                iou = self._compute_iou(det['bbox'], track['bbox'])
                if iou > best_iou and iou >= self.iou_threshold:
                    best_iou = iou
                    best_track_id = track_id
            
            if best_track_id is not None:
                # Update existing track
                track = self.tracks[best_track_id]
                track['bbox'] = det['bbox']
                track['age'] = 0
                track['confidence_history'].append(det['confidence'])
                if len(track['confidence_history']) > 5:
                    track['confidence_history'].pop(0)
                
                matched_tracks.add(best_track_id)
                matched_dets.add(det_idx)
                
                # Use smoothed confidence
                smoothed_conf = np.mean(track['confidence_history'])
                results.append({
                    **det,
                    'track_id': best_track_id,
                    'smoothed_confidence': smoothed_conf,
                    'track_length': len(track['confidence_history'])
                })
            else:
                # Create new track
                track_id = self.next_track_id
                self.next_track_id += 1
                self.tracks[track_id] = {
                    'bbox': det['bbox'],
                    'class': det['class'],
                    'age': 0,
                    'confidence_history': [det['confidence']]
                }
                matched_dets.add(det_idx)
                results.append({
                    **det,
                    'track_id': track_id,
                    'smoothed_confidence': det['confidence'],
                    'track_length': 1
                })
        
        # Age unmatched tracks
        tracks_to_remove = []
        for track_id in self.tracks:
            if track_id not in matched_tracks:
                self.tracks[track_id]['age'] += 1
                if self.tracks[track_id]['age'] > self.max_age:
                    tracks_to_remove.append(track_id)
        
        for track_id in tracks_to_remove:
            del self.tracks[track_id]
        
        return results
    
    def reset(self):
        """Reset tracker state for new video."""
        self.tracks.clear()
        self.next_track_id = 0
        self.frame_count = 0


class DetectionModel:
    """
    Handles vehicle and road damage detection using YOLO models.
    Optimized with batch inference, parallel execution, and temporal tracking.
    """
    
    def __init__(self, config: ProcessingConfig):
        """
        Initialize DetectionModel.
        
        Args:
            config: Processing configuration
        """
        self.config = config
        self.use_gpu = config.use_gpu and torch.cuda.is_available()
        self.device = 'cuda:0' if self.use_gpu else 'cpu'
        
        # Confidence thresholds from config or defaults
        self.congestion_confidence = getattr(config, 'congestion_confidence', 0.40)
        self.pothole_confidence = getattr(config, 'pothole_confidence', 0.35)
        
        # Batch size for inference (tune based on GPU memory)
        self.batch_size = getattr(config, 'inference_batch_size', 8)
        
        # Model will be loaded lazily
        self.vehicle_model = None
        self.damage_model = None
        
        # Temporal trackers for smoothing (one per model type)
        self.vehicle_tracker = TemporalTracker(iou_threshold=0.3, max_age=3)
        self.damage_tracker = TemporalTracker(iou_threshold=0.2, max_age=2)
        
        # Thread pool for parallel model inference
        self._executor = ThreadPoolExecutor(max_workers=2)
        
        logger.info(f"DetectionModel initialized on device: {self.device}")
        logger.info(f"CUDA available: {torch.cuda.is_available()}, Batch size: {self.batch_size}")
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
            if not model_path or not Path(model_path).exists():
                raise ValueError(f"Damage model path required and must exist: {model_path}")

            if is_rfdetr_checkpoint(model_path):
                logger.info(f"Loading pothole/damage RF-DETR model from {model_path}")
                self.damage_model = RFDETRDamageModel(str(model_path), self.device)
            else:
                if not YOLO_AVAILABLE:
                    raise ImportError("ultralytics package required. Install with: pip install ultralytics")
                logger.info(f"Loading pothole/damage YOLO model from {model_path}")
                self.damage_model = YOLO(str(model_path))
            logger.info("Damage detection model loaded successfully")
            
        except Exception as e:
            logger.error(f"Error loading damage detection model: {e}")
            raise
    
    def reset_trackers(self):
        """Reset temporal trackers for new video processing."""
        self.vehicle_tracker.reset()
        self.damage_tracker.reset()
    
    def _parse_vehicle_results(self, results, frame_area: int, use_tracking: bool = True) -> Dict[str, Any]:
        """
        Parse YOLO results for a single frame (vehicle model).
        
        Args:
            results: YOLO inference results for one frame
            frame_area: Frame area in pixels
            use_tracking: Whether to apply temporal tracking
            
        Returns:
            Detection dictionary
        """
        detections = defaultdict(int)
        bboxes_by_class: Dict[str, List] = defaultdict(list)
        all_bboxes = []
        raw_dets = []  # For tracking
        
        for result in results:
            for box in result.boxes:
                class_id = int(box.cls[0].item())
                class_name = result.names[class_id]
                conf = float(box.conf[0].item())
                x1, y1, x2, y2 = map(float, box.xyxy[0])
                
                bbox = (x1, y1, x2, y2)
                detections[class_name] += 1
                bboxes_by_class[class_name].append(bbox)
                all_bboxes.append(bbox)
                raw_dets.append({'bbox': bbox, 'class': class_name, 'confidence': conf})
        
        # Apply temporal tracking if enabled
        if use_tracking and raw_dets:
            tracked = self.vehicle_tracker.update(raw_dets)
            # Could use tracked results for smoothed confidence, etc.
        
        # Compute coverage per class (fast method)
        for class_name, boxes in bboxes_by_class.items():
            coverage_key = f"{class_name}_coverage"
            detections[coverage_key] = compute_coverage_fast(boxes, frame_area)
        
        # Total coverage
        detections["total_vehicle_coverage"] = compute_coverage_fast(all_bboxes, frame_area)
        
        # Total count (exclude coverage keys)
        total_count = sum(v for k, v in detections.items() if not k.endswith('_coverage'))
        detections["total_vehicle_count"] = total_count
        
        return dict(detections)
    
    def _parse_damage_results(self, results, frame_area: int, use_tracking: bool = True) -> Dict[str, Any]:
        """
        Parse YOLO results for a single frame (damage model).
        
        Args:
            results: YOLO inference results for one frame
            frame_area: Frame area in pixels
            use_tracking: Whether to apply temporal tracking
            
        Returns:
            Detection dictionary
        """
        boxes = []
        frame_h, frame_w = 0, 0
        for result in results:
            frame_h, frame_w = frame_h or int(result.orig_shape[0]), frame_w or int(result.orig_shape[1])
            for box in result.boxes:
                class_id = int(box.cls[0].item())
                x1, y1, x2, y2 = map(float, box.xyxy[0])
                boxes.append(((x1, y1, x2, y2), result.names[class_id], float(box.conf[0].item())))
        return self._parse_damage_boxes(filter_damage_boxes(boxes, frame_h, frame_w), frame_area, use_tracking)

    def _parse_damage_boxes(self, boxes: List[Tuple], frame_area: int, use_tracking: bool = True) -> Dict[str, Any]:
        """
        Turn (xyxy, class_name, confidence) boxes of one frame into the damage result dict.
        Shared by the YOLO and RF-DETR damage models.
        """
        output = self._empty_damage_result()

        damage_bboxes = []
        raw_dets = []

        for bbox, class_name, confidence in boxes:
            x1, y1, x2, y2 = bbox
            raw_dets.append({'bbox': bbox, 'class': class_name, 'confidence': confidence})
            name = class_name.lower()

            # Count by class
            if 'pothole' in name:
                output["potholes"] += 1
                output["bboxes"].append([x1, y1, x2, y2])
                output["confidences"].append(confidence)
                output["labels"].append(class_name)
                damage_bboxes.append(bbox)
            elif name in NON_DAMAGE_CLASSES:
                # Manholes / garbage: reported, but not road damage
                output[NON_DAMAGE_CLASSES[name]] += 1
                output["other_boxes"].append({'bbox': [x1, y1, x2, y2], 'label': class_name, 'confidence': confidence})
                continue
            elif 'crack' in name:
                output["road_cracks"] += 1
                damage_bboxes.append(bbox)
            elif 'barricade' in name:
                output["barricades"] += 1
                damage_bboxes.append(bbox)
            else:
                output["bad_road"] += 1
                damage_bboxes.append(bbox)
            if 'pothole' not in name:
                output["other_boxes"].append({'bbox': [x1, y1, x2, y2], 'label': class_name, 'confidence': confidence})
        
        # Apply temporal tracking — expose track IDs for cross-frame unique counting
        # The tracker already runs at O(n*m) cost; we just capture what it returns.
        frame_track_ids: Dict[str, List[int]] = {
            "potholes": [], "road_cracks": [], "barricades": [], "bad_road": []
        }
        if use_tracking and raw_dets:
            tracked = self.damage_tracker.update(raw_dets)
            for t in tracked:
                cls = t.get('class', '').lower()
                tid = t.get('track_id', -1)
                if tid >= 0:
                    if 'pothole' in cls:
                        frame_track_ids['potholes'].append(tid)
                    elif cls in NON_DAMAGE_CLASSES:
                        continue
                    elif 'crack' in cls:
                        frame_track_ids['road_cracks'].append(tid)
                    elif 'barricade' in cls:
                        frame_track_ids['barricades'].append(tid)
                    else:
                        frame_track_ids['bad_road'].append(tid)
        output["track_ids"] = frame_track_ids

        # Compute total damage area (fast method)
        output["total_damage_area"] = compute_coverage_fast(damage_bboxes, frame_area)

        return output
    
    def detect_vehicles_batch(
        self,
        frames: List[np.ndarray],
        frame_area: int,
        use_tracking: bool = True
    ) -> List[Dict[str, Any]]:
        """
        Detect vehicles in a batch of frames using YOLO batch inference.
        
        Args:
            frames: List of frame arrays (BGR format from OpenCV)
            frame_area: Total frame area in pixels
            use_tracking: Whether to apply temporal tracking
            
        Returns:
            List of detection dictionaries (one per frame)
        """
        if self.vehicle_model is None:
            raise RuntimeError("Vehicle model not loaded. Call load_vehicle_detection_model() first.")
        
        if not frames:
            return []
        
        try:
            # Run batch inference
            results_list = self.vehicle_model(
                frames,
                device=self.device,
                conf=self.congestion_confidence,
                verbose=False,
                stream=False  # Get all results at once
            )
            
            # Parse results for each frame
            detections = []
            for results in results_list:
                det = self._parse_vehicle_results([results], frame_area, use_tracking)
                detections.append(det)
            
            return detections
            
        except Exception as e:
            logger.error(f"Error in batch vehicle detection: {e}")
            return [{} for _ in frames]
    
    def detect_damage_batch(
        self,
        frames: List[np.ndarray],
        frame_area: int,
        use_tracking: bool = True
    ) -> List[Dict[str, Any]]:
        """
        Detect road damage in a batch of frames using YOLO batch inference.
        
        Args:
            frames: List of frame arrays (BGR format from OpenCV)
            frame_area: Total frame area in pixels
            use_tracking: Whether to apply temporal tracking
            
        Returns:
            List of detection dictionaries (one per frame)
        """
        if self.damage_model is None:
            raise RuntimeError("Damage model not loaded. Call load_damage_detection_model() first.")
        
        if not frames:
            return []

        if isinstance(self.damage_model, RFDETRDamageModel):
            try:
                per_frame = self.damage_model.predict(frames, threshold=self.pothole_confidence)
                return [self._parse_damage_boxes(filter_damage_boxes(b, f.shape[0], f.shape[1]), frame_area, use_tracking)
                        for b, f in zip(per_frame, frames)]
            except Exception as e:
                logger.error(f"Error in batch damage detection (RF-DETR): {e}")
                return [self._empty_damage_result() for _ in frames]
        
        try:
            # Run batch inference
            results_list = self.damage_model(
                frames,
                device=self.device,
                conf=self.pothole_confidence,
                verbose=False,
                stream=False
            )
            
            # Parse results for each frame
            detections = []
            for results in results_list:
                det = self._parse_damage_results([results], frame_area, use_tracking)
                detections.append(det)
            
            return detections
            
        except Exception as e:
            logger.error(f"Error in batch damage detection: {e}")
            return [self._empty_damage_result() for _ in frames]
    
    def _empty_damage_result(self) -> Dict[str, Any]:
        """Return empty damage detection result."""
        return {
            "potholes": 0,
            "road_cracks": 0,
            "barricades": 0,
            "bad_road": 0,
            "manholes": 0,
            "garbage": 0,
            "total_damage_area": 0.0,
            "bboxes": [],
            "confidences": [],
            "labels": [],
            "other_boxes": []
        }
    
    def detect_batch_parallel(
        self,
        frames: List[np.ndarray],
        frame_area: int,
        use_tracking: bool = True
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """
        Run both vehicle and damage detection in parallel on a batch of frames.
        Uses ThreadPoolExecutor for parallel model execution.
        
        Args:
            frames: List of frame arrays
            frame_area: Total frame area in pixels
            use_tracking: Whether to apply temporal tracking
            
        Returns:
            Tuple of (vehicle_detections, damage_detections) lists
        """
        if not frames:
            return [], []
        
        # Submit both detection tasks in parallel
        vehicle_future = self._executor.submit(
            self.detect_vehicles_batch, frames, frame_area, use_tracking
        )
        damage_future = self._executor.submit(
            self.detect_damage_batch, frames, frame_area, use_tracking
        )
        
        # Wait for results
        vehicle_results = vehicle_future.result()
        damage_results = damage_future.result()
        
        return vehicle_results, damage_results
    
    def detect_vehicles(self, frame: np.ndarray, frame_area: int) -> Dict[str, Any]:
        """
        Detect vehicles in a single frame (legacy method, wraps batch).
        
        Args:
            frame: Frame array (BGR format from OpenCV)
            frame_area: Total frame area in pixels
            
        Returns:
            Dictionary with vehicle counts and coverage metrics
        """
        results = self.detect_vehicles_batch([frame], frame_area, use_tracking=True)
        return results[0] if results else {}
    
    def detect_road_damage(self, frame: np.ndarray, frame_area: int) -> Dict[str, Any]:
        """
        Detect road damage in a single frame (legacy method, wraps batch).
        
        Args:
            frame: Frame array (BGR format from OpenCV)
            frame_area: Total frame area in pixels
            
        Returns:
            Dictionary with damage counts and area metrics
        """
        results = self.detect_damage_batch([frame], frame_area, use_tracking=True)
        return results[0] if results else self._empty_damage_result()
    
    def unload_models(self):
        """Unload models from memory."""
        self.vehicle_model = None
        self.damage_model = None
        self._executor.shutdown(wait=False)
        if self.use_gpu and torch.cuda.is_available():
            torch.cuda.empty_cache()
        logger.info("Models unloaded")
