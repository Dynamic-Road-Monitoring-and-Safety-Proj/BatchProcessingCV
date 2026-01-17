"""
Video annotator for drawing detection boxes on video frames.
"""

import cv2
import sys
import numpy as np
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional

_project_root = str(Path(__file__).parent.parent.parent.resolve())
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from src.utils.logger import get_logger

logger = get_logger(__name__)


class VideoAnnotator:
    """Handles video annotation with detection boxes."""
    
    def __init__(self, settings: Dict[str, Any]):
        """
        Initialize VideoAnnotator.
        
        Args:
            settings: Annotation settings from preferences
        """
        self.draw_vehicle_boxes = settings.get("draw_vehicle_boxes", True)
        self.draw_damage_boxes = settings.get("draw_damage_boxes", True)
        self.vehicle_color = tuple(settings.get("vehicle_box_color", [0, 255, 0]))
        self.damage_color = tuple(settings.get("damage_box_color", [0, 0, 255]))
        self.thickness = settings.get("box_thickness", 2)
        self.show_labels = settings.get("show_labels", True)
        self.show_confidence = settings.get("show_confidence", True)
        self.font_scale = settings.get("font_scale", 0.5)
        
        logger.info("VideoAnnotator initialized")
    
    def annotate_frame(
        self,
        frame: np.ndarray,
        vehicle_detections: Dict[str, Any],
        damage_detections: Dict[str, Any]
    ) -> np.ndarray:
        """
        Annotate a single frame with detection boxes.
        
        Args:
            frame: Frame to annotate (BGR format)
            vehicle_detections: Vehicle detection results with bboxes
            damage_detections: Damage detection results with bboxes
            
        Returns:
            Annotated frame
        """
        annotated = frame.copy()
        
        # Draw vehicle boxes
        if self.draw_vehicle_boxes and 'bboxes' in vehicle_detections:
            for i, bbox in enumerate(vehicle_detections['bboxes']):
                x1, y1, x2, y2 = map(int, bbox[:4])
                cv2.rectangle(annotated, (x1, y1), (x2, y2), self.vehicle_color, self.thickness)
                
                if self.show_labels:
                    label = vehicle_detections.get('labels', ['vehicle'])[i] if i < len(vehicle_detections.get('labels', [])) else 'vehicle'
                    conf = vehicle_detections.get('confidences', [0])[i] if i < len(vehicle_detections.get('confidences', [])) else 0
                    
                    if self.show_confidence:
                        label = f"{label} {conf:.2f}"
                    
                    # Draw label background
                    (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, self.font_scale, 1)
                    cv2.rectangle(annotated, (x1, y1 - h - 5), (x1 + w, y1), self.vehicle_color, -1)
                    cv2.putText(annotated, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 
                               self.font_scale, (255, 255, 255), 1)
        
        # Draw damage boxes
        if self.draw_damage_boxes and 'bboxes' in damage_detections:
            for i, bbox in enumerate(damage_detections['bboxes']):
                x1, y1, x2, y2 = map(int, bbox[:4])
                cv2.rectangle(annotated, (x1, y1), (x2, y2), self.damage_color, self.thickness)
                
                if self.show_labels:
                    label = damage_detections.get('labels', ['damage'])[i] if i < len(damage_detections.get('labels', [])) else 'damage'
                    conf = damage_detections.get('confidences', [0])[i] if i < len(damage_detections.get('confidences', [])) else 0
                    
                    if self.show_confidence:
                        label = f"{label} {conf:.2f}"
                    
                    # Draw label background
                    (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, self.font_scale, 1)
                    cv2.rectangle(annotated, (x1, y1 - h - 5), (x1 + w, y1), self.damage_color, -1)
                    cv2.putText(annotated, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 
                               self.font_scale, (255, 255, 255), 1)
        
        return annotated
    
    def create_annotated_video(
        self,
        frames: List[Tuple[int, np.ndarray]],
        frame_results: List[Dict[str, Any]],
        output_path: str,
        fps: float = 4.0,
        codec: str = "mp4v"  # mp4v is widely available; H.264 often missing in Docker
    ) -> Optional[str]:
        """
        Create an annotated video from frames and detection results.
        
        Args:
            frames: List of (frame_num, frame) tuples
            frame_results: List of detection results per frame
            output_path: Path to save annotated video
            fps: Output video FPS
            codec: Video codec (mp4v recommended for compatibility, avc1/H.264 for web browsers)
            
        Returns:
            Path to annotated video or None if failed
        """
        try:
            if not frames:
                logger.warning("No frames to annotate")
                return None
            
            # Get frame dimensions
            height, width = frames[0][1].shape[:2]
            
            # Try preferred codec first, fallback to alternatives if not available
            fourcc = cv2.VideoWriter_fourcc(*codec)
            out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
            
            # If preferred codec fails, try fallback codecs (mp4v first as most compatible)
            if not out.isOpened():
                fallback_codecs = ['mp4v', 'XVID', 'MJPG']
                for fallback in fallback_codecs:
                    if fallback == codec:
                        continue
                    logger.warning(f"Codec {codec} not available, trying {fallback}")
                    fourcc = cv2.VideoWriter_fourcc(*fallback)
                    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
                    if out.isOpened():
                        codec = fallback
                        break
            
            if not out.isOpened():
                logger.error(f"Failed to open video writer for {output_path} - no compatible codec found")
                return None
            
            logger.info(f"Creating annotated video with codec: {codec}")
            
            # Create a mapping of frame_num to results
            results_map = {}
            for result in frame_results:
                frame_num = result.get('frame_num')
                if frame_num is not None:
                    results_map[frame_num] = result
            
            # Annotate and write each frame
            for frame_num, frame in frames:
                result = results_map.get(frame_num, {})
                
                vehicle_dets = result.get('vehicle_detections', {})
                damage_dets = result.get('damage_detections', {})
                
                annotated = self.annotate_frame(frame, vehicle_dets, damage_dets)
                out.write(annotated)
            
            out.release()
            logger.info(f"Created annotated video: {output_path}")
            return output_path
            
        except Exception as e:
            logger.error(f"Error creating annotated video: {e}", exc_info=True)
            return None
