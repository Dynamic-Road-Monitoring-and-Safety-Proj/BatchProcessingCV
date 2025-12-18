"""
Video processing with frame extraction and vehicle detection.
"""

import cv2
import numpy as np
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path

from config.processing_config import ProcessingConfig
from utils.logger import get_logger

logger = get_logger(__name__)


class VideoProcessor:
    """Handles video frame extraction and preprocessing."""
    
    def __init__(self, config: ProcessingConfig):
        """
        Initialize VideoProcessor.
        
        Args:
            config: Processing configuration
        """
        self.config = config
        self.frame_skip = config.frame_skip
        self.target_width = config.target_frame_width
        self.target_height = config.target_frame_height
        logger.info("VideoProcessor initialized")
    
    def extract_frames(self, video_path: str, fps: int = 4) -> List[Tuple[int, np.ndarray]]:
        """
        Extract frames from video file at specified FPS (matching notebook approach).
        
        Args:
            video_path: Path to video file
            fps: Frames per second to extract (default: 4, matching notebook)
            
        Returns:
            List of (frame_number, frame_array) tuples
        """
        frames = []
        
        try:
            cap = cv2.VideoCapture(video_path)
            
            if not cap.isOpened():
                logger.error(f"Failed to open video: {video_path}")
                return frames
            
            video_fps = cap.get(cv2.CAP_PROP_FPS)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            
            if video_fps == 0:
                logger.warning(f"Could not read FPS for {video_path}")
                cap.release()
                return frames
            
            # Calculate frame interval (extract every Nth frame)
            frame_interval = max(1, round(video_fps / fps))
            
            duration = total_frames / video_fps if video_fps > 0 else 0
            
            logger.info(f"Video: {Path(video_path).name} - {total_frames} frames, "
                       f"{video_fps:.2f} FPS, {duration:.2f}s, extracting every {frame_interval} frames")
            
            frame_number = 0
            extracted_count = 0
            
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Process every Nth frame based on interval
                if frame_number % frame_interval == 0:
                    # Keep frame in original size (BGR format for YOLO)
                    frames.append((frame_number, frame))
                    extracted_count += 1
                
                frame_number += 1
            
            cap.release()
            logger.info(f"Extracted {extracted_count} frames from {total_frames} total frames")
            
        except Exception as e:
            logger.error(f"Error extracting frames from {video_path}: {e}")
        
        return frames
    
    def calculate_frame_area(self, frame: np.ndarray) -> int:
        """
        Calculate frame area in pixels.
        
        Args:
            frame: Frame array
            
        Returns:
            Frame area (height * width)
        """
        h, w = frame.shape[:2]
        return h * w
    
    def preprocess_frame(self, frame: np.ndarray) -> np.ndarray:
        """
        Preprocess frame for detection model (YOLO expects BGR from OpenCV).
        
        Args:
            frame: Frame array (BGR format from OpenCV)
            
        Returns:
            Frame ready for YOLO inference (BGR format)
        """
        # YOLO in ultralytics handles BGR to RGB conversion internally
        # No preprocessing needed, return as-is
        frame_normalized = frame_rgb.astype(np.float32) / 255.0
        
        return frame_normalized
    
    def get_video_metadata(self, video_path: str) -> Dict[str, Any]:
        """
        Get metadata from video file.
        
        Args:
            video_path: Path to video file
            
        Returns:
            Dictionary with video metadata
        """
        metadata = {
            'path': video_path,
            'name': Path(video_path).name,
            'total_frames': 0,
            'fps': 0.0,
            'duration': 0.0,
            'width': 0,
            'height': 0
        }
        
        try:
            cap = cv2.VideoCapture(video_path)
            
            if cap.isOpened():
                metadata['total_frames'] = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                metadata['fps'] = cap.get(cv2.CAP_PROP_FPS)
                metadata['width'] = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                metadata['height'] = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                metadata['duration'] = metadata['total_frames'] / metadata['fps'] \
                    if metadata['fps'] > 0 else 0
                
                cap.release()
        except Exception as e:
            logger.error(f"Error getting video metadata: {e}")
        
        return metadata
    
    def calculate_frame_area(self, frame: np.ndarray) -> int:
        """
        Calculate total frame area in pixels.
        
        Args:
            frame: Frame array
            
        Returns:
            Total area in pixels
        """
        return frame.shape[0] * frame.shape[1]
    
    def batch_frames(self, frames: List[np.ndarray]) -> List[List[np.ndarray]]:
        """
        Batch frames for efficient processing.
        
        Args:
            frames: List of frame arrays
            
        Returns:
            List of frame batches
        """
        batches = []
        batch_size = self.config.batch_size
        
        for i in range(0, len(frames), batch_size):
            batch = frames[i:i + batch_size]
            batches.append(batch)
        
        return batches
