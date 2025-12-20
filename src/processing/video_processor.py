"""
Video processing with frame extraction and vehicle detection.
Optimized with streaming frame extraction and efficient batch processing.
"""

import cv2
import sys
import numpy as np
from typing import List, Dict, Any, Optional, Tuple, Generator, Iterator
from pathlib import Path

_project_root = str(Path(__file__).parent.parent.parent.resolve())
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from src.config.processing_config import ProcessingConfig
from src.utils.logger import get_logger

logger = get_logger(__name__)


class VideoProcessor:
    """Handles video frame extraction and preprocessing with streaming support."""
    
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
        self.batch_size = getattr(config, 'batch_size', 8)
        logger.info("VideoProcessor initialized")
    
    def extract_frames(self, video_path: str, fps: int = 4) -> List[Tuple[int, np.ndarray]]:
        """
        Extract frames from video file at specified FPS (matching notebook approach).
        This method loads all frames into memory - use extract_frames_streaming for large videos.
        
        Args:
            video_path: Path to video file
            fps: Frames per second to extract (default: 4, matching notebook)
            
        Returns:
            List of (frame_number, frame_array) tuples
        """
        frames = list(self.extract_frames_streaming(video_path, fps))
        return frames
    
    def extract_frames_streaming(self, video_path: str, fps: int = 4) -> Generator[Tuple[int, np.ndarray], None, None]:
        """
        Extract frames from video as a generator (memory efficient).
        Uses cap.grab() for efficient frame skipping.
        
        Args:
            video_path: Path to video file
            fps: Frames per second to extract
            
        Yields:
            (frame_number, frame_array) tuples
        """
        cap = None
        try:
            cap = cv2.VideoCapture(video_path)
            
            if not cap.isOpened():
                logger.error(f"Failed to open video: {video_path}")
                return
            
            video_fps = cap.get(cv2.CAP_PROP_FPS)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            
            if video_fps == 0:
                logger.warning(f"Could not read FPS for {video_path}")
                return
            
            # Calculate frame interval (extract every Nth frame)
            frame_interval = max(1, round(video_fps / fps))
            
            duration = total_frames / video_fps if video_fps > 0 else 0
            
            logger.info(f"Video: {Path(video_path).name} - {total_frames} frames, "
                       f"{video_fps:.2f} FPS, {duration:.2f}s, extracting every {frame_interval} frames")
            
            frame_number = 0
            extracted_count = 0
            
            while frame_number < total_frames:
                if frame_number % frame_interval == 0:
                    # We need this frame - decode it
                    ret, frame = cap.read()
                    if not ret:
                        break
                    yield (frame_number, frame)
                    extracted_count += 1
                else:
                    # Skip this frame - grab without decoding is faster
                    if not cap.grab():
                        break
                
                frame_number += 1
            
            logger.info(f"Extracted {extracted_count} frames from {total_frames} total frames")
            
        except Exception as e:
            logger.error(f"Error extracting frames from {video_path}: {e}")
        finally:
            if cap is not None:
                cap.release()
    
    def extract_frames_batched(
        self,
        video_path: str,
        fps: int = 4,
        batch_size: Optional[int] = None
    ) -> Generator[List[Tuple[int, np.ndarray]], None, None]:
        """
        Extract frames in batches for efficient batch processing.
        
        Args:
            video_path: Path to video file
            fps: Frames per second to extract
            batch_size: Number of frames per batch (uses config default if None)
            
        Yields:
            Lists of (frame_number, frame_array) tuples
        """
        if batch_size is None:
            batch_size = self.batch_size
        
        batch = []
        for frame_data in self.extract_frames_streaming(video_path, fps):
            batch.append(frame_data)
            if len(batch) >= batch_size:
                yield batch
                batch = []
        
        # Yield remaining frames
        if batch:
            yield batch
    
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
            Frame ready for YOLO inference (BGR format, unchanged)
        """
        # YOLO in ultralytics handles BGR to RGB conversion internally
        # No preprocessing needed, return as-is
        return frame
    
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
    
    def batch_frames(self, frames: List[np.ndarray], batch_size: Optional[int] = None) -> List[List[np.ndarray]]:
        """
        Batch frames for efficient processing.
        
        Args:
            frames: List of frame arrays
            batch_size: Batch size (uses config default if None)
            
        Returns:
            List of frame batches
        """
        if batch_size is None:
            batch_size = self.batch_size
        
        batches = []
        for i in range(0, len(frames), batch_size):
            batch = frames[i:i + batch_size]
            batches.append(batch)
        
        return batches
