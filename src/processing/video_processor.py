"""
Video processing with frame extraction and vehicle detection.
Optimized with streaming frame extraction and efficient batch processing.
"""

import cv2
import sys
import json
import shutil
import subprocess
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

    # ------------------------------------------------------------------
    # Internal helpers for codec-agnostic video opening
    # ------------------------------------------------------------------

    def _try_open_capture(self, video_path: str) -> Optional[cv2.VideoCapture]:
        """
        Try to open a cv2.VideoCapture using multiple backends.
        Returns an opened capture, or None if all backends fail.
        """
        cap = cv2.VideoCapture(video_path)
        if cap.isOpened():
            return cap
        cap.release()

        # Try explicit FFMPEG backend (fixes headless Linux servers / Windows without DirectShow codecs)
        cap = cv2.VideoCapture(video_path, cv2.CAP_FFMPEG)
        if cap.isOpened():
            logger.info(f"Opened via CAP_FFMPEG: {Path(video_path).name}")
            return cap
        cap.release()

        logger.error(
            f"All OpenCV backends failed to open: {video_path}. "
            f"Ensure ffmpeg is installed and opencv-python (not headless) is used on the server."
        )
        return None

    def _get_metadata_ffprobe(self, video_path: str) -> Dict[str, Any]:
        """
        Get video metadata via ffprobe when OpenCV backends are unavailable.
        Returns a metadata dict (same keys as get_video_metadata).
        """
        metadata: Dict[str, Any] = {
            'path': video_path,
            'name': Path(video_path).name,
            'total_frames': 0,
            'fps': 0.0,
            'duration': 0.0,
            'width': 0,
            'height': 0,
        }
        ffprobe_bin = shutil.which('ffprobe')
        if not ffprobe_bin:
            logger.error("ffprobe not found in PATH — cannot retrieve metadata as fallback")
            return metadata
        try:
            cmd = [
                ffprobe_bin, '-v', 'quiet',
                '-print_format', 'json',
                '-show_streams', '-show_format',
                video_path,
            ]
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
            info = json.loads(result.stdout)
            vstream = next(
                (s for s in info.get('streams', []) if s.get('codec_type') == 'video'),
                None,
            )
            if vstream:
                metadata['width'] = int(vstream.get('width', 0))
                metadata['height'] = int(vstream.get('height', 0))
                # fps may be "30000/1001" — evaluate safely
                fps_str = vstream.get('r_frame_rate', '0/1')
                try:
                    num, den = fps_str.split('/')
                    metadata['fps'] = float(num) / float(den) if float(den) else 0.0
                except Exception:
                    metadata['fps'] = 0.0
                nb_frames = vstream.get('nb_frames')
                if nb_frames:
                    metadata['total_frames'] = int(nb_frames)
                elif metadata['fps'] > 0:
                    dur = float(info.get('format', {}).get('duration', 0))
                    metadata['total_frames'] = int(dur * metadata['fps'])
                    metadata['duration'] = dur
                if metadata['total_frames'] > 0 and metadata['fps'] > 0:
                    metadata['duration'] = metadata['total_frames'] / metadata['fps']
            logger.info(
                f"ffprobe metadata for {metadata['name']}: "
                f"{metadata['width']}x{metadata['height']} @ {metadata['fps']:.2f} fps"
            )
        except Exception as e:
            logger.error(f"ffprobe metadata extraction failed for {video_path}: {e}")
        return metadata

    def _extract_frames_ffmpeg(
        self,
        video_path: str,
        fps: int = 4,
        width: int = 0,
        height: int = 0,
    ) -> Generator[Tuple[int, np.ndarray], None, None]:
        """
        Fallback frame extractor using ffmpeg subprocess pipe.
        Used when all OpenCV backends fail to open the video.
        """
        ffmpeg_bin = shutil.which('ffmpeg')
        if not ffmpeg_bin:
            logger.error("ffmpeg not found in PATH — cannot use ffmpeg frame-extraction fallback")
            return

        # Resolve dimensions if not provided
        if width == 0 or height == 0:
            meta = self._get_metadata_ffprobe(video_path)
            width, height = meta['width'], meta['height']
        if width == 0 or height == 0:
            logger.error(f"Cannot determine frame dimensions for ffmpeg pipe fallback: {video_path}")
            return

        cmd = [
            ffmpeg_bin,
            '-i', video_path,
            '-vf', f'fps={fps}',
            '-f', 'rawvideo',
            '-pix_fmt', 'bgr24',
            'pipe:1',
        ]
        frame_size = width * height * 3
        frame_number = 0
        proc: Optional[subprocess.Popen] = None
        try:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
            logger.info(f"ffmpeg pipe fallback started for {Path(video_path).name}")
            while True:
                raw = proc.stdout.read(frame_size)
                if len(raw) < frame_size:
                    break
                frame = np.frombuffer(raw, dtype=np.uint8).reshape((height, width, 3))
                yield frame_number, frame.copy()
                frame_number += 1
            logger.info(f"ffmpeg pipe extracted {frame_number} frames from {Path(video_path).name}")
        except Exception as e:
            logger.error(f"ffmpeg pipe extraction error for {video_path}: {e}")
        finally:
            if proc is not None and proc.poll() is None:
                proc.terminate()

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
        Tolerates individual corrupt frames without aborting the whole video.
        
        Args:
            video_path: Path to video file
            fps: Frames per second to extract
            
        Yields:
            (frame_number, frame_array) tuples
        """
        cap = None
        try:
            cap = self._try_open_capture(video_path)
            
            if cap is None:
                # All OpenCV backends failed — use ffmpeg subprocess pipe as last resort
                logger.warning(f"Falling back to ffmpeg pipe for: {Path(video_path).name}")
                yield from self._extract_frames_ffmpeg(video_path, fps)
                return
            
            video_fps = cap.get(cv2.CAP_PROP_FPS)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            
            # Fallback: if FPS is 0 or unreasonable, try to read first frame and estimate
            if video_fps <= 0 or video_fps > 240:
                logger.warning(f"Unreliable FPS ({video_fps}) for {Path(video_path).name}, defaulting to 30")
                video_fps = 30.0
            
            if total_frames <= 0:
                logger.warning(f"Cannot determine frame count for {Path(video_path).name}, reading until EOF")
                total_frames = int(1e8)  # Read until natural EOF
            
            # Calculate frame interval (extract every Nth frame)
            frame_interval = max(1, round(video_fps / fps))
            
            duration = total_frames / video_fps if video_fps > 0 else 0
            
            logger.info(f"Video: {Path(video_path).name} - {total_frames} frames, "
                       f"{video_fps:.2f} FPS, {duration:.1f}s, interval={frame_interval}")
            
            frame_number = 0
            extracted_count = 0
            consecutive_failures = 0
            max_consecutive_failures = 30  # Bail after 30 consecutive bad frames
            
            while frame_number < total_frames:
                if frame_number % frame_interval == 0:
                    try:
                        ret, frame = cap.read()
                        if not ret or frame is None:
                            consecutive_failures += 1
                            if consecutive_failures >= max_consecutive_failures:
                                logger.warning(f"{max_consecutive_failures} consecutive bad frames — stopping")
                                break
                            frame_number += 1
                            continue
                        # Validate frame is not empty/zero
                        if frame.size == 0 or frame.shape[0] == 0 or frame.shape[1] == 0:
                            frame_number += 1
                            consecutive_failures += 1
                            continue
                        consecutive_failures = 0
                        yield (frame_number, frame)
                        extracted_count += 1
                    except cv2.error:
                        # Corrupt frame — skip but keep going
                        consecutive_failures += 1
                        frame_number += 1
                        continue
                else:
                    if not cap.grab():
                        consecutive_failures += 1
                        if consecutive_failures >= max_consecutive_failures:
                            break
                        frame_number += 1
                        continue
                    consecutive_failures = 0
                
                frame_number += 1
            
            if extracted_count > 0:
                logger.info(f"Extracted {extracted_count} frames from {Path(video_path).name}")
            else:
                logger.warning(f"Zero frames extracted from {Path(video_path).name}")
            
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
            cap = self._try_open_capture(video_path)

            if cap is None:
                # All OpenCV backends failed — use ffprobe as fallback
                logger.warning(f"OpenCV could not open {Path(video_path).name}, trying ffprobe for metadata")
                return self._get_metadata_ffprobe(video_path)

            metadata['total_frames'] = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            metadata['fps'] = cap.get(cv2.CAP_PROP_FPS)
            metadata['width'] = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            metadata['height'] = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

            # Fallback: if header didn't give dimensions, read first frame
            if metadata['width'] == 0 or metadata['height'] == 0:
                ret, frame = cap.read()
                if ret and frame is not None and frame.size > 0:
                    metadata['height'], metadata['width'] = frame.shape[:2]
                    logger.debug(f"Got dimensions from first frame: {metadata['width']}x{metadata['height']}")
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
