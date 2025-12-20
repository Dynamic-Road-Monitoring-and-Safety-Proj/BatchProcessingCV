"""
Progress tracking system using S3 JSON files.
"""

import json
import sys
from datetime import datetime
from pathlib import Path as _Path
from typing import List, Dict, Set, Optional, Any
from threading import Lock

_project_root = str(_Path(__file__).parent.parent.parent.resolve())
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from src.config.aws_config import AWSConfig
from src.data.s3_manager import S3Manager
from src.utils.logger import get_logger

logger = get_logger(__name__)


class ProgressTracker:
    """
    Manages progress tracking using single nested JSON file in S3.
    
    Structure in videos/processing_state.json:
    {
        "dates": {
            "12-11-2025": {
                "devices": {
                    "test_device": {
                        "videos": {
                            "2025-11-12_10-37-18.mp4": "2025-12-19T10:30:00Z"
                        },
                        "completed": false
                    }
                },
                "completed": false
            }
        },
        "last_updated": "2025-12-19T10:30:00Z"
    }
    """
    
    def __init__(self, s3_manager: S3Manager):
        """
        Initialize ProgressTracker.
        
        Args:
            s3_manager: S3Manager instance
        """
        self.s3 = s3_manager
        self.lock = Lock()
        self.tracking_key = "videos/processing_state.json"
        self._cache = None
        self._cache_time = None
        logger.info("ProgressTracker initialized with unified tracking structure")
    
    def _load_state(self, force_reload: bool = False) -> Dict[str, Any]:
        """Load processing state from S3 with caching."""
        with self.lock:
            # Use cache if available and fresh (< 60 seconds old)
            if not force_reload and self._cache and self._cache_time:
                age = (datetime.utcnow() - self._cache_time).total_seconds()
                if age < 60:
                    return self._cache
            
            data = self.s3.download_json(self.tracking_key)
            if not data or 'dates' not in data:
                data = {'dates': {}, 'last_updated': datetime.utcnow().isoformat()}
            
            self._cache = data
            self._cache_time = datetime.utcnow()
            return data
    
    def _save_state(self, state: Dict[str, Any]) -> bool:
        """Save processing state to S3."""
        with self.lock:
            state['last_updated'] = datetime.utcnow().isoformat()
            success = self.s3.upload_json(state, self.tracking_key)
            if success:
                self._cache = state
                self._cache_time = datetime.utcnow()
                logger.debug(f"Saved processing state to {self.tracking_key}")
            return success
    
    def get_processed_dates(self) -> Set[str]:
        """Get set of fully processed dates."""
        state = self._load_state()
        dates = state.get('dates', {})
        return {date for date, info in dates.items() if info.get('completed', False)}
    
    def get_processed_devices(self, date_str: str) -> Set[str]:
        """Get set of fully processed devices for a date."""
        state = self._load_state()
        date_info = state.get('dates', {}).get(date_str, {})
        devices = date_info.get('devices', {})
        return {dev for dev, info in devices.items() if info.get('completed', False)}
    
    def get_processed_videos(self, date_str: str, device_id: str) -> Set[str]:
        """Get set of processed video names for a device."""
        state = self._load_state()
        device_info = state.get('dates', {}).get(date_str, {}).get('devices', {}).get(device_id, {})
        return set(device_info.get('videos', {}).keys())
    
    def is_date_processed(self, date_str: str) -> bool:
        """Check if date is fully processed."""
        state = self._load_state()
        return state.get('dates', {}).get(date_str, {}).get('completed', False)
    
    def is_device_processed(self, date_str: str, device_id: str) -> bool:
        """Check if device is fully processed."""
        state = self._load_state()
        device_info = state.get('dates', {}).get(date_str, {}).get('devices', {}).get(device_id, {})
        return device_info.get('completed', False)
    
    def is_video_processed(self, date_str: str, device_id: str, video_name: str) -> bool:
        """
        Check if a specific video has been processed.
        
        Args:
            date_str: Date string
            device_id: Device ID
            video_name: Video filename
            
        Returns:
            True if processed
        """
        processed_videos = self.get_processed_videos(date_str, device_id)
        return video_name in processed_videos
    
    def get_unprocessed_videos(self, date_str: str, device_id: str, video_names: List[str]) -> List[str]:
        """
        Filter list of video names to return only unprocessed ones.
        
        Args:
            date_str: Date string
            device_id: Device ID
            video_names: List of all video names
            
        Returns:
            List of unprocessed video names
        """
        processed_videos = self.get_processed_videos(date_str, device_id)
        unprocessed = [v for v in video_names if v not in processed_videos]
        logger.debug(f"Found {len(unprocessed)} unprocessed videos out of {len(video_names)} total")
        return unprocessed
    
    def mark_video_processed(self, date_str: str, device_id: str, video_name: str) -> bool:
        """Mark video as processed in unified state."""
        state = self._load_state(force_reload=True)

        # Ensure nested structure exists
        if date_str not in state['dates']:
            state['dates'][date_str] = {'devices': {}, 'completed': False}
        if device_id not in state['dates'][date_str]['devices']:
            state['dates'][date_str]['devices'][device_id] = {'videos': {}, 'completed': False}

        # Mark video
        state['dates'][date_str]['devices'][device_id]['videos'][video_name] = datetime.utcnow().isoformat()

        success = self._save_state(state)
        if success:
            logger.info(f"[OK] Marked video processed: {video_name}")
        return success
    
    def mark_device_processed(self, date_str: str, device_id: str) -> bool:
        """Mark device as fully processed."""
        state = self._load_state(force_reload=True)

        if date_str in state['dates'] and device_id in state['dates'][date_str]['devices']:
            state['dates'][date_str]['devices'][device_id]['completed'] = True
            success = self._save_state(state)
            if success:
                logger.info(f"[OK] Device completed: {device_id}")
            return success
        return False
    
    def mark_date_processed(self, date_str: str) -> bool:
        """
        Mark a date as fully processed.
        
        Args:
            date_str: Date string
            
        Returns:
            True if successful
        """
        """Mark date as fully processed."""
        state = self._load_state(force_reload=True)

        # Ensure date exists
        if date_str not in state['dates']:
            state['dates'][date_str] = {'devices': {}, 'completed': True}
        else:
            state['dates'][date_str]['completed'] = True

        success = self._save_state(state)
        if success:
            logger.info(f"[OK] Date completed: {date_str}")
        return success
    
    def get_processing_stats(self, date_str: str) -> Dict[str, int]:
        """
        Get processing statistics for a date.
        
        Args:
            date_str: Date string
            
        Returns:
            Dictionary with processing statistics
        """
        processed_devices = self.get_processed_devices(date_str)
        
        total_videos = 0
        processed_videos = 0
        
        # This would need to iterate through all devices to get accurate counts
        # Simplified version here
        
        return {
            'processed_devices': len(processed_devices),
            'total_videos': total_videos,
            'processed_videos': processed_videos
        }
