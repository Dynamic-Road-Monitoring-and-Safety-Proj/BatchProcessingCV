"""
Local storage manager for EC2 temporary files.
"""

import os
import sys
import shutil
from pathlib import Path
from typing import Optional
from contextlib import contextmanager

_project_root = str(Path(__file__).parent.parent.parent.resolve())
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from src.config.processing_config import ProcessingConfig
from src.utils.logger import get_logger

logger = get_logger(__name__)


class LocalStorageManager:
    """Manages local temporary storage on EC2 instance."""
    
    def __init__(self, config: ProcessingConfig):
        """
        Initialize LocalStorageManager.
        
        Args:
            config: Processing configuration
        """
        self.config = config
        self.base_dir = Path(config.local_tmp_base)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"LocalStorageManager initialized at: {self.base_dir}")
    
    def get_work_dir(self, date_str: str, device_id: str) -> Path:
        """
        Get work directory for a specific date and device.
        
        Args:
            date_str: Date string
            device_id: Device ID
            
        Returns:
            Path to work directory
        """
        work_dir = self.base_dir / date_str / device_id
        work_dir.mkdir(parents=True, exist_ok=True)
        return work_dir
    
    def get_video_dir(self, date_str: str, device_id: str) -> Path:
        """
        Get directory for video files.
        
        Args:
            date_str: Date string
            device_id: Device ID
            
        Returns:
            Path to video directory
        """
        video_dir = self.get_work_dir(date_str, device_id) / 'videos'
        video_dir.mkdir(parents=True, exist_ok=True)
        return video_dir
    
    def get_csv_dir(self, date_str: str, device_id: str) -> Path:
        """
        Get directory for CSV files.
        
        Args:
            date_str: Date string
            device_id: Device ID
            
        Returns:
            Path to CSV directory
        """
        csv_dir = self.get_work_dir(date_str, device_id) / 'csv'
        csv_dir.mkdir(parents=True, exist_ok=True)
        return csv_dir
    
    def get_output_dir(self, date_str: str, device_id: str) -> Path:
        """
        Get directory for output files.
        
        Args:
            date_str: Date string
            device_id: Device ID
            
        Returns:
            Path to output directory
        """
        output_dir = self.get_work_dir(date_str, device_id) / 'output'
        output_dir.mkdir(parents=True, exist_ok=True)
        return output_dir
    
    def get_video_path(self, date_str: str, device_id: str, video_name: str) -> str:
        """
        Get local path for a video file.
        
        Args:
            date_str: Date string
            device_id: Device ID
            video_name: Video filename
            
        Returns:
            Local file path
        """
        return str(self.get_video_dir(date_str, device_id) / video_name)
    
    def get_csv_path(self, date_str: str, device_id: str, csv_name: str) -> str:
        """
        Get local path for a CSV file.
        
        Args:
            date_str: Date string
            device_id: Device ID
            csv_name: CSV filename
            
        Returns:
            Local file path
        """
        return str(self.get_csv_dir(date_str, device_id) / csv_name)
    
    def get_output_path(self, date_str: str, device_id: str, filename: str) -> str:
        """
        Get local path for an output file.
        
        Args:
            date_str: Date string
            device_id: Device ID
            filename: Output filename
            
        Returns:
            Local file path
        """
        return str(self.get_output_dir(date_str, device_id) / filename)
    
    def cleanup_device_files(self, date_str: str, device_id: str) -> bool:
        """
        Clean up all files for a device.
        
        Args:
            date_str: Date string
            device_id: Device ID
            
        Returns:
            True if successful
        """
        work_dir = self.get_work_dir(date_str, device_id)
        if work_dir.exists():
            shutil.rmtree(work_dir, ignore_errors=True)
            logger.info(f"Cleaned up files for {device_id} on {date_str}")
            return True
        return False
    
    def cleanup_date_files(self, date_str: str) -> bool:
        """
        Clean up all files for a date.
        
        Args:
            date_str: Date string
            
        Returns:
            True if successful
        """
        date_dir = self.base_dir / date_str
        if date_dir.exists():
            shutil.rmtree(date_dir, ignore_errors=True)
            logger.info(f"Cleaned up files for date {date_str}")
            return True
        return False
    
    def cleanup_all(self) -> bool:
        """
        Clean up all temporary files.
        
        Returns:
            True if successful
        """
        if self.base_dir.exists():
            shutil.rmtree(self.base_dir, ignore_errors=True)
            self.base_dir.mkdir(parents=True, exist_ok=True)
            logger.info("Cleaned up all temporary files")
            return True
        return False
    
    def delete_file(self, file_path: str) -> bool:
        """
        Delete a specific file.
        
        Args:
            file_path: Path to file
            
        Returns:
            True if successful
        """
        try:
            if os.path.exists(file_path):
                os.remove(file_path)
                logger.debug(f"Deleted file: {file_path}")
                return True
        except Exception as e:
            logger.error(f"Error deleting file {file_path}: {e}")
        return False
    
    def get_disk_usage(self) -> dict:
        """
        Get disk usage statistics.
        
        Returns:
            Dictionary with disk usage info
        """
        total, used, free = shutil.disk_usage(self.base_dir)
        
        return {
            'total_gb': total / (1024**3),
            'used_gb': used / (1024**3),
            'free_gb': free / (1024**3),
            'usage_percent': (used / total) * 100
        }
    
    @contextmanager
    def temp_work_dir(self, date_str: str, device_id: str):
        """
        Context manager for temporary work directory.
        
        Args:
            date_str: Date string
            device_id: Device ID
            
        Yields:
            Path to work directory
        """
        work_dir = self.get_work_dir(date_str, device_id)
        try:
            yield work_dir
        finally:
            if self.config.cleanup_on_success:
                self.cleanup_device_files(date_str, device_id)
