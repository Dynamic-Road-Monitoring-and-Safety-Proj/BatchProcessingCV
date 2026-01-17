"""
Preferences manager for loading runtime configuration from S3.
"""

import json
import sys
from pathlib import Path as _Path
from typing import Dict, Any, Optional

_project_root = str(_Path(__file__).parent.parent.parent.resolve())
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from src.utils.logger import get_logger

logger = get_logger(__name__)


class PreferencesManager:
    """Manages preferences loaded from S3 bucket root."""
    
    DEFAULT_PREFERENCES = {
        "enable_video_annotation": True,
        "annotation_settings": {
            "draw_vehicle_boxes": True,
            "draw_damage_boxes": True,
            "vehicle_box_color": [0, 255, 0],  # Green
            "damage_box_color": [0, 0, 255],   # Red
            "box_thickness": 2,
            "show_labels": True,
            "show_confidence": True,
            "font_scale": 0.5
        },
        "output_settings": {
            "annotated_video_format": "mp4",
            "video_codec": "mp4v",  # mp4v is widely available; avc1/H.264 often unavailable in Docker
            "fps": 4
        },
        "processing_settings": {
            "suppress_numpy_warnings": True
        }
    }
    
    def __init__(self, s3_manager):
        """
        Initialize PreferencesManager.
        
        Args:
            s3_manager: S3Manager instance for fetching preferences
        """
        self.s3 = s3_manager
        self.preferences = self.DEFAULT_PREFERENCES.copy()
        self._loaded = False
    
    def load_preferences(self) -> Dict[str, Any]:
        """
        Load preferences from S3 bucket root (preferences.json).
        Falls back to defaults if not found.
        
        Returns:
            Preferences dictionary
        """
        try:
            data = self.s3.download_json("preferences.json")
            if data:
                # Merge with defaults (so missing keys use defaults)
                self.preferences = self._deep_merge(self.DEFAULT_PREFERENCES, data)
                logger.info("Loaded preferences from S3: preferences.json")
                self._loaded = True
            else:
                logger.info("No preferences.json found in S3, using defaults")
                self.preferences = self.DEFAULT_PREFERENCES.copy()
        except Exception as e:
            logger.warning(f"Error loading preferences from S3: {e}. Using defaults.")
            self.preferences = self.DEFAULT_PREFERENCES.copy()
        
        return self.preferences
    
    def _deep_merge(self, base: Dict, override: Dict) -> Dict:
        """Deep merge two dictionaries."""
        result = base.copy()
        for key, value in override.items():
            if key in result and isinstance(result[key], dict) and isinstance(value, dict):
                result[key] = self._deep_merge(result[key], value)
            else:
                result[key] = value
        return result
    
    @property
    def enable_video_annotation(self) -> bool:
        """Check if video annotation is enabled."""
        return self.preferences.get("enable_video_annotation", True)
    
    @property
    def replace_original_video(self) -> bool:
        """Check if original video should be replaced with annotated version."""
        return self.preferences.get("replace_original_video", True)
    
    @property
    def annotation_settings(self) -> Dict[str, Any]:
        """Get annotation settings."""
        return self.preferences.get("annotation_settings", self.DEFAULT_PREFERENCES["annotation_settings"])
    
    @property
    def output_settings(self) -> Dict[str, Any]:
        """Get output settings."""
        return self.preferences.get("output_settings", self.DEFAULT_PREFERENCES["output_settings"])
    
    @property
    def suppress_numpy_warnings(self) -> bool:
        """Check if numpy warnings should be suppressed."""
        return self.preferences.get("processing_settings", {}).get("suppress_numpy_warnings", True)
    
    def get(self, key: str, default: Any = None) -> Any:
        """Get a preference value by key."""
        return self.preferences.get(key, default)
