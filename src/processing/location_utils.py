"""
Location utilities for H3 hexagonal tiling and geocoding.
"""

import h3
import sys
from pathlib import Path as _Path
from typing import Tuple, Optional, List, Dict
from functools import lru_cache
import googlemaps
from datetime import datetime

_project_root = str(_Path(__file__).parent.parent.parent.resolve())
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from src.config.processing_config import ProcessingConfig
from src.utils.logger import get_logger

logger = get_logger(__name__)


class LocationUtils:
    """Handles location-based operations including H3 and geocoding."""
    
    def __init__(self, config: ProcessingConfig):
        """
        Initialize LocationUtils.
        
        Args:
            config: Processing configuration
        """
        self.config = config
        self.h3_resolution = config.h3_resolution
        
        # Cache for reverse geocoding to avoid repeat API calls ($$$)
        self._geocode_cache: Dict[Tuple[float, float], Optional[str]] = {}
        
        # Initialize Google Maps client if API key is provided
        self.gmaps_client = None
        if config.enable_geocoding and config.google_maps_api_key:
            try:
                self.gmaps_client = googlemaps.Client(key=config.google_maps_api_key)
                logger.info("Google Maps API client initialized")
            except Exception as e:
                logger.warning(f"Failed to initialize Google Maps client: {e}")
        
        logger.info(f"LocationUtils initialized with H3 resolution {self.h3_resolution}")
    
    def lat_lon_to_h3(self, lat: float, lon: float, resolution: int = None) -> str:
        """
        Convert latitude/longitude to H3 hexagon ID.
        
        Args:
            lat: Latitude
            lon: Longitude
            resolution: H3 resolution (0-15). If None, uses default from config.
            
        Returns:
            H3 hexagon ID string
        """
        try:
            res = resolution if resolution is not None else self.h3_resolution
            # h3 v4 uses latlng_to_cell instead of geo_to_h3
            hex_id = h3.latlng_to_cell(lat, lon, res)
            return hex_id
        except Exception as e:
            logger.error(f"Error converting lat/lon to H3: {e}")
            return ""
    
    def h3_to_lat_lon(self, hex_id: str) -> Tuple[float, float]:
        """
        Convert H3 hexagon ID to center latitude/longitude.
        
        Args:
            hex_id: H3 hexagon ID
            
        Returns:
            Tuple of (latitude, longitude)
        """
        try:
            # h3 v4 uses cell_to_latlng instead of h3_to_geo
            lat, lon = h3.cell_to_latlng(hex_id)
            return lat, lon
        except Exception as e:
            logger.error(f"Error converting H3 to lat/lon: {e}")
            return 0.0, 0.0
    
    def get_hex_boundary(self, hex_id: str) -> List[Tuple[float, float]]:
        """
        Get boundary coordinates of H3 hexagon.
        
        Args:
            hex_id: H3 hexagon ID
            
        Returns:
            List of (lat, lon) tuples forming the boundary
        """
        try:
            # h3 v4 uses cell_to_boundary instead of h3_to_geo_boundary
            boundary = h3.cell_to_boundary(hex_id)
            return boundary
        except Exception as e:
            logger.error(f"Error getting hex boundary: {e}")
            return []
    
    def get_hex_neighbors(self, hex_id: str, k_ring: int = 1) -> List[str]:
        """
        Get neighboring hexagons.
        
        Args:
            hex_id: H3 hexagon ID
            k_ring: Distance of neighbors (1 = immediate neighbors)
            
        Returns:
            List of neighboring H3 hexagon IDs
        """
        try:
            # h3 v4 uses grid_disk instead of k_ring
            neighbors = h3.grid_disk(hex_id, k_ring)
            return list(neighbors)
        except Exception as e:
            logger.error(f"Error getting hex neighbors: {e}")
            return []
    
    def get_h3_boundary(self, hex_id: str) -> List[Tuple[float, float]]:
        """Alias for get_hex_boundary for backward compatibility."""
        return self.get_hex_boundary(hex_id)
    
    def reverse_geocode(self, lat: float, lon: float) -> Optional[str]:
        """
        Get road name from latitude/longitude using Google Maps API.
        Results are cached by coordinates rounded to 4 decimal places (~11m)
        to avoid redundant API calls.
        
        Args:
            lat: Latitude
            lon: Longitude
            
        Returns:
            Road name or None if not found
        """
        if not self.gmaps_client:
            logger.warning("Google Maps client not initialized")
            return None
        
        # Round to 4 decimals (~11m precision) for effective caching
        cache_key = (round(lat, 4), round(lon, 4))
        if cache_key in self._geocode_cache:
            return self._geocode_cache[cache_key]
        
        try:
            result = self.gmaps_client.reverse_geocode((lat, lon))
            
            road_name = None
            if result and len(result) > 0:
                # Look for route/road name in address components
                for component in result[0].get('address_components', []):
                    if 'route' in component.get('types', []):
                        road_name = component.get('long_name')
                        logger.debug(f"Reverse geocoded: ({lat}, {lon}) -> {road_name}")
                        break
                
                if road_name is None:
                    # Fallback to formatted address
                    road_name = result[0].get('formatted_address')
                    logger.debug(f"Reverse geocoded (fallback): ({lat}, {lon}) -> {road_name}")
            
            self._geocode_cache[cache_key] = road_name
            return road_name
            
        except googlemaps.exceptions.ApiError as e:
            logger.error(f"Google Maps API error: {e}")
            self._geocode_cache[cache_key] = None
            return None
        except Exception as e:
            logger.error(f"Error reverse geocoding: {e}")
            return None
    
    def batch_reverse_geocode(
        self,
        coordinates: List[Tuple[float, float]]
    ) -> Dict[Tuple[float, float], Optional[str]]:
        """
        Batch reverse geocode multiple coordinates.
        
        Args:
            coordinates: List of (lat, lon) tuples
            
        Returns:
            Dictionary mapping coordinates to road names
        """
        results = {}
        
        for lat, lon in coordinates:
            road_name = self.reverse_geocode(lat, lon)
            results[(lat, lon)] = road_name
        
        return results
    
    def calculate_distance_km(
        self,
        lat1: float,
        lon1: float,
        lat2: float,
        lon2: float
    ) -> float:
        """
        Calculate distance between two coordinates in kilometers.
        
        Args:
            lat1: Latitude of first point
            lon1: Longitude of first point
            lat2: Latitude of second point
            lon2: Longitude of second point
            
        Returns:
            Distance in kilometers
        """
        try:
            # Convert to H3 and use H3's distance calculation
            hex1 = self.lat_lon_to_h3(lat1, lon1)
            hex2 = self.lat_lon_to_h3(lat2, lon2)
            
            # H3 v4 API: grid_distance instead of h3_distance
            grid_distance = h3.grid_distance(hex1, hex2)
            
            # H3 v4 API: average_hexagon_edge_length instead of edge_length
            edge_length_km = h3.average_hexagon_edge_length(self.h3_resolution, unit='km')
            distance_km = grid_distance * edge_length_km
            
            return distance_km
            
        except Exception as e:
            logger.error(f"Error calculating distance: {e}")
            return 0.0
    
    def get_hex_area_km2(self, hex_id: str) -> float:
        """
        Get area of H3 hexagon in square kilometers.
        
        Args:
            hex_id: H3 hexagon ID
            
        Returns:
            Area in square kilometers
        """
        try:
            # H3 v4 API: average_hexagon_area instead of hex_area
            area_km2 = h3.average_hexagon_area(self.h3_resolution, unit='km^2')
            return area_km2
        except Exception as e:
            logger.error(f"Error getting hex area: {e}")
            return 0.0
    
    def is_valid_h3(self, hex_id: str) -> bool:
        """
        Check if H3 ID is valid.
        
        Args:
            hex_id: H3 hexagon ID
            
        Returns:
            True if valid
        """
        try:
            # H3 v4 API: is_valid_cell instead of h3_is_valid
            return h3.is_valid_cell(hex_id)
        except Exception:
            return False
