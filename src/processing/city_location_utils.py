"""
City-based location utilities using India specific geocoding APIs.
Provides state and city detection for both backend processing and frontend use.
"""

import sys
import requests
from pathlib import Path as _Path
from typing import Dict, Any, Optional, Tuple

_project_root = str(_Path(__file__).parent.parent.parent.resolve())
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from src.utils.logger import get_logger

logger = get_logger(__name__)

# Module-level cache shared across all instances and GC-safe
# Key: (rounded_lat, rounded_lon, provider) -> (city, state)
_CITY_STATE_CACHE: Dict[tuple, Tuple[Optional[str], Optional[str]]] = {}


class CityLocationUtils:
    """
    Utilities for city and state detection using multiple geocoding APIs.
    
    Supports:
    - OpenCage Geocoder (recommended - includes India postal codes)
    - Nominatim (OpenStreetMap - free but rate limited)
    - Google Maps (premium - requires API key)
    """
    
    def __init__(self, api_key: Optional[str] = None, provider: str = 'opencage'):
        """
        Initialize city location utilities.
        
        Args:
            api_key: API key for the chosen provider
            provider: 'opencage', 'nominatim', or 'google'
        """
        self.api_key = api_key
        self.provider = provider.lower()
        self.session = requests.Session()
        
        # Set user agent for Nominatim
        if self.provider == 'nominatim':
            self.session.headers.update({
                'User-Agent': 'RoadDamageCV/1.0 (Batch Processing System)'
            })
        
        logger.info(f"CityLocationUtils initialized with provider: {self.provider}")
    
    def get_city_and_state(self, lat: float, lon: float) -> Tuple[Optional[str], Optional[str]]:
        """
        Get city and state from coordinates.
        Results are cached in a module-level dict keyed on rounded coords
        to avoid repeated API calls and GC issues with @lru_cache on instance methods.
        
        Args:
            lat: Latitude
            lon: Longitude
            
        Returns:
            Tuple of (city, state) or (None, None) if failed
        """
        # Round to 3 decimals (~111m) — same city at this granularity
        cache_key = (round(lat, 3), round(lon, 3), self.provider)
        if cache_key in _CITY_STATE_CACHE:
            return _CITY_STATE_CACHE[cache_key]
        
        if self.provider == 'opencage':
            result = self._get_from_opencage(lat, lon)
        elif self.provider == 'nominatim':
            result = self._get_from_nominatim(lat, lon)
        elif self.provider == 'google':
            result = self._get_from_google(lat, lon)
        else:
            logger.error(f"Unknown provider: {self.provider}")
            result = (None, None)
        
        _CITY_STATE_CACHE[cache_key] = result
        return result
    
    def _get_from_opencage(self, lat: float, lon: float) -> Tuple[Optional[str], Optional[str]]:
        """
        Get location from OpenCage Geocoder API.
        Sign up at: https://opencagedata.com/
        Free tier: 2,500 requests/day
        
        Args:
            lat: Latitude
            lon: Longitude
            
        Returns:
            Tuple of (city, state)
        """
        if not self.api_key:
            logger.error("OpenCage API key not provided")
            return None, None
        
        try:
            url = "https://api.opencagedata.com/geocode/v1/json"
            params = {
                'q': f"{lat},{lon}",
                'key': self.api_key,
                'language': 'en',
                'no_annotations': 1
            }
            
            response = self.session.get(url, params=params, timeout=10)
            response.raise_for_status()
            data = response.json()
            
            if data.get('results'):
                components = data['results'][0].get('components', {})
                
                # Try to get city from various possible fields
                city = (components.get('city') or 
                       components.get('town') or 
                       components.get('village') or 
                       components.get('municipality') or
                       components.get('state_district'))
                
                # Get state
                state = components.get('state')
                
                logger.debug(f"OpenCage result for ({lat}, {lon}): {city}, {state}")
                return city, state
            
            logger.warning(f"No results from OpenCage for ({lat}, {lon})")
            return None, None
            
        except Exception as e:
            logger.error(f"OpenCage geocoding failed: {e}")
            return None, None
    
    def _get_from_nominatim(self, lat: float, lon: float) -> Tuple[Optional[str], Optional[str]]:
        """
        Get location from Nominatim (OpenStreetMap) API.
        Free but rate limited to 1 request/second.
        
        Args:
            lat: Latitude
            lon: Longitude
            
        Returns:
            Tuple of (city, state)
        """
        try:
            url = "https://nominatim.openstreetmap.org/reverse"
            params = {
                'lat': lat,
                'lon': lon,
                'format': 'json',
                'addressdetails': 1,
                'zoom': 18
            }
            
            response = self.session.get(url, params=params, timeout=10)
            response.raise_for_status()
            data = response.json()
            
            if 'address' in data:
                address = data['address']
                
                # Try to get city from various possible fields
                city = (address.get('city') or 
                       address.get('town') or 
                       address.get('village') or 
                       address.get('municipality') or
                       address.get('county'))
                
                # Get state
                state = address.get('state')
                
                logger.debug(f"Nominatim result for ({lat}, {lon}): {city}, {state}")
                return city, state
            
            logger.warning(f"No address from Nominatim for ({lat}, {lon})")
            return None, None
            
        except Exception as e:
            logger.error(f"Nominatim geocoding failed: {e}")
            return None, None
    
    def _get_from_google(self, lat: float, lon: float) -> Tuple[Optional[str], Optional[str]]:
        """
        Get location from Google Maps Geocoding API.
        Requires API key and billing enabled.
        
        Args:
            lat: Latitude
            lon: Longitude
            
        Returns:
            Tuple of (city, state)
        """
        if not self.api_key:
            logger.error("Google Maps API key not provided")
            return None, None
        
        try:
            url = "https://maps.googleapis.com/maps/api/geocode/json"
            params = {
                'latlng': f"{lat},{lon}",
                'key': self.api_key,
                'result_type': 'locality|administrative_area_level_1'
            }
            
            response = self.session.get(url, params=params, timeout=10)
            response.raise_for_status()
            data = response.json()
            
            if data.get('results'):
                city = None
                state = None
                
                for result in data['results']:
                    for component in result.get('address_components', []):
                        types = component.get('types', [])
                        
                        if 'locality' in types and not city:
                            city = component.get('long_name')
                        
                        if 'administrative_area_level_1' in types and not state:
                            state = component.get('long_name')
                
                logger.debug(f"Google Maps result for ({lat}, {lon}): {city}, {state}")
                return city, state
            
            logger.warning(f"No results from Google Maps for ({lat}, {lon})")
            return None, None
            
        except Exception as e:
            logger.error(f"Google Maps geocoding failed: {e}")
            return None, None
    
    def get_sanitized_city_name(self, city: Optional[str]) -> str:
        """
        Sanitize city name for use in DynamoDB table names.
        Converts to lowercase, replaces spaces with underscores, removes special chars.
        
        Args:
            city: City name
            
        Returns:
            Sanitized city name or 'unknown'
        """
        if not city:
            return 'unknown'
        
        # Convert to lowercase and replace spaces with underscores
        sanitized = city.lower().replace(' ', '_')
        
        # Remove any special characters (keep only alphanumeric and underscore)
        sanitized = ''.join(c for c in sanitized if c.isalnum() or c == '_')
        
        return sanitized or 'unknown'
    
    @staticmethod
    def get_available_providers() -> Dict[str, Dict[str, Any]]:
        """
        Get information about available geocoding providers.
        Useful for frontend to show options.
        
        Returns:
            Dictionary of provider information
        """
        return {
            'opencage': {
                'name': 'OpenCage Geocoder',
                'free_tier': '2,500 requests/day',
                'signup': 'https://opencagedata.com/',
                'recommended': True,
                'requires_key': True
            },
            'nominatim': {
                'name': 'Nominatim (OpenStreetMap)',
                'free_tier': 'Unlimited (rate limited)',
                'signup': 'Not required',
                'recommended': False,
                'requires_key': False,
                'rate_limit': '1 request/second'
            },
            'google': {
                'name': 'Google Maps Geocoding',
                'free_tier': '$200 credit/month',
                'signup': 'https://cloud.google.com/maps-platform',
                'recommended': False,
                'requires_key': True,
                'requires_billing': True
            }
        }
    
    @staticmethod
    def get_indian_states() -> list:
        """
        Get list of Indian states and union territories.
        Useful for frontend dropdowns.
        
        Returns:
            List of state names
        """
        return [
            'Andhra Pradesh',
            'Arunachal Pradesh',
            'Assam',
            'Bihar',
            'Chhattisgarh',
            'Goa',
            'Gujarat',
            'Haryana',
            'Himachal Pradesh',
            'Jharkhand',
            'Karnataka',
            'Kerala',
            'Madhya Pradesh',
            'Maharashtra',
            'Manipur',
            'Meghalaya',
            'Mizoram',
            'Nagaland',
            'Odisha',
            'Punjab',
            'Rajasthan',
            'Sikkim',
            'Tamil Nadu',
            'Telangana',
            'Tripura',
            'Uttar Pradesh',
            'Uttarakhand',
            'West Bengal',
            # Union Territories
            'Andaman and Nicobar Islands',
            'Chandigarh',
            'Dadra and Nagar Haveli and Daman and Diu',
            'Delhi',
            'Jammu and Kashmir',
            'Ladakh',
            'Lakshadweep',
            'Puducherry'
        ]
