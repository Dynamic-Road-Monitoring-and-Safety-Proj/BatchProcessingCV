# City-Based DynamoDB Architecture Changes

## Overview
The DynamoDB architecture has been updated to use **city-based single tables** instead of date-based tables. This provides better data organization and enables efficient querying by geographic location.

## Key Changes

### 1. Table Naming Convention
**Old (Date-based):**
- `road_damage_20250125`
- `road_congestion_20250125`

**New (City-based):**
- `road_mumbai_damage`
- `road_mumbai_congestion`
- `road_delhi_damage`
- `road_delhi_congestion`

### 2. H3 Hexagon Resolutions
Different metrics use different hexagon sizes for optimal aggregation:

| Metric Type | H3 Resolution | Approximate Size | Use Case |
|------------|---------------|------------------|----------|
| **Congestion** | 12 | ~10m radius | Precise traffic monitoring at intersection/street level |
| **Road Damage** | 10 | ~50m radius | Broader road condition assessment |

### 3. Vehicle Composition Format
**Old Format (DynamoDB only):**
```json
{
  "vehicle_composition": {
    "light": {"N": "0"},
    "medium": {"N": "0"},
    "heavy": {"N": "0"}
  }
}
```

**New Format (Includes CV Output):**
```json
{
  "vehicle_composition": {
    "light": 45.5,
    "medium": 32.0,
    "heavy": 22.5
  },
  "vehicle_detailed": {
    "car": 10,
    "truck": 5,
    "bus": 3,
    "motorcycle": 15,
    "auto-rickshaw": 8
  }
}
```

### 4. Location Data Enhancement
```json
{
  "location": {
    "lat": 19.0760,
    "lon": 72.8777,
    "city": "mumbai",
    "state": "Maharashtra"
  }
}
```

### 5. Event Count
**Answer to your question:** Yes, `event_count` represents the **number of videos** that have contributed data to that specific hexagon. It increments each time a new video adds metrics to an existing hex.

### 6. Peak Hour Flag
**Answer to your question:** The `peak_hour_flag` is determined by checking if the video timestamp falls within configured peak hours:
- **Morning Peak:** 7:00 AM - 10:00 AM (default)
- **Evening Peak:** 5:00 PM - 8:00 PM (default)

These can be configured via:
```python
peak_hours_morning: Tuple[int, int] = (7, 10)
peak_hours_evening: Tuple[int, int] = (17, 20)
```

## Geocoding API Options

### Recommended: OpenCage Geocoder
- **Free Tier:** 2,500 requests/day
- **Signup:** https://opencagedata.com/
- **Best for:** India-specific geocoding with accurate city/state detection
- **Configuration:**
  ```bash
  GEOCODING_PROVIDER=opencage
  GEOCODING_API_KEY=your_opencage_key
  ```

### Alternative: Nominatim (OpenStreetMap)
- **Free Tier:** Unlimited (rate limited to 1 req/sec)
- **No API Key Required**
- **Configuration:**
  ```bash
  GEOCODING_PROVIDER=nominatim
  GEOCODING_API_KEY=  # Not required
  ```

### Alternative: Google Maps
- **Free Tier:** $200 credit/month
- **Requires:** Billing account
- **Configuration:**
  ```bash
  GEOCODING_PROVIDER=google
  GEOCODING_API_KEY=your_google_maps_key
  ```

## Frontend Integration

### Available Endpoints (for future frontend development)

#### Get Available Geocoding Providers
```python
from src.processing.city_location_utils import CityLocationUtils

providers = CityLocationUtils.get_available_providers()
# Returns: {'opencage': {...}, 'nominatim': {...}, 'google': {...}}
```

#### Get Indian States List
```python
states = CityLocationUtils.get_indian_states()
# Returns: ['Andhra Pradesh', 'Maharashtra', 'Delhi', ...]
```

#### City Detection from Coordinates
```python
city_utils = CityLocationUtils(api_key='your_key', provider='opencage')
city, state = city_utils.get_city_and_state(19.0760, 72.8777)
# Returns: ('Mumbai', 'Maharashtra')
```

## Database Query Patterns

### Query by City
```python
# List all damage reports for Mumbai
table_name = "road_mumbai_damage"
items = dynamodb.scan_table(table_name)
```

### Query by Hexagon
```python
# Get specific hexagon data
hex_id = "8c2badb0c6e4bff"
item = dynamodb.get_item("road_mumbai_congestion", hex_id)
```

### Filter by Last Updated
```python
# Get recently updated hexagons (within last 24 hours)
from datetime import datetime, timedelta
cutoff = (datetime.utcnow() - timedelta(days=1)).isoformat()
# Use scan with filter expression
```

## Migration Notes

If you have existing date-based tables, you'll need to:

1. **Decide on migration strategy:**
   - Option A: Keep old tables and start fresh with new structure
   - Option B: Migrate data from date-based to city-based tables

2. **For new deployments:**
   - No migration needed
   - Set `ENABLE_CITY_DETECTION=true` in `.env`
   - Provide geocoding API key

3. **Table cleanup:**
   - Old date-based tables won't be used
   - Can be archived or deleted after verifying new system

## Environment Variables

Create a `.env` file based on `.env.example`:

```bash
cp .env.example .env
# Edit .env with your API keys and configuration
```

Key variables:
- `GEOCODING_PROVIDER`: Choose provider (opencage/nominatim/google)
- `GEOCODING_API_KEY`: Your API key
- `ENABLE_CITY_DETECTION`: Enable city-based table naming
- `H3_RESOLUTION_CONGESTION`: 12 for ~10m radius
- `H3_RESOLUTION_DAMAGE`: 10 for ~50m radius
- `DEFAULT_CITY`: Fallback city name if detection fails

## Benefits of New Architecture

1. **Single source of truth:** One table per city per metric type
2. **Efficient queries:** Query by city without scanning multiple date tables
3. **Automatic aggregation:** Hexagon-based averaging happens automatically
4. **Scalable:** Works for multiple cities simultaneously
5. **Frontend-friendly:** Easy to query for specific cities/regions
6. **Detailed metrics:** Stores both aggregated and detailed vehicle composition
