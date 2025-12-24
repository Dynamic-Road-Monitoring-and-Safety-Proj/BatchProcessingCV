# Quick Reference: City-Based Architecture

## Environment Variables (.env)
```bash
# Required
GEOCODING_PROVIDER=opencage
GEOCODING_API_KEY=your_key_here
ENABLE_CITY_DETECTION=true

# H3 Resolutions
H3_RESOLUTION_CONGESTION=12  # ~10m radius
H3_RESOLUTION_DAMAGE=10      # ~50m radius

# AWS
AWS_REGION=ap-south-1
S3_BUCKET_NAME=your-bucket
DYNAMODB_TABLE_PREFIX=road_
```

## API Providers

### OpenCage (Recommended)
- **Free Tier:** 2,500 req/day
- **Signup:** https://opencagedata.com/
- **Config:** `GEOCODING_PROVIDER=opencage`

### Nominatim (Free)
- **Free Tier:** Unlimited (1 req/sec)
- **No signup needed**
- **Config:** `GEOCODING_PROVIDER=nominatim`

### Google Maps
- **Free Tier:** $200/month credit
- **Signup:** https://cloud.google.com/maps-platform
- **Config:** `GEOCODING_PROVIDER=google`

## Table Structure

### Naming Pattern
```
road_{city}_{type}

Examples:
- road_mumbai_damage
- road_mumbai_congestion
- road_delhi_damage
- road_delhi_congestion
```

### H3 Resolutions

| Type | Resolution | Radius | Area |
|------|-----------|--------|------|
| **Damage** | 10 | ~50m | 0.015 km² |
| **Congestion** | 12 | ~10m | 0.0003 km² |

## Data Fields

### Damage Table
```json
{
  "hex_id": "8c2badb0c6e4bff",
  "sensor_metrics": {...},
  "derived_metrics": {...},
  "road_damage_area_avg": 12.5,
  "event_count": 5,
  "last_updated": "2025-12-25T10:30:00",
  "location": {
    "lat": 19.0760,
    "lon": 72.8777,
    "city": "mumbai",
    "state": "Maharashtra"
  },
  "last_5_videos": ["s3://..."]
}
```

### Congestion Table
```json
{
  "hex_id": "8c2badb0c6e4bff",
  "velocity_avg": 25.5,
  "vehicle_count_avg": 15.2,
  "vehicle_composition": {
    "light": 45.5,
    "medium": 32.0,
    "heavy": 22.5
  },
  "vehicle_detailed": {
    "car": 10,
    "truck": 5,
    "bus": 3,
    "motorcycle": 15
  },
  "peak_hour_flag": true,
  "congestion_level": "high",
  "event_count": 5,
  "last_updated": "2025-12-25T10:30:00",
  "location": {
    "lat": 19.0760,
    "lon": 72.8777,
    "city": "mumbai",
    "state": "Maharashtra"
  }
}
```

## Peak Hours  Replace this will some real logic with more data
- **Morning:** 7:00 AM - 10:00 AM
- **Evening:** 5:00 PM - 8:00 PM

## Event Count
**Number of videos** that contributed to hexagon metrics.

## Python Usage

### City Detection
```python
from src.processing.city_location_utils import CityLocationUtils

city_utils = CityLocationUtils(api_key='key', provider='opencage')
city, state = city_utils.get_city_and_state(19.0760, 72.8777)
# Returns: ('Mumbai', 'Maharashtra')
```

### Table Name
```python
from src.config.processing_config import ProcessingConfig

config = ProcessingConfig.from_environment()
damage_table = config.get_damage_table_name('mumbai')
# Returns: 'road_mumbai_damage'
```

### H3 Hexagon
```python
from src.processing.location_utils import LocationUtils

location_utils = LocationUtils(config)

# Damage hexagon (~50m)
hex_damage = location_utils.lat_lon_to_h3(
    lat, lon, 
    resolution=config.h3_resolution_damage
)

# Congestion hexagon (~10m)
hex_congestion = location_utils.lat_lon_to_h3(
    lat, lon,
    resolution=config.h3_resolution_congestion
)
```

## DynamoDB Queries

### Get Hexagon Data
```python
item = dynamodb.get_item(
    table_name='road_mumbai_damage',
    hex_id='8c2badb0c6e4bff'
)
```

### Scan City
```python
items = dynamodb.scan_table('road_mumbai_damage')
```

## Frontend Integration

### List Cities
```javascript
// Get all tables with prefix
const tables = await dynamodb.listTables();
const cities = tables
  .filter(t => t.includes('_damage'))
  .map(t => t.replace('road_', '').replace('_damage', ''));
```

### Display Hexagon on Map
```javascript
import { h3ToGeoBoundary } from 'h3-js';

const boundary = h3ToGeoBoundary(hexId);
const polygon = boundary.map(([lat, lon]) => ({ lat, lng: lon }));

// Use with Google Maps, Leaflet, etc.
```

## Monitoring

### Check Tables Created
```bash
aws dynamodb list-tables --region ap-south-1
```

### View Sample Data
```bash
aws dynamodb scan \
  --table-name road_mumbai_damage \
  --max-items 1
```

## Troubleshooting

### City Detection Fails
- Check API key is valid
- Verify GPS coordinates are not (0.0, 0.0)
- Check API rate limits
- Review logs: `/tmp/batch_processing.log`

### Tables Not Created
- Verify DynamoDB permissions
- Check AWS credentials
- Ensure `ENABLE_CITY_DETECTION=true`
- Check default city: `DEFAULT_CITY=unknown`

## Key Changes from Old System

| Before | After |
|--------|-------|
| Date-based tables | City-based tables |
| Single H3 resolution | Different per metric |
| Percentages only | Percentages + detailed |
| Manual city naming | Automatic detection |

## Documentation Files
- `CHANGES_SUMMARY.md` - Complete change log
- `Documentations/CITY_BASED_DYNAMODB_ARCHITECTURE.md` - Full guide
- `.env.example` - Configuration template
