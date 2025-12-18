# Dashboard Metrics Reference

Quick reference for all metrics available in DynamoDB for dashboard visualization.

## DynamoDB Tables

### Table 1: `road_damage_YYYYMMDD`

| Metric | Type | Description | Dashboard Use |
|--------|------|-------------|---------------|
| **hex_id** | String | H3 hexagon ID | Map visualization key |
| **location** | Object | `{lat, lon, hex_center, hex_boundary}` | Map markers, boundaries |
| **damage_severity_score** | Float (0-100) | Composite damage score | **Heatmap colors** 🔥 |
| **damage_frequency** | Float (0-100) | % of frames with damage | Gauge charts |
| **road_damage_area_avg** | Float | Average damage coverage | Area charts |
| **total_potholes** | Integer | Count of pothole detections | Bar charts |
| **total_cracks** | Integer | Count of crack detections | Bar charts |
| **pothole_events_count** | Integer | Merged sensor+video events | **Critical alerts** ⚠️ |
| **sensor_metrics** | Object | Accelerometer/gyroscope data | Ride quality charts |
| **derived_metrics** | Object | Roughness, comfort scores | Quality indicators |
| **event_count** | Integer | Number of updates (videos) | Data confidence |
| **last_updated** | DateTime | Last processed timestamp | Freshness indicator |

---

### Table 2: `road_congestion_YYYYMMDD`

| Metric | Type | Description | Dashboard Use |
|--------|------|-------------|---------------|
| **hex_id** | String | H3 hexagon ID | Map visualization key |
| **location** | Object | `{lat, lon}` | Map markers |
| **traffic_density** | Float | Vehicles per frame | **Traffic heatmap** 🚗 |
| **peak_vehicle_count** | Integer | Max vehicles in single frame | Congestion hotspots |
| **vehicle_count_avg** | Float | Average vehicles per frame | Trend analysis |
| **velocity_avg** | Float | Average speed (km/h) | Speed map overlay |
| **congestion_level** | String | `high/medium/low` | **Color coding** 🚦 |
| **vehicle_composition** | Object | `{light: %, medium: %, heavy: %}` | **Pie charts** 📊 |
| **vehicle_detailed_counts** | Object | Per-class counts (9 classes) | **Stacked bar charts** |
| **road_name** | String | Geocoded road name | Location labels |
| **peak_hour_flag** | Boolean | During rush hour? | Time-based filtering |
| **event_count** | Integer | Number of updates | Data confidence |
| **last_updated** | DateTime | Last processed timestamp | Freshness indicator |

---

## JSON Output Structure

### Event Result (`events/YYYY-MM-DD/{device_id}.json`)

```json
{
  "event_id": "test_device_2025-12-19T10:30:00",
  "device_id": "test_device",
  "timestamp": "2025-12-19T10:30:00",
  "date": "12-11-2025",
  "video_name": "2025-11-12_10-37-18.mp4",
  
  "location": {
    "lat": 30.632271,
    "lon": 76.725188,
    "hex_id": "891f1d48edfffff",
    "hex_center": [30.632, 76.725],
    "hex_boundary": [[...], ...],
    "h3_resolution": 9
  },
  
  "video_metadata": {
    "duration_seconds": 13.75,
    "total_frames": 55,
    "fps": 4.0,
    "frames_analyzed": 55
  },
  
  "aggregated_metrics": {
    "total_detections": {
      "Car": 145,
      "motorcycle": 30,
      "Bus": 12,
      "Truck": 5
    },
    "total_vehicle_count": 192,
    "total_vehicle_count_avg": 2.64,
    "peak_vehicle_count": 5,
    "traffic_density": 2.64,
    "vehicle_coverage_avg": 0.0646,
    
    "road_damage_counts": {
      "potholes": 25,
      "road_cracks": 3,
      "barricades": 0,
      "bad_road": 0
    },
    "total_damage_count": 28,
    "road_damage_area_avg": 0.0099,
    "damage_severity_score": 25.5,
    "damage_frequency": 45.0,
    "frames_with_damage": 25,
    
    "frames_processed": 55
  },
  
  "sensor_data": {
    "sensor_averages": {
      "acc_x_avg": -0.15,
      "acc_y_avg": 0.25,
      ...
    },
    "derived_metrics": {
      "roughness_index": 2.5,
      "ride_comfort_score": 65.0,
      ...
    },
    "velocity_avg": 25.5,
    "location": {"lat": 30.632, "lon": 76.725}
  },
  
  "pothole_events": [
    {
      "trigger_time": "2025-11-12 10:37:18.012",
      "video_frame": 45,
      "detections": [...],
      "dashboard_metrics": {
        "validation_score": 0.85,
        "roughness_index": 3.2,
        "severity": "High"
      }
    }
  ],
  
  "frames": [...]  // Per-frame detections
}
```

---

## Dashboard Visualization Ideas

### 1. **Map View** 🗺️

#### Traffic Heatmap
- Color hexagons by `traffic_density`
- Red (>5), Yellow (2-5), Green (<2)
- Show `road_name` on hover
- Filter by `peak_hour_flag`

#### Damage Heatmap
- Color hexagons by `damage_severity_score`
- Red (>70), Orange (40-70), Yellow (<40)
- Show `total_potholes` on hover
- Click to view `pothole_events`

#### Hexagon Boundaries
- Draw polygons using `hex_boundary`
- Visualize exact coverage area
- Overlay with road network

---

### 2. **Vehicle Composition** 🚗

#### Pie Chart (3 categories)
```javascript
{
  light: vehicle_composition.light,   // %
  medium: vehicle_composition.medium, // %
  heavy: vehicle_composition.heavy    // %
}
```

#### Bar Chart (9 classes)
```javascript
vehicle_detailed_counts = {
  "Car": 145,
  "motorcycle": 30,
  "Bus": 12,
  "Auto-Rickshaw": 8,
  "Bicycle": 15,
  ...
}
```

---

### 3. **Damage Analysis** 🚧

#### Severity Gauge
- Display `damage_severity_score` (0-100)
- Zones: Safe (0-30), Moderate (30-60), Critical (60-100)

#### Damage Frequency
- Line chart: `damage_frequency` over time
- Compare different roads/hexagons

#### Pothole Hotspots
- Table: Top hexagons by `total_potholes`
- Map: Mark hexagons with `pothole_events_count > 2`

---

### 4. **Traffic Analysis** 🚦

#### Congestion Timeline
- Line chart: `vehicle_count_avg` by hour
- Mark `peak_hour_flag` periods

#### Speed Map
- Color code by `velocity_avg`
- Green (>40 km/h), Yellow (20-40), Red (<20)
- Correlate with `congestion_level`

#### Peak Traffic
- Identify hexagons with `peak_vehicle_count > 10`
- Show during rush hours (7-10 AM, 5-8 PM)

---

### 5. **Multi-Metric Dashboard** 📊

#### Road Quality Score Card
```javascript
{
  "Damage Severity": damage_severity_score,
  "Ride Comfort": sensor_data.derived_metrics.ride_comfort_score,
  "Roughness": sensor_data.derived_metrics.roughness_index,
  "Pothole Events": pothole_events_count
}
```

#### Traffic Status Card
```javascript
{
  "Traffic Density": traffic_density,
  "Avg Speed": velocity_avg,
  "Congestion": congestion_level,
  "Heavy Vehicle %": vehicle_composition.heavy
}
```

---

### 6. **Time-Series Analysis** 📈

#### Trends Over Time
- Query multiple `YYYYMMDD` tables
- Plot metrics by date
- Identify degrading roads (increasing `damage_severity_score`)
- Spot growing congestion (increasing `traffic_density`)

---

## DynamoDB Query Examples

### Get High Damage Areas
```python
response = table.scan(
    FilterExpression='damage_severity_score > :threshold',
    ExpressionAttributeValues={':threshold': Decimal('70')}
)
```

### Get Congested Hexagons
```python
response = table.scan(
    FilterExpression='traffic_density > :density AND congestion_level = :level',
    ExpressionAttributeValues={
        ':density': Decimal('5'),
        ':level': 'high'
    }
)
```

### Get Heavy Vehicle Routes
```python
response = table.scan(
    FilterExpression='vehicle_composition.heavy > :pct',
    ExpressionAttributeValues={':pct': Decimal('30')}
)
```

### Get Pothole Event Clusters
```python
response = table.scan(
    FilterExpression='pothole_events_count >= :count',
    ExpressionAttributeValues={':count': 2}
)
```

---

## Metric Calculations

### Damage Severity Score
```python
score = min(100, (avg_damage_area * 1000) + (damage_density * 10))
```
- Higher area coverage = higher score
- More frequent damage = higher score
- Capped at 100

### Traffic Density
```python
density = total_vehicles / total_frames
```
- Vehicles per frame
- Higher = more congestion

### Damage Frequency
```python
frequency = (frames_with_damage / total_frames) * 100
```
- % of video showing damage
- 0-100%

---

## Dashboard Priority Metrics

**Most Important for User Impact**:
1. 🔥 `damage_severity_score` - Road maintenance priority
2. 🚗 `traffic_density` - Congestion identification
3. ⚠️ `pothole_events_count` - Validated damage events
4. 📊 `vehicle_composition` - Traffic pattern analysis
5. 🗺️ `hex_boundary` - Geographical visualization

Use these to create actionable insights for road authorities! 🎯
