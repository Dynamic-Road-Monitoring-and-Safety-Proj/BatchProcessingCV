# AWS EC2 Batch Processing Pipeline - System Architecture

## High-Level Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                              AWS Cloud Environment                          │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  ┌─────────────┐                                                            │
│  │   S3 Bucket │                                                            │
│  │             │                                                            │
│  │ videos/     │◄──────────────────┐                                        │
│  │ csv/        │                   │                                        │
│  │ events/     │◄──────────┐       │                                        │
│  │ processed/  │           │       │                                        │
│  └─────────────┘           │       │                                        │
│         │                  │       │                                        │
│         │                  │       │                                        │
│         ▼                  │       │                                        │
│  ┌─────────────────────────────────────────────────────────────┐            │
│  │                EC2 GPU Instance (g4dn.xlarge)               │            │
│  │                                                             │            │
│  │  ┌────────────────────────────────────────────────────────┐ │            │
│  │  │         Batch Processing Application                   │ │            │
│  │  │                                                        │ │            │
│  │  │  ┌──────────────┐    ┌──────────────┐                  │ │            │
│  │  │  │ S3 Manager   │    │ Video        │                  │ │            │
│  │  │  │              │───►│ Processor    │                  │ │           │
│  │  │  │ - Download   │    │              │                  │ │           │
│  │  │  │ - Upload     │    │ - Extract    │                  │ │           │
│  │  │  │ - List       │    │   frames     │                  │ │           │
│  │  │  └──────────────┘    │ - Preprocess │                │ │           │
│  │  │                      └──────┬───────┘                │ │           │
│  │  │                             │                         │ │           │
│  │  │                             ▼                         │ │           │
│  │  │  ┌──────────────┐    ┌──────────────┐                │ │           │
│  │  │  │ Sensor       │    │ Detection    │                │ │           │
│  │  │  │ Analyzer     │    │ Model (GPU)  │                │ │           │
│  │  │  │              │    │              │                │ │           │
│  │  │  │ - Roughness  │    │ - Vehicle    │                │ │           │
│  │  │  │ - Comfort    │    │   detection  │                │ │           │
│  │  │  │ - Jerk       │    │ - Damage     │                │ │           │
│  │  │  └──────┬───────┘    │   detection  │                │ │           │
│  │  │         │            └──────┬───────┘                │ │           │
│  │  │         │                   │                         │ │           │
│  │  │         └───────┬───────────┘                         │ │           │
│  │  │                 ▼                                     │ │           │
│  │  │         ┌──────────────┐                             │ │           │
│  │  │         │ Metrics      │                             │ │           │
│  │  │         │ Calculator   │                             │ │           │
│  │  │         │              │                             │ │           │
│  │  │         │ - Coverage   │                             │ │           │
│  │  │         │ - Count      │                             │ │           │
│  │  │         │ - Damage %   │                             │ │           │
│  │  │         └──────┬───────┘                             │ │           │
│  │  │                │                                     │ │           │
│  │  │                ▼                                     │ │           │
│  │  │         ┌──────────────┐    ┌──────────────┐        │ │           │
│  │  │         │ Location     │    │ Prophet      │        │ │           │
│  │  │         │ Utils        │    │ Model        │        │ │           │
│  │  │         │              │    │              │        │ │           │
│  │  │         │ - H3 hex     │    │ - Time-series│        │ │           │
│  │  │         │ - Geocoding  │    │   analysis   │        │ │           │
│  │  │         └──────┬───────┘    └──────┬───────┘        │ │           │
│  │  │                │                   │                 │ │           │
│  │  │                └───────┬───────────┘                 │ │           │
│  │  │                        ▼                             │ │           │
│  │  │                 ┌──────────────┐                     │ │           │
│  │  │                 │ Aggregator   │                     │ │           │
│  │  │                 │              │                     │ │           │
│  │  │                 │ - Weighted   │                     │ │           │
│  │  │                 │   averaging  │                     │ │           │
│  │  │                 └──────┬───────┘                     │ │           │
│  │  │                        │                             │ │           │
│  │  │                        ▼                             │ │           │
│  │  │                 ┌──────────────┐                     │ │───┐       │
│  │  │                 │ DynamoDB     │                     │ │   │       │
│  │  │                 │ Manager      │                     │ │   │       │
│  │  │                 │              │                     │ │   │       │
│  │  │                 │ - CRUD ops   │                     │ │   │       │
│  │  │                 └──────────────┘                     │ │   │       │
│  │  │                                                       │ │   │       │
│  │  │  ┌──────────────┐                                    │ │   │       │
│  │  │  │ Progress     │                                    │ │   │       │
│  │  │  │ Tracker      │                                    │ │   │       │
│  │  │  │              │────────────────────────────────────┼─┼───┘       │
│  │  │  │ - State mgmt │                                    │ │           │
│  │  │  └──────────────┘                                    │ │           │
│  │  │                                                       │ │           │
│  │  └───────────────────────────────────────────────────────┘ │           │
│  │                                                              │           │
│  └──────────────────────────────────────────────────────────────┘           │
│                                                  │                          │
│                                                  │                          │
│                                                  ▼                          │
│  ┌───────────────────────────────────────────────────────────────┐         │
│  │                    DynamoDB Tables                             │         │
│  │                                                                 │         │
│  │  ┌──────────────────────────┐  ┌──────────────────────────┐  │         │
│  │  │ road_damage_YYYYMMDD     │  │ road_congestion_YYYYMMDD │  │         │
│  │  │                          │  │                          │  │         │
│  │  │ PK: hex_id               │  │ PK: hex_id               │  │         │
│  │  │                          │  │                          │  │         │
│  │  │ - sensor_metrics         │  │ - velocity_avg           │  │         │
│  │  │ - derived_metrics        │  │ - vehicle_count_avg      │  │         │
│  │  │ - road_damage_area_avg   │  │ - vehicle_composition    │  │         │
│  │  │ - prophet_classification │  │ - road_name              │  │         │
│  │  │ - event_count            │  │ - peak_hour_flag         │  │         │
│  │  │ - last_5_videos          │  │ - congestion_level       │  │         │
│  │  │ - ride_comfort_score     │  │ - last_5_videos          │  │         │
│  │  └──────────────────────────┘  └──────────────────────────┘  │         │
│  └───────────────────────────────────────────────────────────────┘         │
│                                                                              │
└──────────────────────────────────────────────────────────────────────────────┘

                                      ▲
                                      │
                                      │
                            ┌─────────┴─────────┐
                            │  Google Maps API  │
                            │  (Geocoding)      │
                            └───────────────────┘
```

## Processing Flow

```
Start
  │
  ├──► List dates from S3 (both videos/ and csv/ exist)
  │
  ├──► For each date:
  │     │
  │     ├──► Check if date already processed (skip if yes)
  │     │
  │     ├──► List devices for date (in both videos/ and csv/)
  │     │
  │     ├──► For each device:
  │     │     │
  │     │     ├──► Check if device already processed (skip if yes)
  │     │     │
  │     │     ├──► Download CSV file
  │     │     │
  │     │     ├──► Analyze sensor data:
  │     │     │     ├─► Calculate roughness_index
  │     │     │     ├─► Calculate spike_index
  │     │     │     ├─► Calculate vertical_displacement
  │     │     │     ├─► Calculate jerk_magnitude
  │     │     │     └─► Calculate ride_comfort_score
  │     │     │
  │     │     ├──► List all videos for device
  │     │     │
  │     │     ├──► Filter unprocessed videos
  │     │     │
  │     │     ├──► For each unprocessed video:
  │     │     │     │
  │     │     │     ├──► Download video from S3
  │     │     │     │
  │     │     │     ├──► Extract frames (every Nth frame)
  │     │     │     │
  │     │     │     ├──► For each frame:
  │     │     │     │     ├─► Preprocess frame (resize, normalize)
  │     │     │     │     ├─► Run vehicle detection (GPU)
  │     │     │     │     ├─► Run damage detection (GPU)
  │     │     │     │     ├─► Calculate metrics:
  │     │     │     │     │    ├─► total_vehicle_count
  │     │     │     │     │    ├─► vehicle_coverage
  │     │     │     │     │    └─► road_damage_area
  │     │     │     │     └─► Store frame results
  │     │     │     │
  │     │     │     ├──► Aggregate frame metrics
  │     │     │     │
  │     │     │     ├──► Convert lat/lon to H3 hex_id
  │     │     │     │
  │     │     │     ├──► Prepare event JSON
  │     │     │     │
  │     │     │     ├──► Upload to DynamoDB:
  │     │     │     │     │
  │     │     │     │     ├─► Damage table:
  │     │     │     │     │    ├─► Get existing item (if any)
  │     │     │     │     │    ├─► Weighted averaging:
  │     │     │     │     │    │    new = 0.7 * new + 0.3 * old
  │     │     │     │     │    ├─► Update last_5_videos
  │     │     │     │     │    ├─► Increment event_count
  │     │     │     │     │    └─► Put item
  │     │     │     │     │
  │     │     │     │     └─► Congestion table:
  │     │     │     │          ├─► Reverse geocode (road name)
  │     │     │     │          ├─► Check peak hour
  │     │     │     │          ├─► Calculate congestion level
  │     │     │     │          ├─► Classify vehicle composition
  │     │     │     │          ├─► Weighted averaging
  │     │     │     │          └─► Put item
  │     │     │     │
  │     │     │     ├──► Mark video as processed
  │     │     │     │
  │     │     │     └──► Delete local video file
  │     │     │
  │     │     ├──► Create combined JSON for all videos
  │     │     │
  │     │     ├──► Upload JSON to S3 events/
  │     │     │
  │     │     ├──► Delete local JSON
  │     │     │
  │     │     ├──► Delete CSV file
  │     │     │
  │     │     └──► Mark device as processed
  │     │
  │     └──► Mark date as processed
  │
  └──► Print summary (processed/skipped/failed)
  │
End
```

## Data Structures

### Event JSON Structure

```json
{
  "event_id": "device_001_2025-12-18T10:30:00Z",
  "device_id": "device_001",
  "timestamp": "2025-12-18T10:30:00Z",
  "date": "18-12-2025",
  "lat": 40.7128,
  "lon": -74.0060,
  "hex_id": "89283082837ffff",
  "frames": [
    {
      "frame_num": 0,
      "detection": {
        "car": 5,
        "bike": 2,
        "truck": 1
      },
      "metrics": {
        "total_vehicle_count": 8,
        "vehicle_coverage": 45.2,
        "road_damage_area": 12.5
      }
    }
  ],
  "aggregated_metrics": {
    "total_vehicle_count_avg": 7.5,
    "vehicle_coverage_avg": 42.8,
    "road_damage_area_avg": 11.2
  },
  "sensor_data": {
    "sensor_averages": {
      "acc_x_avg": 0.12,
      "acc_y_avg": 0.05,
      "acc_z_avg": 9.81
    },
    "derived_metrics": {
      "roughness_index": 2.5,
      "spike_index": 0.15,
      "vertical_displacement": 0.08,
      "jerk_magnitude": 1.2,
      "ride_comfort_score": 65.5
    },
    "velocity_avg": 45.5,
    "location": {
      "lat": 40.7128,
      "lon": -74.0060
    }
  }
}
```

### DynamoDB Damage Item

```json
{
  "hex_id": "89283082837ffff",
  "sensor_metrics": {
    "acc_x_avg": 0.12,
    "acc_y_avg": 0.05,
    "acc_z_avg": 9.81,
    "gyro_x_avg": 0.01,
    "gyro_y_avg": 0.02,
    "gyro_z_avg": 0.03
  },
  "derived_metrics": {
    "roughness_index": 2.5,
    "spike_index": 0.15,
    "vertical_displacement": 0.08,
    "jerk_magnitude": 1.2,
    "ride_comfort_score": 65.5
  },
  "road_damage_area_avg": 11.2,
  "prophet_classification": "moderate",
  "event_count": 15,
  "last_5_videos": [
    "s3://bucket/events/year=2025/month=12/day=18/device_001_2025-12-18.json",
    "s3://bucket/events/year=2025/month=12/day=17/device_002_2025-12-17.json"
  ],
  "last_corporation_visit": null,
  "last_updated": "2025-12-18T10:30:00Z",
  "location": {
    "lat": 40.7128,
    "lon": -74.0060
  }
}
```

## Component Dependencies

```
main.py
  │
  ├──► config.AWSConfig
  ├──► config.ProcessingConfig
  │
  ├──► data.S3Manager ────────► config.AWSConfig
  ├──► data.ProgressTracker ──► data.S3Manager
  ├──► data.LocalStorageManager ──► config.ProcessingConfig
  │
  ├──► processing.VideoProcessor ──► config.ProcessingConfig
  ├──► processing.MetricsCalculator ──► config.ProcessingConfig
  ├──► processing.SensorAnalyzer ──► config.ProcessingConfig
  ├──► processing.LocationUtils ──► config.ProcessingConfig
  │
  ├──► models.DetectionModel ──► config.ProcessingConfig
  ├──► models.ProphetModel ──► config.ProcessingConfig
  │
  ├──► database.MetricsAggregator ──► config.ProcessingConfig
  └──► database.DynamoDBManager ──► config.AWSConfig
                                   └──► database.MetricsAggregator
```

## Scalability & Performance

### Horizontal Scaling
- Multiple EC2 instances process different dates
- S3-based progress tracking prevents conflicts
- Each instance operates independently

### Vertical Scaling
- GPU acceleration for inference (10-20x speedup)
- Batch processing of frames
- Configurable worker count

### Cost Optimization
- On-demand DynamoDB (pay per request)
- Automatic cleanup of temporary files
- Frame skipping to reduce processing time
- Spot instances for batch processing

### Fault Tolerance
- Automatic retry with exponential backoff
- Idempotent operations (safe to rerun)
- Granular progress tracking (video-level)
- Continues processing on individual failures
