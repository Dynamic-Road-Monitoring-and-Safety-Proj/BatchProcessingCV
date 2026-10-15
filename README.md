# AWS EC2 Batch Processing Pipeline

A modular Python application for GPU-accelerated batch processing of video and sensor data from S3, with automated inference, metrics calculation, and **city-based DynamoDB storage** with hexagon-level aggregation.

Part of the [SadakVision](https://sadakvision.com) road-safety platform ([Dynamic-Road-Monitoring-and-Safety-Proj](https://github.com/Dynamic-Road-Monitoring-and-Safety-Proj) org). This is the CV/metrics backbone: it ingests the raw video and sensor uploads produced by SadakVision's Android apps ([`Sensors_prod`](https://github.com/Dynamic-Road-Monitoring-and-Safety-Proj/Sensors_prod), [`RS-TM`](https://github.com/Dynamic-Road-Monitoring-and-Safety-Proj/RS-TM)) and turns them into the road-damage, congestion, and driver-behavior metrics rendered on the [`web_v2`](https://github.com/Dynamic-Road-Monitoring-and-Safety-Proj/web_v2) dashboard.

## 🆕 Recent Updates (December 2025)

### City-Based DynamoDB Architecture
The system now uses **city-based single tables** instead of date-based tables:
- **Automatic city detection** from GPS coordinates using geocoding APIs
- **Different H3 hexagon resolutions**: 10m for congestion, 50m for road damage
- **Detailed vehicle composition**: Stores both percentages and raw CV output
- **Optimized for frontend queries**: One table per city per metric type

📖 **See detailed documentation:**
- [Setup Guide](SETUP_GUIDE.md) - Step-by-step configuration
- [Changes Summary](CHANGES_SUMMARY.md) - Complete change log
- [Architecture Guide](Documentations/CITY_BASED_DYNAMODB_ARCHITECTURE.md) - Full technical details
- [Quick Reference](QUICK_REFERENCE.md) - Cheat sheet

## Architecture

```
src/
├── main.py                    # Entry point and orchestration
├── config/
│   ├── aws_config.py          # AWS credentials and client configuration
│   └── processing_config.py   # Processing parameters and thresholds
├── data/
│   ├── s3_manager.py          # S3 operations (upload/download/list)
│   ├── tracker.py             # Progress tracking with S3 JSON files
│   └── local_storage.py       # EC2 temporary file management
├── processing/
│   ├── video_processor.py     # Frame extraction and preprocessing
│   ├── metrics_calculator.py  # Vehicle and damage metrics calculation
│   ├── sensor_analyzer.py     # CSV sensor data analysis
│   └── location_utils.py      # H3 hexagonal tiling and geocoding
├── database/
│   ├── dynamodb_manager.py    # DynamoDB CRUD operations
│   ├── aggregator.py          # Weighted metric aggregation
│   └── schema.py              # Table schemas and item templates
├── models/
│   ├── detection_model.py     # Vehicle/damage detection (GPU-accelerated)
│   └── prophet_model.py       # Time-series classification with Prophet
└── utils/
    ├── logger.py              # Structured logging
    └── retry.py               # Retry decorators with exponential backoff
```

## Features

### 1. **S3 Data Discovery & Download**
- Scans S3 bucket for dates with both video and CSV files
- Identifies all unique device IDs per date
- Downloads sensor CSV files (timestamp, lat, lon, velocity, accelerometer, gyroscope)
- Downloads video files with retry logic and error handling

### 2. **Video Processing**
- GPU-accelerated frame extraction and processing
- Vehicle detection (car, bike, truck, bus) using deep learning
- Per-frame metrics calculation:
  - `total_vehicle_count`: Sum of all detected vehicles
  - `vehicle_coverage`: Percentage of frame covered by vehicles
  - `road_damage_area`: Percentage showing road damage/potholes

### 3. **Sensor Data Analysis**
- CSV parsing and validation
- Calculates derived metrics:
  - **Roughness Index**: sqrt(sum of squared acceleration deltas) / samples
  - **Spike Index**: Ratio of acceleration spikes > 2σ
  - **Vertical Displacement**: Double integration of vertical acceleration
  - **Jerk Magnitude**: Average rate of change of acceleration
  - **Ride Comfort Score**: Weighted combination (0-100 scale)

### 4. **Location Processing**
- Converts lat/lon to H3 hexagon IDs (resolution 9 ≈ 100m tiles)
- Reverse geocoding using Google Maps API for road names
- H3-based spatial indexing for efficient querying

### 5. **DynamoDB Integration**

#### Damage Metrics Table (`road_damage_YYYYMMDD`)
- **Partition Key**: `hex_id` (H3 hexagon ID)
- **Metrics**: Sensor averages, roughness index, spike index, vertical displacement, jerk magnitude, ride comfort score, road damage area
- **Classification**: Prophet time-series analysis ("severe", "moderate", "good")
- **Aggregation**: Weighted average (existing: 30%, new: 70%)
- **History**: Last 5 videos per hexagon

#### Congestion Metrics Table (`road_congestion_YYYYMMDD`)
- **Partition Key**: `hex_id`
- **Metrics**: Velocity average, vehicle count, vehicle composition (light/medium/heavy)
- **Features**: Road name, peak hour flag, congestion level
- **Aggregation**: Same weighted averaging logic

### 6. **Progress Tracking**
- Hierarchical JSON tracking in S3:
  - `processed_dates.json`: Completed dates
  - `{date}/processed_devices.json`: Completed devices
  - `{date}/{device_id}/processed_videos.json`: Completed videos with timestamps
- Atomic updates with thread-safe locking
- Idempotent processing (safe to rerun)

## Configuration

### Environment Variables

```bash
# AWS Configuration (Required)
export S3_BUCKET_NAME="rdcm.s3"
export AWS_REGION="ap-south-1"

# Processing Configuration
export USE_GPU="true"
export BATCH_SIZE="8"
export FRAME_SKIP="5"
export MAX_WORKERS="4"
export H3_RESOLUTION="9"

# Google Maps API (Optional)
export GOOGLE_MAPS_API_KEY="your-api-key"
export ENABLE_GEOCODING="true"

# Cleanup
export CLEANUP_ON_SUCCESS="true"
export LOCAL_TMP_BASE="/tmp/batch_processing"

# DynamoDB
export DYNAMODB_TABLE_PREFIX="road_"
```

## Model Setup

The pipeline requires two YOLO model weights stored in S3:

```bash
# Upload models to S3 (do this once)
aws s3 cp weights/best_Congestion.pt s3://rdcm.s3/weights/best_Congestion.pt
aws s3 cp weights/best_Pothole.pt s3://rdcm.s3/weights/best_Pothole.pt

# Download models locally before running pipeline
python download_models.py
```

The `download_models.py` script will:
- Check if models exist locally (paths from .env)
- Download from `s3://rdcm.s3/weights/` if needed
- Verify file sizes and integrity

**Environment variables for model paths:**
```bash
export VEHICLE_MODEL_PATH="weights/best_Congestion.pt"  # Local path
export DAMAGE_MODEL_PATH="weights/best_Pothole.pt"      # Local path
```

## Installation

### Local Installation

```bash
# Create virtual environment
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Run the pipeline
python src/main.py
```

### Docker Deployment

```bash
# Build the Docker image
docker build -t batch-processing:latest .

# Run with GPU support
docker run --gpus all \
  -e S3_BUCKET_NAME="your-bucket" \
  -e GOOGLE_MAPS_API_KEY="your-key" \
  batch-processing:latest
```

### AWS EC2 Batch Deployment

1. **Create IAM Role** with permissions:
   - S3: `s3:GetObject`, `s3:PutObject`, `s3:ListBucket`
   - DynamoDB: `dynamodb:CreateTable`, `dynamodb:PutItem`, `dynamodb:GetItem`, `dynamodb:UpdateItem`

2. **Launch GPU EC2 Instance** (e.g., g4dn.xlarge)

3. **Install Docker and NVIDIA Container Toolkit**

4. **Deploy** using AWS Batch or ECS

## Usage

### Basic Usage

```python
from src.main import BatchProcessor

# Initialize processor
processor = BatchProcessor()

# Run full pipeline
success = processor.run()

# Process specific date
processor.process_date("18-12-2025")

# Process specific device
processor.process_device("18-12-2025", "device_001")
```

### Custom Processing

```python
from src.config import ProcessingConfig

# Custom configuration
config = ProcessingConfig()
config.frame_skip = 10
config.batch_size = 16
config.h3_resolution = 10

# Use custom config
processor = BatchProcessor()
processor.proc_config = config
```

## Output Structure

### Events JSON (S3)
```
s3://bucket/events/year=2025/month=12/day=18/device_001_2025-12-18.json
```

### DynamoDB Tables
- `road_damage_20251218`: Damage metrics by hexagon
- `road_congestion_20251218`: Congestion metrics by hexagon

## Monitoring

- Logs written to `/tmp/batch_processing.log`
- CloudWatch integration for production deployments
- Progress tracking via S3 JSON files

## Performance

- GPU acceleration for video processing
- Batch inference for efficiency
- Parallel device processing (configurable workers)
- Frame skipping to reduce processing time
- Automatic cleanup of temporary files

## Error Handling

- Retry logic with exponential backoff
- Graceful degradation (continues on individual failures)
- Comprehensive logging at all levels
- Crash recovery via progress tracking

## License

Proprietary - AWS Backend Engineering Team

## Support

For issues or questions, contact the AWS Backend Engineering Team.