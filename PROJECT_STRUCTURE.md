# AWS EC2 Batch Processing Pipeline - Project Structure

## Complete Directory Structure

```
rdcm_ec2/
├── README.md                       # Comprehensive project documentation
├── requirements.txt                # Python dependencies
├── Dockerfile                      # Multi-stage Docker build with GPU support
├── .env.template                   # Environment variable template
├── .gitignore                      # Git ignore patterns
├── run.sh                          # Quick start script (Linux/Mac)
├── run.ps1                         # Quick start script (Windows)
├── docker-build.sh                 # Docker build and deploy helper
├── batch_inference.py              # Original simple inference script
│
├── src/                            # Main application source
│   ├── __init__.py
│   ├── main.py                     # Entry point and orchestration
│   │
│   ├── config/                     # Configuration management
│   │   ├── __init__.py
│   │   ├── aws_config.py           # AWS clients, credentials, boto3 config
│   │   └── processing_config.py    # Processing parameters, thresholds
│   │
│   ├── data/                       # Data management layer
│   │   ├── __init__.py
│   │   ├── s3_manager.py           # S3 operations (CRUD, listing)
│   │   ├── tracker.py              # Progress tracking with S3 JSON
│   │   └── local_storage.py        # EC2 temp file management
│   │
│   ├── processing/                 # Core processing logic
│   │   ├── __init__.py
│   │   ├── video_processor.py      # Frame extraction, preprocessing
│   │   ├── metrics_calculator.py   # Vehicle/damage metrics
│   │   ├── sensor_analyzer.py      # CSV sensor data analysis
│   │   └── location_utils.py       # H3 hexagons, geocoding
│   │
│   ├── database/                   # Database layer
│   │   ├── __init__.py
│   │   ├── dynamodb_manager.py     # DynamoDB CRUD operations
│   │   ├── aggregator.py           # Weighted metric aggregation
│   │   └── schema.py               # Table schemas, item templates
│   │
│   ├── models/                     # ML models
│   │   ├── __init__.py
│   │   ├── detection_model.py      # Vehicle/damage detection (GPU)
│   │   └── prophet_model.py        # Time-series classification
│   │
│   └── utils/                      # Utility functions
│       ├── __init__.py
│       ├── logger.py               # Structured logging
│       └── retry.py                # Retry decorators
│
└── tests/                          # Test suite (to be implemented)
    ├── __init__.py
    ├── test_config.py
    ├── test_s3_manager.py
    ├── test_video_processor.py
    └── test_metrics_calculator.py
```

## Module Responsibilities

### 1. Configuration Layer (`src/config/`)

**aws_config.py**
- AWS service client creation (S3, DynamoDB)
- IAM role authentication
- Retry and timeout configuration
- Boto3 Config objects

**processing_config.py**
- Video processing parameters (frame skip, resolution, batch size)
- Detection thresholds (confidence, IOU)
- Sensor analysis thresholds
- H3 resolution, aggregation weights
- DynamoDB table naming
- Peak hour definitions

### 2. Data Management Layer (`src/data/`)

**s3_manager.py**
- List dates, devices, videos from S3
- Upload/download files with retry logic
- JSON operations (upload/download/parse)
- Object existence checks
- S3 URI generation

**tracker.py**
- Hierarchical progress tracking:
  - `processed_dates.json`
  - `{date}/processed_devices.json`
  - `{date}/{device_id}/processed_videos.json`
- Thread-safe state management
- Check/mark processed status
- Idempotency support

**local_storage.py**
- Temporary directory management
- File path generation
- Cleanup operations
- Disk usage monitoring
- Context managers for automatic cleanup

### 3. Processing Layer (`src/processing/`)

**video_processor.py**
- Frame extraction with OpenCV
- Frame preprocessing and resizing
- Batch frame preparation
- Video metadata extraction

**metrics_calculator.py**
- Total vehicle count calculation
- Vehicle coverage percentage
- Road damage area percentage
- Vehicle composition classification (light/medium/heavy)
- Congestion level determination
- Frame metrics aggregation

**sensor_analyzer.py**
- CSV loading and validation
- Sensor data statistics:
  - Roughness index calculation
  - Spike index calculation
  - Vertical displacement estimation
  - Jerk magnitude calculation
  - Ride comfort score (0-100)
- Time window data extraction

**location_utils.py**
- Lat/lon ↔ H3 hexagon conversion
- Hexagon boundary and neighbors
- Reverse geocoding (Google Maps API)
- Distance calculations
- H3 validation

### 4. Database Layer (`src/database/`)

**dynamodb_manager.py**
- Table creation (if not exists)
- CRUD operations with retry logic
- Batch write operations
- Table scanning
- Error handling for DynamoDB operations

**aggregator.py**
- Weighted averaging (new: 70%, existing: 30%)
- Damage metrics aggregation
- Congestion metrics aggregation
- Video history management (last 5)
- Event count tracking
- New item creation

**schema.py**
- Damage table schema definition
- Congestion table schema definition
- Item templates with default values
- Table creation parameters

### 5. Models Layer (`src/models/`)

**detection_model.py**
- GPU-accelerated vehicle detection
- Road damage detection
- Model loading (pre-trained or custom)
- Batch inference
- Prediction post-processing
- Memory management

**prophet_model.py**
- Time-series classification (severe/moderate/good)
- Trend analysis
- Anomaly detection
- Forecast generation
- Historical data preparation

### 6. Utilities Layer (`src/utils/`)

**logger.py**
- Structured logging setup
- Console and file handlers
- Log level configuration
- Logger instance management

**retry.py**
- Exponential backoff retry decorator
- S3-specific retry decorator
- DynamoDB-specific retry decorator
- Configurable retry attempts and delays

### 7. Main Orchestrator (`src/main.py`)

**BatchProcessor class**
- Component initialization
- Date/device/video processing loops
- Video frame processing pipeline
- DynamoDB upload coordination
- Progress tracking integration
- Error handling and recovery
- Cleanup orchestration

**Processing Flow:**
1. Initialize all components
2. List all dates with matching videos/CSVs
3. For each date:
   - Check if already processed (skip if yes)
   - List all devices
   - For each device:
     - Download CSV and analyze sensors
     - List unprocessed videos
     - For each video:
       - Download video
       - Extract and process frames
       - Run detection models
       - Calculate metrics
       - Upload to DynamoDB
       - Mark as processed
       - Clean up local files
     - Mark device as processed
   - Mark date as processed

## Data Flow

```
S3 Bucket
    ↓
[S3Manager] → Download videos/CSV
    ↓
[LocalStorageManager] → Temp storage
    ↓
[VideoProcessor] → Extract frames
    ↓
[DetectionModel] → Detect vehicles/damage
    ↓
[MetricsCalculator] → Calculate metrics
    ↓
[SensorAnalyzer] → Analyze CSV data
    ↓
[LocationUtils] → Convert to H3 hex
    ↓
[ProphetModel] → Classify damage
    ↓
[MetricsAggregator] → Weighted averaging
    ↓
[DynamoDBManager] → Store in DynamoDB
    ↓
[ProgressTracker] → Mark as processed
    ↓
[LocalStorageManager] → Cleanup
```

## Key Design Patterns

1. **Dependency Injection**: Components receive dependencies via constructor
2. **Context Managers**: Automatic cleanup with `with` statements
3. **Retry Pattern**: Automatic retry with exponential backoff
4. **Factory Pattern**: Configuration objects create AWS clients
5. **Template Method**: Base processing flow with customizable steps
6. **Observer Pattern**: Progress tracking observers processing state

## Scalability Considerations

- **Horizontal**: Multiple EC2 instances can process different dates in parallel
- **Vertical**: GPU acceleration for video processing
- **Batch Processing**: Frame batching for inference efficiency
- **Lazy Loading**: Models loaded only when needed
- **Streaming**: Frame-by-frame processing to limit memory usage

## Production Deployment Checklist

- [ ] Set all required environment variables
- [ ] Configure IAM roles with necessary permissions
- [ ] Set up CloudWatch logging
- [ ] Configure S3 bucket lifecycle policies
- [ ] Set DynamoDB provisioned capacity or on-demand
- [ ] Enable GPU on EC2 instance
- [ ] Set up monitoring and alerting
- [ ] Configure automatic retries for failed jobs
- [ ] Implement dead letter queue for permanent failures
- [ ] Set up VPC endpoints for S3/DynamoDB (cost savings)
