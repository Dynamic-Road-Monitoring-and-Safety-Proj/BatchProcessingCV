# Setup Guide: City-Based DynamoDB Architecture

## Prerequisites
- AWS account with DynamoDB and S3 access
- Python 3.8+
- Geocoding API key (recommended: OpenCage)

## Step-by-Step Setup

### 1. Get Geocoding API Key

#### Option A: OpenCage (Recommended)
1. Go to https://opencagedata.com/
2. Click "Sign Up" (it's free!)
3. Verify your email
4. Go to "API Keys" section
5. Copy your API key
6. **Free tier:** 2,500 requests/day

#### Option B: Use Nominatim (No key needed)
- No signup required
- Rate limited to 1 request/second
- Free forever

#### Option C: Google Maps
1. Go to https://cloud.google.com/maps-platform
2. Enable "Geocoding API"
3. Create API key
4. **Note:** Requires billing account

### 2. Configure Environment

```bash
# Copy example file
cp .env.example .env

# Edit .env file
nano .env
```

**Minimum required configuration:**
```bash
# Geocoding (choose one provider)
GEOCODING_PROVIDER=opencage
GEOCODING_API_KEY=YOUR_OPENCAGE_KEY_HERE
ENABLE_CITY_DETECTION=true
DEFAULT_CITY=unknown

# H3 Resolutions (don't change unless you know what you're doing)
H3_RESOLUTION_CONGESTION=12
H3_RESOLUTION_DAMAGE=10

# AWS (your existing credentials)
AWS_ACCESS_KEY_ID=your_key
AWS_SECRET_ACCESS_KEY=your_secret
AWS_REGION=ap-south-1
S3_BUCKET_NAME=your-bucket-name
DYNAMODB_TABLE_PREFIX=road_

# Processing
USE_GPU=true
BATCH_SIZE=8
```

### 3. Install Dependencies

```bash
# Install Python packages
pip install -r requirements.txt

# Additional packages for geocoding
pip install requests
```

### 4. Test City Detection

Create a test script `test_city_detection.py`:

```python
from src.processing.city_location_utils import CityLocationUtils
from src.config.processing_config import ProcessingConfig

# Load config
config = ProcessingConfig.from_environment()

# Initialize city utils
city_utils = CityLocationUtils(
    api_key=config.geocoding_api_key,
    provider=config.geocoding_provider
)

# Test with some Indian cities
test_coords = [
    (19.0760, 72.8777, "Mumbai"),
    (28.7041, 77.1025, "Delhi"),
    (12.9716, 77.5946, "Bangalore"),
    (22.5726, 88.3639, "Kolkata"),
]

print("Testing city detection...\n")
for lat, lon, expected in test_coords:
    city, state = city_utils.get_city_and_state(lat, lon)
    sanitized = city_utils.get_sanitized_city_name(city)
    
    print(f"Coordinates: ({lat}, {lon})")
    print(f"  Expected: {expected}")
    print(f"  Detected: {city}, {state}")
    print(f"  Table name: road_{sanitized}_damage")
    print()
```

Run the test:
```bash
python test_city_detection.py
```

Expected output:
```
Testing city detection...

Coordinates: (19.076, 72.8777)
  Expected: Mumbai
  Detected: Mumbai, Maharashtra
  Table name: road_mumbai_damage

Coordinates: (28.7041, 77.1025)
  Expected: Delhi
  Detected: New Delhi, Delhi
  Table name: road_new_delhi_damage
...
```

### 5. Test Table Creation

Create `test_table_creation.py`:

```python
from src.config import AWSConfig, ProcessingConfig
from src.database import DynamoDBManager, MetricsAggregator

# Initialize
aws_config = AWSConfig.from_environment()
proc_config = ProcessingConfig.from_environment()
aggregator = MetricsAggregator(proc_config)
db = DynamoDBManager(aws_config, aggregator)

# Test table names
test_city = "mumbai"
damage_table = proc_config.get_damage_table_name(test_city)
congestion_table = proc_config.get_congestion_table_name(test_city)

print(f"Creating tables for city: {test_city}")
print(f"  Damage table: {damage_table}")
print(f"  Congestion table: {congestion_table}")

# Create tables
success1 = db.create_table_if_not_exists(damage_table, 'damage')
success2 = db.create_table_if_not_exists(congestion_table, 'congestion')

if success1 and success2:
    print("\n✅ Tables created successfully!")
else:
    print("\n❌ Table creation failed. Check AWS credentials and permissions.")
```

Run:
```bash
python test_table_creation.py
```

### 6. Verify in AWS Console

1. Go to AWS DynamoDB Console
2. Navigate to "Tables"
3. Look for:
   - `road_mumbai_damage`
   - `road_mumbai_congestion`

Click on a table and check:
- **Partition key:** `hex_id` (String)
- **Billing mode:** Pay per request
- **Status:** Active

### 7. Process Test Video

If you have a test video:

```bash
# Process a single date
python -m src.main

# Or run with specific configuration
python -m src.main --date 25-12-2025
```

Watch for logs indicating:
```
Detected location: Mumbai, Maharashtra
Creating/verifying damage table: road_mumbai_damage (H3-10)
Creating/verifying congestion table: road_mumbai_congestion (H3-12)
```

### 8. Verify Data in DynamoDB

```bash
# List tables
aws dynamodb list-tables --region ap-south-1

# Get sample item
aws dynamodb scan \
  --table-name road_mumbai_damage \
  --max-items 1 \
  --region ap-south-1
```

Check for fields:
- ✅ `hex_id`
- ✅ `location.city`
- ✅ `location.state`
- ✅ `event_count`
- ✅ `last_updated`
- ✅ `vehicle_detailed` (in congestion table)

### 9. Deploy to EC2

#### Update EC2 Environment
```bash
# SSH into EC2
ssh -i your-key.pem ec2-user@your-instance

# Navigate to project
cd /path/to/BatchProcessingCV

# Pull latest code
git pull origin main

# Update environment variables
nano .env
# Add your GEOCODING_API_KEY

# Restart service (if using systemd)
sudo systemctl restart batch-processing
```

#### Update Docker (if using Docker)
```bash
# Rebuild image
docker build -t batch-processing:latest .

# Run with new environment
docker run -d \
  --env-file .env \
  --name batch-processing \
  batch-processing:latest
```

### 10. Monitor and Verify

#### Check Logs
```bash
# Local
tail -f /tmp/batch_processing.log

# EC2
sudo journalctl -u batch-processing -f
```

Look for:
- City detection success messages
- Table creation confirmations
- No geocoding API errors

#### Monitor API Usage

**OpenCage Dashboard:**
1. Go to https://opencagedata.com/dashboard
2. Check "API Calls Today"
3. Ensure you're within 2,500/day limit

**Set up alerts:**
- Get email when 80% of daily limit is reached
- OpenCage provides this in dashboard settings

## Common Issues and Solutions

### Issue: City detection returns None

**Causes:**
- Invalid API key
- Rate limit exceeded
- Invalid coordinates (0.0, 0.0)

**Solutions:**
```bash
# Test API key
curl "https://api.opencagedata.com/geocode/v1/json?q=19.0760,72.8777&key=YOUR_KEY"

# Check rate limit
# OpenCage: https://opencagedata.com/dashboard

# Verify coordinates in CSV files
python -c "
import csv
with open('path/to/csv.csv') as f:
    reader = csv.DictReader(f)
    for row in reader:
        print(f'Lat: {row[\"latitude\"]}, Lon: {row[\"longitude\"]}')
        break
"
```

### Issue: Tables not created

**Causes:**
- Missing DynamoDB permissions
- Invalid AWS credentials
- Table already exists with different schema

**Solutions:**
```bash
# Test AWS credentials
aws sts get-caller-identity

# Test DynamoDB access
aws dynamodb list-tables --region ap-south-1

# Check IAM permissions (need):
# - dynamodb:CreateTable
# - dynamodb:DescribeTable
# - dynamodb:PutItem
# - dynamodb:GetItem
# - dynamodb:UpdateItem
```

### Issue: ImportError for city_location_utils

**Cause:** Module not in Python path

**Solution:**
```bash
# Ensure you're running from project root
cd /path/to/BatchProcessingCV

# Run as module
python -m src.main

# Or add to PYTHONPATH
export PYTHONPATH="${PYTHONPATH}:/path/to/BatchProcessingCV"
```

### Issue: vehicle_detailed field empty

**Cause:** No vehicles detected in video

**Solution:** This is normal if video has no traffic. Check logs for:
```
Total detections: {'car': 0, 'truck': 0, ...}
```

### Issue: Same city name for different cities

**Example:** "Delhi" vs "New Delhi"

**Solution:** 
The system sanitizes names, so both become `new_delhi`. This is intentional for grouping nearby areas.

To override:
```python
# In city_location_utils.py, add custom mapping
CITY_ALIASES = {
    'new delhi': 'delhi',
    'navi mumbai': 'mumbai',
    # Add more as needed
}
```

## Performance Optimization

### Reduce API Calls
The system already caches results, but you can:

1. **Pre-populate city cache** for known routes:
```python
# Cache warming script
common_routes = [
    (19.0760, 72.8777),  # Mumbai
    (28.7041, 77.1025),  # Delhi
    # Add your common routes
]

for lat, lon in common_routes:
    city_utils.get_city_and_state(lat, lon)
```

2. **Use Nominatim for development** (free, no limit):
```bash
GEOCODING_PROVIDER=nominatim
```

3. **Batch process videos** from same route (share city detection)

### H3 Resolution Tuning

If you want different hexagon sizes:

```bash
# Smaller congestion hexagons (more precise, more data)
H3_RESOLUTION_CONGESTION=13  # ~5m radius

# Larger damage hexagons (broader assessment, less data)
H3_RESOLUTION_DAMAGE=9  # ~100m radius
```

**Trade-off:** Higher resolution = more hexagons = more DynamoDB items

## Production Checklist

Before going live:

- [ ] API key configured and tested
- [ ] AWS credentials valid with correct permissions
- [ ] Tables created in DynamoDB
- [ ] Test video processed successfully
- [ ] City detection working for your region
- [ ] Logs show no errors
- [ ] Monitor API usage (set up alerts)
- [ ] Backup strategy for DynamoDB tables
- [ ] CloudWatch alarms configured
- [ ] Error handling tested (what if API fails?)
- [ ] Fallback city configured (`DEFAULT_CITY=unknown`)

## Next Steps

1. **Process historical data** (if needed)
2. **Set up frontend** to query city-based tables
3. **Create dashboards** in CloudWatch
4. **Implement alerting** for damaged roads
5. **Optimize costs** by monitoring DynamoDB usage

## Support

- **Documentation:** See `CHANGES_SUMMARY.md` and `CITY_BASED_DYNAMODB_ARCHITECTURE.md`
- **Quick reference:** See `QUICK_REFERENCE.md`
- **API docs:** 
  - OpenCage: https://opencagedata.com/api
  - Nominatim: https://nominatim.org/release-docs/latest/api/Overview/
  - H3: https://h3geo.org/docs/

## Success Indicators

You'll know it's working when:

1. ✅ Tables named `road_{city}_damage` appear in DynamoDB
2. ✅ Logs show: "Detected location: {City}, {State}"
3. ✅ Hexagon IDs different for damage vs congestion
4. ✅ `vehicle_detailed` populated in congestion records
5. ✅ `event_count` increments for repeat videos
6. ✅ No geocoding API errors in logs

Happy processing! 🚗📊
