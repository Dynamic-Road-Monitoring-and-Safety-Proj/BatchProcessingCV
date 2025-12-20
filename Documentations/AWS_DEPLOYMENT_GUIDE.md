# AWS Deployment Guide - GPU EC2 with Daily Batch Processing

This guide walks you through deploying the road damage detection pipeline on AWS EC2 with GPU support and automated daily execution at midnight.

## Table of Contents
1. [Testing main.py Locally](#1-testing-mainpy-locally)
2. [AWS Infrastructure Setup](#2-aws-infrastructure-setup)
3. [EC2 GPU Instance Setup](#3-ec2-gpu-instance-setup)
4. [Deploy Application Code](#4-deploy-application-code)
5. [Schedule Daily Execution](#5-schedule-daily-execution)
6. [Verify DynamoDB Data](#6-verify-dynamodb-data)
7. [Monitoring & Troubleshooting](#7-monitoring--troubleshooting)

---

## 1. Testing main.py Locally

Before deploying, test the main pipeline locally:

```bash
# Ensure conda environment is activated
conda activate ilgc_env

# Run the main pipeline (processes all dates/devices in S3)
python src/main.py
```

**What main.py does:**
- Lists all dates in S3 bucket under `videos/` and `csv/` prefixes
- For each date, processes all devices
- For each device:
  - Downloads CSV, analyzes sensor data
  - Downloads videos, extracts frames at 4 FPS
  - Runs YOLO inference (vehicle + damage detection)
  - Merges pothole events with sensor data
  - Creates JSON output and uploads to S3
  - Updates DynamoDB tables (damage & congestion metrics)
- Uses progress tracker to avoid reprocessing

**Expected output:**
```
================================================================================
Starting Batch Processing Pipeline
S3 Bucket: rdcm.s3
GPU Enabled: True
================================================================================
Processing date: 12-11-2025
Found 1 devices for date 12-11-2025
Processing device: test_device for date: 12-11-2025
Processing video: 2025-11-12_10-37-18.mp4
Successfully processed video: 2025-11-12_10-37-18.mp4 with 2 pothole events
Uploaded metrics to DynamoDB for hex 891f1d48edfffff
...
================================================================================
Pipeline Complete
  Processed: 1
  Skipped: 0
  Failed: 0
================================================================================
```

---

## 2. AWS Infrastructure Setup

### 2.1 Verify IAM Permissions

Your IAM user needs these permissions (already set up in earlier conversation):

```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Effect": "Allow",
      "Action": [
        "s3:ListBucket",
        "s3:GetObject",
        "s3:PutObject"
      ],
      "Resource": [
        "arn:aws:s3:::rdcm.s3",
        "arn:aws:s3:::rdcm.s3/*"
      ]
    },
    {
      "Effect": "Allow",
      "Action": [
        "dynamodb:CreateTable",
        "dynamodb:DescribeTable",
        "dynamodb:GetItem",
        "dynamodb:PutItem",
        "dynamodb:UpdateItem",
        "dynamodb:Query",
        "dynamodb:Scan"
      ],
      "Resource": "arn:aws:dynamodb:eu-north-1:*:table/road_*"
    },
    {
      "Effect": "Allow",
      "Action": [
        "logs:CreateLogGroup",
        "logs:CreateLogStream",
        "logs:PutLogEvents"
      ],
      "Resource": "*"
    }
  ]
}
```

### 2.2 Create IAM Role for EC2 (Recommended)

Instead of hardcoding credentials, create an IAM role:

1. Go to IAM Console → Roles → Create role
2. Select "AWS service" → "EC2"
3. Attach policies: Custom policy with above permissions
4. Name: `EC2-RoadDamageDetection-Role`
5. This role will be attached to EC2 instance

---

## 3. EC2 GPU Instance Setup

### 3.1 Launch EC2 Instance

**Instance Configuration:**
- **Instance Type**: `g4dn.xlarge` (cheapest GPU option, ~$0.526/hour)
  - 4 vCPUs, 16 GB RAM
  - 1x NVIDIA T4 GPU (16GB VRAM)
  - Good for YOLO inference
- **AMI**: Deep Learning AMI (Ubuntu 20.04) - has CUDA/PyTorch pre-installed
  - Search: "Deep Learning AMI GPU PyTorch"
  - AMI ID varies by region (eu-north-1)
- **Storage**: 100 GB EBS (videos are large)
- **IAM Role**: Attach `EC2-RoadDamageDetection-Role`
- **Security Group**: 
  - Inbound: SSH (22) from your IP only
  - Outbound: All traffic (for S3/DynamoDB access)

**Cost Estimate:**
- Running 24/7: ~$380/month
- Running 2 hours/day (midnight processing): ~$32/month
- **Recommendation**: Use scheduled start/stop (see section 5.2)

### 3.2 Connect to Instance

```bash
# SSH into instance (replace with your key and IP)
ssh -i "your-key.pem" ubuntu@ec2-xx-xx-xx-xx.eu-north-1.compute.amazonaws.com
```

### 3.3 Setup Environment

```bash
# Update system
sudo apt update && sudo apt upgrade -y

# Verify CUDA/GPU
nvidia-smi  # Should show NVIDIA T4

# Create conda environment
conda create -n rdcm_pipeline python=3.11 -y
conda activate rdcm_pipeline

# Install system dependencies
sudo apt install -y libgl1-mesa-glx libglib2.0-0
```

---

## 4. Deploy Application Code

### 4.1 Upload Code to EC2

**Option A: Direct Upload (from local machine)**
```bash
# Zip the project (exclude unnecessary files)
tar -czf rdcm_ec2.tar.gz \
    --exclude='temp/*' \
    --exclude='*.pyc' \
    --exclude='__pycache__' \
    --exclude='.git' \
    rdcm_ec2/

# Upload to EC2
scp -i "your-key.pem" rdcm_ec2.tar.gz ubuntu@ec2-xx-xx-xx-xx:~/

# On EC2: Extract
ssh -i "your-key.pem" ubuntu@ec2-xx-xx-xx-xx
tar -xzf rdcm_ec2.tar.gz
cd rdcm_ec2
```

**Option B: Git Repository (Recommended)**
```bash
# On EC2
git clone https://github.com/your-username/rdcm_ec2.git
cd rdcm_ec2
```

### 4.2 Install Dependencies

```bash
# Activate conda environment
conda activate rdcm_pipeline

# Install requirements
pip install -r requirements.txt

# Verify PyTorch GPU support
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
# Should output: CUDA available: True
```

### 4.3 Upload Model Files to S3

Since model files are large (200MB+), store them in S3:

```bash
# On your local machine
aws s3 cp "B:/College/ILGC/COMPLETE PIPELINE/best_Congestion.pt" \
    s3://rdcm.s3/weights/best_Congestion.pt

aws s3 cp "B:/College/ILGC/COMPLETE PIPELINE/best_Pothole.pt" \
    s3://rdcm.s3/weights/best_Pothole.pt
```

### 4.4 Configure Environment on EC2

Create `.env` file on EC2 (without hardcoded credentials):

```bash
# On EC2
cat > .env << 'EOF'
# AWS Configuration (IAM role provides credentials automatically)
S3_BUCKET_NAME=rdcm.s3
AWS_REGION=eu-north-1

# Processing Configuration
USE_GPU=true
BATCH_SIZE=8
FRAME_SKIP=5
MAX_WORKERS=4
H3_RESOLUTION=9

# Detection Thresholds
CONGESTION_CONFIDENCE=0.40
POTHOLE_CONFIDENCE=0.35

# Model Paths (download from S3 on first run)
VEHICLE_MODEL_PATH=/home/ubuntu/models/best_Congestion.pt
DAMAGE_MODEL_PATH=/home/ubuntu/models/best_Pothole.pt

# Sensor Analysis
ACCELERATION_SPIKE_THRESHOLD=2.0
VELOCITY_LOW_THRESHOLD=20.0
VELOCITY_MEDIUM_THRESHOLD=40.0

# Google Maps API (leave empty to skip geocoding)
GOOGLE_MAPS_API_KEY=
ENABLE_GEOCODING=false

# Cleanup (Clean up temp files on EC2)
CLEANUP_ON_SUCCESS=true
CLEANUP_ON_FAILURE=true
LOCAL_TMP_BASE=/tmp/rdcm_processing

# DynamoDB Configuration
DYNAMODB_TABLE_PREFIX=road_
MAX_RETRY_ATTEMPTS=3

# Aggregation Weights
AGGREGATION_WEIGHT_NEW=0.7
AGGREGATION_WEIGHT_EXISTING=0.3
MAX_VIDEOS_PER_HEX=5
EOF
```

### 4.5 Download Models from S3

Create a setup script:

```bash
cat > setup_models.sh << 'EOF'
#!/bin/bash
set -e

echo "Downloading YOLO models from S3..."
mkdir -p /home/ubuntu/models

aws s3 cp s3://rdcm.s3/weights/best_Congestion.pt /home/ubuntu/models/
aws s3 cp s3://rdcm.s3/weights/best_Pothole.pt /home/ubuntu/models/

echo "✓ Models downloaded successfully"
ls -lh /home/ubuntu/models/
EOF

chmod +x setup_models.sh
./setup_models.sh
```

---

## 5. Schedule Daily Execution

### 5.1 Create Execution Script

```bash
cat > run_pipeline.sh << 'EOF'
#!/bin/bash
# Daily batch processing script

# Set paths
export HOME=/home/ubuntu
export PATH=/home/ubuntu/miniconda3/bin:$PATH
cd /home/ubuntu/rdcm_ec2

# Activate conda environment
source /home/ubuntu/miniconda3/etc/profile.d/conda.sh
conda activate rdcm_pipeline

# Log start time
echo "========================================" >> /var/log/rdcm_pipeline.log
echo "Starting pipeline at $(date)" >> /var/log/rdcm_pipeline.log

# Run main pipeline
python src/main.py >> /var/log/rdcm_pipeline.log 2>&1

# Log completion
echo "Pipeline completed at $(date)" >> /var/log/rdcm_pipeline.log
echo "========================================" >> /var/log/rdcm_pipeline.log
EOF

chmod +x run_pipeline.sh

# Create log directory
sudo touch /var/log/rdcm_pipeline.log
sudo chown ubuntu:ubuntu /var/log/rdcm_pipeline.log
```

### 5.2 Setup Cron Job (Midnight Daily)

```bash
# Open crontab editor
crontab -e

# Add this line to run at midnight UTC every day
0 0 * * * /home/ubuntu/rdcm_ec2/run_pipeline.sh

# Save and exit

# Verify cron job
crontab -l
```

**Cron Schedule Explained:**
- `0 0 * * *` = At 00:00 (midnight) every day
- To run at midnight Indian time (IST = UTC+5:30):
  - Midnight IST = 18:30 UTC previous day
  - Cron: `30 18 * * *`

### 5.3 Cost Optimization - Auto Start/Stop Instance

To run only during processing window (1-2 hours):

**Option A: AWS Lambda + EventBridge**
Create Lambda functions to start/stop EC2:

```python
# start_ec2.py (Lambda)
import boto3
ec2 = boto3.client('ec2', region_name='eu-north-1')

def lambda_handler(event, context):
    ec2.start_instances(InstanceIds=['i-xxxxxxxxx'])
    return {'statusCode': 200}

# stop_ec2.py (Lambda)
def lambda_handler(event, context):
    ec2.stop_instances(InstanceIds=['i-xxxxxxxxx'])
    return {'statusCode': 200}
```

Schedule with EventBridge:
- Start instance: 23:55 UTC daily
- Stop instance: 02:00 UTC daily (gives 2 hours processing time)

**Option B: AWS Instance Scheduler**
Use AWS Instance Scheduler solution (CloudFormation template available)

---

## 6. Verify DynamoDB Data

### 6.1 Check Tables in Console

1. Go to: https://eu-north-1.console.aws.amazon.com/dynamodbv2/home
2. Click "Tables" in left sidebar
3. Look for tables: `road_damage_YYYYMMDD` and `road_congestion_YYYYMMDD`

**If you don't see tables:**
- They're created with date suffix (e.g., `road_damage_20251219`)
- Check "Explore table items" to see data
- Verify region is set to `eu-north-1`

### 6.2 Query Table Data

```bash
# On EC2 or local machine
python -c "
import boto3
from dotenv import load_dotenv
import os

load_dotenv()
dynamodb = boto3.resource('dynamodb', region_name=os.getenv('AWS_REGION'))

# List tables
client = boto3.client('dynamodb', region_name=os.getenv('AWS_REGION'))
tables = client.list_tables()['TableNames']
print('Available tables:', tables)

# Scan a damage table (replace with actual table name)
if tables:
    table = dynamodb.Table(tables[0])
    response = table.scan(Limit=5)
    print(f'\nSample items from {tables[0]}:')
    for item in response['Items']:
        print(f\"  Hex: {item.get('hex_id')}, Updates: {item.get('event_count')}\")
"
```

### 6.3 View Metrics

In DynamoDB Console:
1. Select table (e.g., `road_damage_20251219`)
2. Click "Explore table items"
3. You'll see:
   - `hex_id`: H3 hexagon identifier
   - `event_count`: Number of updates
   - `sensor_metrics`: Accelerometer/gyroscope data
   - `derived_metrics`: Roughness, ride comfort scores
   - `road_damage_area_avg`: Average damage area
   - `last_5_videos`: Links to processed videos
   - `location`: Lat/lon coordinates

---

## 7. Monitoring & Troubleshooting

### 7.1 Check Pipeline Logs

```bash
# Real-time monitoring
tail -f /var/log/rdcm_pipeline.log

# View recent logs
tail -n 100 /var/log/rdcm_pipeline.log

# Search for errors
grep -i error /var/log/rdcm_pipeline.log
```

### 7.2 Monitor GPU Usage

```bash
# Watch GPU utilization
watch -n 1 nvidia-smi

# Check GPU memory
nvidia-smi --query-gpu=memory.used,memory.total --format=csv
```

### 7.3 CloudWatch Logs (Optional)

Install CloudWatch agent for centralized logging:

```bash
sudo apt install -y amazon-cloudwatch-agent

# Configure agent
sudo /opt/aws/amazon-cloudwatch-agent/bin/amazon-cloudwatch-agent-ctl \
    -a fetch-config \
    -m ec2 \
    -c file:/opt/aws/amazon-cloudwatch-agent/etc/config.json \
    -s
```

### 7.4 Common Issues

**Issue**: "CUDA out of memory"
- **Fix**: Reduce `BATCH_SIZE` in `.env` (try 4 or 2)

**Issue**: "No tables in DynamoDB"
- **Fix**: Check region, verify tables created with today's date suffix

**Issue**: "S3 access denied"
- **Fix**: Verify IAM role attached to EC2 instance

**Issue**: "Models not loading"
- **Fix**: Run `./setup_models.sh` to download from S3

**Issue**: "Pipeline runs but no new data"
- **Fix**: Check progress tracker - may have already processed dates
  - Delete `s3://rdcm.s3/_processing_state/` to reset

---

## Quick Start Checklist

- [ ] Test `python src/main.py` locally
- [ ] Upload model files to S3
- [ ] Launch g4dn.xlarge EC2 with Deep Learning AMI
- [ ] Attach IAM role to EC2
- [ ] SSH into instance, setup conda environment
- [ ] Clone/upload code to EC2
- [ ] Create `.env` file on EC2
- [ ] Run `./setup_models.sh` to download models
- [ ] Test pipeline: `python src/main.py`
- [ ] Create `run_pipeline.sh` script
- [ ] Setup cron job: `crontab -e` → `0 0 * * *`
- [ ] Verify DynamoDB tables in console
- [ ] (Optional) Setup auto start/stop for cost savings

---

## Cost Breakdown

**EC2 g4dn.xlarge (eu-north-1):**
- Hourly: ~$0.526
- Running 24/7: ~$380/month
- Running 2 hours/day: ~$32/month (with auto start/stop)

**Storage:**
- 100 GB EBS: ~$10/month

**DynamoDB:**
- On-demand pricing: $1.25 per million write requests
- Expected: < $5/month for typical workload

**S3:**
- Storage: $0.023 per GB/month
- Expected: ~$10-20/month depending on video volume

**Total Estimated Monthly Cost:**
- With 24/7 EC2: ~$415/month
- With auto start/stop: ~$57/month ✅ Recommended

---

## Next Steps

1. **Test locally first**: Run `python src/main.py` and verify output
2. **Deploy to EC2**: Follow sections 3-5
3. **Monitor first run**: Watch logs and DynamoDB for data
4. **Setup alerts**: Use CloudWatch for failure notifications
5. **Optimize costs**: Implement auto start/stop

For issues, check logs at `/var/log/rdcm_pipeline.log` and refer to section 7.4.
