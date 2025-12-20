#!/bin/bash
# Quick test script for main.py

echo "=========================================="
echo "Testing main.py pipeline"
echo "=========================================="

# Check environment
if [ ! -f ".env" ]; then
    echo "❌ Error: .env file not found"
    exit 1
fi

# Check models
MODEL1=$(grep VEHICLE_MODEL_PATH .env | cut -d'=' -f2)
MODEL2=$(grep DAMAGE_MODEL_PATH .env | cut -d'=' -f2)

if [ ! -f "$MODEL1" ]; then
    echo "❌ Error: Vehicle model not found at $MODEL1"
    exit 1
fi

if [ ! -f "$MODEL2" ]; then
    echo "❌ Error: Damage model not found at $MODEL2"
    exit 1
fi

echo "✓ Environment configured"
echo "✓ Model files found"
echo ""

# Check S3 connectivity
echo "Checking S3 connectivity..."
python -c "
import sys
sys.path.insert(0, 'src')
from config import AWSConfig
from data import S3Manager

aws_config = AWSConfig.from_environment()
s3 = S3Manager(aws_config)
dates = s3.list_dates()

if dates:
    print(f'✓ S3 connected - Found {len(dates)} dates to process')
    print(f'  Dates: {dates}')
else:
    print('⚠️  No dates found in S3')
    sys.exit(1)
"

if [ $? -ne 0 ]; then
    echo "❌ S3 connection test failed"
    exit 1
fi

echo ""
echo "=========================================="
echo "Running main.py..."
echo "=========================================="
echo ""

# Run main pipeline
python src/main.py

EXIT_CODE=$?

echo ""
echo "=========================================="
if [ $EXIT_CODE -eq 0 ]; then
    echo "✅ Pipeline completed successfully!"
    echo ""
    echo "Check outputs:"
    echo "  1. Local JSON: temp/*/output/*.json"
    echo "  2. S3 events: s3://rdcm.s3/events/"
    echo "  3. DynamoDB tables:"
    python -c "
import boto3
import os
from dotenv import load_dotenv
load_dotenv()
dynamodb = boto3.client('dynamodb', region_name=os.getenv('AWS_REGION'))
tables = dynamodb.list_tables()['TableNames']
[print(f'     - {t}') for t in tables if t.startswith('road_')]
    "
else
    echo "❌ Pipeline failed with exit code $EXIT_CODE"
    echo ""
    echo "Check logs in temp/ directory"
fi
echo "=========================================="

exit $EXIT_CODE
