#!/bin/bash
# Quick start script for AWS EC2 batch processing

set -e

echo "=========================================="
echo "AWS EC2 Batch Processing Setup"
echo "=========================================="

# Check for required environment variables
if [ -z "$S3_BUCKET_NAME" ]; then
    echo "Error: S3_BUCKET_NAME environment variable is required"
    exit 1
fi

# Create virtual environment
echo "Creating virtual environment..."
python3 -m venv venv
source venv/bin/activate

# Upgrade pip
echo "Upgrading pip..."
pip install --upgrade pip

# Install dependencies
echo "Installing dependencies..."
pip install -r requirements.txt

# Check GPU availability
echo "Checking GPU availability..."
python3 -c "import torch; print('GPU available:', torch.cuda.is_available())"

# Download models if not present
echo "Checking for model files..."
python3 download_models.py

# Create necessary directories
echo "Creating directories..."
mkdir -p /tmp/batch_processing
mkdir -p /tmp/inference_workdir

# Run the pipeline
echo "=========================================="
echo "Starting batch processing pipeline..."
echo "S3 Bucket: $S3_BUCKET_NAME"
echo "=========================================="

python3 src/main.py

echo "=========================================="
echo "Batch processing complete!"
echo "=========================================="
