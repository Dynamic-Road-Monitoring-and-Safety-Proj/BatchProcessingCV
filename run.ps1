# Quick Start Script for Windows
# Run: .\run.ps1

Write-Host "==========================================" -ForegroundColor Cyan
Write-Host "AWS EC2 Batch Processing Setup" -ForegroundColor Cyan
Write-Host "==========================================" -ForegroundColor Cyan

# Check for required environment variable
if (-not $env:S3_BUCKET_NAME) {
    Write-Host "Error: S3_BUCKET_NAME environment variable is required" -ForegroundColor Red
    exit 1
}

# Create virtual environment
Write-Host "Creating virtual environment..." -ForegroundColor Yellow
python -m venv venv
.\venv\Scripts\Activate.ps1

# Upgrade pip
Write-Host "Upgrading pip..." -ForegroundColor Yellow
pip install --upgrade pip

# Install dependencies
Write-Host "Installing dependencies..." -ForegroundColor Yellow
pip install -r requirements.txt

# Check GPU availability
Write-Host "Checking GPU availability..." -ForegroundColor Yellow
python -c "import torch; print('GPU available:', torch.cuda.is_available())"
# Download models if not present
Write-Host "Checking for model files..." -ForegroundColor Cyan
python download_models.py
if ($LASTEXITCODE -ne 0) {
    Write-Host "Error: Failed to download models" -ForegroundColor Red
    exit 1
}
# Create necessary directories
Write-Host "Creating directories..." -ForegroundColor Yellow
New-Item -ItemType Directory -Force -Path "$env:TEMP\batch_processing"
New-Item -ItemType Directory -Force -Path "$env:TEMP\inference_workdir"

# Run the pipeline
Write-Host "==========================================" -ForegroundColor Cyan
Write-Host "Starting batch processing pipeline..." -ForegroundColor Cyan
Write-Host "S3 Bucket: $env:S3_BUCKET_NAME" -ForegroundColor Cyan
Write-Host "==========================================" -ForegroundColor Cyan

python src\main.py

Write-Host "==========================================" -ForegroundColor Green
Write-Host "Batch processing complete!" -ForegroundColor Green
Write-Host "==========================================" -ForegroundColor Green
