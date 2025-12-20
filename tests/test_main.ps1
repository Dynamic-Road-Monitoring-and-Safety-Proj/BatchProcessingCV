# Quick Test & Run main.py
# Windows PowerShell version

Write-Host "==========================================" -ForegroundColor Cyan
Write-Host "Testing main.py pipeline" -ForegroundColor Cyan
Write-Host "==========================================" -ForegroundColor Cyan

# Check environment
if (-not (Test-Path ".env")) {
    Write-Host "❌ Error: .env file not found" -ForegroundColor Red
    exit 1
}

# Check models
$env_content = Get-Content .env
$model1 = ($env_content | Select-String "VEHICLE_MODEL_PATH=(.+)").Matches.Groups[1].Value
$model2 = ($env_content | Select-String "DAMAGE_MODEL_PATH=(.+)").Matches.Groups[1].Value

if (-not (Test-Path $model1)) {
    Write-Host "❌ Error: Vehicle model not found at $model1" -ForegroundColor Red
    exit 1
}

if (-not (Test-Path $model2)) {
    Write-Host "❌ Error: Damage model not found at $model2" -ForegroundColor Red
    exit 1
}

Write-Host "✓ Environment configured" -ForegroundColor Green
Write-Host "✓ Model files found" -ForegroundColor Green
Write-Host ""

# Check S3 connectivity
Write-Host "Checking S3 connectivity..." -ForegroundColor Yellow
python -c @"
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
"@

if ($LASTEXITCODE -ne 0) {
    Write-Host "❌ S3 connection test failed" -ForegroundColor Red
    exit 1
}

Write-Host ""
Write-Host "==========================================" -ForegroundColor Cyan
Write-Host "Running main.py..." -ForegroundColor Cyan
Write-Host "==========================================" -ForegroundColor Cyan
Write-Host ""

# Run main pipeline
python src/main.py

$exit_code = $LASTEXITCODE

Write-Host ""
Write-Host "==========================================" -ForegroundColor Cyan
if ($exit_code -eq 0) {
    Write-Host "✅ Pipeline completed successfully!" -ForegroundColor Green
    Write-Host ""
    Write-Host "Check outputs:" -ForegroundColor Yellow
    Write-Host "  1. Local JSON: temp/*/output/*.json"
    Write-Host "  2. S3 events: s3://rdcm.s3/events/"
    Write-Host "  3. DynamoDB tables:"
    python -c @"
import boto3
import os
from dotenv import load_dotenv
load_dotenv()
dynamodb = boto3.client('dynamodb', region_name=os.getenv('AWS_REGION'))
tables = dynamodb.list_tables()['TableNames']
[print(f'     - {t}') for t in tables if t.startswith('road_')]
"@
} else {
    Write-Host "❌ Pipeline failed with exit code $exit_code" -ForegroundColor Red
    Write-Host ""
    Write-Host "Check logs in temp/ directory"
}
Write-Host "==========================================" -ForegroundColor Cyan

exit $exit_code
