# Local Testing (4 Stages) and Quick AWS Deployment

This file describes a simple, clear local test flow (4 stages) and a short checklist to deploy to AWS.

**Prerequisites**
- Python 3.10+ virtual environment with project `requirements.txt` installed.
- Populate your `.env` with AWS credentials, S3 bucket, and model paths.
- **Download models from S3:** Run `python download_models.py` to fetch weights from `s3://rdcm.s3/weights/`
- Place test files in S3 or locally following naming conventions:
  - Video: videos/dd-mm-yyyy/device_id/YYYY-MM-DD_HH-MM-SS.mp4
  - CSV: csv/dd-mm-yyyy/device_id/YYYY-MM-DD.csv


## 4 Local Test Stages
Run these scripts from the repo root.

- Stage 1 — S3 connectivity
  - Script: [test_s3_connection.py](test_s3_connection.py)
  - Purpose: Verify access to your S3 bucket, list dates/devices/videos/CSVs.
  - Run:

```bash
python test_s3_connection.py
```

- Stage 2 — Video processing
  - Script: [test_video_processing.py](test_video_processing.py)
  - Purpose: Load YOLO models, download a video, extract frames, run inference on a sample frame.
  - Run:

```bash
python test_video_processing.py
```

- Stage 3 — Full pipeline (video + CSV + event merger)
  - Script: [test_full_pipeline.py](test_full_pipeline.py)
  - Purpose: End-to-end processing, JSON output, event merging between video detections and CSV sensor data.
  - Run:

```bash
python test_full_pipeline.py
```

- Stage 4 — DynamoDB integration
  - Script: [test_dynamodb.py](test_dynamodb.py)
  - Purpose: Create/verify DynamoDB tables and test updates/readback.
  - Run:

```bash
python test_dynamodb.py
```


## Local DynamoDB and Local S3 Options
- DynamoDB local (Docker):

```bash
docker run -d -p 8000:8000 --name dynamodb-local amazon/dynamodb-local
```

The `test_dynamodb.py` will create tables if needed; change AWS endpoint in `.env` if pointing to local DynamoDB.

- Local S3 (optional): use LocalStack if you don't want to use real AWS S3:

```bash
docker run -d -p 4566:4566 localstack/localstack
```

Adjust `AWS_ENDPOINT_URL` in `.env` for LocalStack as needed.


## Quick AWS Deployment (concise)
1. Ensure all tests pass locally.
2. Prepare environment on EC2:
   - Upload code to EC2 (git clone or scp).
   - Ensure Python, CUDA (if GPU), and dependencies installed.
3. Upload models to S3 and set `VEHICLE_MODEL_PATH` and `DAMAGE_MODEL_PATH` in `.env` to S3 or EC2 paths.
4. Configure IAM role/user with S3 and DynamoDB permissions; put keys in `.env` or attach role to EC2.
5. Run the batch processor on EC2:

```bash
# Example: process a specific date (dd-mm-yyyy)
python src/main.py --date 12-11-2025
```

6. Monitor logs (e.g., `/tmp/batch_processing.log`) and verify outputs in S3 and DynamoDB.


## Notes & Tips
- Use real S3 for testing if you depend on exact S3 paths; LocalStack is a good alternative for offline testing.
- Match FPS between extraction and merger (`fps=4` by default).
- Ensure CSV `Time` column format: `HH:MM:SS.mmm` and `Pothole_flag` present for event merging.


That's it — run the stages in order, fix any issues the scripts report, then deploy to EC2 when comfortable.