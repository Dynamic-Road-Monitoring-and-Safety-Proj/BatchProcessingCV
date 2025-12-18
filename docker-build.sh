# Build and Deploy Script for Docker

set -e

echo "Building Docker image..."
docker build -t rdcm-batch-processing:latest .

echo "Tagging image..."
docker tag rdcm-batch-processing:latest rdcm-batch-processing:$(date +%Y%m%d)

echo "Build complete!"
echo ""
echo "To run locally with GPU:"
echo "docker run --gpus all -e S3_BUCKET_NAME=your-bucket rdcm-batch-processing:latest"
echo ""
echo "To push to ECR:"
echo "aws ecr get-login-password --region us-east-1 | docker login --username AWS --password-stdin YOUR_ECR_REPO"
echo "docker tag rdcm-batch-processing:latest YOUR_ECR_REPO/rdcm-batch-processing:latest"
echo "docker push YOUR_ECR_REPO/rdcm-batch-processing:latest"
