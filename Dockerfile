# Multi-stage Docker build for GPU-enabled batch processing

# Stage 1: Base image with CUDA support
FROM nvidia/cuda:11.8.0-cudnn8-runtime-ubuntu22.04 AS base

# Set environment variables
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Install system dependencies
RUN apt-get update && apt-get install -y \
    python3.10 \
    python3-pip \
    python3-dev \
    build-essential \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    ffmpeg \
    libavcodec-dev \
    libavformat-dev \
    libswscale-dev \
    wget \
    curl \
    git \
    && rm -rf /var/lib/apt/lists/*

# Create app directory
WORKDIR /app

# Stage 2: Install Python dependencies
FROM base AS dependencies

# Copy requirements first for better caching
COPY requirements.txt .

# Upgrade pip and install Python packages
RUN pip3 install --upgrade pip setuptools wheel && \
    pip3 install -r requirements.txt

# Stage 3: Final application image
FROM dependencies AS final

# Copy application source code
COPY src/ ./src/

# Create necessary directories
RUN mkdir -p /tmp/batch_processing /tmp/inference_workdir

# Set Python path
ENV PYTHONPATH=/app/src:$PYTHONPATH

# Configure GPU support
ENV NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility

# Default environment variables (can be overridden)
ENV S3_BUCKET_NAME="" \
    AWS_REGION="ap-south-1" \
    USE_GPU="true" \
    BATCH_SIZE="8" \
    FRAME_SKIP="5" \
    MAX_WORKERS="4" \
    H3_RESOLUTION="9" \
    CLEANUP_ON_SUCCESS="true" \
    GOOGLE_MAPS_API_KEY="" \
    ENABLE_GEOCODING="true"

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD python3 -c "import torch; print('GPU available:', torch.cuda.is_available())" || exit 1

# Set entrypoint
ENTRYPOINT ["python3", "-m", "main"]

# Labels
LABEL maintainer="AWS Backend Engineering Team" \
      version="1.0.0" \
      description="GPU-enabled batch processing for ML inference pipeline"
