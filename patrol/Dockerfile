# AI Patrol ingest job: a scheduled ECS Fargate task (linux/arm64).
# Build from BatchProcessingCV/ with the patrol/ folder as context:
#   docker build --platform linux/arm64 -f patrol/Dockerfile -t patrol patrol/
FROM python:3.12-slim-bookworm

# ffprobe (part of ffmpeg) checks that uploaded clips decode
RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt /app/patrol/requirements.txt
# awslambdaric lets the same image serve the dashboard API as a Lambda (patrol.api.handler.handler);
# installed here only, so local macOS dev setups never need to build it
RUN pip install --no-cache-dir -r /app/patrol/requirements.txt awslambdaric==4.1.0
COPY . /app/patrol

RUN useradd --system --create-home --uid 10001 patrol
USER patrol
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
ENTRYPOINT ["python", "-m", "patrol.run"]
