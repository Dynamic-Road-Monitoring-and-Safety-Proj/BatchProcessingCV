#!/bin/bash
# Runs once at boot on batchAMIF (via patrol-batch.service): update the code, run the
# pipeline, then power off so the GPU instance never keeps running.
#
# Maintenance: create ~/NO_AUTORUN before starting the instance to skip the run and
# the shutdown (delete it again afterwards).

APP_DIR="${APP_DIR:-/home/ec2-user/ml-job/BatchProcessingCV}"
# Python 3.12 venv on top of the image PyTorch (/opt/pytorch); rfdetr needs Python >= 3.10.
# The older Python 3.9 env (ml-job/venv) is kept as a fallback.
VENV="${VENV:-/home/ec2-user/ml-job/venv312}"
LOG=/home/ec2-user/batch_runs.log

if [ -f /home/ec2-user/NO_AUTORUN ]; then
  echo "$(date -u +%FT%TZ) NO_AUTORUN present: skipping run and shutdown" >> "$LOG"
  exit 0
fi

# Whatever happens below (errors included), power off at the end.
trap 'sync; sudo shutdown -h now' EXIT

{
  echo "===== $(date -u +%FT%TZ) batch run start ====="
  cd "$APP_DIR" || exit 1
  git pull --ff-only origin main || echo "git pull failed; running the code already on disk"
  git stash list | head -1   # earlier local edits stay in the stash, never discarded
  source "$VENV/bin/activate"
  # ffmpeg from the imageio-ffmpeg wheel (Amazon Linux has no ffmpeg package)
  export PATH="$HOME/.local/bin:$PATH"
  python download_models.py || echo "model download check failed"
  # Hard limit so a stuck run can never keep the GPU instance alive
  timeout 3h python src/main.py
  echo "===== $(date -u +%FT%TZ) batch run end (exit $?) ====="
} >> "$LOG" 2>&1
