#!/bin/bash
set -euo pipefail

export PATH="/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin"
REPO_DIR="/Users/lokeshwarab/Desktop/yt_shorts_engine"
cd "$REPO_DIR"

mkdir -p output
LOG_FILE="$REPO_DIR/output/local_engineered.log"

{
  echo "=========================================="
  echo "[$(date '+%Y-%m-%d %H:%M:%S %Z')] Starting local Engineered Truth slot (MLX cloned voice)"

  if [ ! -f "$REPO_DIR/.env" ]; then
    echo "[Error] Missing .env in $REPO_DIR"
    exit 1
  fi

  if [ ! -f "$REPO_DIR/voiceovers/my_voice_ref.wav" ]; then
    echo "[Error] Missing voiceovers/my_voice_ref.wav"
    exit 1
  fi

  set -a
  # shellcheck disable=SC1091
  source "$REPO_DIR/.env"
  set +a

  FORCE_CHANNEL=engineered "$REPO_DIR/.venv/bin/python" "$REPO_DIR/run_cloud_slot.py"
  echo "[$(date '+%Y-%m-%d %H:%M:%S %Z')] Completed local Engineered Truth slot."
} >> "$LOG_FILE" 2>&1
