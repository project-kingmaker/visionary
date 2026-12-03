#!/usr/bin/env bash
# preprocess.sh — Preprocess video clips for LTX-2 MLX training
# Encodes images into VAE latents and prompts into text embeddings
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

LTX_DIR="$PROJECT_ROOT/ltx-2-mlx"
DATA_DIR="$PROJECT_ROOT/data"
MODEL_PATH="$HOME/.cache/huggingface/hub/models--dgrauet--ltx-2.3-mlx-q4/snapshots/latest"

echo "============================================"
echo " LTX-2 MLX Preprocessing"
echo "============================================"

cd "$LTX_DIR"

# Check model exists
if [ ! -d "$MODEL_PATH" ]; then
  echo "[ERROR] Model not found at: $MODEL_PATH"
  echo "Run: scripts/setup.sh first (downloads the base model)"
  exit 1
fi

# Verify key model files exist
for f in transformer-distilled.safetensors vae_encoder.safetensors vae_decoder.safetensors; do
  if [ ! -f "$MODEL_PATH/$f" ]; then
    echo "[ERROR] Missing model file: $MODEL_PATH/$f"
    echo "Run: scripts/setup.sh first"
    exit 1
  fi
done
echo "[OK] Model files verified"

# Check video clips exist
VIDEO_COUNT=$(find "$DATA_DIR/videos" -name "*.mp4" 2>/dev/null | wc -l)
if [ "$VIDEO_COUNT" -eq 0 ]; then
  echo "[ERROR] No video clips found in $DATA_DIR/videos"
  echo "Run: scripts/prepare_dataset.sh first"
  exit 1
fi

echo "[INFO] Found $VIDEO_COUNT video clips"
echo "[INFO] Preprocessing with model: $MODEL_PATH"
echo ""

# Run preprocess — 25 frames is valid (25 % 8 == 1)
uv run ltx-2-mlx preprocess \
  --videos "$DATA_DIR/videos" \
  --captions "$DATA_DIR/captions" \
  --model "$MODEL_PATH" \
  --gemma mlx-community/gemma-3-12b-it-4bit \
  --height 480 \
  --width 704 \
  --max-frames 25 \
  -o "$DATA_DIR/preprocessed"

echo ""
echo "============================================"
echo " Preprocessing Complete"
echo "============================================"
echo "Output: $DATA_DIR/preprocessed"
