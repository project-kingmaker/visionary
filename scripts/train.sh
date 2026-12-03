#!/usr/bin/env bash
# train.sh — Train LoRA fine-tuning on Apple Silicon with MLX
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

LTX_DIR="$PROJECT_ROOT/ltx-2-mlx"
CONFIG="$PROJECT_ROOT/configs/comic_lora.yaml"

echo "============================================"
echo " LTX-2 MLX LoRA Training"
echo "============================================"

MODEL_PATH="$HOME/.cache/huggingface/hub/models--dgrauet--ltx-2.3-mlx-q4/snapshots/latest"
if [ ! -f "$MODEL_PATH/transformer-distilled.safetensors" ]; then
  echo "[ERROR] Base model not found at: $MODEL_PATH"
  echo "Run: scripts/setup.sh to download the model"
  exit 1
fi

# Check preprocessed data exists
if [ ! -d "$PROJECT_ROOT/data/preprocessed/.precomputed" ]; then
  echo "[ERROR] Preprocessed data not found at data/preprocessed/.precomputed"
  echo "Run: scripts/preprocess.sh first"
  exit 1
fi

cd "$LTX_DIR"

# Run training
uv run python -m ltx_trainer_mlx \
  --config "$CONFIG" \
  --disable-progress-bars

echo ""
echo "============================================"
echo " Training Complete"
echo "============================================"
echo "Results: $PROJECT_ROOT/outputs/comic_lora/"
