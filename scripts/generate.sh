#!/usr/bin/env bash
# generate.sh — Generate video with the trained comic LoRA
#
# Usage:
#   scripts/generate.sh                     # latest checkpoint
#   scripts/generate.sh /path/to/lora.saf   # specific checkpoint
#   scripts/generate.sh "" "custom prompt"  # custom prompt
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

LTX_DIR="$PROJECT_ROOT/ltx-2-mlx"
MODEL_PATH="$HOME/.cache/huggingface/hub/models--dgrauet--ltx-2.3-mlx-q4/snapshots/latest"

# Find latest checkpoint
LATEST_LORA=$(ls -t "$OUTPUT_DIR"/lora_weights_step_*.safetensors 2>/dev/null | head -1)

if [ -z "$LATEST_LORA" ]; then
  echo "[ERROR] No trained LoRA checkpoint found in $OUTPUT_DIR"
  echo "Run: scripts/train.sh first"
  exit 1
fi

# Verify model files
if [ ! -f "$MODEL_PATH/transformer-distilled.safetensors" ]; then
  echo "[ERROR] Base model not found at: $MODEL_PATH"
  echo "Run: scripts/setup.sh to download the model"
  exit 1
fi

LORA_PATH="${1:-$LATEST_LORA}"
PROMPT="${2:-COMICS, comic illustration, monochrome ink style. A character sits at a desk, clutching a book, deep in study, surrounded by stacks of pages and old manuscripts. Dramatic chiaroscuro lighting, bold cross-hatching, rich in texture and contrast.}"

echo "============================================"
echo " LTX-2 MLX Video Generation with Comic LoRA"
echo "============================================"
echo ""
echo "LoRA:    $LORA_PATH"
echo "Prompt:  $PROMPT"
echo ""

cd "$LTX_DIR"

uv run ltx-2-mlx generate \
  --prompt "$PROMPT" \
  --two-stage \
  --frame-rate 24 \
  --frames 25 \
  --height 480 \
  --width 704 \
  --model "$MODEL_PATH" \
  --output "$PROJECT_ROOT/outputs/comic_lora/generated_output.mp4" \
  --lora "$LORA_PATH" 1.0 \
  --seed 42

echo ""
echo "============================================"
echo " Generated: $PROJECT_ROOT/outputs/comic_lora/generated_output.mp4"
