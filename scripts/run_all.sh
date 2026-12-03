#!/usr/bin/env bash
# run_all.sh — Full pipeline: setup → prepare → preprocess → train
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

echo "============================================"
echo " Full Comic LoRA Fine-tuning Pipeline"
echo "============================================"
echo ""

cd "$PROJECT_ROOT"

echo ">> Step 1/4: Setup (clone + install)"
bash "$SCRIPT_DIR/setup.sh"
echo ""

echo ">> Step 2/4: Prepare Dataset (download + convert)"
bash "$SCRIPT_DIR/prepare_dataset.sh"
echo ""

echo ">> Step 3/4: Preprocess (encode latents + embeddings)"
bash "$SCRIPT_DIR/preprocess.sh"
echo ""

echo ">> Step 4/4: Train LoRA"
bash "$SCRIPT_DIR/train.sh"
echo ""

echo "============================================"
echo " Pipeline Complete!"
echo "============================================"
echo ""
echo "Results:"
echo "  LoRA weights: $PROJECT_ROOT/outputs/comic_lora/checkpoints/"
echo "  Config:       $PROJECT_ROOT/outputs/comic_lora/training_config.yaml"
echo ""
echo "To generate: scripts/generate.sh"
