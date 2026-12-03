#!/usr/bin/env bash
# setup.sh — Clone ltx-2-mlx repo and install ltx-trainer-mlx dependencies
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

echo "============================================"
echo " LTX-2 MLX Setup"
echo "============================================"

cd "$PROJECT_ROOT"

# 1. Clone ltx-2-mlx repo
LTX_DIR="$PROJECT_ROOT/ltx-2-mlx"
if [ -d "$LTX_DIR/.git" ]; then
  echo "[OK] ltx-2-mlx repo already cloned"
  cd "$LTX_DIR"
  git pull || true
else
  echo "[INFO] Cloning ltx-2-mlx repo..."
  git clone https://github.com/dgrauet/ltx-2-mlx.git "$LTX_DIR"
  cd "$LTX_DIR"
fi

# 2. Install dependencies
echo "[INFO] Installing dependencies (uv sync --all-extras)..."
uv sync --all-extras

# 3. Verify installation
echo "[INFO] Verifying installation..."
uv run python -c "import ltx_trainer_mlx; print('[OK] ltx_trainer_mlx ready')"

# 4. Download base model if not present
MODEL_CACHE="$HOME/.cache/huggingface/hub/models--dgrauet--ltx-2.3-mlx-q4/snapshots/latest"
if [ -d "$MODEL_CACHE/transformer-distilled.safetensors" ]; then
  echo "[OK] Model already cached at: $MODEL_CACHE"
else
  echo "[INFO] Downloading base model (this may take 20-30 minutes)..."
  cd "$LTX_DIR"
  uv run python - << 'PYTHON_SCRIPT'
from huggingface_hub import snapshot_download
from pathlib import Path
cache_dir = Path.home() / ".cache/huggingface/hub"
target = cache_dir / "models--dgrauet--ltx-2.3-mlx-q4" / "snapshots" / "latest"
snapshot_download("dgrauet/ltx-2.3-mlx-q4", repo_type="model", local_dir=str(target))
print(f"[OK] Model downloaded to: {target}")
PYTHON_SCRIPT
fi

echo ""
echo "Setup complete!"
echo ""
echo "Next:  huggingface-cli login   (if not already logged in)"
echo "Next:  scripts/prepare_dataset.sh"
