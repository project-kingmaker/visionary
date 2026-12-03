#!/usr/bin/env python3
"""Fuse a trained comic LoRA into the base distilled transformer at multiple strengths.

Usage:
  # Local fusion only (default)
  python3 fuse_lora_fused.py

  # Upload to HuggingFace
  python3 fuse_lora_fused.py --upload-repo itslenoid/ltx-2.3-mlx-q4-comic-lora-fused

  # Select specific strengths
  python3 fuse_lora_fused.py --strengths 1.0 2.0

  # Skip already-fused strengths
  python3 fuse_lora_fused.py --skip-existing

Requirements:
  - Apple Silicon Mac (M1/M2/M3), 32 GB+ RAM recommended
  - ltx-2-mlx repo cloned and `uv sync --all-extras` run
  - Base model downloaded: dgrauet/ltx-2.3-mlx-q4
  - Trained LoRA checkpoint available

How fusion works:
  The base model (int4 quantized) is dequantized, the scaled LoRA delta
  (δW = strength × B @ A) is added to every matching weight, then the
  result is re-quantized to int4. The output is a single transformer.safetensors
  (~29 GB) that can be used without loading the LoRA at runtime.

Typical runtime: ~2-3 hours per strength on M1 Pro (16 GB) due to
loading ~60 GB of model weights and processing 12,750 tensors.
"""

import argparse
import mlx.core as mx
from pathlib import Path

from ltx_core_mlx.loader.fuse_loras import apply_loras
from ltx_core_mlx.loader.primitives import StateDict, LoraStateDictWithStrength
from huggingface_hub import HfApi, create_repo, upload_folder


def load_safetensors_sd(path: str) -> StateDict:
    """Load a single safetensors file as StateDict using MLX's native loader."""
    sd = {}
    total = 0
    dtypes = set()
    weights = mx.load(path, format="safetensors")
    for key, value in weights.items():
        sd[key] = value
        total += value.nbytes
        dtypes.add(value.dtype)
    return StateDict(sd=sd, size=total, dtype=dtypes)


def load_dir_sd(directory: str) -> StateDict:
    """Load all .safetensors files in a directory as a single StateDict."""
    sd = {}
    total = 0
    dtypes = set()
    for fpath in sorted(Path(directory).glob("*.safetensors")):
        weights = mx.load(str(fpath), format="safetensors")
        for key, value in weights.items():
            sd[key] = value
            total += value.nbytes
            dtypes.add(value.dtype)
    return StateDict(sd=sd, size=total, dtype=dtypes)


def save_state_dict_to_file(state: StateDict, output_path: str):
    """Save StateDict to a single safetensors file using MLX's native safetensors saver."""
    mx.save_safetensors(output_path, state.sd)
    print(f"  Saved: {output_path} ({state.size / 1e9:.2f} GB)")


def fuse_at_strength(model_dir: str, lora_path: str, strength: float) -> StateDict:
    """Fuse comic LoRA at given strength into base distilled transformer."""
    print(f"\n=== Fusing LoRA at strength {strength} ===")

    # Load base distilled transformer (all safetensors in model dir)
    print(f"Loading model from: {model_dir}")
    base = load_dir_sd(model_dir)
    print(f"  {len(base.sd)} tensors, {base.size / 1e9:.2f} GB")

    # Load comic LoRA
    print(f"Loading LoRA from: {lora_path}")
    lora_raw = load_safetensors_sd(lora_path)
    lora_keys = [k for k in lora_raw.sd.keys() if "lora" in k.lower()]
    print(f"  {len(lora_keys)} LoRA tensors")

    # Create LoRA input with strength
    lora_input = LoraStateDictWithStrength(
        state_dict=StateDict(sd=lora_raw.sd, size=lora_raw.size, dtype=lora_raw.dtype),
        strength=strength
    )

    # Apply fusion (dequantize → add scaled delta → re-quantize for int4)
    print("Fusing...")
    fused = apply_loras(base, [lora_input])
    print(f"  Result: {len(fused.sd)} tensors, {fused.size / 1e9:.2f} GB")

    return fused


def upload_to_hf(output_dir: str, repo_id: str, strength: float):
    """Upload fused model to HuggingFace using upload_folder with retries."""
    print(f"\n=== Uploading strength {strength} to {repo_id} ===")

    api = HfApi()

    # Create repo if needed
    try:
        create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)
    except Exception as e:
        print(f"  Repo note: {e}")

    # Use upload_folder with large file support (chunked upload for 29 GB files)
    upload_folder(
        folder_path=output_dir,
        repo_id=repo_id,
        repo_type="model",
        commit_message=f"Fused comic LoRA at strength {strength}",
        create_pr=False,
        ignore_patterns=[".git/**"],
    )
    print(f"  Uploaded! https://huggingface.co/{repo_id}/tree/main")


def main():
    parser = argparse.ArgumentParser(
        description="Fuse comic LoRA at multiple strengths and optionally upload to HuggingFace"
    )
    parser.add_argument(
        "--model-dir",
        default="/Users/leonid/.cache/huggingface/hub/models--dgrauet--ltx-2.3-mlx-q4/snapshots/latest",
        help="Base model directory (distilled transformer)",
    )
    parser.add_argument(
        "--lora",
        default="/Users/leonid/src/visionary/outputs/comic_lora/checkpoints/lora_weights_step_00050.safetensors",
        help="Comic LoRA checkpoint",
    )
    parser.add_argument(
        "--output-dir",
        default="/Users/leonid/src/visionary/outputs/comic_lora/fused",
        help="Output directory for fused models",
    )
    parser.add_argument(
        "--strengths",
        nargs="+",
        type=float,
        default=[1.0, 1.5, 2.0],
        help="LoRA strength multipliers (linear scaling: δW = strength × (B @ A))",
    )
    parser.add_argument(
        "--upload-repo",
        help="HuggingFace repo ID to upload to (e.g., itslenoid/ltx-2.3-mlx-q4-comic-lora-fused)",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip strengths whose output file already exists",
    )
    args = parser.parse_args()

    output_base = Path(args.output_dir)

    for strength in args.strengths:
        out_dir = output_base / f"strength_{strength}"
        out_path = str(out_dir / "transformer.safetensors")

        # Skip if exists and --skip-existing
        if args.skip_existing and Path(out_path).exists():
            print(f"\n=== Skipping strength {strength} (already exists) ===")
            continue

        # Fuse
        fused = fuse_at_strength(args.model_dir, args.lora, strength)

        # Save
        out_dir.mkdir(parents=True, exist_ok=True)
        save_state_dict_to_file(fused, out_path)

        # Upload if requested
        if args.upload_repo:
            upload_to_hf(str(out_dir), args.upload_repo, strength)

    print("\n=== Done! ===")


if __name__ == "__main__":
    main()
