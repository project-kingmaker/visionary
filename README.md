# LTX-2.3 Comic Illustration Fine-tuning

[![Apple Silicon](https://img.shields.io/badge/Apple%20Silicon-M1%20Pro%2016%20GB-black?logo=apple)](https://support.apple.com/en-us/111902)
[![Framework](https://img.shields.io/badge/Framework-MLX-blue)](https://github.com/ml-explore/mlx)
[![Base Model](https://img.shields.io/badge/Base%20Model-LTX--2.3%20q4-orange)](https://huggingface.co/dgrauet/ltx-2.3-mlx-q4)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-Pre--fused%20Weights-yellow?logo=huggingface)](https://huggingface.co/itslenoid/ltx-2.3-mlx-q4-comic-lora-fused)

Fine-tuning **LTX-2.3** (`dgrauet/ltx-2.3-mlx-q4`) for comic-style video generation on **16 GB Apple Silicon (M1 Pro)** using LoRA and MLX. This project pairs memory-constrained local training optimizations with ready-to-use **LoRA** and **pre-fused model weights** (`1.0×`, `1.5×`, `2.0×`) on HuggingFace.

## Key Highlights

| Area | Details |
|------|---------|
| **Hardware** | Apple Silicon M1 Pro, **16 GB unified memory** (all tuning & fusion done on 16 GB) |
| **Base & Text Encoder** | `dgrauet/ltx-2.3-mlx-q4` (int4) + `mlx-community/gemma-3-4b-it-4bit` |
| **Dataset** | `itslenoid/comic-illustration-dataset` (86 comic illustrations → 25-frame clips) |
| **Memory & Watchdog Tuning** | Gradient checkpointing, `LTX2_DIT_EVAL_EVERY=16`, `caffeinate -i`, 4-bit Gemma |
| **Training** | 50-step LoRA (rank 16, ~2.4 hrs at ~174s/step) |
| **Deliverables** | Standalone LoRA (`321 MB`) + pre-fused `transformer.safetensors` at `1.0×`, `1.5×`, `2.0×` |

```mermaid
flowchart LR
    A["86 Comic Images"] --> B["25-Frame MP4s + Captions"]
    B --> C["Preprocess: Gemma 3 4B + VAE"]
    C --> D["LoRA Training (50 steps, 16 GB)"]
    D --> E["Weight Fusion (1.0x / 1.5x / 2.0x)"]
    E --> F["HuggingFace Pre-fused Models"]
```

## Prerequisites

- macOS with Apple Silicon (M-series)
- **16 GB RAM** (tuned and verified on M1 Pro 16 GB)
- 80 GB+ free disk space
- [`uv`](https://docs.astral.sh/uv/) for Python management
- `ffmpeg` for video conversion
- [`script`](https://ss64.com/osx/script.html) (macOS built-in) for session logging

## Setup

```bash
# Clone the trainer repo
git clone https://github.com/dgrauet/ltx-2-mlx.git
cd ltx-2-mlx
uv sync --all-extras

# Clone the project repo (where data, configs, scripts live)
git clone https://github.com/itslenoid/ltx-comic-fine-tuning.git ~/src/visionary
cd ~/src/visionary
mkdir -p data/videos data/captions data/preprocessed/.precomputed/conditions data/preprocessed/.precomputed/latents
```

## 1. Download & Prepare Dataset

### Download dataset images & metadata

```bash
uv run python3 -c "
from huggingface_hub import snapshot_download
snapshot_download(
    'itslenoid/comic-illustration-dataset',
    repo_type='dataset',
    local_dir='data',
)
"
```

### Convert images to video clips (25 frames each, silent stills)

```bash
for f in data/*.png; do
    ffmpeg -y -loop 1 -i "$f" -c:v libx264 -t 1 -framerate 24 \
        -pix_fmt yuv420p \
        "data/videos/$(basename "$f" .png).mp4"
done
```

### Replace `[TRIGGER]` with `COMICS` in all captions

```bash
for f in data/captions/*.txt; do
    sed -i '' 's/\[TRIGGER\]/COMICS/g' "$f"
done
```

## 2. Preprocessing (Text Encoding)

### Critical: macOS GPU Watchdog

macOS kills long-running Metal workloads after ~10-15 minutes via GPU watchdog. **Always run with `caffeinate -i`**:

```bash
cd ltx-2-mlx

# Run with caffeinate to prevent watchdog kills
caffeinate -i uv run ltx-2-mlx preprocess \
    --videos ~/src/visionary/data/videos \
    --captions ~/src/visionary/data/captions \
    --model ~/.cache/huggingface/hub/models--dgrauet--ltx-2.3-mlx-q4/snapshots/latest \
    --gemma mlx-community/gemma-3-4b-it-4bit \
    --height 480 --width 704 \
    --max-frames 25 \
    -o ~/src/visionary/data/preprocessed 2>&1 | tee /tmp/preprocess.log
```

**If killed by GPU watchdog** (process exits silently): just re-run. It resumes from where it left off. Repeat until all 86 conditions are written:

```bash
# Check progress
ls ~/src/visionary/data/preprocessed/.precomputed/conditions/ | wc -l
# Should be 86 before proceeding
```

### Preprocessing phases

| Phase | What | Duration | Output |
|-------|------|----------|--------|
| 1. Text encoding | Gemma 3 4B encodes captions | ~30-40 min (split across 3-5 restarts due to GPU watchdog) | `data/preprocessed/.precomputed/conditions/condition_00XX.safetensors` (86 files, ~25 MB each) |
| 2. VAE encoding | Encodes video clips into latent space | ~30-40 min | `data/preprocessed/.precomputed/latents/latent_00XX.safetensors` (86 files) |

### Expected artifacts

```
data/
├── videos/                  # 86 MP4 clips (25 frames each, ~300-500 KB)
├── captions/                # 86 TXT files with COMICS trigger word
└── preprocessed/
    └── .precomputed/
        ├── conditions/      # 86 safetensors (Gemma text embeddings, ~25 MB each)
        └── latents/         # 86 safetensors (VAE latents, ~2-10 MB each)
```

## 3. Training (LoRA)

### Prerequisites

- Base model: `dgrauet/ltx-2.3-mlx-q4` (~12 GB, int4 quantized)
- Text encoder: `mlx-community/gemma-3-4b-it-4bit` (~4 GB, 4-bit — **not** 12B)
- Preprocessed data: 86 condition files + 86 latent files in `data/preprocessed/`

### Config (`configs/comic_lora.yaml`)

```yaml
model:
  model_path: ~/.cache/huggingface/hub/models--dgrauet--ltx-2.3-mlx-q4/snapshots/latest
  text_encoder_path: mlx-community/gemma-3-4b-it-4bit
  training_mode: lora

lora:
  rank: 16
  alpha: 16
  dropout: 0.0
  target_modules:
    - to_k
    - to_q
    - to_v
    - to_out.0

optimization:
  learning_rate: 3.0e-4
  steps: 50
  batch_size: 1
  gradient_accumulation_steps: 1
  max_grad_norm: 1.0
  weight_decay: 0.0
  scheduler_type: linear
  scheduler_params:
    start_factor: 1.0
    end_factor: 0.1
  enable_gradient_checkpointing: true

data:
  preprocessed_data_root: ~/src/visionary/data/preprocessed

training_strategy:
  name: text_to_video
  generate_audio: false

flow_matching:
  timestep_sampling_mode: shifted_logit_normal

validation:
  interval: null
  skip_initial_validation: true

checkpoints:
  interval: 50
  keep_last_n: 3

hub:
  push_to_hub: false

seed: 42
output_dir: ~/src/visionary/outputs/comic_lora
```

### Key config decisions

| Setting | Value | Why |
|---------|-------|-----|
| Text encoder | `gemma-3-4b-it-4bit` | 12B OOMs on 16 GB; 4B fits with headroom |
| Gradient checkpointing | `true` | Trades ~2× compute for ~50% memory savings (recomputes activations on backprop) |
| Validation | `interval: null` + `skip_initial_validation: true` | Default validation (960×544, 97 frames, 50 steps) consumes too much memory — even with no prompts it runs because `interval` defaults to 100 |
| LoRA rank | 16 | Balance between capacity and memory (full LoRA at rank 16, 4 target modules) |
| DiT eval interval | `LTX2_DIT_EVAL_EVERY=16` | Fewer Metal syncs = less watchdog pressure; no quality change |
| Resolution | 704×480 / 25 frames | Preprocessed data locked — reducing would require full reprocessing |

### Run training — exact command that worked

```bash
cd ltx-2-mlx && LTX2_DIT_EVAL_EVERY=16 caffeinate -i script -q /tmp/train.log uv run ltx-2-mlx train --config ~/src/visionary/configs/comic_lora.yaml
```

Notes on each part:

| Part | Why |
|------|-----|
| `LTX2_DIT_EVAL_EVERY=16` | Halves the number of Metal sync points inside the DiT block loop (default 8), reducing watchdog pressure with no quality impact |
| `caffeinate -i` | Prevents macOS idle sleep / display sleep during the multi-hour run |
| `script -q /tmp/train.log` | Records the entire terminal session (including ANSI output) to `/tmp/train.log` so progress survives disconnects; unlike `tee`, it captures the exact TTY stream |
| `uv run ltx-2-mlx train` | Runs from the repo root so package imports resolve |

**Runtime**: ~174 seconds/step on M1 Pro (16 GB) with `LTX2_DIT_EVAL_EVERY=16`. 50 steps ≈ 2.4 hours total. Training completed successfully with initial loss ~0.50 and checkpoints in `outputs/comic_lora/`.

### Output structure

```
outputs/comic_lora/
├── checkpoints/
│   └── lora_weights_step_00050.safetensors   # Trained LoRA (321 MB)
├── lora.safetensors                          # Convenience symlink/alias
└── training_config.yaml                      # Training config copy
```

### Troubleshooting

#### GPU watchdog kills (process exits silently)

```bash
# Check if process is still running
ps aux | grep "ltx.*train" | grep -v grep

# If dead, just re-run the exact command above — training resumes from the last checkpoint
```

#### Still out of memory

- Confirm `enable_gradient_checkpointing: true` in config
- Confirm `LTX2_DIT_EVAL_EVERY=16` env var is set (fewer Metal syncs = less watchdog pressure)
- Keep `caffeinate -i script -q /tmp/train.log` wrapping — never run bare
- Try reducing `steps` (fewer steps = less memory pressure from optimizer state)
- Close all other apps (browser, etc.) — Safari alone can use 4-6 GB

## 4. Generation (with trained LoRA)

```bash
cd ltx-2-mlx

# Generate video from trained LoRA
caffeinate -i LTX2_COMPUTE_DTYPE=float16 uv run ltx-2-mlx generate \
    --prompt "COMICS, comic illustration, monochrome ink style" \
    --lora ~/src/visionary/outputs/comic_lora/lora.safetensors \
    --model ~/.cache/huggingface/hub/models--dgrauet--ltx-2.3-mlx-q4/snapshots/latest \
    --distilled \
    -H 480 -W 704 -f 25 --frame-rate 25 \
    -o ~/src/visionary/output/generated.mp4
```

## 5. LoRA Fusion (Fused Model Weights)

LoRA fusion bakes the trained LoRA weights directly into the base model. The output `transformer.safetensors` can be used at inference time without loading the LoRA separately — this is faster and simpler to share.

### How it works

The base model (int4 quantized) is dequantized, the scaled LoRA delta is added to every matching weight, then the result is re-quantized:

```
δW = strength × (B @ A)
W_fused = W_base + δW
```

### Options & strengths

| Strength | Effect |
|----------|--------|
| 1.0 | One-to-one LoRA blend with base model (recommended starting point) |
| 1.5 | 50% stronger comic style influence |
| 2.0 | 2× LoRA influence, strongest comic style |

Higher strengths increase the comic effect but may reduce fidelity to the prompt. Try multiple strengths and pick what works for your use case.

### Run fusion

```bash
cd ltx-2-mlx

# Local fusion (default strengths 1.0, 1.5, 2.0)
caffeinate -i uv run python3 ~/src/visionary/scripts/fuse_lora_fused.py

# Fusion with upload to HuggingFace
caffeinate -i uv run python3 ~/src/visionary/scripts/fuse_lora_fused.py \
    --upload-repo itslenoid/ltx-2.3-mlx-q4-comic-lora-fused

# Select specific strengths
caffeinate -i uv run python3 ~/src/visionary/scripts/fuse_lora_fused.py \
    --strengths 1.0 2.0

# Skip already-fused strengths (incremental)
caffeinate -i uv run python3 ~/src/visionary/scripts/fuse_lora_fused.py \
    --skip-existing
```

### Output structure

```
outputs/comic_lora/fused/
├── strength_1.0/
│   └── transformer.safetensors   # ~29 GB
├── strength_1.5/
│   └── transformer.safetensors   # ~29 GB
└── strength_2.0/
    └── transformer.safetensors   # ~29 GB
```

### Runtime & resources

| Step | Duration | Notes |
|------|----------|-------|
| Load base model | ~2-5 min | 12,750 tensors, ~60 GB on disk |
| Fusion (dequantize → add → re-quantize) | ~1-2 hours | Intermediate FP weights processed in unified memory |
| Save output | ~5-10 min | Writes ~29 GB `transformer.safetensors` |

**Total**: ~2-3 hours per strength on 16 GB Apple Silicon.

### Upload to HuggingFace

The script has built-in upload support via `--upload-repo`. Each strength gets a subdirectory:

```bash
caffeinate -i uv run python3 ~/src/visionary/scripts/fuse_lora_fused.py \
    --upload-repo your-username/ltx-2.3-mlx-q4-comic-lora-fused
```

This creates `strength_1.0/`, `strength_1.5/`, `strength_2.0/` under the repo root, each containing a single `transformer.safetensors`.

> **Note**: For very large files (~29 GB), use `upload_folder` with retries (built into the script). Avoid `upload_file` — it is unreliable for large single-file uploads and can hang.

## 6. Pre-fused Models

Pre-fused model weights are available at HuggingFace:

| Strength | Repo | URL |
|----------|------|-----|
| 1.0× | `itslenoid/ltx-2.3-mlx-q4-comic-lora-fused` | https://huggingface.co/itslenoid/ltx-2.3-mlx-q4-comic-lora-fused |
| 1.5× | `itslenoid/ltx-2.3-mlx-q4-comic-lora-fused-1.5x` | https://huggingface.co/itslenoid/ltx-2.3-mlx-q4-comic-lora-fused-1.5x |
| 2.0× | `itslenoid/ltx-2.3-mlx-q4-comic-lora-fused-2x` | https://huggingface.co/itslenoid/ltx-2.3-mlx-q4-comic-lora-fused-2x |

Each repo contains a single file: `transformer.safetensors` (~29 GB).

### Download & use

```bash
uv run python3 -c "
from huggingface_hub import snapshot_download
snapshot_download(
    'itslenoid/ltx-2.3-mlx-q4-comic-lora-fused',  # or -1.5x / -2x
    repo_type='model',
    local_dir='~/src/visionary/fused_model',
)
"

# Use without LoRA:
cd ltx-2-mlx
caffeinate -i LTX2_COMPUTE_DTYPE=float16 uv run ltx-2-mlx generate \
    --prompt "COMICS, comic illustration, monochrome ink style" \
    --model ~/src/visionary/fused_model/transformer.safetensors \
    -H 480 -W 704 -f 25 --frame-rate 25 \
    -o output.mp4
```

## Disk Space Summary

| Component | Size |
|-----------|------|
| Base model (LTX-2.3 q4) | ~12 GB |
| Gemma 3 4B 4-bit | ~4 GB |
| Dataset (86 images + videos) | ~2 GB |
| Preprocessed conditions | ~2.2 GB |
| Preprocessed latents | ~0.8 GB |
| Training output (LoRA checkpoint) | ~0.3 GB |
| Fused models (3 × ~29 GB) | ~87 GB |
| **Total** | **~108 GB** |

## Scripts & Configs

| File | Purpose |
|------|---------|
| `scripts/fuse_lora_fused.py` | LoRA fusion at multiple strengths with optional HuggingFace upload |
| `configs/comic_lora.yaml` | Training config (50 steps, rank 16, lr 3e-4) |

## How to Reproduce

1. **Clone repos** → `ltx-2-mlx` (trainer) and `visionary` (this repo, data + configs)
2. **Prepare dataset** → download comic images, convert to 25-frame clips, set trigger words
3. **Preprocess** → text encoding (Gemma) + VAE encoding (~1-2 hrs, with watchdog restarts)
4. **Train** → 50 steps LoRA (~2.4 hrs) → `lora_weights_step_00050.safetensors`
5. **Fuse** → merge LoRA into base model at desired strength(s) (~2-3 hrs each)
6. **Upload** → `--upload-repo` flag or `upload_folder` CLI

## Repo Links

- Trainer: https://github.com/dgrauet/ltx-2-mlx
- Dataset: https://huggingface.co/datasets/itslenoid/comic-illustration-dataset
- Base model: https://huggingface.co/dgrauet/ltx-2.3-mlx-q4
- Trained LoRA: https://huggingface.co/itslenoid/ltx-2.3-mlx-q4-comic-lora
- Fused 1.0×: https://huggingface.co/itslenoid/ltx-2.3-mlx-q4-comic-lora-fused-1x
- Fused 1.5×: https://huggingface.co/itslenoid/ltx-2.3-mlx-q4-comic-lora-fused-1.5x
- Fused 2.0×: https://huggingface.co/itslenoid/ltx-2.3-mlx-q4-comic-lora-fused-2x
