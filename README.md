# LTX-2.3 Comic Illustration Fine-tuning

Fine-tune `dgrauet/ltx-2.3-mlx-q4` on the `itslenoid/comic-illustration-dataset` (86 comic illustrations) using LoRA on Apple Silicon (M1 Pro, 16 GB RAM).

## Prerequisites

- macOS with Apple Silicon (M-series)
- 16 GB RAM, 30 GB+ free disk space
- [`uv`](https://docs.astral.sh/uv/) for Python management

## Setup

```bash
# Clone the trainer repo
git clone https://github.com/dgrauet/ltx-2-mlx.git
cd ltx-2-mlx
uv sync --all-extras

# Create project directory
cd /Users/leonid/src/visionary
mkdir -p data/videos data/captions data/preprocessed/.precomputed/conditions data/preprocessed/.precomputed/latents
```

## 1. Download & Prepare Dataset

### Download dataset images & metadata

```bash
uv run python -c "
from huggingface_hub import snapshot_download
snapshot_download(
    'itslenoid/comic-illustration-dataset',
    repo_type='dataset',
    local_dir='/Users/leonid/src/visionary/data',
)
"
```

### Convert images to video clips (25 frames each, silent stills)

```bash
for f in /Users/leonid/src/visionary/data/*.png; do
    ffmpeg -y -loop 1 -i "$f" -c:v libx264 -t 1 -framerate 24 \
        -pix_fmt yuv420p \
        /Users/leonid/src/visionary/data/videos/$(basename "$f" .png).mp4
done
```

### Replace `[TRIGGER]` with `COMICS` in all captions

```bash
for f in /Users/leonid/src/visionary/data/captions/*.txt; do
    sed -i '' 's/\[TRIGGER\]/COMICS/g' "$f"
done
```

## 2. Preprocessing (Text Encoding)

### Critical: macOS GPU Watchdog

macOS kills long-running Metal workloads after ~10-15 minutes via GPU watchdog. **Always run with `caffeinate -i`**:

```bash
cd /Users/leonid/src/visionary/ltx-2-mlx

# Run with caffeinate to prevent watchdog kills
caffeinate -i uv run ltx-2-mlx preprocess \
    --videos /Users/leonid/src/visionary/data/videos \
    --captions /Users/leonid/src/visionary/data/captions \
    --model ~/.cache/huggingface/hub/models--dgrauet--ltx-2.3-mlx-q4/snapshots/latest \
    --gemma mlx-community/gemma-3-4b-it-4bit \
    --height 480 --width 704 \
    --max-frames 25 \
    -o /Users/leonid/src/visionary/data/preprocessed 2>&1 | tee /tmp/preprocess.log
```

**If killed by GPU watchdog** (process exits silently): just re-run. It resumes from where it left off. Repeat until all 86 conditions are written:

```bash
# Check progress
ls /Users/leonid/src/visionary/data/preprocessed/.precomputed/conditions/ | wc -l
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
  preprocessed_data_root: /Users/leonid/src/visionary/data/preprocessed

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
output_dir: /Users/leonid/src/visionary/outputs/comic_lora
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
cd /Users/leonid/src/visionary/ltx-2-mlx && LTX2_DIT_EVAL_EVERY=16 caffeinate -i script -q /tmp/train.log uv run ltx-2-mlx train --config /Users/leonid/src/visionary/configs/comic_lora.yaml
```

Notes on each part:

| Part | Why |
|------|-----|
| `LTX2_DIT_EVAL_EVERY=16` | Halves the number of Metal sync points inside the DiT block loop (default 8), reducing watchdog pressure with no quality impact |
| `caffeinate -i` | Prevents macOS idle sleep / display sleep during the multi-hour run |
| `script -q /tmp/train.log` | Records the entire terminal session (including ANSI output) to `/tmp/train.log` so progress survives disconnects; unlike `tee`, it captures the exact TTY stream |
| `uv run ltx-2-mlx train` | Runs from the repo root so package imports resolve |

**Runtime**: ~174 seconds/step on M1 Pro (16 GB) with `LTX2_DIT_EVAL_EVERY=16`. 50 steps ≈ 2.4 hours total. Training completed successfully with initial loss ~0.50 and checkpoints in `outputs/comic_lora/`.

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
cd /Users/leonid/src/visionary/ltx-2-mlx

# Generate video from trained LoRA
# Replace with actual LoRA path from outputs/comic_lora/
caffeinate -i LTX2_COMPUTE_DTYPE=float16 uv run ltx-2-mlx generate \
    --prompt "COMICS, comic illustration, monochrome ink style" \
    --lora /Users/leonid/src/visionary/outputs/comic_lora/lora.safetensors \
    --model ~/.cache/huggingface/hub/models--dgrauet--ltx-2.3-mlx-q4/snapshots/latest \
    --distilled \
    -H 480 -W 704 -f 25 --frame-rate 25 \
    -o /Users/leonid/src/visionary/output/generated.mp4
```

## Disk Space Summary

| Component | Size |
|-----------|------|
| Base model (LTX-2.3 q4) | ~12 GB |
| Gemma 3 4B 4-bit | ~4 GB |
| Dataset (86 images + videos) | ~2 GB |
| Preprocessed conditions | ~2.2 GB |
| Preprocessed latents | ~0.8 GB |
| Training output (checkpoints + LoRA) | ~0.5 GB |
| **Total needed** | **~25 GB** |

## Next Steps

1. ~~Run training (Section 3)~~ — **done**: 50 steps at ~3 min/step ≈ 2.4 hours
2. Test generation with different prompts (Section 4)
3. Evaluate output quality and consider:
   - Increasing training steps (50 → 150-300) if style is underfit
   - Adjusting learning rate (started at 3.0e-4 with linear decay)
   - Adding more images to the dataset
   - Higher resolution training (preprocessed data locked at 704×480)
