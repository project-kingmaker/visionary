#!/usr/bin/env bash
# prepare_dataset.sh — Download dataset, extract images, convert to video clips
# Replaces [TRIGGER] keyword with COMICS in all captions
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

LTX_DIR="$PROJECT_ROOT/ltx-2-mlx"
DATA_DIR="$PROJECT_ROOT/data"
RAW_DIR="$DATA_DIR/raw"
VIDEO_DIR="$DATA_DIR/videos"
CAPTION_DIR="$DATA_DIR/captions"

echo "============================================"
echo " Comic Illustration Dataset Preparation"
echo "============================================"

cd "$PROJECT_ROOT"
mkdir -p "$RAW_DIR" "$VIDEO_DIR" "$CAPTION_DIR"

echo "[INFO] Downloading dataset (metadata + images)..."

# Download dataset using Python API (huggingface-cli not in PATH)
cd "$LTX_DIR"
DATA_DIR="$DATA_DIR" VIDEO_DIR="$VIDEO_DIR" CAPTION_DIR="$CAPTION_DIR" uv run python - << 'PYTHON_SCRIPT'
import os, subprocess, sys
from pathlib import Path

data_dir = Path(os.environ.get("DATA_DIR", "data"))
raw_dir = data_dir / "raw"
videos_dir = data_dir / "videos"
captions_dir = data_dir / "captions"

raw_dir.mkdir(parents=True, exist_ok=True)
videos_dir.mkdir(parents=True, exist_ok=True)
captions_dir.mkdir(parents=True, exist_ok=True)

# Download dataset snapshot (metadata + images)
from huggingface_hub import snapshot_download

print("[INFO] Downloading itslenoid/comic-illustration-dataset...")
snapshot_download(
    repo_id="itslenoid/comic-illustration-dataset",
    repo_type="dataset",
    local_dir=str(raw_dir),
)

print("[OK] Dataset downloaded to:", raw_dir)

# Use pyarrow to read parquet files directly (avoids datasets library dependency issues)
import pyarrow.parquet as pq
import numpy as np

parquet_files = list(raw_dir.glob("*.parquet"))
arrow_files = list(raw_dir.glob("*.arrow"))
json_files = list(raw_dir.glob("*.json"))

rows = []
if json_files:
    print("[INFO] Loading from JSON")
    import json
    with open(json_files[0]) as f:
        data = json.load(f)
    if isinstance(data, dict) and "data" in data:
        rows = data["data"]
    elif isinstance(data, list):
        rows = data
    else:
        print("[ERROR] Unknown JSON format")
        sys.exit(1)
elif parquet_files:
    print("[INFO] Loading from Parquet:", parquet_files[0])
    table = pq.read_table(parquet_files[0])
    # Convert to list of dicts
    for i in range(table.num_rows):
        row = {}
        for col_name in table.column_names:
            col = table.column(col_name)
            val = col.to_pylist()[i]
            # Convert numpy types to native Python types
            if isinstance(val, (np.ndarray,)):
                if val.dtype == object:
                    val = val.tolist()
                else:
                    val = val.item() if val.ndim == 0 else val.tolist()
            elif hasattr(val, 'item'):
                val = val.item()
            row[col_name] = val
        rows.append(row)
elif arrow_files:
    print("[INFO] Loading from Arrow:", arrow_files[0])
    table = pq.read_table(arrow_files[0])
    for i in range(table.num_rows):
        row = {}
        for col_name in table.column_names:
            row[col_name] = table.column(col_name).to_pylist()[i]
        rows.append(row)
else:
    # Check for JSONL (JSON Lines) format
    jsonl_files = list(raw_dir.glob("*.jsonl"))
    if jsonl_files:
        print("[INFO] Loading from JSONL:", jsonl_files[0])
        import json as json_mod
        with open(jsonl_files[0]) as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json_mod.loads(line))
    else:
        print("[ERROR] No dataset files found")
        for f in raw_dir.iterdir():
            print(f"  {f}")
        sys.exit(1)

print(f"[INFO] Dataset loaded: {len(rows)} samples")

# Images directory
images_dir = raw_dir / "images"
trigger_word = "COMICS"

processed = 0
skipped = 0
errors = 0

for i, row in enumerate(rows):
    file_name = row.get("file_name", "")       # e.g. "images/image1.jpeg"
    text_prompt = row.get("text", "")           # e.g. "[TRIGGER], comic illustration..."
    image_id = row.get("image_id", f"img_{i}")  # e.g. "image1"

    # Find the image file
    img_path = None
    candidates = [
        images_dir / file_name,
        images_dir / image_id,
        raw_dir / file_name,
        raw_dir / image_id,
    ]
    for ext in [".jpeg", ".jpg", ".png", ".webp"]:
        candidates += [
            images_dir / f"{image_id}{ext}",
            raw_dir / f"{image_id}{ext}",
            images_dir / f"{file_name}{ext}",
        ]

    for candidate in candidates:
        if candidate.exists():
            img_path = candidate
            break

    if not img_path:
        skipped += 1
        continue

    # Replace [TRIGGER] → COMICS
    caption = text_prompt.replace("[TRIGGER]", trigger_word)
    if not caption.startswith(trigger_word):
        caption = f"{trigger_word}, {caption}"

    # Write caption
    caption_file = captions_dir / f"{image_id}.txt"
    caption_file.write_text(caption.strip() + "\n")

    # Create 25-frame video clip (1 second still image)
    video_file = videos_dir / f"{image_id}.mp4"
    if video_file.exists():
        continue

    try:
        result = subprocess.run(
            ["ffmpeg", "-y", "-loop", "1", "-i", str(img_path),
             "-t", "1.0", "-vf", "fps=25",
             "-c:v", "libx264", "-pix_fmt", "yuv420p",
             "-crf", "18", "-preset", "ultrafast",
             str(video_file)],
            capture_output=True, text=True, timeout=60
        )
        if result.returncode == 0:
            processed += 1
            if processed % 10 == 0:
                print(f"  Processed {processed}...")
        else:
            errors += 1
    except Exception as e:
        errors += 1
        print(f"[WARN] Error processing {image_id}: {e}")

print(f"\n[DONE]")
print(f"  Processed: {processed} video clips and captions")
print(f"  Skipped:   {skipped} (image not found)")
print(f"  Errors:    {errors}")
print(f"  Trigger word: {trigger_word}")
PYTHON_SCRIPT

echo ""
echo "============================================"
echo " Dataset Preparation Complete"
echo "============================================"
