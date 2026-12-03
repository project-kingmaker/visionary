#!/bin/bash
# Watchdog script: monitors the preprocess process and auto-restarts on failure
# Keeps trying until all 86 conditions are done

PREPROCESS_LOG="/tmp/preprocess.log"
CONDITIONS_DIR="/Users/leonid/src/visionary/data/preprocessed/.precomputed/conditions"
MAX_RETRIES=50
RETRY_COUNT=0

echo "[$(date +%H:%M:%S)] Watchdog started, watching for $MAX_RETRIES retries max" >> /tmp/preprocess_monitor.log

while [ "$RETRY_COUNT" -lt "$MAX_RETRIES" ]; do
    # Check if done
    CONDS=$(ls "$CONDITIONS_DIR"/*.safetensors 2>/dev/null | wc -l | tr -d ' ')
    echo "[$(date +%H:%M:%S)] Retry $RETRY_COUNT/$MAX_RETRIES - conditions: $CONDS/86" >> /tmp/preprocess_monitor.log

    if [ "$CONDS" -ge 86 ]; then
        echo "[$(date +%H:%M:%S)] DONE! All 86 conditions complete." >> /tmp/preprocess_monitor.log
        break
    fi

    # Start preprocess
    > "$PREPROCESS_LOG"
    cd /Users/leonid/src/visionary/ltx-2-mlx
    export MLX_METAL_GPU_TIMEOUT=3600
    export MLX_METAL_COMMAND_BUFFER_MODE=0
    export PYTHONUNBUFFERED=1

    echo "[$(date +%H:%M:%S)] Starting preprocess (attempt $((RETRY_COUNT+1)))..." >> /tmp/preprocess_monitor.log

    # Use caffeinate -i to prevent idle sleep, but let display stay on
    # This is less aggressive and may avoid watchdog kills
    caffeinate -i uv run ltx-2-mlx preprocess \
        --videos /Users/leonid/src/visionary/data/videos \
        --captions /Users/leonid/src/visionary/data/captions \
        --model /Users/leonid/.cache/huggingface/hub/models--dgrauet--ltx-2.3-mlx-q4/snapshots/latest \
        --gemma mlx-community/gemma-3-12b-it-4bit \
        --height 480 --width 704 --max-frames 25 \
        -o /Users/leonid/src/visionary/data/preprocessed \
        >> "$PREPROCESS_LOG" 2>&1

    RETRY_EXIT=$?
    CONDS_NOW=$(ls "$CONDITIONS_DIR"/*.safetensors 2>/dev/null | wc -l | tr -d ' ')

    echo "[$(date +%H:%M:%S)] Preprocess exited with code $RETRY_EXIT, conditions: $CONDS_NOW/86" >> /tmp/preprocess_monitor.log

    if [ "$CONDS_NOW" -ge 86 ]; then
        echo "[$(date +%H:%M:%S)] DONE! All 86 conditions complete after exit." >> /tmp/preprocess_monitor.log
        break
    fi

    # Check for errors
    if grep -qi "error\|valueerror\|exception" "$PREPROCESS_LOG" 2>/dev/null; then
        echo "[$(date +%H:%M:%S)] ERROR detected, checking last 3 lines:" >> /tmp/preprocess_monitor.log
        tail -3 "$PREPROCESS_LOG" >> /tmp/preprocess_monitor.log 2>/dev/null
    fi

    RETRY_COUNT=$((RETRY_COUNT + 1))

    # Wait before restart
    echo "[$(date +%H:%M:%S)] Waiting 30s before retry..." >> /tmp/preprocess_monitor.log
    sleep 30
done

CONDS_FINAL=$(ls "$CONDITIONS_DIR"/*.safetensors 2>/dev/null | wc -l | tr -d ' ')
if [ "$CONDS_FINAL" -lt 86 ]; then
    echo "[$(date +%H:%M:%S)] MAX RETRIES ($MAX_RETRIES) reached" >> /tmp/preprocess_monitor.log
fi
