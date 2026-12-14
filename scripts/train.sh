#!/usr/bin/env bash
# Train the causal Zipformer-small transducer on 1 GPU.
#   NUM_EPOCHS=40 MAX_DURATION=500 scripts/train.sh
# Resume after an interruption: START_EPOCH=<last finished epoch + 1> scripts/train.sh
# MAX_DURATION = seconds of audio per batch. Rough starting points: 16 GB -> 300, 24 GB -> 500,
# 48 GB -> 900. Raise it until the OOM pre-check in the log complains, then back off.
set -euo pipefail
source "$(dirname "$0")/_common.sh"
cd "$RECIPE_DIR"
mkdir -p "$EXP_DIR"
python3 zipformer/train.py \
  --world-size 1 \
  --num-epochs "${NUM_EPOCHS:-40}" \
  --start-epoch "${START_EPOCH:-1}" \
  --use-fp16 "${USE_FP16:-1}" \
  --exp-dir "$EXP_DIR" \
  --manifest-dir "$DATA_DIR" \
  --bpe-model "$LANG_DIR/bpe.model" \
  --max-duration "${MAX_DURATION:-500}" \
  --num-workers "${NUM_WORKERS:-8}" \
  --base-lr "${BASE_LR:-0.045}" \
  --enable-musan 0 \
  "${MODEL_ARGS[@]}" \
  ${EXTRA_TRAIN_ARGS:-}
