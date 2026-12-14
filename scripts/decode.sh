#!/usr/bin/env bash
# Simulated-streaming decode of dev/test sets (dev-clean=dev, dev-other=dev_open,
# test-clean=test, test-other=test_open; see recipe/jatayu_overrides.py).
#   EPOCH=30 AVG=8 METHOD=greedy_search scripts/decode.sh
set -euo pipefail
source "$(dirname "$0")/_common.sh"
cd "$RECIPE_DIR"
python3 zipformer/decode.py \
  --epoch "${EPOCH:-30}" --avg "${AVG:-8}" --use-averaged-model 1 \
  --exp-dir "$EXP_DIR" \
  --manifest-dir "$DATA_DIR" \
  --bpe-model "$LANG_DIR/bpe.model" \
  --max-duration 600 \
  --chunk-size "$CHUNK_SIZE_DECODE" --left-context-frames "$LEFT_CONTEXT_DECODE" \
  --decoding-method "${METHOD:-greedy_search}" \
  "${MODEL_ARGS[@]}"
