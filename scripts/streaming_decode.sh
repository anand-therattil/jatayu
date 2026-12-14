#!/usr/bin/env bash
# True chunk-by-chunk streaming decode (matches deployment behaviour).
#   EPOCH=30 AVG=8 scripts/streaming_decode.sh
set -euo pipefail
source "$(dirname "$0")/_common.sh"
cd "$RECIPE_DIR"
python3 zipformer/streaming_decode.py \
  --epoch "${EPOCH:-30}" --avg "${AVG:-8}" --use-averaged-model 1 \
  --exp-dir "$EXP_DIR" \
  --manifest-dir "$DATA_DIR" \
  --bpe-model "$LANG_DIR/bpe.model" \
  --chunk-size "$CHUNK_SIZE_DECODE" --left-context-frames "$LEFT_CONTEXT_DECODE" \
  --num-decode-streams "${NUM_STREAMS:-200}" \
  --decoding-method "${METHOD:-greedy_search}" \
  "${MODEL_ARGS[@]}"
