#!/usr/bin/env bash
# Export the streaming model to ONNX for sherpa-onnx (encoder/decoder/joiner + tokens.txt).
#   EPOCH=30 AVG=8 scripts/export_onnx.sh
set -euo pipefail
source "$(dirname "$0")/_common.sh"
cd "$RECIPE_DIR"
python3 zipformer/export-onnx-streaming.py \
  --tokens "$LANG_DIR/tokens.txt" \
  --use-averaged-model 1 --epoch "${EPOCH:-30}" --avg "${AVG:-8}" \
  --exp-dir "$EXP_DIR" \
  "${MODEL_ARGS[@]}" \
  --chunk-size "$CHUNK_SIZE_DECODE" --left-context-frames "$LEFT_CONTEXT_DECODE" \
  --fp16 True
echo "ONNX files are in $EXP_DIR (copy them together with $LANG_DIR/tokens.txt to the sherpa-onnx host)."
