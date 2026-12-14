#!/usr/bin/env bash
# Sourced by the other scripts. Override anything via environment variables or configs/train.env.
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[ -f "$REPO/configs/train.env" ] && source "$REPO/configs/train.env"

ICEFALL_DIR="${ICEFALL_DIR:-$REPO/icefall}"
VOCAB_SIZE="${VOCAB_SIZE:-1000}"
DATA_DIR="${DATA_DIR:-$REPO/data/fbank}"
LANG_DIR="${LANG_DIR:-$REPO/data/lang_bpe_${VOCAB_SIZE}}"
EXP_DIR="${EXP_DIR:-$REPO/exp/zipformer_small_causal}"

# Streaming decode/export settings. Units are frames at 50 Hz: 16 frames = 320 ms.
# Training samples chunk sizes from 16,32,64,-1 and left contexts from 64,128,256,-1.
CHUNK_SIZE_DECODE="${CHUNK_SIZE_DECODE:-16}"
LEFT_CONTEXT_DECODE="${LEFT_CONTEXT_DECODE:-128}"

# Make relative paths absolute (relative to where you invoked the script), because the
# scripts cd into the icefall recipe directory.
for _v in ICEFALL_DIR DATA_DIR LANG_DIR EXP_DIR; do
  case "${!_v}" in /*) ;; *) printf -v "$_v" '%s' "$PWD/${!_v}" ;; esac
done

RECIPE_DIR="$ICEFALL_DIR/egs/jatayu/ASR"
export PYTHONPATH="$ICEFALL_DIR:${PYTHONPATH:-}"

# Zipformer-small, causal (about 23M parameters). Must be identical for train/decode/export.
MODEL_ARGS=(
  --num-encoder-layers 2,2,2,2,2,2
  --feedforward-dim 512,768,768,768,768,768
  --encoder-dim 192,256,256,256,256,256
  --encoder-unmasked-dim 192,192,192,192,192,192
  --causal 1
)
