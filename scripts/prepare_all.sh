#!/usr/bin/env bash
# Data pipeline: CSVs -> manifests -> tokenizer -> fbank.
# Usage: JOBS=16 scripts/prepare_all.sh [extra args for prepare_data.py, e.g. --pilot-hours 100]
set -euo pipefail
source "$(dirname "$0")/_common.sh"
JOBS="${JOBS:-8}"
cd "$REPO"
python3 scripts/prepare_data.py --config configs/data.yaml --out data/manifests --num-jobs "$JOBS" "$@"
python3 scripts/train_tokenizer.py --text data/manifests/train_text.txt \
  --vocab-size "$VOCAB_SIZE" --lang-dir "$LANG_DIR" --cuts data/manifests/train_cuts.jsonl.gz
python3 scripts/compute_fbank.py --manifests data/manifests --out "$DATA_DIR" --num-jobs "$JOBS"
echo "Done. Next: scripts/train.sh"
