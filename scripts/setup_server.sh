#!/usr/bin/env bash
# One-time setup on the training server:
#   1. clone icefall at the commit this repo was tested against
#   2. install python deps (NOT torch/k2: they must match your CUDA, see README)
#   3. build egs/jatayu/ASR from the stock zipformer recipe
#   4. run the environment check
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
ICEFALL_COMMIT=6e15e85cd0792f89d64907dc31226f3d54ccecea

if [ ! -d "$REPO/icefall/.git" ]; then
  git clone https://github.com/k2-fsa/icefall.git "$REPO/icefall"
fi
git -C "$REPO/icefall" checkout "$ICEFALL_COMMIT"

pip install -r "$REPO/icefall/requirements.txt" -r "$REPO/requirements.txt"
python3 "$REPO/recipe/apply_recipe.py" --icefall-dir "$REPO/icefall"
python3 "$REPO/scripts/check_env.py" || {
  echo
  echo "Environment incomplete. Install torch + k2 matching your CUDA first:"
  echo "  torch:  https://pytorch.org/get-started/locally/"
  echo "  k2:     https://k2-fsa.github.io/k2/installation/from_wheels.html"
  exit 1
}
