#!/usr/bin/env python3
"""Create icefall/egs/jatayu/ASR/zipformer from the stock LibriSpeech zipformer recipe.

  1. copies egs/librispeech/ASR/{zipformer,local} (following symlinks, so the copy is
     self-contained),
  2. appends recipe/jatayu_overrides.py to asr_datamodule.py (our manifests instead
     of LibriSpeech),
  3. patches train.py so the 'too many tokens for the frames' filter also works for
     cuts without precomputed features (needed for --on-the-fly-feats 1).

Every textual patch asserts that the expected text is present, so an icefall version
that changed the code fails loudly instead of silently training on the wrong thing.
"""
import argparse
import shutil
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

OLD_T = "T = ((c.num_frames - 7) // 2 + 1) // 2"
NEW_T = "T = (((c.num_frames if c.num_frames is not None else int(c.duration * 100)) - 7) // 2 + 1) // 2"
MARK = "# JATAYU OVERRIDES"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--icefall-dir", required=True)
    args = ap.parse_args()
    ice = Path(args.icefall_dir).resolve()
    src = ice / "egs/librispeech/ASR"
    dst = ice / "egs/jatayu/ASR"
    assert (src / "zipformer/train.py").is_file(), f"{src}/zipformer/train.py not found"

    dst.mkdir(parents=True, exist_ok=True)
    for d in ("zipformer", "local"):
        if (dst / d).exists():
            shutil.rmtree(dst / d)
        shutil.copytree(src / d, dst / d, symlinks=False)

    dm = dst / "zipformer/asr_datamodule.py"
    text = dm.read_text(encoding="utf-8")
    assert MARK not in text
    assert "class LibriSpeechAsrDataModule" in text and "def load_manifest" in text
    dm.write_text(text + (REPO / "recipe/jatayu_overrides.py").read_text(encoding="utf-8"), encoding="utf-8")

    tr = dst / "zipformer/train.py"
    t = tr.read_text(encoding="utf-8")
    assert t.count(OLD_T) == 1, "train.py frame-count line not found - icefall version changed; update recipe/apply_recipe.py"
    tr.write_text(t.replace(OLD_T, NEW_T), encoding="utf-8")

    print(f"recipe ready at {dst}/zipformer")
    print(f"export PYTHONPATH={ice}:$PYTHONPATH   # icefall python package")


if __name__ == "__main__":
    main()
