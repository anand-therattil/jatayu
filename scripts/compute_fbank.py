#!/usr/bin/env python3
"""Compute 80-dim fbank features for the manifests written by prepare_data.py.

  python scripts/compute_fbank.py --manifests data/manifests --out data/fbank --num-jobs 16

Writes <out>/<split>_cuts.jsonl.gz (+ feature storage under <out>/feats_<split>/).
Use --speed-perturb to add 0.9x/1.1x copies of the TRAIN set (3x storage).
Storage estimate without speed perturbation: roughly 20-30 GB per 1000 h.
"""
import argparse
import logging
from pathlib import Path

from lhotse import CutSet, Fbank, FbankConfig, LilcomChunkyWriter

SPLITS = ("train", "dev", "test", "dev_open", "test_open")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifests", default="data/manifests")
    ap.add_argument("--out", default="data/fbank")
    ap.add_argument("--num-jobs", type=int, default=8)
    ap.add_argument("--speed-perturb", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    extractor = Fbank(FbankConfig(num_mel_bins=80))

    for split in SPLITS:
        src = Path(args.manifests) / f"{split}_cuts.jsonl.gz"
        dst = out / f"{split}_cuts.jsonl.gz"
        if not src.exists():
            continue
        if dst.exists():
            logging.info(f"{dst} exists, skipping")
            continue
        cuts = CutSet.from_file(src)
        if args.speed_perturb and split == "train":
            cuts = cuts + cuts.perturb_speed(0.9) + cuts.perturb_speed(1.1)
        logging.info(f"[{split}] computing fbank for {len(cuts)} cuts")
        cuts = cuts.compute_and_store_features(
            extractor=extractor,
            storage_path=out / f"feats_{split}",
            num_jobs=args.num_jobs,
            storage_type=LilcomChunkyWriter,
        )
        cuts.to_file(dst)
        logging.info(f"[{split}] wrote {dst}")


if __name__ == "__main__":
    main()
