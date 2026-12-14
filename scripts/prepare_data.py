#!/usr/bin/env python3
"""CSV transcripts + audio  ->  lhotse cut manifests (train / dev / test ...).

Usage:
  python scripts/prepare_data.py --config configs/data.yaml --out data/manifests \
      --num-jobs 16 [--pilot-hours 100]

Writes <out>/{train,dev,test,dev_open,test_open}_cuts.jsonl.gz (only non-empty
splits), <out>/train_text.txt and <out>/stats.json.
Audio is NOT copied; cuts reference the original files and carry a lazy
resample-to-16k transform when needed.
"""
import argparse
import csv
import hashlib
import json
import logging
import random
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import yaml
from tqdm import tqdm

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from lhotse import CutSet, Recording, RecordingSet, SupervisionSegment, SupervisionSet  # noqa: E402

from jatayu.text_norm import NormConfig, TextNormalizer, load_spelling_map, script_profile  # noqa: E402

SPLITS = ("train", "dev", "test", "dev_open", "test_open")
ROLE_TO_SPLIT = {"train": "train", "dev": "dev", "test": "test", "dev_open": "dev_open", "test_open": "test_open"}


def _h(seed, key) -> int:
    return int(hashlib.md5(f"{seed}:{key}".encode()).hexdigest()[:12], 16)


def read_rows(ds):
    """Yield dicts with audio, text, speaker (may be None)."""
    delim = ds.get("delimiter", ",")
    with open(ds["csv"], newline="", encoding="utf-8-sig") as f:
        reader = csv.reader(f, delimiter=delim)
        header = next(reader) if ds.get("header", True) else None

        def col(spec):
            if spec is None:
                return None
            if isinstance(spec, int):
                return spec
            if header is None:
                raise ValueError(f"{ds['name']}: column {spec!r} given by name but header: false")
            return header.index(spec)

        ia, it, isp = col(ds["audio_col"]), col(ds["text_col"]), col(ds.get("speaker_col"))
        for row in reader:
            if not row or len(row) <= max(ia, it):
                continue
            yield {
                "audio": row[ia].strip(),
                "text": row[it],
                "speaker": row[isp].strip() if isp is not None and len(row) > isp else None,
            }


def _load_recording(args):
    rid, path = args
    try:
        return Recording.from_file(path, recording_id=rid)
    except Exception as e:  # noqa: BLE001
        return f"{type(e).__name__}: {e}"


def cap_hours(items, max_hours, seed):
    if not max_hours:
        return items
    out, total = [], 0.0
    for it in sorted(items, key=lambda x: _h(seed, x["id"])):
        if total >= max_hours * 3600:
            break
        out.append(it)
        total += it["dur"]
    return out


def split_holdout(items, dev_hours, test_hours, seed):
    groups = defaultdict(list)
    for it in items:
        groups[it["speaker"] or it["id"]].append(it)
    dev, test, train = [], [], []
    dev_s = test_s = 0.0
    for g in sorted(groups, key=lambda k: _h(seed, k)):
        dur = sum(i["dur"] for i in groups[g])
        if dev_s < dev_hours * 3600:
            dev += groups[g]
            dev_s += dur
        elif test_s < test_hours * 3600:
            test += groups[g]
            test_s += dur
        else:
            train += groups[g]
    return train, dev, test


def hours(items):
    return sum(i["dur"] for i in items) / 3600


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", default="data/manifests")
    ap.add_argument("--num-jobs", type=int, default=8)
    ap.add_argument("--pilot-hours", type=float, default=0, help="cap training set to N hours (quick pilot run)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    seed = cfg.get("seed", 42)
    sr = cfg.get("target_sample_rate", 16000)
    ncfg = dict(cfg.get("normalization") or {})
    sp_path = ncfg.pop("spelling_map", None)
    if sp_path and not Path(sp_path).is_absolute() and not Path(sp_path).exists():
        sp_path = str(REPO / sp_path)
    norm = TextNormalizer(NormConfig(spelling_map=load_spelling_map(sp_path), **ncfg))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stats = {"datasets": {}, "dropped": {}}
    per_split = {s: [] for s in SPLITS}

    for ds in cfg["datasets"]:
        name, role = ds["name"], ds["role"]
        logging.info(f"[{name}] reading {ds['csv']}")
        rows, st = [], Counter()
        for i, r in enumerate(read_rows(ds)):
            st["rows"] += 1
            res = norm.normalize(r["text"])
            if res.text is None:
                st[f"drop_text_{res.reason}"] += 1
                continue
            p = Path(r["audio"])
            if not p.is_absolute() and ds.get("audio_root"):
                p = Path(ds["audio_root"]) / p
            rows.append({"id": f"{name}-{i:08d}", "path": str(p), "text": res.text, "speaker": r["speaker"]})
        logging.info(f"[{name}] {len(rows)}/{st['rows']} rows kept after text normalization")

        with ProcessPoolExecutor(args.num_jobs) as ex:
            recs = list(tqdm(ex.map(_load_recording, [(r["id"], r["path"]) for r in rows], chunksize=64),
                             total=len(rows), desc=f"[{name}] audio headers"))
        items = []
        for r, rec in zip(rows, recs):
            if isinstance(rec, str):
                st["drop_audio_unreadable"] += 1
                if st["drop_audio_unreadable"] <= 5:
                    logging.warning(f"[{name}] unreadable {r['path']}: {rec}")
                continue
            d = rec.duration
            if d < cfg.get("min_duration", 0.5) or d > cfg.get("max_duration", 30.0):
                st["drop_duration"] += 1
                continue
            items.append({**r, "rec": rec, "dur": d, "dataset": name})
        if st["drop_audio_unreadable"] > 0.05 * max(1, len(rows)):
            logging.error(f"[{name}] more than 5% of audio files are unreadable - check audio_root/audio_col")

        items = cap_hours(items, ds.get("max_hours"), seed)
        if role == "split":
            ho = ds.get("holdout", {})
            tr, dv, ts = split_holdout(items, ho.get("dev_hours", 3), ho.get("test_hours", 3), seed)
            per_split["train"] += tr
            per_split["dev"] += dv
            per_split["test"] += ts
            st.update(train_utts=len(tr), dev_utts=len(dv), test_utts=len(ts))
        else:
            per_split[ROLE_TO_SPLIT[role]] += items
            st[f"{role}_utts"] = len(items)
        st["hours_kept"] = round(hours(items), 2)
        stats["datasets"][name] = dict(st)

    # ---- text leakage between train and dev/test -------------------------------
    if cfg.get("drop_train_text_overlap", True):
        eval_texts = {i["text"] for s in SPLITS if s != "train" for i in per_split[s]}
        kept = [i for i in per_split["train"] if i["text"] not in eval_texts]
        removed = len(per_split["train"]) - len(kept)
        stats["dropped"]["train_text_overlap_with_eval"] = removed
        if removed:
            logging.warning(f"removed {removed} train utterances whose text also appears in dev/test")
        per_split["train"] = kept

    if args.pilot_hours:
        per_split["train"] = cap_hours(per_split["train"], args.pilot_hours, seed)
        logging.info(f"pilot mode: train capped to ~{args.pilot_hours} h")
    random.Random(seed).shuffle(per_split["train"])

    # ---- write manifests ---------------------------------------------------------------
    for s in SPLITS:
        its = per_split[s]
        if not its:
            continue
        recs = RecordingSet.from_recordings(i["rec"] for i in its)
        sups = SupervisionSet.from_segments(
            SupervisionSegment(
                id=i["id"], recording_id=i["id"], start=0.0, duration=i["dur"], channel=0, text=i["text"],
                speaker=i["speaker"] or i["dataset"], language="hi-en",
                custom={"dataset": i["dataset"], "script": script_profile(i["text"])},
            )
            for i in its
        )
        cuts = CutSet.from_manifests(recordings=recs, supervisions=sups).resample(sr)
        path = out / f"{s}_cuts.jsonl.gz"
        cuts.to_file(path)
        prof = Counter(script_profile(i["text"]) for i in its)
        stats[s] = {"utts": len(its), "hours": round(hours(its), 2), "script_profile": dict(prof),
                    "by_dataset_hours": {d: round(hours([i for i in its if i["dataset"] == d]), 2)
                                         for d in sorted({i["dataset"] for i in its})}}
        logging.info(f"wrote {path}: {stats[s]['utts']} utts, {stats[s]['hours']} h, scripts={dict(prof)}")

    with open(out / "train_text.txt", "w", encoding="utf-8") as f:
        for i in per_split["train"]:
            f.write(i["text"] + "\n")

    stats["text_drop_reasons"] = dict(norm.reason_counts)
    stats["top_unknown_chars"] = [(c, n, f"U+{ord(c):04X}") for c, n in norm.unknown_char_counts.most_common(30)]
    json.dump(stats, open(out / "stats.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    logging.info(f"text drop reasons: {dict(norm.reason_counts)}")
    if norm.unknown_char_counts:
        logging.warning(f"top unknown chars (utterances dropped unless unknown_chars=drop_char): "
                        f"{norm.unknown_char_counts.most_common(10)}")
    logging.info(f"done; stats in {out/'stats.json'}")


if __name__ == "__main__":
    main()
