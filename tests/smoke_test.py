"""End-to-end smoke test of the data pipeline on generated audio (no GPU, no icefall needed).

  python -m pytest -q tests/smoke_test.py
Generates ~2 minutes of fake audio at mixed sample rates, then runs
prepare_data -> train_tokenizer -> compute_fbank and loads a training batch.
"""
import csv
import json
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import yaml

REPO = Path(__file__).resolve().parents[1]

HI = "जी सर आपका खाता बैंक में है के लिए और चाहिए होगा लगेगा कृपया धन्यवाद नमस्ते आधार पैन जमा निकासी".split()
EN = "digital KYC PAN Aadhaar verification income proof bank statement document balance account".split()


def make_sentences(n, rng, prefix=""):
    out = []
    for i in range(n):
        words = [rng.choice(HI if rng.random() < 0.6 else EN) for _ in range(rng.randint(4, 9))]
        out.append(prefix + " ".join(words) + rng.choice(["।", ",", "", "!"]))
    return out


def write_dataset(root: Path, name, sentences, rates, speakers=None, seed=0):
    rng = np.random.default_rng(seed)
    d = root / name
    d.mkdir(parents=True)
    rows = []
    for i, text in enumerate(sentences):
        sr = rates[i % len(rates)]
        dur = float(rng.uniform(1.5, 5.0))
        n = int(sr * dur)
        wav = (0.1 * rng.standard_normal(n)).astype("float32")
        if i == 3:  # one stereo file to exercise channel handling
            wav = np.stack([wav, wav], axis=1)
        rel = f"{name}_{i:04d}.wav"
        sf.write(d / rel, wav, sr)
        rows.append([rel, text, (speakers[i % len(speakers)] if speakers else "")])
    rows.append(["missing_file.wav", "यह फाइल नहीं है", ""])  # unreadable audio
    rows.append([f"{name}_0000.wav", "price ₹500 है", ""])  # unknown char -> dropped
    rows.append([f"{name}_0000.wav", "।।", ""])  # empty after normalization
    with open(d / "meta.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["audio_path", "text", "speaker"])
        w.writerows(rows)
    return d


@pytest.fixture(scope="module")
def workdir(tmp_path_factory):
    root = tmp_path_factory.mktemp("jatayu_smoke")
    rng = random.Random(0)
    syn = make_sentences(80, rng)
    studio = make_sentences(90, rng, prefix="")
    studio[0] = syn[0]  # a sentence shared across datasets -> tests leakage removal
    openset = make_sentences(10, rng)
    write_dataset(root, "synthetic", syn, [16000, 22050, 24000], seed=1)
    write_dataset(root, "studio", studio, [16000, 44100], speakers=[f"spk{i}" for i in range(15)], seed=2)
    write_dataset(root, "open_eval", openset, [16000], seed=3)
    cfg = {
        "target_sample_rate": 16000, "min_duration": 0.5, "max_duration": 30.0, "seed": 1,
        "normalization": {"nukta": "keep", "chandrabindu": "keep", "digits": "keep",
                          "unknown_chars": "drop_utt", "spelling_map": str(REPO / "configs/spelling_map.tsv"),
                          "symbol_map": {}},
        "drop_train_text_overlap": True,
        "datasets": [
            {"name": "synthetic", "csv": str(root / "synthetic/meta.csv"), "audio_root": str(root / "synthetic"),
             "audio_col": "audio_path", "text_col": "text", "role": "train"},
            {"name": "studio", "csv": str(root / "studio/meta.csv"), "audio_root": str(root / "studio"),
             "audio_col": "audio_path", "text_col": "text", "speaker_col": "speaker", "role": "split",
             "holdout": {"dev_hours": 0.01, "test_hours": 0.01}},
            {"name": "open_eval", "csv": str(root / "open_eval/meta.csv"), "audio_root": str(root / "open_eval"),
             "audio_col": 0, "text_col": 1, "header": True, "role": "test_open"},
        ],
    }
    yaml.safe_dump(cfg, open(root / "data.yaml", "w", encoding="utf-8"), allow_unicode=True)
    return root


def run(*args):
    r = subprocess.run([sys.executable, *map(str, args)], capture_output=True, text=True, cwd=REPO)
    assert r.returncode == 0, r.stdout + r.stderr
    return r.stdout + r.stderr


def test_pipeline(workdir):
    man, fb, lang = workdir / "manifests", workdir / "fbank", workdir / "lang"
    out = run("scripts/prepare_data.py", "--config", workdir / "data.yaml", "--out", man, "--num-jobs", 2)
    stats = json.load(open(man / "stats.json", encoding="utf-8"))
    assert stats["datasets"]["synthetic"]["drop_audio_unreadable"] == 1
    assert stats["text_drop_reasons"]["unknown_char"] == 3  # one rupee-sign row per dataset
    assert stats["text_drop_reasons"]["empty"] == 3
    for split in ("train", "dev", "test", "test_open"):
        assert (man / f"{split}_cuts.jsonl.gz").exists(), split
    assert stats["dropped"]["train_text_overlap_with_eval"] >= 1

    # nothing from dev/test leaks into train
    from lhotse import CutSet

    texts = lambda s: {c.supervisions[0].text for c in CutSet.from_file(man / f"{s}_cuts.jsonl.gz")}  # noqa: E731
    train = texts("train")
    assert not (train & texts("dev")) and not (train & texts("test"))
    # speakers are not shared between dev/test/train (studio split is by speaker)
    spk = lambda s: {c.supervisions[0].speaker for c in CutSet.from_file(man / f"{s}_cuts.jsonl.gz")}  # noqa: E731
    assert not (spk("dev") & spk("test"))
    # normalized text has no punctuation / uppercase
    for t in train:
        assert t == t.lower() and "," not in t and "।" not in t

    out = run("scripts/train_tokenizer.py", "--text", man / "train_text.txt", "--vocab-size", 60,
              "--lang-dir", lang, "--cuts", man / "train_cuts.jsonl.gz")
    assert "tokens/second" in out
    toks = (lang / "tokens.txt").read_text(encoding="utf-8").splitlines()
    assert toks[0] == "<blk> 0" and toks[1] == "<sos/eos> 1" and toks[2].endswith(" 2")

    run("scripts/compute_fbank.py", "--manifests", man, "--out", fb, "--num-jobs", 2)
    cuts = CutSet.from_file(fb / "train_cuts.jsonl.gz")
    c = next(iter(cuts))
    assert c.has_features and c.features.num_features == 80 and c.sampling_rate == 16000

    # a training batch exactly as icefall builds it
    from lhotse.dataset import DynamicBucketingSampler, K2SpeechRecognitionDataset, PrecomputedFeatures
    from torch.utils.data import DataLoader

    ds = K2SpeechRecognitionDataset(input_strategy=PrecomputedFeatures(), return_cuts=True)
    dl = DataLoader(ds, sampler=DynamicBucketingSampler(cuts, max_duration=60, shuffle=False), batch_size=None)
    batch = next(iter(dl))
    assert batch["inputs"].shape[-1] == 80 and len(batch["supervisions"]["text"]) == batch["inputs"].shape[0]
