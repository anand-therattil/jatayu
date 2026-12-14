# jatayu

Streaming Hindi + English (code-switched) speech recognition.

Baseline model: causal **Zipformer-small transducer** from [icefall](https://github.com/k2-fsa/icefall)
(about 24.5M parameters with a 1000-piece vocabulary), trained on one GPU, deployable with sherpa-onnx.

```
audio 16 kHz -> fbank (80-dim, 100 Hz) -> conv embed (50 Hz, 192-dim)
             -> causal Zipformer encoder (25 Hz, 256-dim) -> joiner <- prediction net <- previous tokens
```

Streaming chunk = 16 frames at 50 Hz = 320 ms (training samples 16/32/64/full-context chunks, so one
model supports several latencies; left context 128 frames = 2.56 s at decode time).

## Layout

| Path | What |
|---|---|
| `jatayu/text_norm.py` | Hindi+English text normalizer (tested) |
| `configs/data.example.yaml` | datasets, roles, normalization policy |
| `configs/spelling_map.tsv` | word-level spelling variants (Aadhaar etc.) |
| `scripts/prepare_data.py` | CSV + audio -> lhotse manifests, train/dev/test split, leakage removal, stats |
| `scripts/train_tokenizer.py` | SentencePiece unigram model in icefall layout (`<blk>`=0, `<sos/eos>`=1, `<unk>`=2) |
| `scripts/compute_fbank.py` | 80-dim fbank features |
| `recipe/apply_recipe.py` | builds `icefall/egs/jatayu/ASR` from the stock zipformer recipe |
| `scripts/train.sh` `decode.sh` `streaming_decode.sh` `export_onnx.sh` | training, evaluation, ONNX export |
| `tests/` | normalizer unit tests + end-to-end data-pipeline smoke test on generated audio |

## Quickstart (on the training server)

```bash
git clone <this repo> && cd jatayu
chmod +x scripts/*.sh scripts/*.py recipe/*.py     # exec bits can be lost when files are copied around

# 0. torch + k2 must match your CUDA. Install them first:
#    https://pytorch.org/get-started/locally/
#    https://k2-fsa.github.io/k2/installation/from_wheels.html
# 1. clone icefall (pinned commit), install deps, build the recipe, check the environment
scripts/setup_server.sh

# 2. describe your data
cp configs/data.example.yaml configs/data.yaml      # edit paths / column names / roles

# 3. pilot first (about 100 h): checks the whole pipeline before the long run
JOBS=16 scripts/prepare_all.sh --pilot-hours 100
NUM_EPOCHS=15 EXP_DIR=exp/pilot scripts/train.sh

# 4. full run
JOBS=16 scripts/prepare_all.sh
NUM_EPOCHS=40 scripts/train.sh

# 5. evaluate and export
EPOCH=40 AVG=8 scripts/decode.sh
EPOCH=40 AVG=8 scripts/streaming_decode.sh
EPOCH=40 AVG=8 scripts/export_onnx.sh
```

Step 3 rewrites `data/`; rerun `prepare_all.sh` without `--pilot-hours` (delete `data/` first) for the full run.
Defaults live in `scripts/_common.sh`; override with environment variables or `configs/train.env`.

## Data format

Each dataset is a CSV with an audio path column and a transcript column (names or integer indices, see
`configs/data.example.yaml`). Audio may be any sample rate (resampled lazily to 16 kHz; first channel only).
Roles: `train`, `split` (hold out dev/test hours by speaker, rest to train), `dev`, `test`,
`dev_open`, `test_open`. Decoding reports them as `dev-clean`=dev, `dev-other`=dev_open,
`test-clean`=test, `test-other`=test_open (icefall's names; see `recipe/jatayu_overrides.py`).

`prepare_data.py` also: drops unreadable audio and bad durations, removes train utterances whose text appears
in dev/test, and writes `data/manifests/stats.json` (hours per split/dataset, script mix, drop reasons,
unknown characters). **Read it before training.**

## Decisions to make before the full run

1. **Digits** (`normalization.digits`): `keep` trains on digit tokens, which only works if the transcripts
   write digits the way they are spoken. Otherwise verbalize numbers or use `drop`.
2. **Symbols** such as `%`, `₹`, `&` drop the utterance by default; map them with `symbol_map`.
3. **English words in Devanagari** in open-source data conflict with your Latin-script convention. Convert
   them or leave those sets out of training.
4. **Nukta / chandrabindu**: `keep` by default; `strip` / `to_anusvara` merge common annotation variants.
5. **Synthetic share**: ~80% of your hours is synthetic. Cap it with `max_hours` on that dataset so real
   speech dominates, and keep a real-speech dev set (the `split` role does this for the studio data).

## Training notes

- `MAX_DURATION` (seconds of audio per batch) is the main memory knob. Rough starting points:
  16 GB -> 300, 24 GB -> 500, 48 GB -> 900. icefall checks the worst batches for OOM at startup.
- fp16 is on by default; set `USE_FP16=0 EXTRA_TRAIN_ARGS="--use-bf16 1"` on GPUs with bf16.
- Resume: `START_EPOCH=<last finished epoch + 1> scripts/train.sh`.
- Monitor: `tensorboard --logdir exp/zipformer_small_causal/tensorboard`.
- Measure time per epoch in the pilot run before choosing `NUM_EPOCHS` for the full run.
- Features are precomputed without speed perturbation (about 20-30 GB per 1000 h). Add
  `--speed-perturb` to `compute_fbank.py` for 3x data at 3x storage, or use `--on-the-fly-feats 1`
  via `EXTRA_TRAIN_ARGS` (CPU-bound; `recipe/apply_recipe.py` patches the frame filter for it).

## What was verified

- Normalizer unit tests and the data pipeline (`python -m pytest tests/`): mixed sample rates, stereo,
  unreadable files, bad symbols, speaker-level split, leakage removal, tokenizer, fbank, batch loading.
- The recipe overlay compiles against the pinned icefall commit and its data module resolves
  train/dev/test from our manifests.
- The small causal model builds on CPU: 24.53M parameters (encoder 21.72M); a 4 s clip gives conv-embed
  output (196, 192) and encoder output (98, 256), i.e. about 25 frames per second.

**Not verified here:** an actual training step (needs k2 and a GPU, neither available in the build
environment) and your real data. Run the 100 h pilot first.
