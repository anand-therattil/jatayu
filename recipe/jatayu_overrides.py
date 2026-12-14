

# =============================================================================
# JATAYU OVERRIDES (appended by recipe/apply_recipe.py - do not edit by hand)
#
# icefall's zipformer scripts hard-code LibriSpeech cut-set names. Instead of
# patching every script, we point those names at our own manifests in
# --manifest-dir (data/fbank), written by scripts/prepare_data.py and
# scripts/compute_fbank.py:
#
#   train_all_shuf_cuts / train_clean_100_cuts  -> train_cuts.jsonl.gz
#   dev_clean_cuts   ("dev-clean"  in logs)     -> dev_cuts.jsonl.gz
#   dev_other_cuts   ("dev-other")              -> dev_open_cuts.jsonl.gz  (falls back to dev)
#   test_clean_cuts  ("test-clean")             -> test_cuts.jsonl.gz
#   test_other_cuts  ("test-other")             -> test_open_cuts.jsonl.gz (falls back to test)
# =============================================================================
def _jatayu_cuts(self, name, fallback=None):
    base = Path(self.args.manifest_dir)
    path = base / f"{name}_cuts.jsonl.gz"
    if not path.is_file() and fallback is not None:
        logging.warning(f"{path} not found; using {fallback}_cuts.jsonl.gz instead")
        path = base / f"{fallback}_cuts.jsonl.gz"
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found. Run scripts/prepare_data.py and scripts/compute_fbank.py first.")
    return self.load_manifest(str(path))


LibriSpeechAsrDataModule.train_all_shuf_cuts = lambda self: _jatayu_cuts(self, "train")
LibriSpeechAsrDataModule.train_clean_100_cuts = lambda self: _jatayu_cuts(self, "train")
LibriSpeechAsrDataModule.dev_clean_cuts = lambda self: _jatayu_cuts(self, "dev")
LibriSpeechAsrDataModule.dev_other_cuts = lambda self: _jatayu_cuts(self, "dev_open", fallback="dev")
LibriSpeechAsrDataModule.test_clean_cuts = lambda self: _jatayu_cuts(self, "test")
LibriSpeechAsrDataModule.test_other_cuts = lambda self: _jatayu_cuts(self, "test_open", fallback="test")
