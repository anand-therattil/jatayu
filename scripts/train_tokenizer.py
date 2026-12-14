#!/usr/bin/env python3
"""Train the SentencePiece model in the layout icefall's zipformer recipe expects.

  data/lang_bpe_<V>/bpe.model, tokens.txt   (ids: <blk>=0, <sos/eos>=1, <unk>=2)

Usage:
  python scripts/train_tokenizer.py --text data/manifests/train_text.txt \
      --vocab-size 1000 --lang-dir data/lang_bpe_1000 \
      [--cuts data/manifests/train_cuts.jsonl.gz --dev-text ...]
"""
import argparse
import sys
import tempfile
from pathlib import Path

import sentencepiece as spm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", required=True, help="one normalized sentence per line")
    ap.add_argument("--vocab-size", type=int, default=1000)
    ap.add_argument("--lang-dir", required=True)
    ap.add_argument("--model-type", default="unigram", choices=["unigram", "bpe"])
    ap.add_argument("--no-dedup", action="store_true", help="keep duplicate sentences (default: dedupe)")
    ap.add_argument("--cuts", help="optional cuts manifest to report tokens/second against the 25 Hz output rate")
    args = ap.parse_args()

    lang = Path(args.lang_dir)
    lang.mkdir(parents=True, exist_ok=True)
    lines = [l.strip() for l in open(args.text, encoding="utf-8") if l.strip()]
    n_all = len(lines)
    if not args.no_dedup:
        lines = list(dict.fromkeys(lines))  # heavy sentence repetition (e.g. TTS data) would skew pieces
    print(f"tokenizer text: {len(lines)} sentences ({n_all - len(lines)} duplicates removed)")

    with tempfile.NamedTemporaryFile("w", suffix=".txt", encoding="utf-8", delete=False) as f:
        f.write("\n".join(lines) + "\n")
        tmp = f.name

    prefix = str(lang / f"{args.model_type}_{args.vocab_size}")
    spm.SentencePieceTrainer.train(
        input=tmp,
        vocab_size=args.vocab_size,
        model_type=args.model_type,
        model_prefix=prefix,
        input_sentence_size=100_000_000,
        character_coverage=1.0,
        user_defined_symbols=["<blk>", "<sos/eos>"],
        unk_id=2,
        bos_id=-1,
        eos_id=-1,
        normalization_rule_name="identity",  # text is already normalized by jatayu.text_norm
    )
    (lang / "bpe.model").write_bytes(Path(prefix + ".model").read_bytes())

    sp = spm.SentencePieceProcessor()
    sp.load(str(lang / "bpe.model"))
    assert sp.piece_to_id("<blk>") == 0 and sp.piece_to_id("<sos/eos>") == 1 and sp.unk_id() == 2
    with open(lang / "tokens.txt", "w", encoding="utf-8") as f:
        for i in range(sp.get_piece_size()):
            f.write(f"{sp.id_to_piece(i)} {i}\n")

    # ---- diagnostics -----------------------------------------------------------------
    sample = lines[:200000]
    ids = sp.encode(sample)
    n_tok = sum(map(len, ids))
    n_word = sum(len(s.split()) for s in sample)
    n_unk = sum(i == 2 for x in ids for i in x)
    print(f"vocab={sp.get_piece_size()}  tokens/word={n_tok / max(1, n_word):.2f}  unk rate={n_unk / max(1, n_tok):.5f}")

    if args.cuts:
        from lhotse import CutSet

        rates = []
        for c in CutSet.from_file(args.cuts).subset(first=50000):
            rates.append(len(sp.encode(c.supervisions[0].text)) / c.duration)
        rates.sort()
        q = lambda p: rates[min(len(rates) - 1, int(p * len(rates)))]  # noqa: E731
        print(f"tokens/second: median={q(.5):.1f} p99={q(.99):.1f} max={rates[-1]:.1f}  (encoder output = 25 frames/s; must stay well below)")
        if rates[-1] > 20:
            print("WARNING: some utterances have >20 tokens/s; they will be filtered by the training script.", file=sys.stderr)


if __name__ == "__main__":
    main()
