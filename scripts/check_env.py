#!/usr/bin/env python3
"""Verify the training environment (torch, CUDA, k2, lhotse, icefall, sentencepiece)."""
import importlib
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, os.environ.get("ICEFALL_DIR", str(REPO / "icefall")))

ok = True
for mod in ("torch", "k2", "lhotse", "sentencepiece", "icefall", "kaldialign", "onnx", "onnxruntime", "soundfile"):
    try:
        m = importlib.import_module(mod)
        print(f"ok      {mod:14s} {getattr(m, '__version__', '')}")
    except Exception as e:  # noqa: BLE001
        ok = False
        print(f"MISSING {mod:14s} {type(e).__name__}: {e}")

try:
    import torch

    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        print(f"GPU     {p.name}, {p.total_memory / 2**30:.1f} GiB, {torch.cuda.device_count()} device(s)")
    else:
        ok = False
        print("MISSING CUDA GPU (torch.cuda.is_available() is False)")
except Exception:  # noqa: BLE001
    pass
sys.exit(0 if ok else 1)
