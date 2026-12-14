"""Text normalization for Hindi (Devanagari) + English (Latin) code-switched ASR.

Convention enforced here (matches the transcripts in the project):
  * Hindi words are written in Devanagari, English words in lowercase Latin.
  * No punctuation (including the danda "।"), single spaces between words.
  * Only these characters survive: Devanagari letters/marks, a-z, 0-9, and an
    apostrophe inside a Latin word (don't).

Everything else is handled by an explicit policy so that no utterance is changed
silently: see NormConfig.
"""
from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional

_ZERO_WIDTH = dict.fromkeys(map(ord, "​‌‍⁠﻿"), None)
_APOSTROPHES = dict.fromkeys(map(ord, "‘’ʼ`´"), "'")
_DEVANAGARI_DIGITS = {ord(c): str(i) for i, c in enumerate("०१२३४५६७८९")}

NUKTA = "़"
CHANDRABINDU = "ँ"
ANUSVARA = "ं"
_DANDAS = {"।", "॥", "॰"}  # danda, double danda, abbreviation sign

_WS = re.compile(r"\s+")


def is_devanagari(ch: str) -> bool:
    return "ऀ" <= ch <= "ॿ" and ch not in _DANDAS


def is_latin_letter(ch: str) -> bool:
    return "a" <= ch <= "z" or "A" <= ch <= "Z"


@dataclass
class NormConfig:
    nukta: str = "keep"  # keep | strip
    chandrabindu: str = "keep"  # keep | to_anusvara
    digits: str = "keep"  # keep | drop (drop the utterance)
    unknown_chars: str = "drop_utt"  # drop_utt | drop_char
    symbol_map: Dict[str, str] = field(default_factory=dict)  # e.g. {"%": " percent "}
    spelling_map: Dict[str, str] = field(default_factory=dict)

    def __post_init__(self):
        assert self.nukta in ("keep", "strip")
        assert self.chandrabindu in ("keep", "to_anusvara")
        assert self.digits in ("keep", "drop")
        assert self.unknown_chars in ("drop_utt", "drop_char")


def load_spelling_map(path: Optional[str]) -> Dict[str, str]:
    mapping: Dict[str, str] = {}
    if not path:
        return mapping
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) != 2:
            raise ValueError(f"{path}: expected 'variant<TAB>canonical', got: {line!r}")
        mapping[parts[0].strip().lower()] = parts[1].strip().lower()
    return mapping


@dataclass
class NormResult:
    text: Optional[str]  # None when the utterance is dropped
    reason: Optional[str] = None  # why it was dropped


class TextNormalizer:
    def __init__(self, cfg: Optional[NormConfig] = None):
        self.cfg = cfg or NormConfig()
        self.unknown_char_counts: Counter = Counter()
        self.reason_counts: Counter = Counter()

    # ------------------------------------------------------------------
    def normalize(self, text: str) -> NormResult:
        res = self._normalize(text)
        if res.reason:
            self.reason_counts[res.reason] += 1
        return res

    def __call__(self, text: str) -> Optional[str]:
        return self.normalize(text).text

    # ------------------------------------------------------------------
    def _normalize(self, text: str) -> NormResult:
        cfg = self.cfg
        if text is None:
            return NormResult(None, "empty")
        text = unicodedata.normalize("NFC", text)
        text = text.translate(_ZERO_WIDTH).translate(_APOSTROPHES)
        text = text.translate(_DEVANAGARI_DIGITS)
        if cfg.nukta == "strip":
            text = text.replace(NUKTA, "")
        if cfg.chandrabindu == "to_anusvara":
            text = text.replace(CHANDRABINDU, ANUSVARA)
        text = text.lower()

        out = []
        n = len(text)
        has_digit = False
        for i, ch in enumerate(text):
            if is_devanagari(ch) or "a" <= ch <= "z":
                out.append(ch)
            elif "0" <= ch <= "9":
                has_digit = True
                out.append(ch)
            elif ch == "'":
                prev_ok = i > 0 and "a" <= text[i - 1] <= "z"
                next_ok = i + 1 < n and "a" <= text[i + 1] <= "z"
                out.append("'" if prev_ok and next_ok else " ")
            elif ch.isspace() or ch in _DANDAS:
                out.append(" ")
            elif ch in cfg.symbol_map:
                out.append(cfg.symbol_map[ch])
            else:
                cat = unicodedata.category(ch)
                if cat.startswith("P") or cat.startswith("Z") or cat.startswith("C"):
                    out.append(" ")  # punctuation / separators / control chars
                else:
                    self.unknown_char_counts[ch] += 1
                    if cfg.unknown_chars == "drop_utt":
                        return NormResult(None, "unknown_char")
                    out.append(" ")

        if has_digit and cfg.digits == "drop":
            return NormResult(None, "has_digit")

        words = _WS.sub(" ", "".join(out)).strip().split(" ")
        words = [cfg.spelling_map.get(w, w) for w in words if w]
        if not words:
            return NormResult(None, "empty")
        return NormResult(" ".join(words))


def script_profile(text: str) -> str:
    """'hi' (Devanagari only), 'en' (Latin only), 'mixed', or 'other'."""
    dev = any(is_devanagari(c) for c in text)
    lat = any(is_latin_letter(c) for c in text)
    if dev and lat:
        return "mixed"
    if dev:
        return "hi"
    if lat:
        return "en"
    return "other"
