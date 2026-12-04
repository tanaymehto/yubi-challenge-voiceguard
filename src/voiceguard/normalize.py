"""Text normalisation shared by rules and the classifier.

Goal: make evasive spellings look like their plain form *before* detection, so
"p@y  0r  3lse", "P A Y", "paaaay" and zero-width-joined text are scored the
same as "pay or else". ASR transcripts also spell digits as words, so PII rules
get a digits view of the text.
"""
from __future__ import annotations

import re
import unicodedata
from functools import lru_cache

_ZERO_WIDTH = re.compile("[​‌‍⁠﻿­]")
_LEET = str.maketrans({"@": "a", "4": "a", "3": "e", "1": "i", "!": "i", "0": "o", "$": "s", "5": "s", "7": "t", "|": "i"})
_REPEAT = re.compile(r"([a-z])\1{2,}")  # letters only: "5000" must stay "5000"
# "p a y" / "p.a.y" / "p-a-y": 3+ single letters separated by one space or punctuation
_SPACED = re.compile(r"\b(?:[a-z][\s.\-_*]){2,}[a-z]\b")
_WS = re.compile(r"\s+")

_NUM_WORDS = {
    "zero": "0", "oh": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
    # common Hindi digit words seen in Hinglish ASR output
    "ek": "1", "do": "2", "teen": "3", "char": "4", "paanch": "5", "chhe": "6",
    "saat": "7", "aath": "8", "nau": "9", "shunya": "0",
}
_NUM_WORD_RE = re.compile(r"\b(" + "|".join(sorted(_NUM_WORDS, key=len, reverse=True)) + r")\b")
_DOUBLE_RE = re.compile(r"\b(double|triple)\s+(\d)\b")


MAX_CHARS = 4000  # bounds regex work per turn (defends against pathological inputs)


def basic(text: str) -> str:
    """Unicode-normalise, drop invisible characters, lowercase, squash whitespace."""
    text = unicodedata.normalize("NFKC", (text or "")[:MAX_CHARS])
    text = _ZERO_WIDTH.sub("", text)
    return _WS.sub(" ", text).strip().lower()


def _despace(match: re.Match[str]) -> str:
    return re.sub(r"[\s.\-_*]", "", match.group(0))


_WORD_WITH_LETTER = re.compile(r"\S*[a-z]\S*")


@lru_cache(maxsize=262_144)
def for_detection(text: str) -> str:
    """Aggressive view used for semantic detection (not for PII digit checks).

    Cached: every rule and the classifier ask for the same view of the same
    turn, so it is computed once per distinct text (pure function, so caching
    cannot change results)."""
    t = basic(text)
    # de-leet only inside tokens that contain letters, so plain numbers ("Rs 5000") survive
    t = _WORD_WITH_LETTER.sub(lambda m: m.group(0).translate(_LEET), t)
    t = _SPACED.sub(_despace, t)
    t = _REPEAT.sub(r"\1\1", t)
    return t


@lru_cache(maxsize=65_536)
def digits_view(text: str) -> str:
    """Spoken digits to numerals: 'four four one seven' -> '4 4 1 7', 'double 5' -> '5 5'."""
    t = basic(text)
    t = _NUM_WORD_RE.sub(lambda m: _NUM_WORDS[m.group(1)], t)
    t = _DOUBLE_RE.sub(lambda m: " ".join([m.group(2)] * (2 if m.group(1) == "double" else 3)), t)
    return t


def digit_runs(text: str, min_len: int, max_len: int) -> list[str]:
    """Contiguous digit sequences allowing single space/hyphen separators."""
    out = []
    for m in re.finditer(r"\d(?:[\s\-]?\d)+", text):
        digits = re.sub(r"\D", "", m.group(0))
        # Runs longer than max_len are deliberately NOT sliced into windows:
        # checksums like Luhn pass ~10% of random strings, so windowing a long
        # run would manufacture false positives.
        if min_len <= len(digits) <= max_len:
            out.append(digits)
    return out
