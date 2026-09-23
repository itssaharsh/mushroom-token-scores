"""Tier-0/Tier-1 baselines: degenerate floors and confound controls (T4, C3).

`unigram_freq` is the load-bearing control (H5): per-character suspicion =
negative Zipf frequency of the containing word, from wordfreq's language-
matched corpora — the model is never consulted. If the token-score signals do
not beat this, "confidence" is largely a rare-token detector.

Language coverage (measured at install, 2026-08-15): wordfreq supports 13/14
Mu-SHROOM languages; Basque (EU, test-only surprise language) is NOT covered
and is reported as "confound unavailable" there, never silently defaulted.
"""

from __future__ import annotations

import unicodedata
import zlib

import numpy as np

from src.signals.base import ScoredRecord

WORDFREQ_LANGS = {
    "AR", "CA", "CS", "DE", "EN", "ES", "FA", "FI", "FR", "HI", "IT", "SV", "ZH",
}

def _is_word_char(ch: str) -> bool:
    """Word characters: letters, numbers, COMBINING MARKS (category M: Devanagari
    vowel signs and virama, Arabic harakat), underscore, and ZWNJ (U+200C,
    word-internal in Persian). Python's ``\\w`` excludes category M and split
    every Hindi word into consonant fragments (review finding 2026-09-23;
    corrected before any number was published)."""
    return ch == "_" or ch == "\u200c" or unicodedata.category(ch)[0] in ("L", "M", "N")


def _word_spans(text: str, lang: str) -> list[tuple[int, int, str]]:
    """(start, end, word) spans. ZH uses jieba (no whitespace word boundaries);
    everything else uses a unicode-category scan (see _is_word_char)."""
    if lang == "ZH":
        import jieba

        out = []
        for word, s, e in jieba.tokenize(text):
            if any(unicodedata.category(c)[0] in ("L", "N") for c in word):
                out.append((s, e, word))
        return out
    spans: list[tuple[int, int, str]] = []
    start: int | None = None
    for i, ch in enumerate(text):
        if _is_word_char(ch):
            if start is None:
                start = i
        elif start is not None:
            spans.append((start, i, text[start:i]))
            start = None
    if start is not None:
        spans.append((start, len(text), text[start:]))
    return spans


def _fill(scores: np.ndarray) -> np.ndarray:
    """Nearest-left fill for chars outside words (same rule as align.py)."""
    out = scores.copy()
    for c in range(1, len(out)):
        if np.isnan(out[c]):
            out[c] = out[c - 1]
    for c in range(len(out) - 2, -1, -1):
        if np.isnan(out[c]):
            out[c] = out[c + 1]
    if np.isnan(out).any():  # no words at all
        out[:] = 0.0
    return out


def unigram_freq(rec: ScoredRecord) -> np.ndarray:
    """Suspicion = -Zipf(word). Unseen words get Zipf 0 (max suspicion 0->8).
    Raises for languages without wordfreq coverage — callers must exclude and
    report, not default."""
    from wordfreq import zipf_frequency

    if rec.lang not in WORDFREQ_LANGS:
        raise ValueError(f"no wordfreq corpus for lang {rec.lang}")
    out = np.full(len(rec.text), np.nan)
    for s, e, w in _word_spans(rec.text, rec.lang):
        z = zipf_frequency(w.lower(), rec.lang.lower())
        out[s:e] = -z
    return _fill(out)


def is_content_word(rec: ScoredRecord) -> np.ndarray:
    """Suspicion 1.0 for content words, 0.0 for stopwords/function words."""
    import stopwordsiso

    sw = stopwordsiso.stopwords(rec.lang.lower())
    out = np.full(len(rec.text), np.nan)
    for s, e, w in _word_spans(rec.text, rec.lang):
        out[s:e] = 0.0 if w.lower() in sw else 1.0
    return _fill(out)


def position(rec: ScoredRecord) -> np.ndarray:
    """Relative char position — controls 'hallucinations come late'."""
    n = len(rec.text)
    return np.arange(n) / max(1, n - 1)


def length_only(rec: ScoredRecord) -> np.ndarray:
    """Constant response length — only meaningful pooled across responses."""
    return np.full(len(rec.text), float(len(rec.text)))


def random_scores(rec: ScoredRecord, seed: int = 0) -> np.ndarray:
    """Seeded from (seed, crc32(id)). Python's str hash() is salted per process
    and made this baseline irreproducible across runs (fixed 2026-09-23)."""
    rng = np.random.default_rng([seed, zlib.crc32(rec.id.encode("utf-8"))])
    return rng.uniform(size=len(rec.text))


def token_length_chars(rec: ScoredRecord) -> np.ndarray:
    """Residualization feature: length (in chars) of the covering token."""
    out = np.full(len(rec.text), np.nan)
    counts: dict[int, int] = {}
    for owners in rec.alignment.char_token_map:
        for t in owners:
            counts[t] = counts.get(t, 0) + 1
    for c, owners in enumerate(rec.alignment.char_token_map):
        if owners:
            out[c] = float(np.mean([counts[t] for t in owners]))
    return _fill(out)


CONFOUND_SIGNALS = {
    "unigram_freq": unigram_freq,
    "is_content_word": is_content_word,
    "position_only": position,
    "length_only": length_only,
    "random": random_scores,
}
