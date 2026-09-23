"""Multilingual NLI entailment baseline (T5, Tier-3 comparator).

Per response: split the answer into sentences (regex splitter — documented
limitation); retrieve the top-k reference chunks per sentence by character
4-gram overlap (script-agnostic lexical retrieval, no model call); score
(chunk = premise, sentence = hypothesis) pairs with an XNLI cross-encoder;
suspicion = 1 - max_chunk P(entailment). Sentence scores broadcast to their
characters; response score = max sentence suspicion.

Model: MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7
(multilingual NLI cross-encoder; the 03-PROTOCOL.md §3 "mDeBERTa-v3 XNLI"
comparator). Runs on CPU.

Design revision 2026-09-23 — made BEFORE any full validation run (the only
earlier run was an 8-row smoke test, results/t5_nli_val), recorded here so
the baseline is not silently changed:
- sentence splitter adds Devanagari danda (। ॥) and Arabic ؟, and no longer
  splits on a decimal point ("3.5 cm") — review finding;
- premise chunks 1200 -> 600 chars (XNLI premises are short), 50% overlap;
- exhaustive all-chunk scoring (~13.7k pairs on validation, ~35 h on this
  CPU) replaced by top-k = 4 lexical retrieval per sentence;
- tokenizer truncation "only_first": the premise, never the hypothesis, is
  cut; hypotheses too long for the budget are counted and reported.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

NLI_MODEL_ID = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"

# A sentence ends at: . ! ? not preceded by a digit and followed by whitespace
# or end-of-text; a CJK / Devanagari / Arabic terminator; a newline run; or the
# end of the text. Matches partition the text (offsets are on the original).
_SENT_RE = re.compile(r".+?(?:(?<=\D)[.!?](?=\s|$)|[。？！।॥؟]|\n+|$)", re.S)

CHUNK_CHARS = 600
CHUNK_STEP = 300
MAX_CHUNKS = 400  # covers 120k chars of reference; longer articles are flagged


class NoReferenceError(ValueError):
    """No usable reference document — caller must exclude and count the row."""


def sentence_spans(text: str) -> list[tuple[int, int]]:
    """Sentence spans covering the whole text (whitespace-only spans dropped)."""
    spans = [(m.start(), m.end()) for m in _SENT_RE.finditer(text)]
    return [(s, e) for s, e in spans if text[s:e].strip()]


def chunk_reference(reference: str, max_chars: int = CHUNK_CHARS) -> tuple[list[str], bool]:
    """Overlapping chunks small enough for the cross-encoder's premise slot.
    Returns (chunks, truncated) — truncated when the article exceeds MAX_CHUNKS."""
    ref = " ".join(reference.split())
    if not ref:
        return [], False
    step = max(1, max_chars // 2)
    chunks = [ref[i : i + max_chars] for i in range(0, len(ref), step)]
    return chunks[:MAX_CHUNKS], len(chunks) > MAX_CHUNKS


def _char_ngrams(s: str, n: int = 4) -> set[str]:
    s = " ".join(s.casefold().split())
    if len(s) <= n:
        return {s} if s else set()
    return {s[i : i + n] for i in range(len(s) - n + 1)}


def rank_chunks(sentence: str, chunk_grams: list[set[str]], k: int) -> list[int]:
    """Indices of the k chunks containing the largest fraction of the
    sentence's character 4-grams (ties -> earlier chunk). No model involved."""
    q = _char_ngrams(sentence)
    if not q:
        return list(range(min(k, len(chunk_grams))))
    scored = sorted((-len(q & g) / len(q), i) for i, g in enumerate(chunk_grams))
    return [i for _, i in scored[:k]]


@dataclass
class NliScorer:
    device: str = "cpu"
    batch_size: int = 16
    top_k: int = 4
    max_length: int = 384
    threads: int | None = None
    n_long_hypotheses: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self._torch = torch
        if self.threads:
            torch.set_num_threads(self.threads)
        self.tokenizer = AutoTokenizer.from_pretrained(NLI_MODEL_ID)
        self.model = AutoModelForSequenceClassification.from_pretrained(NLI_MODEL_ID)
        self.model.eval().to(self.device)
        # label order differs across NLI checkpoints — resolve from config
        self.entail_idx = {
            v.lower(): k for k, v in self.model.config.id2label.items()
        }["entailment"]

    def _hyp_too_long(self, hypothesis: str) -> bool:
        n = len(self.tokenizer(hypothesis, add_special_tokens=False)["input_ids"])
        return n > self.max_length - 32  # leave room for specials + some premise

    def entailment_probs(self, pairs: list[tuple[str, str]]) -> np.ndarray:
        """P(entailment) for (premise, hypothesis) pairs. The premise is
        truncated ("only_first"); a hypothesis that alone exceeds the budget
        is truncated with "longest_first" and counted."""
        torch = self._torch
        out = np.empty(len(pairs))
        long_flags = [self._hyp_too_long(h) for _, h in pairs]
        self.n_long_hypotheses += sum(long_flags)
        for flag in (False, True):
            idx = [i for i, f in enumerate(long_flags) if f == flag]
            for start in range(0, len(idx), self.batch_size):
                bi = idx[start : start + self.batch_size]
                enc = self.tokenizer(
                    [pairs[i][0] for i in bi],
                    [pairs[i][1] for i in bi],
                    truncation="longest_first" if flag else "only_first",
                    max_length=self.max_length,
                    padding=True,
                    return_tensors="pt",
                ).to(self.device)
                with torch.no_grad():
                    logits = self.model(**enc).logits
                probs = torch.softmax(logits, dim=-1)[:, self.entail_idx].cpu().numpy()
                out[bi] = probs
        return out

    def score_response(
        self, answer: str, reference: str | None
    ) -> tuple[np.ndarray, float, dict[str, int | bool]]:
        """Returns (char_scores, response_score, stats).

        No reference -> NoReferenceError (caller must exclude and count, never
        score without evidence)."""
        if not reference or not reference.strip():
            raise NoReferenceError("no reference document")
        sents = sentence_spans(answer)
        chunks, truncated = chunk_reference(reference)
        if not sents or not chunks:
            raise NoReferenceError("empty sentences or reference chunks")
        chunk_grams = [_char_ngrams(c) for c in chunks]
        pairs: list[tuple[str, str]] = []
        owner: list[int] = []
        for si, (s, e) in enumerate(sents):
            for ci in rank_chunks(answer[s:e], chunk_grams, self.top_k):
                pairs.append((chunks[ci], answer[s:e]))
                owner.append(si)
        probs = self.entailment_probs(pairs)
        char_scores = np.zeros(len(answer))
        resp = 0.0
        owner_arr = np.asarray(owner)
        for si, (s, e) in enumerate(sents):
            suspicion = 1.0 - float(probs[owner_arr == si].max())
            char_scores[s:e] = suspicion
            resp = max(resp, suspicion)
        stats: dict[str, int | bool] = {
            "n_pairs": len(pairs),
            "n_sentences": len(sents),
            "n_chunks": len(chunks),
            "reference_truncated": truncated,
        }
        return char_scores, resp, stats
