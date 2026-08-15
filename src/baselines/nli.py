"""Multilingual NLI entailment baseline (T5, Tier-3 comparator).

Per response: split the answer into sentences (naive multilingual regex
splitter — documented limitation), score each sentence as hypothesis against
chunks of the Wikipedia reference as premise with an XNLI cross-encoder, and
take suspicion = 1 - max_chunk P(entailment). Sentence scores broadcast to
their characters; response score = max sentence suspicion.

Model: MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7
(multilingual NLI cross-encoder; the 03-PROTOCOL.md §3 "mDeBERTa-v3 XNLI"
comparator). Runs on CPU.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

NLI_MODEL_ID = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"

_SENT_RE = re.compile(r"[^.!?。？！\n]+[.!?。？！\n]*", re.UNICODE)


def sentence_spans(text: str) -> list[tuple[int, int]]:
    """Naive multilingual sentence spans covering the whole text."""
    spans = [(m.start(), m.end()) for m in _SENT_RE.finditer(text)]
    return [(s, e) for s, e in spans if text[s:e].strip()]


def chunk_reference(reference: str, max_chars: int = 1200) -> list[str]:
    """Split the reference into overlapping chunks small enough for the
    cross-encoder's premise slot."""
    ref = reference.strip()
    if not ref:
        return []
    step = max_chars // 2
    return [ref[i : i + max_chars] for i in range(0, len(ref), step)][:24]


@dataclass
class NliScorer:
    device: str = "cpu"
    batch_size: int = 16

    def __post_init__(self) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self._torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(NLI_MODEL_ID)
        self.model = AutoModelForSequenceClassification.from_pretrained(NLI_MODEL_ID)
        self.model.eval().to(self.device)
        # label order differs across NLI checkpoints — resolve from config
        self.entail_idx = {
            v.lower(): k for k, v in self.model.config.id2label.items()
        }["entailment"]

    def entailment_probs(self, pairs: list[tuple[str, str]]) -> np.ndarray:
        """P(entailment) for (premise, hypothesis) pairs."""
        torch = self._torch
        out = []
        for i in range(0, len(pairs), self.batch_size):
            batch = pairs[i : i + self.batch_size]
            enc = self.tokenizer(
                [p for p, _ in batch],
                [h for _, h in batch],
                truncation=True,
                max_length=512,
                padding=True,
                return_tensors="pt",
            ).to(self.device)
            with torch.no_grad():
                logits = self.model(**enc).logits
            probs = torch.softmax(logits, dim=-1)[:, self.entail_idx]
            out.append(probs.cpu().numpy())
        return np.concatenate(out) if out else np.array([])

    def score_response(
        self, answer: str, reference: str | None
    ) -> tuple[np.ndarray, float, int]:
        """Returns (char_scores, response_score, n_pairs_scored).

        No reference -> raises ValueError (caller must exclude and count,
        never silently score without evidence)."""
        if not reference or not reference.strip():
            raise ValueError("no reference document")
        sents = sentence_spans(answer)
        chunks = chunk_reference(reference)
        if not sents or not chunks:
            raise ValueError("empty sentences or reference chunks")
        pairs = [(c, answer[s:e]) for s, e in sents for c in chunks]
        probs = self.entailment_probs(pairs)
        char_scores = np.zeros(len(answer))
        resp = 0.0
        k = len(chunks)
        for i, (s, e) in enumerate(sents):
            best_entail = float(probs[i * k : (i + 1) * k].max())
            suspicion = 1.0 - best_entail
            char_scores[s:e] = suspicion
            resp = max(resp, suspicion)
        return char_scores, resp, len(pairs)
