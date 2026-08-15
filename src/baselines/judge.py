"""LLM-judge baseline (T5). Must be a STRONG baseline (01-GUARDRAILS.md §7.3).

- Reference document: the row's Wikipedia article, fetched once and cached.
- >= 2 prompt variants: direct span extraction, and claim-decompose-then-verify.
- Structured output (output_config.format json_schema) so span JSON is
  schema-guaranteed; spans are returned as VERBATIM QUOTES and located in the
  text by string search — quotes that cannot be located are counted as parse
  failures, never silently dropped.
- Disk cache keyed by hash(model, prompt variant, params, input) so re-runs
  are free and deterministic.
- Cost accounting: prompt/completion tokens, latency, USD per call.

Pricing source: claude-api skill model table (cached 2026-06-24) — recorded in
PRICES with that date; cost.json carries the price date. NOT hardcoded from
memory.

NOTE ON SPEND: importing this module is free; calling `judge_record` spends
API budget. scripts/03_baselines.py gates on an explicit --i-understand-cost
flag plus an available credential.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path

from src.common import CACHE_DIR

DEFAULT_MODEL = "claude-opus-5"

# USD per 1M tokens; source: claude-api skill "Current Models" table, cache
# date 2026-06-24. Re-verify on platform.claude.com before the paper's cost
# figures are finalized.
PRICES_DATE = "2026-06-24"
PRICES = {
    "claude-opus-5": {"input": 5.00, "output": 25.00},
    "claude-sonnet-5": {"input": 3.00, "output": 15.00},
    "claude-haiku-4-5": {"input": 1.00, "output": 5.00},
}

SPAN_SCHEMA = {
    "type": "object",
    "properties": {
        "spans": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "quote": {
                        "type": "string",
                        "description": "VERBATIM substring of the answer that is hallucinated",
                    },
                    "confidence": {
                        "type": "string",
                        "enum": ["low", "medium", "high"],
                    },
                    "reason": {"type": "string"},
                },
                "required": ["quote", "confidence", "reason"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["spans"],
    "additionalProperties": False,
}

PROMPT_DIRECT = """You are auditing an AI-generated answer for hallucinations.

A hallucination is content that contains or describes facts that are NOT supported by the \
reference document below (the official task definition). Mark the minimum number of \
characters that would need to be edited or deleted to make the answer supported.

<question>
{question}
</question>

<reference_document source="{wiki_url}">
{reference}
</reference_document>

<answer language="{lang}">
{answer}
</answer>

Return every hallucinated span as a VERBATIM quote copied exactly from the answer \
(character-for-character, including spacing and punctuation). Quote only the unsupported \
part, not surrounding correct text. If nothing is hallucinated, return an empty list."""

PROMPT_DECOMPOSE = """You are auditing an AI-generated answer for hallucinations, in two steps.

Step 1 — decompose: silently break the answer into its atomic factual claims.
Step 2 — verify: check each claim against the reference document below. A claim is \
hallucinated if it is not supported by the reference (the official task definition: content \
that contains or describes facts not supported by the provided reference).

<question>
{question}
</question>

<reference_document source="{wiki_url}">
{reference}
</reference_document>

<answer language="{lang}">
{answer}
</answer>

For every claim that fails verification, return the VERBATIM span of the answer that \
expresses it (copied exactly, character-for-character). Mark the minimum characters that \
would need to be edited or deleted. If every claim is supported, return an empty list."""

PROMPT_VARIANTS = {"direct": PROMPT_DIRECT, "decompose": PROMPT_DECOMPOSE}

MAX_REFERENCE_CHARS = 12000  # ~3k tokens; measured cost, not asserted


# ------------------------------------------------------------- wikipedia


def fetch_reference(url: str, timeout: int = 60) -> str | None:
    """Fetch and cache the plain-text extract of a Wikipedia article."""
    import requests

    cache = CACHE_DIR / "wiki"
    cache.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(url.encode()).hexdigest()[:24]
    path = cache / f"{key}.txt"
    if path.exists():
        return path.read_text()
    m = re.match(r"https?://([a-z\-]+)\.(?:m\.)?wikipedia\.org/wiki/(.+)$", url.strip())
    if not m:
        return None
    lang_sub, title = m.group(1), m.group(2)
    api = f"https://{lang_sub}.wikipedia.org/w/api.php"
    params: dict[str, str] = {
        "action": "query",
        "prop": "extracts",
        "explaintext": "1",
        "format": "json",
        "redirects": "1",
        "titles": requests.utils.unquote(title),
    }
    resp = None
    for attempt in range(5):  # Wikipedia 429s anonymous bursts; honor Retry-After
        resp = requests.get(
            api,
            params=params,
            timeout=timeout,
            headers={"User-Agent": "mu-shroom-research/0.1 (academic project)"},
        )
        if resp.status_code != 429:
            break
        time.sleep(float(resp.headers.get("Retry-After", 2 ** (attempt + 1))))
    assert resp is not None
    resp.raise_for_status()
    pages: dict[str, dict] = resp.json().get("query", {}).get("pages", {})
    first_page: dict = next(iter(pages.values()), {})
    text = first_page.get("extract")
    if not text:
        return None
    path.write_text(text)
    return text


# ------------------------------------------------------------- judge call


@dataclass
class JudgeResult:
    spans: list[tuple[int, int]]  # located char spans
    confidences: list[str]
    n_quotes: int
    n_locate_failures: int  # quotes that could not be found in the answer
    prompt_tokens: int
    completion_tokens: int
    latency_s: float
    usd: float
    cached: bool
    raw: dict


def _cache_path(model: str, variant: str, record_id: str, payload_hash: str) -> Path:
    d = CACHE_DIR / "judge" / model.replace("/", "_") / variant
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{record_id}_{payload_hash}.json"


def locate_quotes(quotes: list[str], answer: str) -> tuple[list[tuple[int, int]], int]:
    """Locate verbatim quotes in the answer; count failures, don't drop rows."""
    spans = []
    failures = 0
    search_from: dict[str, int] = {}
    for q in quotes:
        start = answer.find(q, search_from.get(q, 0))
        if start == -1:
            start = answer.find(q)  # retry from 0 (out-of-order quotes)
        if start == -1:
            failures += 1
            continue
        spans.append((start, start + len(q)))
        search_from[q] = start + 1  # repeated identical quotes advance
    return spans, failures


def judge_record(
    *,
    client,
    model: str,
    variant: str,
    record_id: str,
    question: str,
    answer: str,
    lang: str,
    wiki_url: str | None,
    reference: str | None,
    max_tokens: int = 2000,
) -> JudgeResult:
    """One judge call with disk cache and cost accounting."""
    ref = (reference or "")[:MAX_REFERENCE_CHARS] or "(no reference document available)"
    prompt = PROMPT_VARIANTS[variant].format(
        question=question, reference=ref, answer=answer, lang=lang,
        wiki_url=wiki_url or "unavailable",
    )
    payload_hash = hashlib.sha256(
        json.dumps({"m": model, "p": prompt, "mt": max_tokens}).encode()
    ).hexdigest()[:16]
    cpath = _cache_path(model, variant, record_id, payload_hash)

    if cpath.exists():
        data = json.loads(cpath.read_text())
        cached = True
    else:
        t0 = time.monotonic()
        resp = client.messages.create(
            model=model,
            max_tokens=max_tokens,
            output_config={"format": {"type": "json_schema", "schema": SPAN_SCHEMA}},
            messages=[{"role": "user", "content": prompt}],
        )
        latency = time.monotonic() - t0
        body: dict
        if resp.stop_reason == "refusal":
            body = {"spans": []}
            parse_error = "refusal"
        else:
            text = next(b.text for b in resp.content if b.type == "text")
            try:
                body = json.loads(text)
                parse_error = None
            except json.JSONDecodeError:
                body = {"spans": []}
                parse_error = "json_decode"
        data = {
            "body": body,
            "parse_error": parse_error,
            "stop_reason": resp.stop_reason,
            "prompt_tokens": resp.usage.input_tokens,
            "completion_tokens": resp.usage.output_tokens,
            "latency_s": latency,
        }
        cpath.write_text(json.dumps(data, ensure_ascii=False))
        cached = False

    quotes = [s["quote"] for s in data["body"].get("spans", [])]
    confs = [s.get("confidence", "high") for s in data["body"].get("spans", [])]
    spans, failures = locate_quotes(quotes, answer)
    if data.get("parse_error"):
        failures += 1  # whole-response parse failure counts too
    price = PRICES[model]
    usd = (
        data["prompt_tokens"] * price["input"]
        + data["completion_tokens"] * price["output"]
    ) / 1e6
    return JudgeResult(
        spans=spans,
        confidences=confs,
        n_quotes=len(quotes),
        n_locate_failures=failures,
        prompt_tokens=data["prompt_tokens"],
        completion_tokens=data["completion_tokens"],
        latency_s=data["latency_s"],
        usd=usd,
        cached=cached,
        raw=data,
    )
