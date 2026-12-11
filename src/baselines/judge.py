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
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from src.common import CACHE_DIR

DEFAULT_MODEL = "claude-opus-5"

# USD per 1M tokens; source: claude-api skill "Current Models" table, cache
# date 2026-11-03 (re-checked 2026-12-11: opus-5 row unchanged at 5/25).
# Message Batches API bills 50% of these rates (same skill, batches.md).
PRICES_DATE = "2026-11-03"
BATCH_DISCOUNT = 0.5
PRICES = {
    "claude-opus-5": {"input": 5.00, "output": 25.00},
    "claude-sonnet-5": {"input": 2.00, "output": 10.00},  # was 3/15 (= sonnet-4-6 row); fixed 2026-09-23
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

MAX_REFERENCE_CHARS = 12000  # ~3k tokens; measured cost, not asserted. Rows whose
# reference exceeds this are flagged (JudgeResult.reference_truncated) and counted.

# Accepts /wiki/<title> and the Chinese variant paths /zh-cn/, /zh-tw/, ... (39/50
# ZH validation URLs use /zh-cn/ and were silently dropped before 2026-09-23).
_WIKI_URL_RE = re.compile(
    r"https?://([a-z\-]+)\.(?:m\.)?wikipedia\.org/(?:wiki|zh(?:-[a-z]+)?)/(.+)$"
)


# ------------------------------------------------------------- wikipedia


def reference_cache_path(url: str) -> Path:
    return CACHE_DIR / "wiki" / f"{hashlib.sha256(url.encode()).hexdigest()[:24]}.txt"


def fetch_reference(url: str, timeout: int = 60) -> str | None:
    """Fetch and cache the plain-text extract of a Wikipedia article."""
    import requests

    path = reference_cache_path(url)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        return path.read_text(encoding="utf-8")
    m = _WIKI_URL_RE.match(url.strip())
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
        ra = resp.headers.get("Retry-After", "")
        time.sleep(float(ra) if ra.strip().isdigit() else 2 ** (attempt + 1))
    assert resp is not None
    resp.raise_for_status()
    pages: dict[str, dict] = resp.json().get("query", {}).get("pages", {})
    first_page: dict = next(iter(pages.values()), {})
    text = first_page.get("extract")
    if not text:
        return None
    path.write_text(text, encoding="utf-8")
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
    latency_s: float | None  # None for Message Batches results (no per-call latency)
    usd: float
    cached: bool
    raw: dict
    stop_reason: str | None = None
    reference_truncated: bool = False


def _cache_path(model: str, variant: str, record_id: str, payload_hash: str) -> Path:
    d = CACHE_DIR / "judge" / model.replace("/", "_") / variant
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{record_id}_{payload_hash}.json"


def _collapse_ws(s: str) -> tuple[str, list[int]]:
    """Whitespace-collapsed copy of `s` plus a map collapsed-index -> original index."""
    out: list[str] = []
    idx: list[int] = []
    prev_space = False
    for i, ch in enumerate(s):
        if ch.isspace():
            if prev_space:
                continue
            out.append(" ")
            idx.append(i)
            prev_space = True
        else:
            out.append(ch)
            idx.append(i)
            prev_space = False
    return "".join(out), idx


def locate_quotes_with_conf(
    quotes: list[str], confs: list[str], answer: str
) -> tuple[list[tuple[int, int]], list[str], int]:
    """Locate verbatim quotes in the answer; returns (spans, confidences aligned
    to spans, n_failures). Failures are counted, never dropped silently.
    Exact match first; then a whitespace-collapsed + NFC fallback mapped back
    to original offsets (only when NFC does not change the string length).
    Empty quotes are failures; repeated identical quotes advance past the
    previous match so they cannot overlap."""
    spans: list[tuple[int, int]] = []
    kept: list[str] = []
    failures = 0
    search_from: dict[str, int] = {}
    ans_c, ans_map = _collapse_ws(answer)
    ans_n = unicodedata.normalize("NFC", ans_c)
    for q, conf in zip(quotes, confs, strict=True):
        if not q.strip():
            failures += 1
            continue
        start = answer.find(q, search_from.get(q, 0))
        if start == -1:
            start = answer.find(q)  # retry from 0 (out-of-order quotes)
        if start != -1:
            end = start + len(q)
        else:
            qn = unicodedata.normalize("NFC", _collapse_ws(q.strip())[0])
            pos = ans_n.find(qn) if (qn and len(ans_n) == len(ans_c)) else -1
            if pos == -1:
                failures += 1
                continue
            start, end = ans_map[pos], ans_map[pos + len(qn) - 1] + 1
        spans.append((start, end))
        kept.append(conf)
        search_from[q] = end
    return spans, kept, failures


def locate_quotes(quotes: list[str], answer: str) -> tuple[list[tuple[int, int]], int]:
    """Locate verbatim quotes in the answer; count failures, don't drop rows."""
    spans, _, failures = locate_quotes_with_conf(quotes, ["high"] * len(quotes), answer)
    return spans, failures


def build_request(
    *,
    model: str,
    variant: str,
    record_id: str,
    question: str,
    answer: str,
    lang: str,
    wiki_url: str | None,
    reference: str | None,
    max_tokens: int = 16000,
) -> tuple[dict, Path, bool]:
    """Request params, cache path and reference-truncation flag for one call.
    Shared by the synchronous and the Message Batches paths, so both hit the
    same cache key (model, prompt, max_tokens, output config)."""
    reference_truncated = bool(reference) and len(reference or "") > MAX_REFERENCE_CHARS
    ref = (reference or "")[:MAX_REFERENCE_CHARS] or "(no reference document available)"
    prompt = PROMPT_VARIANTS[variant].format(
        question=question, reference=ref, answer=answer, lang=lang,
        wiki_url=wiki_url or "unavailable",
    )
    output_config = {"format": {"type": "json_schema", "schema": SPAN_SCHEMA}}
    payload_hash = hashlib.sha256(
        json.dumps(
            {"m": model, "p": prompt, "mt": max_tokens, "oc": output_config}, sort_keys=True
        ).encode()
    ).hexdigest()[:16]
    params = {
        "model": model,
        "max_tokens": max_tokens,
        "output_config": output_config,
        "messages": [{"role": "user", "content": prompt}],
    }
    return params, _cache_path(model, variant, record_id, payload_hash), reference_truncated


def _cache_entry(msg, latency: float | None, batch: bool) -> dict:
    """Normalize a Message into the cache record (parse failures counted, never raised)."""
    body: dict
    if msg.stop_reason == "refusal":
        body, parse_error = {"spans": []}, "refusal"
    else:
        text = next((b.text for b in msg.content if b.type == "text"), None)
        if text is None:
            body, parse_error = {"spans": []}, "no_text_block"
        else:
            try:
                body, parse_error = json.loads(text), None
            except json.JSONDecodeError:
                body, parse_error = {"spans": []}, "json_decode"
    return {
        "body": body,
        "parse_error": parse_error,
        "stop_reason": msg.stop_reason,
        "prompt_tokens": msg.usage.input_tokens,
        "completion_tokens": msg.usage.output_tokens,
        "latency_s": latency,
        "batch": batch,
    }


def batch_fill_cache(client, requests: list[tuple[dict, Path]], poll_s: float = 30.0,
                     log=print, chunk: int = 5000, max_usd: float | None = None,
                     usd_per_call_guess: float | None = None) -> dict:
    """Send every uncached request through the Message Batches API (50% price)
    and write each result to its cache file. Errored/expired requests are left
    uncached and counted; the caller's synchronous path then retries them.
    With max_usd, requests go in chunks and a chunk is submitted only if the
    spend so far plus its projection (mean batch cost so far, else the guess)
    stays within max_usd; unsent requests are counted in info["not_sent_cap"]."""
    todo = [(p, c) for p, c in requests if not c.exists()]
    info: dict = {"submitted": 0, "succeeded": 0, "errored": 0, "batch_ids": [],
                  "usd": 0.0, "not_sent_cap": 0}
    if not todo:
        return info
    by_id: dict[str, Path] = {}
    reqs = []
    for i, (params, cpath) in enumerate(todo):
        cid = f"r{i}"
        by_id[cid] = cpath
        reqs.append({"custom_id": cid, "params": params})
    for start in range(0, len(reqs), chunk):  # chunk <= 5000: well under the 100k / 256 MB limits
        part = reqs[start:start + chunk]
        if max_usd is not None:
            per = info["usd"] / info["succeeded"] if info["succeeded"] else usd_per_call_guess
            if per is None or info["usd"] + per * len(part) > max_usd:
                info["not_sent_cap"] = len(reqs) - start
                log(f"STOP: next chunk of {len(part)} projected over cap ${max_usd:.2f} "
                    f"(spent ${info['usd']:.2f}); {info['not_sent_cap']} requests not sent")
                break
        batch = client.messages.batches.create(requests=part)
        info["batch_ids"].append(batch.id)
        info["submitted"] += len(part)
        log(f"batch {batch.id}: {len(part)} requests submitted")
        while True:
            b = client.messages.batches.retrieve(batch.id)
            if b.processing_status == "ended":
                break
            log(f"batch {batch.id}: {b.processing_status}, processing={b.request_counts.processing}")
            time.sleep(poll_s)
        for res in client.messages.batches.results(batch.id):
            if res.result.type == "succeeded":
                entry = _cache_entry(res.result.message, None, batch=True)
                by_id[res.custom_id].write_text(json.dumps(entry, ensure_ascii=False), encoding="utf-8")
                info["succeeded"] += 1
                price = PRICES[res.result.message.model] if res.result.message.model in PRICES \
                    else PRICES[DEFAULT_MODEL]
                info["usd"] += (entry["prompt_tokens"] * price["input"]
                                + entry["completion_tokens"] * price["output"]) / 1e6 * BATCH_DISCOUNT
            else:
                info["errored"] += 1
    return info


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
    max_tokens: int = 16000,
) -> JudgeResult:
    """One judge call with disk cache and cost accounting.

    claude-opus-5 thinks by default (adaptive) and `max_tokens` caps thinking
    plus text, so the budget is generous (16k); a response with no text block
    (thinking exhausted the budget) is a counted parse failure, never a crash
    (review finding 2026-09-23). The output config is part of the cache key."""
    params, cpath, reference_truncated = build_request(
        model=model, variant=variant, record_id=record_id, question=question,
        answer=answer, lang=lang, wiki_url=wiki_url, reference=reference,
        max_tokens=max_tokens,
    )

    if cpath.exists():
        data = json.loads(cpath.read_text(encoding="utf-8"))
        cached = True
    else:
        t0 = time.monotonic()
        resp = client.messages.create(**params)
        data = _cache_entry(resp, time.monotonic() - t0, batch=False)
        cpath.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        cached = False

    quotes = [s["quote"] for s in data["body"].get("spans", [])]
    confs_all = [s.get("confidence", "high") for s in data["body"].get("spans", [])]
    spans, confs, failures = locate_quotes_with_conf(quotes, confs_all, answer)
    if data.get("parse_error"):
        failures += 1  # whole-response parse failure counts too
    price = PRICES[model]
    usd = (
        data["prompt_tokens"] * price["input"]
        + data["completion_tokens"] * price["output"]
    ) / 1e6 * (BATCH_DISCOUNT if data.get("batch") else 1.0)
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
        stop_reason=data.get("stop_reason"),
        reference_truncated=reference_truncated,
    )
