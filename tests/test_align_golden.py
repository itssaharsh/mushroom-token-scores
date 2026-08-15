"""Golden-file alignment test: 20 hand-checked validation rows (2 per language).

Hand-check performed 2026-08-15: each anchor token's projected character span
was verified by eye to match the token's surface form, including a byte-BPE
split-codepoint case (val-de-1 token 'ģ' = continuation byte of 'Á') and
trailing-▁ SentencePiece variants (val-fi-1).

Requires the downloaded dataset; skipped when data/ is absent.
"""

import json
from pathlib import Path

import pytest

from src.data.align import align_record
from src.data.load import parquet_path

GOLDEN = json.loads(
    (Path(__file__).parent / "golden" / "alignment_golden.json").read_text()
)

pytestmark = pytest.mark.skipif(
    not parquet_path("validation").exists(), reason="dataset not downloaded"
)


@pytest.fixture(scope="module")
def val_by_id():
    from src.data.load import load_df

    df = load_df("validation")
    return {r["id"]: r for _, r in df.iterrows()}


@pytest.mark.parametrize("case", GOLDEN, ids=[c["id"] for c in GOLDEN])
def test_golden_alignment(case, val_by_id):
    row = val_by_id[case["id"]]
    toks = [str(t) for t in row["model_output_tokens"]]
    a = align_record(toks, row["model_output_text"])
    assert a.ok == case["ok"]
    assert a.round_trip_exact == case["round_trip_exact"]
    assert a.coverage == pytest.approx(case["coverage"], abs=1e-6)
    assert a.convention == case["convention"]
    for anchor in case["anchors"]:
        ti = anchor["token_idx"]
        chars = [c for c, owners in enumerate(a.char_token_map) if ti in owners]
        s, e = min(chars), max(chars) + 1
        assert [s, e] == anchor["span"]
        assert row["model_output_text"][s:e] == anchor["substring"]
