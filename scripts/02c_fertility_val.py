"""T4 addendum — H4 preliminary on VALIDATION: per-language AUROC vs tokenizer fertility.

Usage: python scripts/02c_fertility_val.py --signals-run results/t4_signals_val --seed 0

Fertility is MEASURED from the shipped tokens of the same rows scored at T4
(alignment-flagged rows excluded, counted):
  - tok_per_char : n_tokens / n_chars
  - tok_per_word : n_tokens / n_words  (same segmentation as src/signals/confounds.py)
Per language: mean over responses (denominator = responses of that language).

H4 test (03-PROTOCOL.md §4, charter §3): Spearman rho across the validation
languages between each language's char-level AUROC (val_char_table.csv) and
its mean fertility. n = 10 languages, so the bootstrap CI (over languages) is
wide by construction; a permutation p-value (two-sided, 20,000 permutations)
is reported alongside. Test-set outcome remains [PENDING] until T7.

Also measures the wall-clock cost of computing every Tier-2 char signal for
one response (the "0 extra calls" point on the cost axis) — measured, not asserted.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.common import RunContext
from src.data.load import download, load_df
from src.signals.confounds import _word_spans
from src.signals.logprob import CHAR_SIGNALS


def _load_build_records():
    spec = importlib.util.spec_from_file_location(
        "signals_script", Path(__file__).resolve().parent / "02_signals.py"
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod.build_records


def n_words(text: str, lang: str) -> int:
    """Same word segmentation as the confound baselines (jieba for ZH,
    unicode-category scan elsewhere — combining marks are word characters)."""
    return max(1, len(_word_spans(text, lang)))


def spearman_with_ci(x: np.ndarray, y: np.ndarray, n_boot: int, n_perm: int, seed: int):
    rng = np.random.default_rng(seed)
    n = len(x)
    rho = float(spearmanr(x, y).correlation)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(x[idx])) < 2 or len(np.unique(y[idx])) < 2:
            continue
        boots.append(spearmanr(x[idx], y[idx]).correlation)
    boots_arr = np.asarray(boots)
    perms = np.array(
        [spearmanr(x, rng.permutation(y)).correlation for _ in range(n_perm)]
    )
    p_perm = float((np.abs(perms) >= abs(rho) - 1e-12).mean())
    return {
        "rho": rho,
        "lo": float(np.percentile(boots_arr, 2.5)),
        "hi": float(np.percentile(boots_arr, 97.5)),
        "p_perm_two_sided": p_perm,
        "n_langs": int(n),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--signals-run", default="results/t4_signals_val")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--n-perm", type=int, default=20000)
    ap.add_argument("--run-name", default="t4_fertility_val")
    ap.add_argument("--split", default="validation", choices=["validation", "test"])
    args = ap.parse_args()
    pre = "val" if args.split == "validation" else "test"

    sig_dir = Path(args.signals_run)
    ctx = RunContext(args.run_name, vars(args), seed=args.seed)
    ctx.add_input(download(args.split, config="all"))
    ctx.add_input(sig_dir / f"{pre}_char_table.csv")

    build_records = _load_build_records()
    df = load_df(args.split, config="all")
    recs = build_records(df, ctx)

    # ---- fertility per response, then per language (denominator: responses)
    per_resp = pd.DataFrame(
        {
            "id": [r.id for r in recs],
            "lang": [r.lang for r in recs],
            "model_id": [r.model_id for r in recs],
            "n_tokens": [len(r.token_scores) for r in recs],
            "n_chars": [len(r.text) for r in recs],
            "n_words": [n_words(r.text, r.lang) for r in recs],
        }
    )
    per_resp["tok_per_char"] = per_resp.n_tokens / per_resp.n_chars.clip(lower=1)
    per_resp["tok_per_word"] = per_resp.n_tokens / per_resp.n_words.clip(lower=1)
    # unicode-category profile of the scored text (paper: combining marks in Hindi)
    import unicodedata

    per_resp["frac_combining"] = [
        sum(unicodedata.category(c)[0] == "M" for c in r.text) / max(1, len(r.text)) for r in recs
    ]
    by_lang = (
        per_resp.groupby("lang")
        .agg(
            n_responses=("id", "size"),
            n_models=("model_id", "nunique"),
            tok_per_char=("tok_per_char", "mean"),
            tok_per_word=("tok_per_word", "mean"),
            frac_combining=("frac_combining", "mean"),
        )
        .reset_index()
    )

    # ---- join with per-language AUROC from T4 and correlate
    char = pd.read_csv(sig_dir / f"{pre}_char_table.csv")
    corr_rows = []
    for signal, g in char.groupby("signal"):
        m = g.merge(by_lang, on="lang")
        if len(m) < 4:
            continue
        for fert in ("tok_per_char", "tok_per_word"):
            res = spearman_with_ci(
                m[fert].to_numpy(float), m["auroc"].to_numpy(float),
                args.n_boot, args.n_perm, args.seed,
            )
            corr_rows.append({"signal": signal, "fertility": fert, **res})
    corr = pd.DataFrame(corr_rows)

    # ---- measured cost of the free signals (wall-clock per response)
    t0 = time.perf_counter()
    n_calls = 0
    for rec in recs:
        for fn in CHAR_SIGNALS.values():
            fn(rec)
            n_calls += 1
    wall = time.perf_counter() - t0
    cost = {
        "what": f"all Tier-2 char signals (6) computed for every usable {args.split} response",
        "n_responses": len(recs),
        "n_signal_evaluations": n_calls,
        "wall_clock_s_total": wall,
        "ms_per_response_all_signals": 1000 * wall / len(recs),
        "ms_per_response_per_signal": 1000 * wall / n_calls,
        "extra_model_calls": 0,
        "usd": 0.0,
        "note": "single-threaded numpy on the run machine (see manifest); includes token->char projection",
    }

    by_lang.to_csv(ctx.run_dir / "fertility_by_lang.csv", index=False)
    per_resp.to_csv(ctx.run_dir / "fertility_per_response.csv", index=False)
    corr.to_csv(ctx.run_dir / "h4_correlations.csv", index=False)
    with open(ctx.run_dir / "cost_free_signals.json", "w") as f:
        json.dump(cost, f, indent=2)
    for _, r in by_lang.iterrows():
        ctx.log(f"{r.lang}: n={r.n_responses} tok/char={r.tok_per_char:.3f} tok/word={r.tok_per_word:.3f}")
    for _, r in corr.iterrows():
        ctx.log(
            f"H4 prelim {r.signal} vs {r.fertility}: rho={r.rho:+.3f} "
            f"[{r.lo:+.3f}, {r.hi:+.3f}] p_perm={r.p_perm_two_sided:.3f}"
        )
    ctx.log(f"free-signal cost: {cost['ms_per_response_all_signals']:.2f} ms/response (6 signals)")
    ctx.finish()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
