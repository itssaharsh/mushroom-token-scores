"""Figure drafts from completed runs (T4 exit: confound decomposition figure).

Usage: python scripts/06_report.py --signals-run results/t4_signals_val --seed 0

Panel A: raw vs residualized char AUROC per Tier-2 signal (macro mean over the
10 validation languages; per-language dots show spread — the denominator is
languages, not rows). Panel B: paired Δ AUROC over the unigram-frequency
confound. One axis per panel; chance/zero reference lines.

Palette: dataviz reference palette (validated adjacent pair: blue #2a78d6,
orange #eb6834); text in ink, not series color.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.common import RunContext

BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e5e4e0"
PRETTY = {"tok_neg_raw": "raw score", "tok_neg_z": "z-score", "tok_rank": "rank",
          "tok_winmax3": "win-max$_3$", "tok_winmax5": "win-max$_5$", "tok_winmax10": "win-max$_{10}$"}
TIER2 = ["tok_neg_raw", "tok_neg_z", "tok_rank", "tok_winmax3", "tok_winmax5", "tok_winmax10"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--signals-run", default="results/t4_signals_val")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--run-name", default="t4_fig_confound")
    args = ap.parse_args()

    sig_dir = Path(args.signals_run)
    ctx = RunContext(args.run_name, vars(args), seed=args.seed)
    ctx.add_input(sig_dir / "val_char_table.csv")
    ctx.add_input(sig_dir / "val_resid_table.csv")

    char = pd.read_csv(sig_dir / "val_char_table.csv")
    resid = pd.read_csv(sig_dir / "val_resid_table.csv")
    char = char[char.signal.isin(TIER2)]
    resid = resid[resid.signal.isin(TIER2)]

    order = (
        char.groupby("signal")["auroc"].mean().reindex(TIER2).dropna().sort_values(ascending=False).index
    )
    x = np.arange(len(order))

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(11, 4.2), dpi=150)
    fig.patch.set_facecolor("white")

    # ---- Panel A: raw vs residualized AUROC
    w = 0.36
    for ax in (ax_a, ax_b):
        ax.set_facecolor("white")
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(GRID)
        ax.tick_params(colors=MUTED, labelsize=8)
        ax.grid(axis="y", color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)

    raw_macro = [char[char.signal == s]["auroc"].mean() for s in order]
    res_macro = [resid[resid.signal == s]["resid_auroc"].mean() for s in order]
    ax_a.bar(x - w / 2, raw_macro, w, color=BLUE, label="raw AUROC", zorder=2)
    ax_a.bar(x + w / 2, res_macro, w, color=ORANGE, label="residualized AUROC", zorder=2)
    rng = np.random.default_rng(args.seed)
    for i, s in enumerate(order):
        jit = rng.uniform(-0.08, 0.08, size=(char.signal == s).sum())
        ax_a.scatter(i - w / 2 + jit, char[char.signal == s]["auroc"], s=9, color=INK,
                     alpha=0.45, linewidths=0, zorder=3)
        jit = rng.uniform(-0.08, 0.08, size=(resid.signal == s).sum())
        ax_a.scatter(i + w / 2 + jit, resid[resid.signal == s]["resid_auroc"], s=9,
                     color=INK, alpha=0.45, linewidths=0, zorder=3)
    ax_a.axhline(0.5, color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
    ax_a.text(len(order) - 0.5, 0.502, "chance", color=MUTED, fontsize=7.5, ha="right")
    ax_a.set_xticks(x, [PRETTY[o] for o in order], rotation=20, ha="right", color=INK)
    ax_a.set_ylabel("char-level AUROC", color=INK, fontsize=9)
    ymin = min(char["auroc"].min(), resid["resid_auroc"].min()) - 0.03
    ax_a.set_ylim(ymin, max(0.75, max(raw_macro) + 0.08))
    ax_a.legend(frameon=False, fontsize=8, loc="upper right", labelcolor=INK)
    ax_a.set_title("A. Signal vs. its confound-residualized self", fontsize=9.5,
                   color=INK, loc="left")

    # ---- Panel B: Δ over unigram-freq (paired), with per-language dots
    d_macro = [char[char.signal == s]["delta_vs_unigram"].mean() for s in order]
    ax_b.bar(x, d_macro, 0.5, color=BLUE, zorder=2)
    for i, s in enumerate(order):
        sub = char[char.signal == s]
        jit = rng.uniform(-0.1, 0.1, size=len(sub))
        ax_b.scatter(i + jit, sub["delta_vs_unigram"], s=9, color=INK, alpha=0.45,
                     linewidths=0, zorder=3)
    ax_b.axhline(0.0, color=MUTED, linewidth=1)
    ax_b.axhline(0.05, color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
    ax_b.text(len(order) - 0.5, 0.052, "H5 threshold (+0.05)", color=MUTED,
              fontsize=7.5, ha="right")
    ax_b.set_xticks(x, [PRETTY[o] for o in order], rotation=20, ha="right", color=INK)
    ax_b.set_ylabel("Δ AUROC vs. word frequency", color=INK, fontsize=9)
    ax_b.set_title("B. Gain over word frequency (paired)", fontsize=9.5,
                   color=INK, loc="left")

    fig.suptitle(
        "Confound decomposition on validation: macro mean over 10 languages (dots are languages)",
        fontsize=10, color=INK, x=0.01, ha="left",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out = ctx.run_dir / "fig_confound_decomposition.png"
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(ctx.run_dir / "fig_confound_decomposition.pdf", bbox_inches="tight")
    ctx.log(f"wrote {out}")
    ctx.finish()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
