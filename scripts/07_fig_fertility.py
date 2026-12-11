"""Figure: per-language char-AUROC vs tokenizer fertility (H4 preliminary, VALIDATION).

Usage: python scripts/07_fig_fertility.py --signals-run results/t4_signals_val_r2 \
    --fertility-run results/t4_fertility_val_r2 --seed 0

Two panels (tokens per character; tokens per word), one y-axis (char-level
AUROC), two series (best Tier-2 signal per metrics.json; tok_neg_z), every point
direct-labeled with its language code, Spearman rho + permutation p from
h4_correlations.csv in the panel title. dataviz conventions: categorical slots
1 (blue) and 2 (orange); thin marks; labels in ink; chance line dashed; no
trend line (rho is rank-based and n = 10 languages).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.common import RunContext

BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e5e4e0"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--signals-run", required=True)
    ap.add_argument("--fertility-run", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--run-name", default="t4_fig_fertility")
    args = ap.parse_args()

    sig_dir, fert_dir = Path(args.signals_run), Path(args.fertility_run)
    ctx = RunContext(args.run_name, vars(args), seed=args.seed)
    for p in (sig_dir / "val_char_table.csv", sig_dir / "metrics.json",
              fert_dir / "fertility_by_lang.csv", fert_dir / "h4_correlations.csv"):
        ctx.add_input(p)

    char = pd.read_csv(sig_dir / "val_char_table.csv")
    best = json.loads((sig_dir / "metrics.json").read_text())["h5_preliminary"]["best_tier2_signal"]
    fert = pd.read_csv(fert_dir / "fertility_by_lang.csv")
    corr = pd.read_csv(fert_dir / "h4_correlations.csv")

    pretty = {"tok_neg_z": "z-score", "tok_rank": "rank", "tok_winmax3": "win-max$_3$",
              "tok_winmax5": "win-max$_5$", "tok_winmax10": "win-max$_{10}$"}
    series = [(best, BLUE, f"{pretty.get(best, best)} (best signal)"), ("tok_neg_z", ORANGE, "z-score")]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8), dpi=150, sharey=True)
    fig.patch.set_facecolor("white")
    for ax, (fcol, xlabel) in zip(axes, [("tok_per_char", "tokens per character"),
                                         ("tok_per_word", "tokens per word")], strict=True):
        ax.set_facecolor("white")
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(GRID)
        ax.tick_params(colors=MUTED, labelsize=8)
        ax.grid(color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.axhline(0.5, color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
        titles = []
        for sig, color, label in series:
            m = char[char.signal == sig].merge(fert, on="lang")
            ax.scatter(m[fcol], m["auroc"], s=28, color=color, linewidths=0, zorder=3, label=label)
            for _, r in m.iterrows():
                ax.annotate(r["lang"], (r[fcol], r["auroc"]), xytext=(4, 3),
                            textcoords="offset points", fontsize=7, color=INK)
            c = corr[(corr.signal == sig) & (corr.fertility == fcol)].iloc[0]
            titles.append(f"{label}: ρ={c.rho:+.2f} [{c.lo:+.2f}, {c.hi:+.2f}], p={c.p_perm_two_sided:.2f}")
        ax.set_xlabel(xlabel, color=INK, fontsize=9)
        ax.set_title("\n".join(titles), fontsize=8, color=INK, loc="left")
    axes[0].set_ylabel("char-level AUROC (validation)", color=INK, fontsize=9)
    axes[0].legend(frameon=False, fontsize=8, loc="lower right", labelcolor=INK)
    fig.suptitle("Per-language AUROC vs. tokenizer fertility (10 validation languages)",
                 fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out = ctx.run_dir / "fig_fertility.png"
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(ctx.run_dir / "fig_fertility.pdf", bbox_inches="tight")
    ctx.log(f"wrote {out}")
    ctx.finish()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
