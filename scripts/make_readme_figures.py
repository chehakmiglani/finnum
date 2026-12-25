"""Rebuild the README figures from the saved result files in results/ (not in Git)."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from finnum.analysis import load_dir

ROOT = Path(__file__).resolve().parents[1]
RESULTS, OUT = ROOT / "results", ROOT / "docs" / "figures"
INK, INK_2, GRID, SURFACE, BLUE, GRAY = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb", "#2a78d6", "#b5b3ac"


def barh(ax, labels, values, highlight, xmax, title, subtitle, sd=None):
    y = np.arange(len(labels))
    ax.barh(y, values, height=0.58, color=[BLUE if h else GRAY for h in highlight], zorder=2)
    if sd is not None:
        ax.errorbar(values, y, xerr=[np.minimum(sd, values), np.minimum(sd, 100 - np.array(values))], fmt="none",
                    ecolor=INK_2, elinewidth=1.2, capsize=3, zorder=3)
    for i, v in enumerate(values):
        end = v if sd is None else min(100, v + sd[i])
        ax.text(end + xmax * 0.015, i, f"{v:.1f}%", va="center", fontsize=9, color=INK)
    ax.set_yticks(y, labels, fontsize=9, color=INK)
    ax.set_xlim(0, xmax)
    ax.invert_yaxis()
    ax.set_facecolor(SURFACE)
    for s in ("top", "right", "bottom"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color(GRID)
    ax.tick_params(length=0)
    ax.set_xticks([])
    ax.set_title(f"{title}\n", fontsize=11, color=INK, loc="left", fontweight="bold")
    ax.text(0, 1.03, subtitle, transform=ax.transAxes, fontsize=9, color=INK_2)


def reversal():
    preds = load_dir(RESULTS / "preds_full", "zero-shot")
    acc = preds.groupby("style").correct_approx.mean().mul(100).sort_values(ascending=False)
    names = {"plain": "Plain digits", "intl": "International commas", "indian": "Indian commas",
             "scaled_indian": "Lakh / crore words", "scaled_intl": "Million / billion words"}
    runs = {}
    for p in sorted((RESULTS / "week3_full_cache").glob("*.json")):
        d = json.loads(p.read_text(encoding="utf8"))
        runs.setdefault(d["scheme"], []).append(100 * d["test_id"]["by_task"]["cr"])
    schemes = {"indian": "Indian (lakh/crore)", "digit": "Single digits", "r2l3": "Threes, from the right",
               "l2r3": "Threes, from the left\n(GPT-4 style)"}
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.5))
    fig.patch.set_facecolor(SURFACE)
    barh(a, [names[s] for s in acc.index], acc.values, [s == "indian" for s in acc.index], 60,
         "Reading: Indian commas score lowest", "Study 1: accuracy, average of 4 pretrained models")
    barh(b, list(schemes.values()), [np.mean(runs[s]) for s in schemes], [s == "indian" for s in schemes], 118,
         "Learning: Indian grouping scores highest", "Study 2: rupee-to-crore conversion, mean ± SD of 3 seeds",
         sd=[np.std(runs[s], ddof=1) for s in schemes])
    fig.tight_layout(w_pad=3)
    fig.savefig(OUT / "indian_grouping.png", dpi=160)


def encodings():
    df = load_dir(RESULTS / "retrofit_full_nse", "retrofit")
    acc = df.groupby("model").correct_approx.mean().mul(100).sort_values(ascending=False)
    names = {"text": "Plain text (control)", "value_prefix": "Value prefix", "xval": "xVal", "fone": "FoNE",
             "bittokens": "BitTokens", "fone_units": "fone_units (ours)"}
    fig, ax = plt.subplots(figsize=(8, 3.6))
    fig.patch.set_facecolor(SURFACE)
    keeps = [m in ("text", "value_prefix") for m in acc.index]
    barh(ax, [names[m] for m in acc.index], acc.values, keeps, 78,
         "Methods that keep the digits score about twice as high",
         "Study 3: accuracy on 2,700 test prompts. Blue keeps the digits, grey replaces them.")
    fig.tight_layout()
    fig.savefig(OUT / "encodings.png", dpi=160)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    reversal()
    encodings()
