"""Render the two-panel Belebele forest plot used as Figure 1 of the paper.

Panel (a): full folding and the two restorations against standard spelling for the five models that
are clearly above chance in Azerbaijani. Panel (b): the seven single-letter arms and the full fold for
Qwen3-4B. All intervals are 95% passage-cluster bootstrap intervals (unadjusted), read from a summary
written by paired_results.py.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


MODELS = {
    "qwen3-8b": "Qwen3-8B",
    "qwen3-4b": "Qwen3-4B",
    "qwen3-1.7b": "Qwen3-1.7B",
    "mamaylm-gemma-3-4b": "MamayLM",
    "aya-expanse-8b": "Aya Expanse 8B",
}

# Categorical slots 1-3 of the validated default palette, each with its own marker so the series
# stay distinguishable in grayscale print.
SERIES = {
    "ascii": ("Full fold", "#257de0", "o"),
    "restored_dictionary": ("Dictionary restored", "#f47230", "s"),
    "restored_byt5": ("ByT5 restored", "#00b894", "^"),
}

ARMS = {
    "ascii": "Full fold",
    "schwa": "ə → e",
    "dotless_i": "ı → i",
    "s_cedilla": "ş → s",
    "c_cedilla": "ç → c",
    "g_breve": "ğ → g",
    "o_diaeresis": "ö → o",
    "u_diaeresis": "ü → u",
}

INK = "0.15"
MUTED = "0.45"


def contrast(results, model, condition):
    value = results[model][condition]["vs_standard"]
    low, high = value["cluster_bootstrap_95_ci"]
    return 100 * value["delta"], 100 * low, 100 * high


def style(ax):
    ax.axvline(0, color=MUTED, linewidth=.75, zorder=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(axis="y", length=0, colors=INK)
    ax.tick_params(axis="x", colors=INK)
    ax.xaxis.grid(True, color="0.9", linewidth=.6)
    ax.set_axisbelow(True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path, help="Summary JSON with restored_byt5 rows (runs/e3-15k/summary.json)")
    parser.add_argument("--arms-model", default="qwen3-4b")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    results = json.loads(args.summary.read_text(encoding="utf-8"))

    plt.rcParams.update({"font.size": 8.5, "pdf.fonttype": 42, "axes.titlesize": 8.5})
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.0, 3.1), layout="constrained",
                                      sharex=True, gridspec_kw={"width_ratios": [1.15, 1]})

    spacing = .24
    for index, (condition, (label, color, marker)) in enumerate(SERIES.items()):
        offset = (index - 1) * spacing
        for row, model in enumerate(MODELS):
            delta, low, high = contrast(results, model, condition)
            left.hlines(row + offset, low, high, color=color, linewidth=1.2)
            left.plot(delta, row + offset, linestyle="none", marker=marker, markersize=4.5, color=color,
                      markeredgecolor="white", markeredgewidth=.6, label=label if row == 0 else None)
    left.set_yticks(range(len(MODELS)), MODELS.values())
    left.set_ylim(len(MODELS) - .5, -.5)
    left.set_xlabel("Difference from standard spelling (points)", color=INK)
    left.set_title("(a) Folding and restoration, five models", loc="left", color=INK)
    style(left)
    fig.legend(loc="outside upper center", ncol=len(SERIES), frameon=False, handlelength=1.2,
               labelcolor=INK)

    color = SERIES["ascii"][1]
    for row, condition in enumerate(ARMS):
        delta, low, high = contrast(results, args.arms_model, condition)
        right.hlines(row, low, high, color=color, linewidth=1.2)
        right.plot(delta, row, linestyle="none", marker="o", markersize=4.5, color=color,
                   markeredgecolor="white", markeredgewidth=.6)
    right.set_yticks(range(len(ARMS)), ARMS.values())
    right.set_ylim(len(ARMS) - .5, -.5)
    right.set_xlabel("Difference from standard spelling (points)", color=INK)
    right.set_title(f"(b) Single-letter folds, {MODELS.get(args.arms_model, args.arms_model)}", loc="left",
                    color=INK)
    style(right)
    right.set_xticks(range(-10, 3, 2))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=200)


if __name__ == "__main__":
    main()
