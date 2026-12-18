"""Render passage-cluster confidence intervals for the spelling interventions."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


CONDITIONS = {
    "ascii": "Full fold",
    "schwa": "ə → e",
    "dotless_i": "ı → i",
    "s_cedilla": "ş → s",
    "c_cedilla": "ç → c",
    "g_breve": "ğ → g",
    "o_diaeresis": "ö → o",
    "u_diaeresis": "ü → u",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("--model", action="append", required=True, help="Include this key from the summary")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    results = json.loads(args.summary.read_text(encoding="utf-8"))

    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(6.4, 3.45), layout="constrained")
    spacing = min(.19, .7 / len(args.model))
    for index, model in enumerate(args.model):
        values = [results[model][condition]["vs_standard"] for condition in CONDITIONS]
        deltas = [100 * value["delta"] for value in values]
        intervals = [value["cluster_bootstrap_95_ci"] for value in values]
        offset = (index - (len(args.model) - 1) / 2) * spacing
        positions = [position + offset for position in range(len(CONDITIONS))]
        marker = ("o", "s", "^", "D", "v", "P")[index % 6]
        points, = ax.plot(deltas, positions, linestyle="none", marker=marker, markersize=4, label=model)
        ax.hlines(positions, [100 * limits[0] for limits in intervals], [100 * limits[1] for limits in intervals],
                  color=points.get_color(), linewidth=1)
    ax.axvline(0, color="0.35", linewidth=.75)
    ax.set_yticks(range(len(CONDITIONS)), CONDITIONS.values())
    ax.invert_yaxis()
    ax.set_xlabel("Accuracy difference from standard spelling (percentage points)")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    if len(args.model) > 1:
        ax.legend(loc="lower center", bbox_to_anchor=(.5, 1), ncol=min(len(args.model), 3), frameon=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output)


if __name__ == "__main__":
    main()
