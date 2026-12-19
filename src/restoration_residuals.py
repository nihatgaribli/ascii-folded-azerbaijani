"""Word-level restoration quality on Belebele for the dictionary and both ByT5 checkpoints.

For each restorer: share of folding-changed words restored correctly, items restored exactly, and for each
reading model the mean accuracy difference (restored minus standard) on items restored exactly and on items
with at least one wrong word. Also, for each model, the median gap between the top two answer log probabilities
on items that folding makes correct, makes incorrect, or leaves unchanged. Post hoc; uses existing restored texts
and predictions only.
"""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import statistics

import e4_restore  # noqa: F401  (loads pyarrow through e2_ambiguity before numpy-heavy imports)
from e2_ambiguity import WORD, restore_dictionary
from e3_accuracy import FIELDS, read_rows
from strip import standardize, strip

import numpy as np

MODELS = ("qwen3-8b", "qwen3-4b", "qwen3-1.7b", "mamaylm-gemma-3-4b", "aya-expanse-8b")


def correctness(path, condition):
    out = {}
    with path.open(encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row["condition"] == condition:
                out[(row["link"], row["question_number"])] = int(int(row["pred"]) == int(row["gold"]))
    return out


def flip_margins(path):
    rows = {}
    with path.open(encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            rows[(row["link"], row["question_number"], row["condition"])] = row

    def gap(row):
        top = sorted((float(row[f"logp_{label}"]) for label in "ABCD"), reverse=True)
        return top[0] - top[1]

    groups = defaultdict(list)
    for link, number in sorted({(a, b) for a, b, _ in rows}):
        std, fold = rows[(link, number, "standard")], rows[(link, number, "ascii")]
        s_ok, f_ok = std["pred"] == std["gold"], fold["pred"] == fold["gold"]
        name = {(False, True): "gained", (True, False): "lost", (True, True): "both_correct",
                (False, False): "both_incorrect"}[(s_ok, f_ok)]
        groups[name].append((gap(std), gap(fold)))
    return {name: {"n": len(v), "median_gap_standard": statistics.median(x for x, _ in v),
                   "median_gap_folded": statistics.median(y for _, y in v)} for name, v in groups.items()}


def load_restored(path):
    with path.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    return {(r["link"], str(r["question_number"])): tuple(r["texts"][f] for f in FIELDS) for r in rows}


def score(standard, restored):
    changed = wrong = 0
    errors = {}
    for k, gold_fields in standard.items():
        n = 0
        for gold, hyp in zip(gold_fields, restored[k]):
            gw, hw = WORD.findall(gold), WORD.findall(hyp)
            if len(gw) != len(hw):
                n += max(len(gw), len(hw))
                continue
            for g, h in zip(gw, hw):
                if strip(g) != g:
                    changed += 1
                    wrong += g != h
                n += g != h
        errors[k] = n
    return {"changed_words": changed, "wrong_changed_words": wrong,
            "changed_word_accuracy": 1 - wrong / changed,
            "items_exact": sum(v == 0 for v in errors.values()),
            "items_with_errors": sum(v > 0 for v in errors.values())}, errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/raw/belebele"))
    parser.add_argument("--dictionary", type=Path, default=Path("runs/e2/dictionary.json"))
    parser.add_argument("--predictions", type=Path, default=Path("runs/e3"))
    parser.add_argument("--output", type=Path, default=Path("runs/restoration_residuals.json"))
    args = parser.parse_args()

    az = read_rows(args.data / "azj_Latn.jsonl")
    standard = {k: tuple(standardize(az[k][f]) for f in FIELDS) for k in az}
    dictionary = json.loads(args.dictionary.read_text(encoding="utf-8"))
    restorers = {
        "dictionary": ({k: tuple(restore_dictionary(strip(t), dictionary) for t in v) for k, v in standard.items()},
                       lambda m: (args.predictions / f"{m}.csv", "restored_dictionary")),
        "byt5_1k": (load_restored(Path("runs/byt5/belebele_restored.jsonl")),
                    lambda m: (args.predictions / (f"{m}-byt5.csv" if m == "qwen3-4b" else f"{m}.csv"), "restored_byt5")),
        "byt5_15k": (load_restored(Path("runs/byt5-15k/belebele_restored.jsonl")),
                     lambda m: (args.predictions / f"{m}-byt5-15k.csv", "restored_byt5")),
    }
    results = {}
    for name, (restored, source) in restorers.items():
        summary, errors = score(standard, restored)
        summary["models"] = {}
        for m in MODELS:
            path, condition = source(m)
            got, base = correctness(path, condition), correctness(args.predictions / f"{m}.csv", "standard")
            if len(got) != 900:
                continue
            exact = [k for k in standard if errors[k] == 0]
            inexact = [k for k in standard if errors[k] > 0]
            summary["models"][m] = {
                "restored_minus_standard_exact_items": float(np.mean([got[k] - base[k] for k in exact])) if exact else None,
                "restored_minus_standard_items_with_errors": float(np.mean([got[k] - base[k] for k in inexact]))}
        results[name] = summary
    results["fold_flip_margins"] = {m: flip_margins(args.predictions / f"{m}.csv") for m in MODELS}
    args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "models"} for k, v in results.items()
                      if k != "fold_flip_margins"}, indent=1))
    print(json.dumps(results["fold_flip_margins"]["qwen3-4b"], indent=1))


if __name__ == "__main__":
    main()
