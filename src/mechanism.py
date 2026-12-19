"""Post hoc analysis: does the folding loss track lexical ambiguity or the amount of changed input?

Three parts, all on existing Belebele predictions:
A. Per spelling arm: characters and prompt tokens changed per item, next to each model's accuracy change.
B. Dictionary residuals: items whose dictionary restoration differs from the standard text, and whether
   accuracy on those items falls below standard spelling.
C. Item-level regression of the full-fold accuracy change on the share of words in plausible collision groups
   and the share of prompt tokens removed by folding, with passage-cluster bootstrap intervals.
"""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path

import e4_restore  # noqa: F401  (loads pyarrow through e2_ambiguity before numpy-heavy imports)
from e2_ambiguity import WORD, restore_dictionary
from e3_accuracy import FIELDS, read_rows
from strip import LETTER_PAIRS, az_lower, standardize, strip

import numpy as np

ARMS = ("ascii", *LETTER_PAIRS)
MODELS = {"qwen3-8b": "Qwen3-8B", "qwen3-4b": "Qwen3-4B", "qwen3-1.7b": "Qwen3-1.7B",
          "mamaylm-gemma-3-4b": "MamayLM", "aya-expanse-8b": "Aya Expanse 8B"}


def load_predictions(path):
    correct, tokens = defaultdict(dict), defaultdict(dict)
    with path.open(encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            key = (row["link"], row["question_number"])
            correct[key][row["condition"]] = int(int(row["pred"]) == int(row["gold"]))
            tokens[key][row["condition"]] = int(row["input_tokens"])
    return correct, tokens


def plausible_groups(counts, min_count=5, min_share=0.01):
    """Folded forms whose second most frequent held-out spelling passes both thresholds (paper, Section 5.2)."""
    groups = defaultdict(list)
    for word, count in counts.items():
        groups[strip(word)].append(count)
    keep = set()
    for folded, values in groups.items():
        if len(values) > 1:
            values.sort(reverse=True)
            if values[1] >= min_count and values[1] / sum(values) >= min_share:
                keep.add(folded)
    return keep


def cluster_bootstrap_ols(y, x, clusters, draws, seed):
    """OLS coefficients with percentile intervals from resampling clusters."""
    design = np.column_stack([np.ones(len(y)), x])
    beta = np.linalg.lstsq(design, y, rcond=None)[0]
    ids = sorted(set(clusters))
    index = defaultdict(list)
    for i, c in enumerate(clusters):
        index[c].append(i)
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(draws):
        rows = np.concatenate([index[ids[j]] for j in rng.integers(0, len(ids), len(ids))])
        samples.append(np.linalg.lstsq(design[rows], y[rows], rcond=None)[0])
    low, high = np.percentile(np.array(samples), [2.5, 97.5], axis=0)
    return [{"coef": float(b), "ci": [float(l), float(h)]} for b, l, h in zip(beta, low, high)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/raw/belebele"))
    parser.add_argument("--dictionary", type=Path, default=Path("runs/e2/dictionary.json"))
    parser.add_argument("--counts", type=Path, default=Path("runs/e2/test_counts.json"))
    parser.add_argument("--predictions", type=Path, default=Path("runs/e3"))
    parser.add_argument("--output", type=Path, default=Path("runs/mechanism.json"))
    parser.add_argument("--draws", type=int, default=10000)
    args = parser.parse_args()

    az = read_rows(args.data / "azj_Latn.jsonl")
    keys = list(az)
    standard = {k: tuple(standardize(az[k][f]) for f in FIELDS) for k in keys}
    dictionary = json.loads(args.dictionary.read_text(encoding="utf-8"))
    groups = plausible_groups(json.loads(args.counts.read_text(encoding="utf-8")))

    # Part A inputs: characters changed per item and arm (folding maps one code point to one).
    chars = {arm: {k: sum(a != b for t in standard[k] for a, b in zip(t, strip(t, arm))) for k in keys} for arm in ARMS}

    # Part B: dictionary residuals against the standard text.
    restored = {k: tuple(restore_dictionary(strip(t), dictionary) for t in standard[k]) for k in keys}
    changed_words = wrong_words = 0
    residual = {}
    for k in keys:
        errors = 0
        for gold, hyp in zip(standard[k], restored[k]):
            for g, h in zip(WORD.findall(gold), WORD.findall(hyp), strict=True):
                if strip(g) != g:
                    changed_words += 1
                    wrong_words += g != h
                errors += g != h
        residual[k] = errors

    # Part C predictors: share of words in plausible collision groups.
    words = {k: [w for t in standard[k] for w in WORD.findall(az_lower(t))] for k in keys}
    amb_share = {k: sum(strip(w) in groups for w in words[k]) / max(1, len(words[k])) for k in keys}

    results = {"n_items": len(keys), "plausible_groups": len(groups),
               "dictionary_on_belebele": {"changed_words": changed_words, "wrong_changed_words": wrong_words,
                                          "changed_word_accuracy": 1 - wrong_words / changed_words,
                                          "items_exact": sum(v == 0 for v in residual.values()),
                                          "items_with_errors": sum(v > 0 for v in residual.values())},
               "arms": {}, "models": {}}
    predictions = {m: load_predictions(args.predictions / f"{m}.csv") for m in MODELS}
    for arm in ARMS:
        entry = {"mean_chars_changed": float(np.mean([chars[arm][k] for k in keys]))}
        for m, (correct, tokens) in predictions.items():
            entry[f"{m}_mean_tokens_removed"] = float(np.mean([tokens[k]["standard"] - tokens[k][arm] for k in keys]))
            entry[f"{m}_accuracy_change"] = float(np.mean([correct[k][arm] - correct[k]["standard"] for k in keys]))
        results["arms"][arm] = entry

    clusters = [hashlib.sha256(k[0].encode()).hexdigest() for k in keys]
    for m, (correct, tokens) in predictions.items():
        exact = [k for k in keys if residual[k] == 0]
        inexact = [k for k in keys if residual[k] > 0]
        delta = np.array([correct[k]["ascii"] - correct[k]["standard"] for k in keys], dtype=float)
        tok_share = np.array([(tokens[k]["standard"] - tokens[k]["ascii"]) / tokens[k]["standard"] for k in keys])
        amb = np.array([amb_share[k] for k in keys])
        z = lambda v: (v - v.mean()) / v.std()
        results["models"][m] = {
            "dictionary_minus_standard_exact_items": {
                "n": len(exact), "delta": float(np.mean([correct[k]["restored_dictionary"] - correct[k]["standard"] for k in exact]))},
            "dictionary_minus_standard_items_with_errors": {
                "n": len(inexact), "delta": float(np.mean([correct[k]["restored_dictionary"] - correct[k]["standard"] for k in inexact]))},
            "fold_regression": {
                "predictors": ["intercept", "z_ambiguous_word_share", "z_token_share_removed"],
                "terms": cluster_bootstrap_ols(delta, np.column_stack([z(amb), z(tok_share)]), clusters, args.draws, 42),
                "corr_ambiguous_vs_token_share": float(np.corrcoef(amb, tok_share)[0, 1])},
        }
    args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
