"""Summarize complete Belebele predictions with paired inference."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest


def paired(condition, baseline):
    difference = condition.astype(int) - baseline.astype(int)
    wins = int((difference == 1).sum())
    losses = int((difference == -1).sum())
    clusters = difference.groupby(level="link").agg(["sum", "size"]).to_numpy()
    rng = np.random.default_rng(42)
    draws = rng.integers(len(clusters), size=(10000, len(clusters)))
    sampled = clusters[draws].sum(axis=1)
    interval = np.percentile(sampled[:, 0] / sampled[:, 1], [2.5, 97.5])
    signs = 2 * rng.integers(2, size=(10000, len(clusters)), dtype=np.int8) - 1
    permuted = signs @ clusters[:, 0]
    permutation_p = (1 + np.count_nonzero(np.abs(permuted) >= abs(difference.sum()))) / (len(signs) + 1)
    return {
        "delta": float(difference.mean()), "cluster_bootstrap_95_ci": interval.tolist(),
        "wins": wins, "losses": losses,
        "mcnemar_exact_p": binomtest(wins, wins + losses).pvalue if wins + losses else 1.0,
        "cluster_sign_flip_p": permutation_p,
    }


def model_results(path, additional_restoration=None):
    rows = pd.read_csv(path)
    if additional_restoration is not None:
        extra = pd.read_csv(additional_restoration)
        primary_run = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        restored_run = json.loads(additional_restoration.with_suffix(".json").read_text(encoding="utf-8"))
        keys = ("revision", "checkpoint", "torch", "transformers", "limit", "quantized_nf4", "script_sha256", "seed")
        if any(primary_run[key] != restored_run[key] for key in keys):
            raise ValueError(f"Different model or scoring settings in {additional_restoration}")
        for language in ("azj_Latn.jsonl", "eng_Latn.jsonl"):
            if primary_run["data_sha256"][language] != restored_run["data_sha256"][language]:
                raise ValueError(f"Different benchmark data in {additional_restoration}: {language}")
        if rows["passage_truncated"].any() or extra["passage_truncated"].any():
            raise ValueError("Score conditions together when passages require truncation")
        if set(extra["condition"]) != {"restored_byt5"} or "restored_byt5" in set(rows["condition"]):
            raise ValueError(f"Expected only the additional restored_byt5 condition in {additional_restoration}")
        rows = pd.concat([rows, extra], ignore_index=True)
    if set(rows["gold"]) - {0, 1, 2, 3} or set(rows["pred"]) - {0, 1, 2, 3}:
        raise ValueError(f"Invalid answer label in {path}")
    if (rows.groupby(["link", "question_number"])["gold"].nunique() != 1).any():
        raise ValueError(f"Answer key differs across conditions in {path}")
    rows["correct"] = rows["gold"] == rows["pred"]
    paired_scores = rows.pivot(index=["link", "question_number"], columns="condition", values="correct")
    if paired_scores.shape[0] != 900 or paired_scores.isna().any().any():
        raise ValueError(f"Expected 900 complete paired items in {path}")
    estimates = {}
    groups = rows.groupby("condition")
    for condition in paired_scores:
        group = groups.get_group(condition)
        result = {"accuracy": float(paired_scores[condition].mean()), "n": len(group),
                  "mean_model_input_tokens": float(group["input_tokens"].mean())}
        if "passage_truncated" in group:
            result["n_passages_truncated"] = int(group["passage_truncated"].sum())
        if condition == "restored_dictionary":
            result["restoration_ms_p50"] = float(group["restoration_ns"].median() / 1e6)
            result["restoration_ms_p95"] = float(group["restoration_ns"].quantile(.95) / 1e6)
        if condition not in ("standard", "english"):
            changed = group.set_index(["link", "question_number"])["changed"].reindex(paired_scores.index)
            if not pd.api.types.is_bool_dtype(changed):
                raise ValueError(f"Invalid changed indicator for {condition} in {path}")
            result["n_changed_vs_standard"] = int(changed.sum())
            result["vs_standard"] = paired(paired_scores[condition], paired_scores["standard"])
            if not condition.startswith("restored_") and changed.any():
                result["vs_standard_affected_items"] = paired(
                    paired_scores.loc[changed, condition], paired_scores.loc[changed, "standard"])
        if condition.startswith("restored_"):
            result["vs_ascii"] = paired(paired_scores[condition], paired_scores["ascii"])
        estimates[condition] = result
    return estimates


def holm(tests):
    by_p = sorted(tests, key=lambda test: test["cluster_sign_flip_p"])
    running = 0.0
    for rank, result in enumerate(by_p):
        running = min(1.0, max(running, (len(by_p) - rank) * result["cluster_sign_flip_p"]))
        result["cluster_holm_p"] = running


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", nargs="+", type=Path)
    parser.add_argument("--restored-predictions", action="append", default=[], metavar="MODEL=CSV",
                        help="Join a separate ByT5-only CSV to the named base run")
    parser.add_argument("--output", type=Path, default=Path("runs/e3_summary.json"))
    args = parser.parse_args()
    additional = {}
    for argument in args.restored_predictions:
        model, separator, filename = argument.partition("=")
        if not separator or not filename or model in additional or model not in {path.stem for path in args.predictions}:
            parser.error("Each restored predictions argument must specify a base run by stem and a CSV path")
        additional[model] = Path(filename)
    results = {path.stem: model_results(path, additional.get(path.stem)) for path in args.predictions}
    primary, letters, recovery = [], [], []
    for model in results.values():
        for condition, estimate in model.items():
            if condition == "ascii":
                primary.append(estimate["vs_standard"])
            elif condition.startswith("restored_"):
                recovery.extend((estimate["vs_standard"], estimate["vs_ascii"]))
            elif "vs_standard" in estimate:
                letters.append(estimate["vs_standard"])
    for family in (primary, letters, recovery):
        holm(family)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
