"""Evaluate the effect of question spelling on pinned AZ-Eval short answers."""

import argparse
from dataclasses import asdict
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import sys

from strip import standardize, strip


REVISION = "9b5f0f4b49c9e5bdfc99bb40ead292284b53ef9a"
DATA_SHA256 = "c3b33f006e1393cbda8fd042a387c7c969657d183090ba60ecd7d2374e75f7b4"


def read_jsonl(path):
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--benchmark", required=True, type=Path, help="AZ-Eval dataset snapshot directory")
    parser.add_argument("--scorer-root", required=True, type=Path, help="Canonical AZ-Eval repository root")
    parser.add_argument("--dictionary", type=Path, default=Path("runs/e2/dictionary.json"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--4bit", dest="quantize", action="store_true")
    args = parser.parse_args()
    if args.benchmark.name != REVISION:
        parser.error(f"Expected the pinned AZ-Eval revision {REVISION}")
    if args.batch_size < 1 or (args.limit is not None and args.limit < 1):
        parser.error("Batch size and item limit must be positive")
    source = args.benchmark / "az_eval_v0.jsonl"
    if file_hash(source) != DATA_SHA256:
        raise ValueError(f"AZ-Eval data digest differs from the pinned source: {source}")

    # Run the original prompt builder, generator, and scorer without writing into P-006.
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(args.scorer_root.resolve()))
    # e2_ambiguity loads pyarrow, which must be imported before torch on Windows (else a native crash).
    from e2_ambiguity import restore_dictionary
    import torch

    from src.metrics import STRICT, bootstrap_ci, paired_bootstrap_diff, score_example
    from src.run_eval import GenerationConfig, TransformersBackend, run_evaluation

    records = read_jsonl(source)
    if len(records) != 1006 or len({row["id"] for row in records}) != len(records):
        raise ValueError("Expected 1,006 distinct AZ-Eval items")
    if args.limit is not None:
        records = sorted(records, key=lambda row: hashlib.sha256(row["id"].encode()).digest())[:args.limit]
    dictionary = json.loads(args.dictionary.read_text(encoding="utf-8"))
    conditions = {
        "standard": standardize,
        "ascii": strip,
        "restored_dictionary": lambda text: restore_dictionary(strip(text), dictionary),
    }
    config = GenerationConfig(seed=42, batch_size=args.batch_size)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    run = {
        "benchmark_revision": REVISION,
        "data_sha256": DATA_SHA256,
        "dictionary_sha256": file_hash(args.dictionary),
        "script_sha256": file_hash(Path(__file__)),
        "scorer_sha256": file_hash(args.scorer_root / "src/metrics.py"),
        "generator_sha256": file_hash(args.scorer_root / "src/run_eval.py"),
        "model": args.snapshot.resolve().parent.parent.name,
        "model_revision": args.snapshot.name,
        "device": device,
        "torch": str(torch.__version__),
        "transformers": version("transformers"),
        "quantized_nf4": args.quantize,
        "generation": vars(config),
        "limit": args.limit,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    metadata_path = args.output / "run.json"
    if metadata_path.exists():
        if json.loads(metadata_path.read_text(encoding="utf-8")) != run:
            raise ValueError(f"Existing AZ-Eval run has different settings: {metadata_path}")
    else:
        metadata_path.write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")

    backend = None
    scores = {}
    for name, transform in conditions.items():
        path = args.output / f"{name}.jsonl"
        prompts = [dict(row, question_az=transform(row["question_az"])) for row in records]
        if not path.exists() or len(read_jsonl(path)) < len(records):
            if backend is None:
                torch.set_num_threads(min(4, torch.get_num_threads()))
                backend = TransformersBackend(str(args.snapshot.resolve()), config, args.quantize, device)
            print(name, flush=True)
            run_evaluation(prompts, backend, "az", path, config)
        responses = read_jsonl(path)
        indexed = {row["id"]: row["raw_response"] for row in responses}
        if len(responses) != len(records) or indexed.keys() != {row["id"] for row in records}:
            raise ValueError(f"Incomplete or mismatched AZ-Eval results: {path}")
        scores[name] = [
            score_example(indexed[row["id"]], [row["answer"], *(row["answer_aliases"] or [])], STRICT)
            for row in records
        ]

    summary = {}
    for metric in ("em", "f1"):
        values = {name: [row[metric] for row in rows] for name, rows in scores.items()}
        summary[metric] = {
            "by_condition": {name: asdict(bootstrap_ci(data, seed=42)) for name, data in values.items()},
            "paired_deltas": {
                f"{left}_minus_{right}": asdict(paired_bootstrap_diff(values[left], values[right], seed=42))
                for left, right in (("ascii", "standard"), ("restored_dictionary", "ascii"))
            },
        }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
