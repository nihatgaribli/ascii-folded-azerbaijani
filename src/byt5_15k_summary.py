"""Rebuild the paired Belebele summary with the 15,000-update ByT5 restorer in place of the 1,000-update one.

Each base prediction file is copied to the output folder without its restored_byt5 rows, and the new
restored_byt5 predictions (`runs/e3/<model>-byt5-15k.csv`) are joined through paired_results.py, which checks
that model, scoring settings and benchmark data match. The original files are not modified.
"""

import argparse
import csv
from pathlib import Path
import shutil
import subprocess
import sys

BASE = {"qwen3-8b": "qwen3-8b", "qwen3-4b": "qwen3-4b", "qwen3-1.7b": "qwen3-1.7b",
        "mamaylm-gemma-3-4b": "mamaylm-gemma-3-4b", "aya-expanse-8b": "aya-expanse-8b",
        "smollm2-1.7b": "smollm2-1.7b", "g0-optimized": None, "g1-optimized": None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, default=Path("runs/e3"))
    parser.add_argument("--work", type=Path, default=Path("runs/e3-15k"))
    parser.add_argument("--output", type=Path, default=Path("runs/e3-15k/summary.json"))
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    paths, extra = [], []
    for stem, restored in BASE.items():
        source = args.predictions / f"{stem}.csv"
        target = args.work / f"{stem}.csv"
        with source.open(encoding="utf-8", newline="") as src, target.open("w", encoding="utf-8", newline="") as dst:
            reader = csv.DictReader(src)
            writer = csv.DictWriter(dst, fieldnames=reader.fieldnames)
            writer.writeheader()
            writer.writerows(row for row in reader if row["condition"] != "restored_byt5")
        shutil.copyfile(source.with_suffix(".json"), target.with_suffix(".json"))
        paths.append(str(target))
        if restored:
            extra += ["--restored-predictions", f"{stem}={args.predictions / f'{restored}-byt5-15k.csv'}"]
    subprocess.run([sys.executable, str(Path(__file__).with_name("paired_results.py")), *paths, *extra,
                    "--output", str(args.output)], check=True)


if __name__ == "__main__":
    main()
