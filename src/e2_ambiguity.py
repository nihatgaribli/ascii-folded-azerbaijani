"""Build a Wikipedia word lexicon and measure collisions under ASCII folding."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re

import pyarrow.parquet as pq

from strip import az_lower, standardize, strip


WORD = re.compile(r"\b[a-zA-ZƏəİıŞşÇçĞğÖöÜü]+\b")


def wikipedia_counts(path):
    counts = {"train": Counter(), "test": Counter()}
    articles = Counter()
    for batch in pq.ParquetFile(path).iter_batches(columns=["id", "text"], batch_size=512):
        for row in batch.to_pylist():
            bucket = int.from_bytes(hashlib.sha256(str(row["id"]).encode()).digest()[:8], "big") % 20
            split = "test" if bucket == 0 else "train"
            articles[split] += 1
            counts[split].update(WORD.findall(az_lower(row["text"])))
    return counts, articles


def fold_groups(counts):
    groups = defaultdict(list)
    for word, frequency in counts.items():
        groups[strip(word)].append((word, frequency))
    return groups


def summary(counts):
    groups = fold_groups(counts)
    collisions = {fold: sorted(forms, key=lambda pair: (-pair[1], pair[0]))
                  for fold, forms in groups.items() if len(forms) > 1}
    collision_counts = {fold: sum(count for _, count in forms) for fold, forms in collisions.items()}
    return {
        "standard_types": len(counts),
        "folded_types": len(groups),
        "running_tokens": counts.total(),
        "ambiguous_standard_types": sum(map(len, collisions.values())),
        "ambiguous_folded_types": len(collisions),
        "ambiguous_running_tokens": sum(collision_counts.values()),
        "top_collisions": [{"fold": fold, "tokens": collision_counts[fold], "forms": collisions[fold]}
                           for fold in sorted(collisions, key=lambda k: (-collision_counts[k], k))[:30]],
    }


def most_frequent_forms(counts):
    return {fold: min(forms, key=lambda pair: (-pair[1], pair[0]))[0]
            for fold, forms in fold_groups(counts).items()}


def collision_support(counts):
    """Measure collision rates when the second spelling must meet a support threshold."""
    groups = fold_groups(counts)
    supports = []
    for forms in groups.values():
        if len(forms) > 1:
            frequencies = sorted((frequency for _, frequency in forms), reverse=True)
            supports.append((frequencies[1], sum(frequencies)))

    results = []
    for minimum, share in ((1, 0), (5, 0), (10, 0), (5, .01), (5, .05)):
        qualifying = [total for second, total in supports if second >= minimum and second >= share * total]
        results.append({"min_second_form_count": minimum, "min_second_form_share": share,
                        "ambiguous_folded_types": len(qualifying), "ambiguous_running_tokens": sum(qualifying)})
    return {"folded_types": len(groups), "running_tokens": sum(counts.values()), "thresholds": results}


def restore_dictionary(text, forms):
    def replace(match):
        word = match.group()
        candidate = forms.get(word.lower(), word)
        candidate = "".join(("İ" if char == "i" else "I" if char == "ı" else char.upper())
                            if source.isupper() else char for source, char in zip(word, candidate, strict=True))
        return candidate if strip(candidate) == word else word

    return WORD.sub(replace, standardize(text))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wikipedia", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/e2"))
    args = parser.parse_args()
    counts, articles = wikipedia_counts(args.wikipedia)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results = {"articles": articles, **summary(counts["train"] + counts["test"])}
    (args.output_dir / "ambiguity.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    support = collision_support(counts["test"])
    (args.output_dir / "heldout-collisions.json").write_text(json.dumps(support, indent=2) + "\n", encoding="utf-8")
    for name, values in (("dictionary", most_frequent_forms(counts["train"])), ("test_counts", counts["test"])):
        (args.output_dir / f"{name}.json").write_text(json.dumps(values, ensure_ascii=False), encoding="utf-8")
    print({key: value for key, value in results.items() if key != "top_collisions"}, flush=True)


if __name__ == "__main__":
    main()
