"""Evaluate identity and dictionary restoration on FLORES and held-out Wikipedia."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from time import perf_counter_ns

from e1_tokens import flores_pairs
from e2_ambiguity import WORD, restore_dictionary
from strip import standardize, strip


def evaluate(examples, restore):
    counts = Counter()
    elapsed = 0
    for gold, weight in examples:
        gold = standardize(gold)
        folded = strip(gold)
        start = perf_counter_ns()
        prediction = restore(folded)
        elapsed += perf_counter_ns() - start
        if strip(prediction) != folded or len(prediction) != len(gold):
            raise ValueError("Restorer changed the folded text")
        gold_words = WORD.findall(gold)
        predicted_words = WORD.findall(prediction)
        counts["words"] += weight * len(gold_words)
        counts["correct_words"] += weight * sum(a == b for a, b in zip(gold_words, predicted_words, strict=True))
        counts["changed_words"] += weight * sum(strip(word) != word for word in gold_words)
        counts["correct_changed_words"] += weight * sum(a == b and strip(a) != a
                                                         for a, b in zip(gold_words, predicted_words, strict=True))
        for target, source, predicted in zip(gold, folded, prediction, strict=True):
            counts["gold_marks"] += weight * (target != source)
            counts["predicted_marks"] += weight * (predicted != source)
            counts["correct_marks"] += weight * (target == predicted and target != source)
    return {
        **counts,
        "word_accuracy": counts["correct_words"] / counts["words"],
        "changed_word_accuracy": counts["correct_changed_words"] / counts["changed_words"],
        "diacritic_position_f1": 2 * counts["correct_marks"] / (counts["gold_marks"] + counts["predicted_marks"]),
        "total_restore_seconds": elapsed / 1e9,
    }


def baseline_restorers(dictionary, aztext_snapshot=None):
    methods = {"identity": lambda text: text, "dictionary": lambda text: restore_dictionary(text, dictionary)}
    if aztext_snapshot:
        sys.path.insert(0, str(aztext_snapshot.resolve(strict=True)))
        try:
            from aztext import deasciify
        finally:
            sys.path.pop(0)

        def restore_aztext(text):
            def replace(match):
                word = match.group()
                restored = deasciify(word)
                return restored if strip(restored) == word and len(restored) == len(word) else word

            return WORD.sub(replace, text)

        methods["aztext_constrained"] = restore_aztext
    return methods


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flores", type=Path, default=Path("data/raw/flores"))
    parser.add_argument("--lexicon", type=Path, default=Path("runs/e2"))
    parser.add_argument("--aztext-snapshot", type=Path)
    parser.add_argument("--output", type=Path, default=Path("runs/e4_restoration.json"))
    args = parser.parse_args()
    dictionary = json.loads((args.lexicon / "dictionary.json").read_text(encoding="utf-8"))
    wiki_counts = json.loads((args.lexicon / "test_counts.json").read_text(encoding="utf-8"))
    data = {split: [] for split in ("dev", "devtest")}
    for split, _, text, _ in flores_pairs(args.flores):
        data[split].append((text, 1))
    data["wikipedia_heldout_words"] = list(wiki_counts.items())
    methods = baseline_restorers(dictionary, args.aztext_snapshot)
    results = {split: {name: evaluate(rows, restore) for name, restore in methods.items()}
               for split, rows in data.items()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    for split, methods_result in results.items():
        for method, values in methods_result.items():
            print(split, method, round(values["word_accuracy"], 4), round(values["diacritic_position_f1"], 4))


if __name__ == "__main__":
    main()
