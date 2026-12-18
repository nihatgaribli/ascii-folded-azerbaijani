"""Measure token counts on aligned FLORES-200 sentences."""

import argparse
from base64 import b64decode
import csv
from importlib.metadata import version
import json
from pathlib import Path

from strip import LETTER_PAIRS, standardize, strip


def flores_pairs(directory):
    for split in ("dev", "devtest"):
        columns = [(directory / f"{lang}.{split}").read_text(encoding="utf-8-sig").splitlines()
                   for lang in ("azj_Latn", "eng_Latn")]
        expected_rows = {"dev": 997, "devtest": 1012}[split]
        if any(len(rows) != expected_rows or not all(rows) for rows in columns):
            raise ValueError(f"Expected {expected_rows} nonempty lines per language in {split}")
        for item_id, (az, en) in enumerate(zip(*columns, strict=True), start=1):
            yield split, item_id, az, en


def tokenizer_counters(snapshot_paths):
    import tiktoken

    for name in ("o200k_base", "cl100k_base"):
        encoding = tiktoken.get_encoding(name)
        yield name, f"tiktoken-{version('tiktoken')}", lambda texts: [
            len(encoding.encode_ordinary(text)) for text in texts
        ]
    yield "utf8_bytes", "UTF-8", lambda texts: [len(text.encode("utf-8")) for text in texts]
    if snapshot_paths:
        from transformers import AutoTokenizer

        for path in snapshot_paths:
            model_id = path.parent.parent.name.removeprefix("models--").replace("--", "/", 1)
            if (path / "az_unigram_32k.model").is_file():
                from sentencepiece import SentencePieceProcessor

                sp = SentencePieceProcessor(model_file=str(path / "az_unigram_32k.model"))
                yield model_id, path.name, lambda texts: list(map(len, sp.encode(texts)))
                continue
            if (path / "tekken.json").is_file() and not (path / "tokenizer.json").exists():
                spec = json.loads((path / "tekken.json").read_bytes())
                cfg = spec["config"]
                size = cfg["default_vocab_size"] - cfg["default_num_special_tokens"]
                vocab = {b64decode(row["token_bytes"]): row["rank"] for row in spec["vocab"] if row["rank"] < size}
                tekken = tiktoken.Encoding(name="tekken", pat_str=cfg["pattern"], mergeable_ranks=vocab, special_tokens={})
                yield model_id + "/Tekken", path.name, lambda texts: [len(tekken.encode_ordinary(text)) for text in texts]
                continue
            tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
            yield model_id, path.name, lambda texts: [
                len(ids) for ids in tokenizer(texts, add_special_tokens=False, verbose=False)["input_ids"]
            ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/raw/flores"))
    parser.add_argument("--output", type=Path, default=Path("runs/e1_tokens.csv"))
    parser.add_argument("--snapshot", type=Path, action="append", default=[])
    args = parser.parse_args()

    pairs = list(flores_pairs(args.data))
    standard = [standardize(az) for _, _, az, _ in pairs]
    conditions = {"standard": standard, "english": [standardize(en) for _, _, _, en in pairs]}
    conditions.update({scheme: [strip(text, scheme) for text in standard]
                       for scheme in ("ascii", *LETTER_PAIRS)})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp = args.output.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(("tokenizer", "revision", "split", "item_id", "condition", "tokens", "words", "characters"))
        for name, revision, count in tokenizer_counters(args.snapshot):
            for condition, texts in conditions.items():
                for (split, item_id, _, _), text, tokens in zip(pairs, texts, count(texts), strict=True):
                    writer.writerow((name, revision, split, item_id, condition, tokens, len(text.split()), len(text)))
            print(name, revision, flush=True)
    temp.replace(args.output)


if __name__ == "__main__":
    main()
