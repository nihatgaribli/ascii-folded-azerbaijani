"""Score a fine-tuned ByT5 restorer and prepare its paired Belebele inputs."""

import argparse
from functools import partial
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import re
from time import perf_counter_ns

from e1_tokens import flores_pairs
from strip import strip


def split_input(text, max_bytes):
    """Split on whitespace and return offsets, retaining all boundaries in the source."""
    start = end = None
    size = 0
    for word in re.finditer(r"\S+", text):
        word_bytes = len(word.group().encode("utf-8"))
        if word_bytes > max_bytes:
            if start is not None:
                yield start, end
            start = end = None
            size = 0
            continue
        gap = len(text[end:word.start()].encode("utf-8")) if end is not None else 0
        if start is not None and size + gap + word_bytes > max_bytes:
            yield start, end
            start = end = None
            size = 0
        if start is None:
            start = word.start()
            gap = 0
        end = word.end()
        size += gap + word_bytes
    if start is not None:
        yield start, end


def generate_byt5(source, model, tokenizer, device):
    import torch

    encoded = tokenizer(source, padding=True, return_tensors="pt").to(device)
    with torch.inference_mode():
        ids = model.generate(**encoded, do_sample=False,
                             max_new_tokens=min(2 * encoded.input_ids.shape[1] + 1, 768))[:, 1:]
    return (tokenizer.batch_decode(ids, skip_special_tokens=True),
            int(encoded.attention_mask.sum()), int((ids != tokenizer.pad_token_id).sum()))


FEW_SHOT_EXAMPLES = (
    "Səhər külək əsirdi, amma yağış yağmadı.",
    "Üç şagird bağçada köhnə ağacın yanında dayandı.",
    "İsti çörəyin qoxusu bütün otağa yayıldı.",
)


def generate_few_shot(source, model, tokenizer, device):
    import torch

    examples = "\n".join(f"{strip(text)} → {text}" for text in FEW_SHOT_EXAMPLES)
    messages = [[{"role": "user", "content": (
        "Azərbaycan dilində mətni bərpa et. Hərfləri düzəlt, boşluqları, durğu işarələrini və "
        f"sözlərin sırasını saxla. Yalnız bərpa edilmiş mətni yaz.\n\n{examples}\n\n"
        f"Bərpa ediləcək mətn:\n{text}"
    )}] for text in source]
    prompts = [tokenizer.apply_chat_template(message, tokenize=False, add_generation_prompt=True,
                                             enable_thinking=False) for message in messages]
    encoded = tokenizer(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to(device)
    output_limit = max(len(ids) for ids in tokenizer(source, add_special_tokens=False)["input_ids"]) * 2 + 8
    with torch.inference_mode():
        ids = model.generate(**encoded, do_sample=False, max_new_tokens=output_limit,
                             pad_token_id=tokenizer.pad_token_id)[:, encoded.input_ids.shape[1]:]
    return ([text.strip() for text in tokenizer.batch_decode(ids, skip_special_tokens=True)],
            int(encoded.attention_mask.sum()), int((ids != tokenizer.pad_token_id).sum()))


def restore_texts(texts, generate, batch_size, max_bytes):
    spans = [(index, start, end) for index, text in enumerate(texts)
             for start, end in split_input(text, max_bytes)]
    spans.sort(key=lambda span: len(texts[span[0]][span[1]:span[2]].encode("utf-8")))
    predictions = [[] for _ in texts]
    input_tokens = output_tokens = invalid = 0
    for offset in range(0, len(spans), batch_size):
        batch_spans = spans[offset:offset + batch_size]
        source = [texts[index][start:end] for index, start, end in batch_spans]
        decoded, encoded_count, decoded_count = generate(source)
        input_tokens += encoded_count
        output_tokens += decoded_count
        for (index, start, end), original, restored in zip(batch_spans, source, decoded, strict=True):
            if len(restored) != len(original) or strip(restored) != original:
                invalid += 1
                restored = original
            predictions[index].append((start, end, restored))
        if (offset // batch_size + 1) % 25 == 0:
            print(f"Restored {min(offset + batch_size, len(spans))}/{len(spans)} chunks", flush=True)

    rebuilt = []
    for original, chunks in zip(texts, predictions, strict=True):
        previous = 0
        parts = []
        for start, end, restored in sorted(chunks):
            parts.extend((original[previous:start], restored))
            previous = end
        parts.append(original[previous:])
        rebuilt.append("".join(parts))
    return rebuilt, {"input_tokens": input_tokens, "output_tokens": output_tokens,
                     "chunks": len(spans), "invalid_chunks": invalid}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--flores", type=Path, default=Path("data/raw/flores"))
    parser.add_argument("--wiki-test", type=Path, default=Path("data/cache/byt5/test.jsonl"))
    parser.add_argument("--belebele", type=Path, default=Path("data/raw/belebele/azj_Latn.jsonl"))
    parser.add_argument("--dictionary", type=Path, default=Path("runs/e2/dictionary.json"))
    parser.add_argument("--aztext-snapshot", type=Path)
    parser.add_argument("--few-shot", action="store_true", help="Use a cached Qwen3 checkpoint as a prompted restoration baseline")
    parser.add_argument("--4bit", dest="quantize", action="store_true", help="Load the few-shot model in NF4")
    parser.add_argument("--standalone-only", action="store_true")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--max-bytes", type=int, default=256)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.batch_size < 1 or not 1 <= args.max_bytes <= 383 or (args.limit is not None and args.limit < 1):
        parser.error("Expected positive batch size/limit and byte cap between 1 and 383")
    if args.quantize and not args.few_shot:
        parser.error("--4bit requires --few-shot")

    # e4_restore loads pyarrow, which must be imported before torch on Windows (else a native crash).
    from e4_restore import baseline_restorers, evaluate
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    from e3_accuracy import FIELDS, load_model, read_rows

    torch.set_num_threads(min(4, torch.get_num_threads()))
    if args.few_shot:
        model, tokenizer, device = load_model(args.checkpoint, args.quantize)
        tokenizer.padding_side = "left"
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        generate = generate_few_shot
    else:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if device == "cuda" else torch.float32
        tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
        model = AutoModelForSeq2SeqLM.from_pretrained(args.checkpoint, local_files_only=True, dtype=dtype).to(device).eval()
        generate = generate_byt5
    run_restorer = partial(generate, model=model, tokenizer=tokenizer, device=device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    datasets = {
        "flores_devtest": [az for split, _, az, _ in flores_pairs(args.flores) if split == "devtest"],
        "wiki_test": [json.loads(line) for line in args.wiki_test.read_text(encoding="utf-8").splitlines()],
    }
    dictionary = json.loads(args.dictionary.read_text(encoding="utf-8"))
    baselines = baseline_restorers(dictionary, args.aztext_snapshot)
    inputs = [args.wiki_test, args.flores / "azj_Latn.devtest", args.dictionary]
    if not args.standalone_only:
        inputs.append(args.belebele)
    if (args.checkpoint / "training.json").exists():
        inputs.append(args.checkpoint / "training.json")
    settings = {"checkpoint": str(args.checkpoint.resolve()), "device": device, "torch": str(torch.__version__),
                "method": "few_shot" if args.few_shot else "byt5", "quantized_nf4": args.quantize,
                "transformers": version("transformers"), "batch_size": args.batch_size, "max_bytes": args.max_bytes,
                "limit": args.limit, "standalone_only": args.standalone_only,
                "aztext_revision": args.aztext_snapshot.name if args.aztext_snapshot else None,
                "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "inputs_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in inputs}}
    metrics_path = args.output_dir / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else dict(settings)
    if any(metrics.get(key) != value for key, value in settings.items()):
        raise ValueError(f"Existing restoration metrics have different settings: {metrics_path}")

    def save_metrics():
        pending = metrics_path.with_suffix(".tmp")
        pending.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
        pending.replace(metrics_path)

    for name, sentences in datasets.items():
        if name in metrics:
            continue
        print(name, flush=True)
        sentences = sentences[:args.limit]
        folded = list(dict.fromkeys(map(strip, sentences)))
        started = perf_counter_ns()
        restored, cost = restore_texts(folded, run_restorer, args.batch_size, args.max_bytes)
        elapsed = (perf_counter_ns() - started) / 1e9
        predictions = dict(zip(folded, restored, strict=True))
        examples = [(sentence, 1) for sentence in sentences]
        values = evaluate(examples, predictions.__getitem__)
        metrics[name] = {**values, **cost, "total_restore_seconds": elapsed, "sentences": len(sentences),
                         "unique_inputs": len(folded)}
        metrics[name]["baselines"] = {method: evaluate(examples, restorer) for method, restorer in baselines.items()}
        save_metrics()
        print(name, values["word_accuracy"], cost, flush=True)
    output_file = args.output_dir / "belebele_restored.jsonl"
    if args.standalone_only or ("belebele" in metrics and output_file.is_file()):
        return
    rows = list(read_rows(args.belebele).items())[:args.limit]
    # Score a shared passage once and then reuse it across its questions.
    distinct = dict.fromkeys(strip(row[field]) for _, row in rows for field in FIELDS)
    started = perf_counter_ns()
    print("belebele", flush=True)
    restored, cost = restore_texts(list(distinct), run_restorer, args.batch_size, args.max_bytes)
    elapsed = (perf_counter_ns() - started) / 1e9
    lookup = dict(zip(distinct, restored, strict=True))
    pending_output = output_file.with_suffix(".tmp")
    with pending_output.open("w", encoding="utf-8") as output:
        for (link, number), row in rows:
            restored_fields = {field: lookup[strip(row[field])] for field in FIELDS}
            output.write(json.dumps({"link": link, "question_number": number, "texts": restored_fields},
                                    ensure_ascii=False) + "\n")
    pending_output.replace(output_file)
    metrics["belebele"] = {**cost, "total_restore_seconds": elapsed, "unique_fields": len(distinct),
                           "items": len(rows)}
    save_metrics()


if __name__ == "__main__":
    main()
