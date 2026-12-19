"""Score paired Belebele conditions with the log likelihood of answer labels."""

import argparse
import csv
import hashlib
from importlib.metadata import version
import inspect
import json
import os
from pathlib import Path
import time

import torch

from strip import LETTER_PAIRS, standardize, strip


LABELS = "ABCD"
FIELDS = ("flores_passage", "question", *(f"mc_answer{i}" for i in range(1, 5)))
CONDITIONS = ("standard", "ascii", "restored_dictionary", *LETTER_PAIRS, "english")


def read_rows(path):
    with path.open(encoding="utf-8-sig") as source:
        rows = [json.loads(line) for line in source if line.strip()]
    indexed = {(row["link"], str(row["question_number"])): row for row in rows}
    if len(rows) != 900 or len(indexed) != 900:
        raise ValueError(f"Expected 900 distinct Belebele items in {path}")
    return indexed


def make_prompt(texts, english, fold_instruction=False):
    passage, question, *choices = texts
    listing = "\n".join(f"{letter}. {answer}" for letter, answer in zip(LABELS, choices, strict=True))
    instruction = "Choose the correct answer based on the passage." if english else "Mətnə əsasən düzgün cavabı seçin."
    if fold_instruction:  # sensitivity condition: the instruction line is folded along with the item
        instruction = strip(instruction)
    answer = "Answer" if english else "Cavab"
    return f"{instruction}\n\n{passage}\n\n{question}\n{listing}\n\n{answer}:"


def make_examples(data, conditions, dictionary, limit, restored=None):
    az = read_rows(data / "azj_Latn.jsonl")
    en = read_rows(data / "eng_Latn.jsonl")
    if az.keys() != en.keys():
        raise ValueError("Azerbaijani and English Belebele item IDs differ")
    keys = list(az)
    if limit:
        keys = sorted(keys, key=lambda key: hashlib.sha256(repr(key).encode()).digest())[:limit]
    texts_by_key = {key: tuple(standardize(az[key][field]) for field in FIELDS) for key in keys}
    for key in keys:
        gold = int(az[key]["correct_answer_num"]) - 1
        if int(en[key]["correct_answer_num"]) - 1 != gold:
            raise ValueError(f"Mismatched parallel answer keys for {key}")
        standard = texts_by_key[key]
        variants = []
        for condition in conditions:
            restoration_ns = 0
            if condition == "english":
                texts = tuple(standardize(en[key][field]) for field in FIELDS)
            elif condition == "standard":
                texts = standard
            elif condition == "restored_dictionary":
                from e2_ambiguity import restore_dictionary

                folded = tuple(strip(text) for text in standard)
                started = time.perf_counter_ns()
                texts = tuple(restore_dictionary(text, dictionary) for text in folded)
                restoration_ns = time.perf_counter_ns() - started
            elif condition == "restored_byt5":
                texts = restored[key]
                if tuple(map(strip, texts)) != tuple(map(strip, standard)):
                    raise ValueError(f"Restored fields do not fold back to the source: {key}")
            elif condition == "ascii_prompt":
                texts = tuple(strip(text) for text in standard)
            else:
                texts = tuple(strip(text, condition) for text in standard)
            variants.append(((*key, condition, gold, texts != standard, restoration_ns), texts))
        yield variants


def encode_labels(tokenizer, prompt, bos):
    prefix = tokenizer.encode(prompt, add_special_tokens=False)
    completions = [tokenizer.encode(prompt + " " + label, add_special_tokens=False) for label in LABELS]
    if any(variant[:-1] != prefix for variant in completions):
        raise ValueError("Expected each ' A'–' D' completion to add exactly one token")
    ids = [variant[-1] for variant in completions]
    if len(set(ids)) != len(LABELS):
        raise ValueError("Answer labels did not tokenize distinctly")
    return [bos] + prefix if bos is not None else prefix, ids


def encode_item(variants, tokenizer, bos, context):
    standard = next((texts for fields, texts in variants if fields[2] == "standard"), None)

    def crop(texts, fraction):
        passage, *rest = texts
        if fraction < 1000:
            prefix = passage[:len(passage) * fraction // 1000]
            passage = prefix.rsplit(maxsplit=1)[0] if len(prefix.split()) > 1 else ""
        return passage, *rest

    def encode(fraction):
        encoded = []
        comparison = crop(standard, fraction) if standard is not None else None
        for fields, texts in variants:
            link, number, condition, gold, changed, elapsed = fields
            texts = crop(texts, fraction)
            if comparison is not None:
                changed = texts != comparison
            prompt = make_prompt(texts, condition == "english", condition == "ascii_prompt")
            ids, answers = encode_labels(tokenizer, prompt, bos)
            encoded.append(((link, number, condition, gold, changed, elapsed, fraction < 1000), ids, answers))
        return encoded

    full = encode(1000)
    if context is None or all(len(ids) < context for _, ids, _ in full):
        return full
    # Fit a common prefix for the item across conditions, keeping every question and choice.
    best = encode(0)
    if any(len(ids) >= context for _, ids, _ in best):
        raise ValueError(f"Question and choices alone exceed context length {context}: {best[0][0][:2]}")
    low, high = 1, 999
    while low <= high:
        middle = (low + high) // 2
        candidate = encode(middle)
        if all(len(ids) < context for _, ids, _ in candidate):
            best = candidate
            low = middle + 1
        else:
            high = middle - 1
    return best


def load_model(snapshot, quantize):
    from transformers import (
        AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer, BitsAndBytesConfig,
    )

    # The pinned nano checkpoint classes are local. All loading is offline.
    nano = snapshot.parent.parent.name.startswith("models--AZERDSQ--")
    common = dict(local_files_only=True, trust_remote_code=nano)
    tokenizer = AutoTokenizer.from_pretrained(snapshot, **common)
    config = AutoConfig.from_pretrained(snapshot, **common)
    factory = AutoModelForImageTextToText if config.model_type == "gemma3" else AutoModelForCausalLM
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    options = {"dtype": dtype, "device_map": {"": device}}
    if quantize:
        if device != "cuda":
            raise RuntimeError("4-bit evaluation requires CUDA")
        os.environ.setdefault("BNB_CUDA_VERSION", "130")
        options["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype,
        )
    model = factory.from_pretrained(snapshot, config=config, **common, **options).eval()
    return model, tokenizer, device


@torch.inference_mode()
def score_batch(model, batch, pad, device):
    lengths = [len(ids) for _, ids, _ in batch]
    width = max(lengths)
    ids = torch.tensor([seq + [pad] * (width - len(seq)) for _, seq, _ in batch], device=device)
    positions = torch.tensor(lengths, device=device) - 1
    mask = torch.arange(width, device=device)[None, :] <= positions[:, None]
    options = {"attention_mask": mask.long(), "use_cache": False}
    hook = None
    if "logits_to_keep" in inspect.signature(model.forward).parameters:
        selected, positions = torch.unique(positions, sorted=True, return_inverse=True)
        options["logits_to_keep"] = selected
    elif model.config.model_type in {"g0nano", "nanogpt"}:
        selected, positions = torch.unique(positions, sorted=True, return_inverse=True)
        # The nano checkpoints' output heads otherwise materialize logits for every padded position.
        hook = model.lm_head.register_forward_pre_hook(lambda _, inputs: (inputs[0].index_select(1, selected),))
    try:
        logits = model(ids, **options).logits[torch.arange(len(batch), device=device), positions].float()
    finally:
        if hook is not None:
            hook.remove()
    answer_ids = torch.tensor([answers for _, _, answers in batch], device=device)
    scores = logits.log_softmax(dim=-1).gather(1, answer_ids)
    if not torch.isfinite(scores).all():
        raise ValueError("Nonfinite answer log likelihood")
    return scores.cpu().tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--data", type=Path, default=Path("data/raw/belebele"))
    parser.add_argument("--dictionary", type=Path, default=Path("runs/e2/dictionary.json"))
    parser.add_argument("--restored-json", type=Path, help="Prepared ByT5 Belebele restorations")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--4bit", dest="quantize", action="store_true")
    parser.add_argument("--conditions", nargs="+", choices=(*CONDITIONS, "restored_byt5", "ascii_prompt"), default=CONDITIONS)
    args = parser.parse_args()
    if args.batch_size <= 0 or (args.limit is not None and not 1 <= args.limit <= 900):
        parser.error("batch size must be positive and limit must be between 1 and 900")
    if "restored_byt5" in args.conditions and args.restored_json is None:
        parser.error("restored_byt5 requires --restored-json")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    dictionary_bytes = args.dictionary.read_bytes() if "restored_dictionary" in args.conditions else b"{}"
    inputs = [args.data / f"{lang}.jsonl" for lang in ("azj_Latn", "eng_Latn")]
    restored = None
    if args.restored_json is not None:
        inputs.append(args.restored_json)
        restored_rows = [json.loads(line) for line in args.restored_json.read_text(encoding="utf-8").splitlines()]
        restored = {(row["link"], str(row["question_number"])): tuple(row["texts"][field] for field in FIELDS)
                    for row in restored_rows}
        if len(restored) != len(restored_rows):
            raise ValueError("Duplicate restored item IDs")
    metadata = {
        "revision": args.snapshot.name, "checkpoint": args.snapshot.parent.parent.name,
        "torch": torch.__version__, "transformers": version("transformers"),
        "limit": args.limit, "conditions": list(args.conditions), "quantized_nf4": args.quantize,
        "data_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},
        "dictionary_sha256": hashlib.sha256(dictionary_bytes).hexdigest(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "seed": 42,
    }
    meta_path = args.output.with_suffix(".json")
    if meta_path.exists() and json.loads(meta_path.read_text(encoding="utf-8")) != metadata:
        raise ValueError(f"Resume configuration differs from {meta_path}")
    if args.output.exists() and not meta_path.exists():
        raise ValueError("Existing predictions have no matching metadata file")
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    done = set()
    if args.output.exists():
        with args.output.open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                if row["logp_D"] is None:
                    raise ValueError("Incomplete CSV row at resume")
                done.add((row["link"], row["question_number"], row["condition"]))

    torch.manual_seed(42)
    torch.set_num_threads(min(8, torch.get_num_threads()))
    model, tokenizer, device = load_model(args.snapshot, args.quantize)
    config = getattr(model.config, "text_config", model.config)
    context = getattr(config, "max_position_embeddings", None) or getattr(config, "block_size", None)
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    pad = 0 if pad is None else pad
    bos = tokenizer.bos_token_id if getattr(tokenizer, "add_bos_token", False) else None
    examples = []
    for variants in make_examples(args.data, args.conditions, json.loads(dictionary_bytes), args.limit, restored):
        unfinished = {fields[:3] for fields, _ in variants} - done
        if unfinished:
            examples.extend(example for example in encode_item(variants, tokenizer, bos, context)
                            if example[0][:3] in unfinished)
    examples.sort(key=lambda example: len(example[1]))

    header = ("link", "question_number", "condition", "gold", "changed", "restoration_ns", "passage_truncated",
              "input_tokens", "pred", "logp_A", "logp_B", "logp_C", "logp_D")
    write_header = not args.output.exists() or args.output.stat().st_size == 0
    with args.output.open("a", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        if write_header:
            writer.writerow(header)
        for offset in range(0, len(examples), args.batch_size):
            batch = examples[offset:offset + args.batch_size]
            for (fields, ids, _), scores in zip(batch, score_batch(model, batch, pad, device), strict=True):
                writer.writerow((*fields, len(ids), scores.index(max(scores)), *scores))
            stream.flush()
            if offset % (args.batch_size * 25) == 0:
                print(f"Wrote {min(offset + args.batch_size, len(examples))}/{len(examples)} remaining items", flush=True)
    print(f"Complete: {args.output}", flush=True)


if __name__ == "__main__":
    main()
