"""Fine-tune ByT5-small to restore Azerbaijani spelling on Wikipedia only."""

import argparse
import hashlib
import json
from pathlib import Path
import random
import re
import time

from e1_tokens import flores_pairs
from strip import standardize, strip


SENTENCE_BOUNDARY = re.compile(r"[\r\n]+|(?<=[.!?…])\s+")


def benchmark_texts():
    fields = {" ".join(strip(az).split()) for _, _, az, _ in flores_pairs(Path("data/raw/flores"))}
    with Path("data/raw/belebele/azj_Latn.jsonl").open(encoding="utf-8") as data:
        for raw in data:
            row = json.loads(raw)
            for key in ("flores_passage", "question", *(f"mc_answer{i}" for i in range(1, 5))):
                text = strip(row[key])
                fields.add(" ".join(text.split()))
                fields.update(" ".join(value.split()) for value in SENTENCE_BOUNDARY.split(text))
    return fields


def prepare(wikipedia, directory, max_bytes, train_size, heldout_size):
    import pyarrow.parquet as pq

    excluded = benchmark_texts()
    rng = random.Random(42)
    data = pq.ParquetFile(wikipedia)
    order = list(range(data.metadata.num_row_groups))
    rng.shuffle(order)
    limits = {"train": train_size, "dev": heldout_size, "test": heldout_size}
    examples = {split: [] for split in limits}
    seen = set()
    for index in order:
        articles = data.read_row_group(index, columns=["id", "text"]).to_pylist()
        rng.shuffle(articles)
        for article in articles:
            bucket = int.from_bytes(hashlib.sha256(str(article["id"]).encode()).digest()[:8], "big") % 20
            split = "test" if bucket == 0 else "dev" if bucket == 1 else "train"
            candidates = []
            for value in SENTENCE_BOUNDARY.split(standardize(article["text"])):
                gold = " ".join(value.split())
                if not 24 <= len(gold.encode("utf-8")) < max_bytes:
                    continue
                folded = strip(gold)
                if folded == gold or folded in excluded or folded in seen:
                    continue
                candidates.append((folded, gold))
            for folded, gold in rng.sample(candidates, min(4, len(candidates))):
                if folded not in seen:
                    seen.add(folded)
                    examples[split].append(gold)
        if all(len(examples[split]) >= limit for split, limit in limits.items()):
            break
    directory.mkdir(parents=True, exist_ok=True)
    for split, rows in examples.items():
        rng.shuffle(rows)
        sampled = rows[:limits[split]]
        if len(sampled) != limits[split]:
            raise ValueError(f"Only {len(sampled)} eligible {split} examples for requested {limits[split]}")
        (directory / f"{split}.jsonl").write_text(
            "\n".join(json.dumps(text, ensure_ascii=False) for text in sampled) + "\n", encoding="utf-8")
        print(split, len(sampled), flush=True)


def train(args):
    import torch
    from transformers import Adafactor, AutoModelForSeq2SeqLM, AutoTokenizer

    torch.manual_seed(42)
    torch.set_num_threads(min(8, torch.get_num_threads()))
    rng = random.Random(42)
    tokenizer = AutoTokenizer.from_pretrained(args.snapshot, local_files_only=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.snapshot, local_files_only=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    train_path, dev_path = (args.data / f"{split}.jsonl" for split in ("train", "dev"))
    rows = [json.loads(line) for line in train_path.read_text(encoding="utf-8").splitlines()]
    dev = [json.loads(line) for line in dev_path.read_text(encoding="utf-8").splitlines()][:args.dev_limit]
    if not rows or not dev:
        raise ValueError("Expected nonempty prepared train and development splits")

    def batch(texts):
        inputs = tokenizer([strip(text) for text in texts], padding=True, return_tensors="pt").to(device)
        targets = tokenizer(text_target=texts, padding=True, return_tensors="pt").input_ids.to(device)
        return {**inputs, "labels": targets.masked_fill(targets == tokenizer.pad_token_id, -100)}

    def chunks(texts):
        return (texts[start:start + args.batch_size] for start in range(0, len(texts), args.batch_size))

    args.output.mkdir(parents=True, exist_ok=True)
    checkpoint = args.output / "training-state.pt"
    settings = {
        "base_revision": args.snapshot.name, "torch": str(torch.__version__), "seed": 42,
        "steps": args.steps, "batch_size": args.batch_size, "accumulation": args.accumulation,
        "dev_limit": args.dev_limit, "device": device.type, "learning_rate": args.learning_rate,
        "train_sha256": hashlib.sha256(train_path.read_bytes()).hexdigest(),
        "dev_sha256": hashlib.sha256(dev_path.read_bytes()).hexdigest(),
    }
    state = torch.load(checkpoint, map_location="cpu", weights_only=True) if checkpoint.exists() else None
    if state is not None:
        if state["settings"] != settings:
            raise ValueError(f"Checkpoint settings differ from this run: {checkpoint}")
        model.load_state_dict(state.pop("model"))
    model.to(device)
    optimizer = Adafactor(model.parameters(), lr=args.learning_rate, relative_step=False,
                         scale_parameter=False, warmup_init=False)
    started = time.perf_counter()
    elapsed = 0.0
    losses, seen_examples = [], 0
    if state is not None:
        optimizer.load_state_dict(state["optimizer"])
        rng.setstate(state["sampling_rng"])
        torch.set_rng_state(state["torch_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"])
        losses, seen_examples, elapsed = state["losses"], state["examples_seen"], state["elapsed_seconds"]
        del state
        print(f"Resuming after step {len(losses)}", flush=True)
    for step in range(len(losses) + 1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        sampled = rng.sample(rows, min(args.batch_size * args.accumulation, len(rows)))
        for texts in chunks(sampled):
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                loss = model(**batch(texts)).loss
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite training loss at step {step}")
            weight = len(texts) / len(sampled)
            (weight * loss).backward()
            step_loss += weight * loss.detach().item()
        optimizer.step()
        seen_examples += len(sampled)
        losses.append(step_loss)
        if step == 1 or step % 25 == 0:
            print(f"step {step}/{args.steps} loss {step_loss:.4f}", flush=True)
        if step % args.checkpoint_every == 0 or step == args.steps:
            pending = checkpoint.with_suffix(".tmp")
            torch.save({
                "settings": settings, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "sampling_rng": rng.getstate(), "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state() if device.type == "cuda" else None,
                "losses": losses, "examples_seen": seen_examples,
                "elapsed_seconds": elapsed + time.perf_counter() - started,
            }, pending)
            pending.replace(checkpoint)
    model.eval()
    with torch.inference_mode():
        loss = [model(**batch(texts)).loss.item() for texts in chunks(dev)]
    model.config.use_cache = True
    model.save_pretrained(args.output)
    tokenizer.save_pretrained(args.output)
    (args.output / "training.json").write_text(json.dumps({
        **settings, "examples_seen": seen_examples,
        "elapsed_seconds": elapsed + time.perf_counter() - started, "train_losses": losses,
        "dev_mean_batch_loss": sum(loss) / len(loss),
    }, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    prep = modes.add_parser("prepare")
    prep.add_argument("wikipedia", type=Path)
    prep.add_argument("--data", type=Path, default=Path("data/cache/byt5"))
    prep.add_argument("--max-bytes", type=int, default=384)
    prep.add_argument("--train-size", type=int, default=120000)
    prep.add_argument("--heldout-size", type=int, default=3000)
    fit = modes.add_parser("fit")
    fit.add_argument("snapshot", type=Path)
    fit.add_argument("--data", type=Path, default=Path("data/cache/byt5"))
    fit.add_argument("--output", type=Path, required=True)
    fit.add_argument("--steps", type=int, default=1000)
    fit.add_argument("--batch-size", type=int, default=1)
    fit.add_argument("--accumulation", type=int, default=8)
    fit.add_argument("--dev-limit", type=int, default=128)
    fit.add_argument("--checkpoint-every", type=int, default=100)
    fit.add_argument("--learning-rate", type=float, default=3e-4)
    args = parser.parse_args()
    if args.mode == "prepare":
        if min(args.train_size, args.heldout_size) < 1 or args.max_bytes <= 24:
            parser.error("Expected positive split sizes and a byte limit above 24")
        prepare(args.wikipedia, args.data, args.max_bytes, args.train_size, args.heldout_size)
    else:
        if min(args.steps, args.batch_size, args.accumulation, args.dev_limit, args.checkpoint_every) < 1 or args.learning_rate <= 0:
            parser.error("Expected positive training parameters")
        train(args)


if __name__ == "__main__":
    main()
