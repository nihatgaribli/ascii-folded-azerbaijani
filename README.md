# Token cost and reading comprehension in ASCII-folded Azerbaijani

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25386190.svg)](https://doi.org/10.5281/zenodo.25386190)

Code and results for a study of Azerbaijani typed without its special letters
(ə ı ş ç ğ ö ü written as e i s c g o u). The study measures

1. **Token cost**: tokens for standard and folded Azerbaijani across 11 tokenizers, and parity with English, on FLORES-200.
2. **Accuracy**: paired Belebele reading comprehension (900 items) under standard spelling, full folding, seven
   single-letter folds, and two restorations, for eight open models. A secondary short-answer test uses AZ-Eval.
   Sensitivity runs fold the prompt instruction too (three models) and repeat Qwen3-1.7B in BF16.
3. **Restoration**: a Wikipedia frequency dictionary, `aztext`, a fine-tuned ByT5-small (15,000 updates; a
   1,000-update run is kept as a budget point) and few-shot Qwen3-8B, scored on FLORES and held-out Wikipedia and
   used before the reading model.

## Repository layout

| Path | Contents |
|---|---|
| `src/strip.py` | Folding schemes (`ascii` and one scheme per letter) with NFC handling |
| `src/e1_tokens.py` | Token counts, fertility and parity on FLORES-200 |
| `src/e2_ambiguity.py` | Wikipedia lexicon, fold collisions, dictionary restorer |
| `src/e3_accuracy.py` | Belebele log-likelihood scoring for all spelling conditions |
| `src/paired_results.py` | Paired differences, passage-cluster bootstrap, sign-flip tests, Holm correction |
| `src/e4_restore.py`, `src/train_byt5.py`, `src/byt5_restore.py` | Restoration baselines, ByT5 training, ByT5 and few-shot restoration |
| `src/az_eval.py` | AZ-Eval with folded or restored questions, using the AZ-Eval scorer |
| `src/byt5_15k_summary.py` | Paired summary with the 15,000-update ByT5 predictions in place of the 1,000-update ones |
| `src/mechanism.py` | Post hoc analysis: per-arm characters and tokens changed, dictionary residuals, item-level regression |
| `src/restoration_residuals.py` | Word-level restoration quality on Belebele per restorer; confidence margins of answers that folding flips |
| `src/plot_results.py` | Single-letter ablation figure |
| `src/plot_forest.py` | Paper Figure 1: forest plot of folding and restoration (five models) and the Qwen3-4B single-letter arms, from `runs/e3-15k/summary.json` |
| `tests/` | Unit tests for folding and scoring |
| `data/SOURCES.md` | Versions, licences and SHA-256 digests of all inputs |
| `runs/` | All result files reported in the paper (see below) |

## Results in `runs/`

- `e1_tokens.csv`: per-sentence token counts for every tokenizer and spelling condition.
- `e2/`: lexicon statistics, fold collisions, and the restoration dictionary (`dictionary.json`).
- `e3/<model>.csv`: one row per Belebele item and condition with the prediction, the four answer log likelihoods and
  the input length. `<model>.json` records the model revision, library versions, input hashes and settings.
  `e3/summary.json` holds the paired estimates for all models (Holm correction across models) with the
  1,000-update ByT5; `e3-15k/summary.json` holds the same with the 15,000-update ByT5 (the paper's main table).
- `e3/<model>-byt5-15k.csv`: `restored_byt5` predictions with the 15,000-update ByT5 text.
- `e3/<model>-prompt-fold.csv` and `e3/prompt-fold-summary.json`: standard, folded, and folded-with-folded-instruction
  (`ascii_prompt`) conditions for Qwen3-8B, Qwen3-4B and MamayLM.
- `e3/qwen3-1.7b-bf16.csv` and `e3/qwen3-1.7b-bf16-summary.json`: Qwen3-1.7B without quantization.
- `byt5/` (1,000 updates) and `byt5-15k/` (15,000 updates): ByT5 restoration metrics, training logs
  (`training.json`) and the restored Belebele text used for the `restored_byt5` condition.
- `mechanism.json`, `restoration_residuals.json`: post hoc analyses.
- `fewshot-qwen3-8b/`: few-shot restoration metrics.
- `e4_restoration.json`: dictionary, identity and `aztext` restoration metrics.
- `az-eval/<model>/`: AZ-Eval generations per condition, run settings and summary.

## Setup

Python 3.14 with the versions in `requirements.txt`. The experiments ran on one RTX 5070 Laptop GPU (8 GB), with
all models except the G0/G1 nano controls loaded in 4-bit NF4 with BF16 compute. On Windows, set `BNB_CUDA_VERSION` to match
the CUDA build of bitsandbytes. The inputs (FLORES-200, Belebele, the 2023-11-01 Azerbaijani Wikipedia snapshot,
AZ-Eval) are not redistributed here: download the versions listed in `data/SOURCES.md` and check their digests.

```sh
python -m unittest discover -s tests
python src/e1_tokens.py --snapshot <local-tokenizer-snapshot>          # repeat --snapshot per tokenizer
python src/e2_ambiguity.py data/raw/wikipedia/20231101.az/train-00000-of-00001.parquet
python src/e4_restore.py --aztext-snapshot <aztext-snapshot>
python src/e3_accuracy.py <model-snapshot> --4bit --restored-json runs/byt5/belebele_restored.jsonl \
    --conditions standard ascii restored_dictionary schwa dotless_i s_cedilla c_cedilla g_breve \
                 o_diaeresis u_diaeresis english restored_byt5 \
    --output runs/e3/<model>.csv
python src/paired_results.py runs/e3/*.csv --output runs/e3/summary.json
```

ByT5 restorer (base checkpoint `google/byt5-small` at `68377bdc18a2ffec8a0533fef03b1c513a4dd49d`):

```sh
python src/train_byt5.py prepare data/raw/wikipedia/20231101.az/train-00000-of-00001.parquet
python src/train_byt5.py fit <byt5-small-snapshot> --output checkpoints/byt5-wiki-15k \
    --steps 15000 --batch-size 8 --accumulation 1
python src/byt5_restore.py checkpoints/byt5-wiki-15k --output-dir runs/byt5-15k --batch-size 48
python src/e3_accuracy.py <model-snapshot> --4bit --restored-json runs/byt5-15k/belebele_restored.jsonl \
    --conditions restored_byt5 --output runs/e3/<model>-byt5-15k.csv
python src/byt5_15k_summary.py                                         # writes runs/e3-15k/summary.json
python src/byt5_restore.py <Qwen3-8B-snapshot> --few-shot --4bit --standalone-only --output-dir runs/fewshot-qwen3-8b
```

Each generated restoration chunk must fold back exactly to its input, or the folded chunk is kept.

Every result file records the SHA-256 of the script that produced it, and these match the scripts here, with one
exception: `runs/byt5/metrics.json` was produced by an earlier `src/byt5_restore.py` (SHA-256 prefix `de084b01c782`)
that imported `torch` before `e4_restore`. The current file imports `e4_restore` first, because on Windows loading
`pyarrow` after `torch` can crash the process. Nothing else changed. Second, `src/e3_accuracy.py` gained the
`ascii_prompt` condition in version 1.1.0 (SHA-256 prefix `780d45b559c1`); the `*-prompt-fold` runs used this version,
and all other `runs/e3/` files were produced by the version in release 1.0.0 (prefix `2d1f27a3879c`), which differs
only by lacking that condition. AZ-Eval needs the
pinned dataset snapshot and a checkout of the AZ-Eval code for its prompt builder, generator and scorer:

```sh
python src/az_eval.py <model-snapshot> --4bit --benchmark <az-eval-snapshot-9b5f0f4> \
    --scorer-root <az-eval-repository> --output runs/az-eval/<model>
```

## Licences

Code: MIT (`LICENSE`). Result files in `runs/` are derived from FLORES-200, Belebele and Wikipedia (CC BY-SA 4.0) and
from AZ-Eval (CC BY 4.0) and are released under CC BY-SA 4.0. Model outputs are subject to the licences of the
respective models, listed in `data/SOURCES.md`.

## Citation

Archived on Zenodo (all versions: https://doi.org/10.5281/zenodo.25386190). Version 1.1.0:
https://doi.org/10.5281/zenodo.25431823; version 1.0.0: https://doi.org/10.5281/zenodo.25386191. See `CITATION.cff`.
