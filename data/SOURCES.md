# Data sources

Acquired on 2026-12-06. Raw inputs and generated outputs are git-ignored. The hashes below refer to the original bytes.

| Input | Source and version | License | SHA-256 |
| --- | --- | --- | --- |
| `raw/flores/azj_Latn.dev` | [Original FLORES-200, 2022 archive](https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz), Azerbaijani dev, 997 rows | [CC BY-SA 4.0](https://github.com/facebookresearch/flores#licenses) | `ac9358119dc437c2fabb14815f83f5a66f30652e11f4f2c40ad7b3650f022c5c` |
| `raw/flores/azj_Latn.devtest` | Same archive, Azerbaijani devtest, 1,012 rows | CC BY-SA 4.0 | `dd91acbcbe6cd5b7cad71c30513576ef482ee6a0caa401f8aa64aceaa726d650` |
| `raw/flores/eng_Latn.dev` | Same archive, English dev, 997 rows | CC BY-SA 4.0 | `51a25f527fd81f428b6933d85a2f5e5544af92aa82042c7fbf0c4120327fba0a` |
| `raw/flores/eng_Latn.devtest` | Same archive, English devtest, 1,012 rows | CC BY-SA 4.0 | `612e9fbe87997617c0fa8fa8929654a4f49b728d96738112c2b86ef6a1d78d88` |
| `raw/belebele/azj_Latn.jsonl` | [Belebele `c8e56b6`](https://huggingface.co/datasets/facebook/belebele/tree/c8e56b6fb6e58e7000e648ffb8828375ac7c059b/data), Azerbaijani, 900 rows | CC BY-SA 4.0 | `b5a02d1ab513c7aa59866621a5db9a28640de113879e0e0b0ff0f5b9a11807ac` |
| `raw/belebele/eng_Latn.jsonl` | Same revision, English, 900 rows | CC BY-SA 4.0 | `15af884c2b5994fdc71199e79d553a1864b08ce1b31894aa87f6be925a064a31` |
| `raw/wikipedia/20231101.az/train-00000-of-00001.parquet` | [Wikimedia Wikipedia, 2023-11-01 Azerbaijani, `b04c8d1`](https://huggingface.co/datasets/wikimedia/wikipedia/tree/b04c8d1ceb2f5cd4588862100d08de323dccfbaa/20231101.az) | Dataset card lists CC BY-SA 3.0 and GFDL, with text-specific exceptions | `e89a396f96447068c2cdd878beb8c3a582504c43ee922e7d6d5408908b213532` |
| `az_eval_v0.jsonl` in local cache | AZ-Eval `9b5f0f4b49c9e5bdfc99bb40ead292284b53ef9a`, 1,006 rows in the pinned file | CC BY 4.0 per pinned card | `c3b33f006e1393cbda8fd042a387c7c969657d183090ba60ecd7d2374e75f7b4` |

The four FLORES files downloaded from the DGME mirror were verified byte for byte against Meta's original archive. Sources for the two corpora used in evaluation are the FLORES-200 and Belebele papers. The Wikipedia dump alone supplies the dictionary. SHA-256 of the article ID assigns articles to train (19 buckets out of 20) and held-out test (one bucket). This split separates articles, and passages shared with external benchmarks through independent corpus origins have not been audited for near duplicates. Wikipedia counts include text in the selected alphabet, including apparent typos, names, and borrowed words.

## FLORES tokenizer revisions

The FLORES evaluation counts `o200k_base` and `cl100k_base` with tiktoken 0.13.0 and uses UTF-8 bytes as a separate reference. The other tokenizer files come from the following cached snapshots. Tokenizer counting requires no model weight downloads.

| Tokenizer | Revision |
| --- | --- |
| `Qwen/Qwen3-4B` | `1cfa9a7208912126459214e8b04321603b3df60c` |
| `google/gemma-3-4b-it` | `093f9f388b31de276ce2de164bdc2081324b9767` |
| `meta-llama/Meta-Llama-3-8B` | `8cde5ca8380496c9a6cc7ef3a8b46a0372a1d920` |
| `xlm-roberta-base` | `e73636d4f797dec63c3081bb6ed5c7b0bb3f2089` |
| `HuggingFaceTB/SmolLM2-1.7B-Instruct` | `31b70e2e869a7173562077fd711b654946d38674` |
| `google/mt5-base` | `2eb15465c5dd7f72a8f7984306ad05ebc3dd1e1f` |
| `microsoft/phi-4` | `2db69c1c3e91a05d2c64a3185acfbaf36f744e25` |
| `kamaalg/az-unigram-32k` | `ca8d4a8af004712aeeb577fdd874666822e699da` |
| `mistralai/Mistral-Small-3.2-24B-Instruct-2506` (Tekken) | `95a6d26c4bfb886c58daf9d3f7332c857cb27b43` |

## Kaggle Azerbaijani Unicodification

[The archived public overview](https://www.kaggle.com/competitions/azerbaijani-unicodification) identifies the 2018 restoration task and its token-level metric. The authenticated Kaggle SDK listed one 9,470,074-byte archive and returned the archived `rules`, `data-description`, and `Evaluation` pages on 2026-12-17. The rules include general competition restrictions on sharing and a placeholder for dataset-specific usage rules. The data description gives no reuse license and lists tokenized training sentences and a folded test input, without test references. The leaderboard is readable, with a top listed score of 0.98258. This result uses the competition's own token-level denominator, which includes tokens such as punctuation and numbers. No competition data were downloaded or included in evaluation because permission for external research use remains unverified, and the archived materials do not describe an offline reference set.

## Nano model snapshots

| Checkpoint | Revision | Weights | License |
| --- | --- | --- | --- |
| [AZERDSQ/G0-nano-instruct](https://huggingface.co/AZERDSQ/G0-nano-instruct/tree/2779317f21e0d6156a8cf6f8460fc5339bcdae01) | `2779317f21e0d6156a8cf6f8460fc5339bcdae01` | 248,466,328 bytes | Apache 2.0 |
| [AZERDSQ/G1-nano-instruct](https://huggingface.co/AZERDSQ/G1-nano-instruct/tree/bb64ef630bb10d22bc6bef7dbd7255e8749f91b0) | `bb64ef630bb10d22bc6bef7dbd7255e8749f91b0` | 240,146,776 bytes | Apache 2.0 |

Only the model cards were initially in the cache. We downloaded the remaining files for those same pinned checkpoints and inspected the local Python modules before loading them offline. Both pinned cards describe English-only training. The models are small English-trained controls.

## Cached main-model checkpoints

| Checkpoint | Revision | License |
| --- | --- | --- |
| [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B/tree/1cfa9a7208912126459214e8b04321603b3df60c) | `1cfa9a7208912126459214e8b04321603b3df60c` | Apache 2.0 |
| [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B/tree/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e) | `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` | Apache 2.0 |
| [SmolLM2-1.7B-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-Instruct/tree/31b70e2e869a7173562077fd711b654946d38674) | `31b70e2e869a7173562077fd711b654946d38674` | Apache 2.0 |
| [MamayLM-Gemma-3-4B-IT-v1.0](https://huggingface.co/INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0/tree/d412311be458242624cf1206c0679fa2fd0defdb) | `d412311be458242624cf1206c0679fa2fd0defdb` | Gemma Terms of Use |

## Restoration baselines

- [Google ByT5-small](https://huggingface.co/google/byt5-small/tree/68377bdc18a2ffec8a0533fef03b1c513a4dd49d), Apache 2.0, revision `68377bdc18a2ffec8a0533fef03b1c513a4dd49d`. The author authorized the `pytorch_model.bin` download of 1,198,627,927 bytes. SHA-256 `5c5aaf56299d6f2d4eaadad550a40765198828ead4d74f0a15f91cbe0961931a`.
- [aztext](https://huggingface.co/kamaalg/aztext/tree/39b00ada7399ce9bf3007c04e02e63cdf8eb90f3), MIT, revision `39b00ada7399ce9bf3007c04e02e63cdf8eb90f3`. Local source files only. In the constrained baseline a proposed replacement must fold back to the exact original word.
- The ByT5 preparation step collected 120,000 synthetic training pairs, 3,000 development pairs and 3,000 held-out test pairs from Wikipedia. The script removes exact normalized folded matches with FLORES and Belebele fields or their extracted sentences and deduplicates normalized folded strings across splits. This check does not address approximate overlap. The local training run used 1,000 Adafactor updates and drew 8,000 training examples, counting repeats. The prepared train and development files have SHA-256 digests `f61c8a633acaa2a983ce8750a700b9b011313d60c3cf2206207b215ce422a106` and `6044839056610762467139fcd471721a800385ee4e301d806147022a07ade52a`, respectively. Run settings are in `checkpoints/byt5-wiki/training.json`.

## Qwen3-4B replication on Kaggle

The private T4 notebook uses [Qwen3-4B at revision `1cfa9a7`](https://huggingface.co/Qwen/Qwen3-4B/tree/1cfa9a7208912126459214e8b04321603b3df60c). The author authorized downloading the approximately 8.045 GB of model weights into the private Kaggle session. The notebook fetches the pinned public Belebele files and Wikipedia snapshot and verifies their SHA-256 hashes. It reproduces and verifies the Wikipedia dictionary before scoring.

The T4 notebook is configured for NF4 weights and FP16 compute. It was stopped in the earlier session and supplies no verified results. The completed local Qwen3-4B run uses NF4 weights and BF16 compute on Windows with an RTX 5070 Laptop GPU. It covers all 900 paired items and 11 conditions. Predictions from the two environments were not combined.
