# Training and evaluation record

This index separates scripts, reports, and reproducibility evidence. A script is not evidence that it was run. A report is evidence only to the extent its underlying artifacts and protocol can be inspected.

## Experiment entry points

| Entry | Checked-in behavior | Evidence boundary |
|---|---|---|
| `tokenizer/train_ne_tokenizer.py` | Builds the Nepali v0.1 ByteLevel BPE tokenizer from a processed Wikipedia JSONL file. | Input corpus is external to the checkout; script output is not a language-model result. |
| `training/train_ne_exp_001.py` | Early Nepali model experiment. | Inspect the report and exact source/data files before comparing it with later runs. |
| `training/train_ne_exp_002.py` | Nepali model experiment with its own configuration/checkpoint flow. | Do not assume equivalent validation sampling unless verified in the evaluation implementation. |
| `training/train_ne_exp_003.py` | Initializes from the EXP-002 best weights and creates a fresh AdamW optimizer; uses seed 43, batch size 1, sequence length 256, and 5,000 configured steps. | Script requires the tokenizer, binary token streams, and EXP-002 checkpoint. These are not all present in a clean checkout. |
| `evaluation/ZERO_NEPALI_EXP_003_REPORT.md` | Reports sampled and full-validation losses and perplexity for EXP-003. | The report is repository evidence, but checkpoint/data artifacts and run logs were not independently reproduced in this documentation pass. |

## Reading the EXP-003 report

The report states 98,130,432 parameters, a 16,000-token vocabulary, 5,000 training steps, and a full-validation loss of 3.250068 (perplexity 25.7921) over 620,896 target tokens. These are reported results, not independently verified here. The report itself limits interpretation to next-token prediction and notes that generation-quality evaluation is pending.

Perplexity is (\exp(\mathcal{L})) when (\mathcal{L}) is the mean natural-log next-token loss. It is dependent on tokenization and evaluation distribution; compare values only when data, tokenization, context handling, and aggregation match.

The experiment script uses fixed validation start positions for periodic sampled checks. The report describes a separate full-stream evaluation with sequential windows. Those two validation procedures serve different purposes and should not be conflated.

## Reproduction checklist

Before attempting a reproduction, resolve and record:

1. Exact Git commit and Python, PyTorch, NumPy, and Tokenizers versions.
2. Dataset source revision, license, preprocessing command, train/validation split, and file hashes.
3. The tokenizer JSON and its measured vocabulary size.
4. The exact source checkpoint and its hash; EXP-003 expects an EXP-002 checkpoint.
5. Device and precision settings, random seeds, and any nondeterministic kernels.
6. Training command, logs, checkpoint hashes, and the full validation command.
7. The difference between periodic sampled validation and full validation.

If an input artifact is unavailable, record the reproduction as blocked rather than substituting an undocumented file. Do not publish updated benchmark numbers without a complete run record.
