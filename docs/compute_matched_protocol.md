# Compute-Matched Protocol (Week 7, task 5)

**Why this exists:** if FoodoBERT-v1 sees more training tokens/steps than the
baseline, any improvement it shows in Week 10 could be due to "it trained
longer," not "domain adaptation helped." This document pins the budget every
arm must share, and the code that mechanically verifies it.

## The rule

Every pretraining arm (baseline, FoodoBERT-v1, FoodoBERT-v2a/b in Week 9) must
train on:

| Field | Required value | Why |
|---|---|---|
| Corpus file | `corpus/structured/train.txt` (same file) | same data, same order |
| `max_length` | 512 | identical truncation |
| Effective batch size | 32 (`per_device_batch × grad_accum`) | identical optimisation granularity |
| Epochs | 2 | identical pass count |
| → Total steps | **111,430** | derived from the above — must match exactly |
| → Total tokens | **613,305,560** | derived from the above — must match exactly |
| Precision | bf16 | does not change what the model learns, only speed/memory |

Per-device batch size and gradient-accumulation steps individually are allowed
to differ between arms (e.g. to fit different free VRAM) **as long as their
product — the effective batch — matches**, since that is what affects the
optimisation trajectory, not the hardware split.

## How it's enforced

`configs/week7_baseline.yaml` and `configs/week8_dapt.yaml` are built from the
same corpus/max_length/epoch/batch fields on purpose. Rather than trusting that
by eye, `check_compute_matched()` in `src/training/pretrain.py` loads both
configs, computes each one's training plan (`plan_dapt`), and asserts the
compute-relevant fields are identical:

```python
from src.training.config import DaptConfig
from src.training.pretrain import check_compute_matched

baseline = DaptConfig.from_yaml("configs/week7_baseline.yaml")
v1 = DaptConfig.from_yaml("configs/week8_dapt.yaml")
report = check_compute_matched(baseline, v1)
assert report["compute_matched"]  # True — verified in tests/test_training.py
```

This is run as part of the test suite (`TestComputeMatchedProtocol`) so a
config edit that accidentally breaks the match (e.g. someone bumps FoodoBERT's
epochs to 3 without updating the baseline) **fails CI**, not just a manual
review.

## What is intentionally allowed to differ

- **Model architecture add-ons**: FoodoBERT-v2 (Week 9) adds a contrastive head
  and SOP head on top of the same MLM backbone + token budget. The *extra
  parameters* are not "more training tokens" in the sense this protocol
  guards against — but Week 9's report must still show the same base MLM
  token count as v1 for a fair MLM-perplexity comparison, and document the
  head-specific compute separately.
- **Learning-rate schedule shape**, as long as total steps match (warmup
  ratio is a fraction of the matched step count, so it scales automatically).

## Record, per run

Every `training_metadata.json` (written by `build_metadata`) includes a
`config_hash` (a 12-character SHA-256 prefix of the compute-relevant config
fields) and the full `plan` (steps, tokens, effective batch, precision), so
any two runs can be compared after the fact without re-deriving the numbers.
