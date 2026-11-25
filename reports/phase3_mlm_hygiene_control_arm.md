# Phase 3 / P0 — pretraining hygiene continuation (+ matched control)

Two compute-matched arms continued from FoodoBERT-v1:

| | hygiene arm | plain-MLM control |
| --- | --- | --- |
| init_from | models/foodobert_v1 | models/foodobert_v1 |
| dynamic_padding | True | False |
| whole_word_masking | False | True |
| mask_replace_prob | 0.8 | None |
| random_replace_prob | 0.1 | None |
| max_steps | 25000 | 25000 |

**Compute-matched:** True (same step budget 25000, effective batch 32, lr 5e-05, warmup 2500, seed 42).

The three hygiene fixes (vs Week 8): (1) continue from FoodoBERT-v1, not bert-base; (2) dynamic batch padding instead of pad-to-512 (~3x less compute); (3) proper 80/10/10 masking instead of 100% [MASK] (Week 8's whole_word_mask=true forces 100% [MASK] in Transformers 5.x).

## Plan / ETA

| arm | total steps | warmup | total tokens | ETA (shared GPU) |
| --- | --- | --- | --- | --- |
| hygiene | 25000 | 2500 | 137,600,000 | 4.8 h |
| control | 25000 | 2500 | 137,600,000 | 4.8 h |

## Results

| arm | final eval_loss | perplexity | MLM accuracy | wall (s) | peak GPU (MB) |
| --- | --- | --- | --- | --- | --- |
| hygiene | 0.41707855463027954 | 1.5175217166104127 | 0.8898418654516216 | 3295.7 | 5020.9 |
| control | 0.6849486231803894 | 1.983669918267532 | 0.8293298148938647 | 4147.3 | 5020.8 |

**These eval losses are NOT comparable across the two arms.** Each arm's in-training eval uses its OWN masking collator: the control is scored under 100% [MASK] (the scheme v1 was trained on), the hygiene arm under 80/10/10, where 10% of scored positions are random-replaced tokens that a 100%-[MASK]-trained model initially tends to copy. A higher hygiene eval_loss here is expected and is not a regression.

The fair comparison uses a COMMON protocol for every model: the Phase-1 MLM eval (`src/evaluation/mlm_eval.py`, one fixed collator and mask seed) plus the downstream suite (NER, few-shot gold NER, FoodBase, retrieval, step-order, cuisine) in comparison v2. The hygiene arm's own claim is matched-step quality at ~3x less compute per step.
