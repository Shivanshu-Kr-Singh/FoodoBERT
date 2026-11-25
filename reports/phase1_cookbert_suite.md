# Phase 1 / E3 — CookBERT FoodBase NER (CookBERT's exact protocol)

Models: `foodobert_v1`, `bert_base`

> **COMPLETE.** Every (model, scheme, fold) ran under CookBERT's exact protocol. Per-fold predictions saved under `experiments/cookbert_suite/`.

## Protocol (CookBERT's own)

- 1000-recipe pre-shuffled FoodBase, 10-fold CV by contiguous 10% slices (exactly CookBERT's `train[k%:k+10%]`).
- 15 epochs, lr 2e-05, batch 8 × accum 4 (effective 32), seed 42, dynamic padding, seqeval overall F1.
- 50 runs/model × 2 models = 100 fine-tunes.

**Contamination (near-dup check):** 999/1000 FoodBase recipes have a RecipeNLG near-duplicate at Jaccard ≥ 0.5 (99.9%). See `reports/phase1_foodbase_dedup.md`.

## Headline — overall F1 per scheme (vs CookBERT's published F1)

| Scheme | CookBERT (published) | FoodoBERT-v1 (ours, Week 8 DAPT) | BERT-base (uncased, stock) |
| --- | --- | --- | --- |
| food-classification | 94.47 | 94.12 ± 0.61 | 93.74 ± 0.61 |
| foodon | 73.42 | 75.55 ± 2.53 | 72.91 ± 2.31 |
| hansard-parent | 85.83 | 85.97 ± 1.33 | 85.70 ± 1.27 |
| hansard-closest | 76.08 | 79.12 ± 1.63 | 77.71 ± 1.71 |
| snomedct | 71.87 | 72.60 ± 2.66 | 71.12 ± 2.98 |

F1 as a percentage (seqeval overall, mean±std over 10 folds), matching CookBERT's reporting scale. CookBERT's own numbers are reproduced from the research report; `bert_base` here is the calibration row (should land near CookBERT's published BERT numbers if the environment is faithful).

## Per-scheme precision / recall / F1 / accuracy (mean±std)

### FoodoBERT-v1 (ours, Week 8 DAPT)

| Scheme | precision | recall | F1 | accuracy |
| --- | --- | --- | --- | --- |
| food-classification | 92.00 ± 0.51 | 96.34 ± 0.84 | 94.12 ± 0.61 | 98.79 ± 0.12 |
| foodon | 72.34 ± 3.03 | 79.08 ± 2.29 | 75.55 ± 2.53 | 97.79 ± 0.22 |
| hansard-parent | 82.61 ± 1.50 | 89.63 ± 1.27 | 85.97 ± 1.33 | 97.99 ± 0.19 |
| hansard-closest | 75.72 ± 2.08 | 82.87 ± 1.52 | 79.12 ± 1.63 | 97.39 ± 0.21 |
| snomedct | 69.59 ± 2.51 | 75.90 ± 2.99 | 72.60 ± 2.66 | 97.78 ± 0.21 |

### BERT-base (uncased, stock)

| Scheme | precision | recall | F1 | accuracy |
| --- | --- | --- | --- | --- |
| food-classification | 91.56 ± 0.96 | 96.02 ± 0.76 | 93.74 ± 0.61 | 98.65 ± 0.15 |
| foodon | 69.01 ± 2.33 | 77.27 ± 2.38 | 72.91 ± 2.31 | 97.65 ± 0.15 |
| hansard-parent | 82.03 ± 1.35 | 89.71 ± 1.42 | 85.70 ± 1.27 | 97.89 ± 0.19 |
| hansard-closest | 73.47 ± 1.90 | 82.46 ± 1.48 | 77.71 ± 1.71 | 97.20 ± 0.17 |
| snomedct | 67.32 ± 2.56 | 75.39 ± 3.53 | 71.12 ± 2.98 | 97.62 ± 0.25 |
