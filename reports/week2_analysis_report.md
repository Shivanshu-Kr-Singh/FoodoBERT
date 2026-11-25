# Week 2 Report: Exploratory Analysis, Data Quality & Splits

**Dataset size:** 2,231,142 recipes | **Mode:** FULL CORPUS (streaming, every task on all 2,231,142 recipes)

## Task 1 — Duplicate Analysis

| Metric | Value |
|---|---:|
| Exact-duplicate rows | 0 (0.0%) |
| Unique content hashes | 2,231,142 |
| Unique duplicate-hash groups | 0 |
| Largest duplicate cluster | 1 |
| Cross-source overlapping hashes | 0 |
| Near-duplicate pairs (Jaccard ≥ 0.50) | 12,349 |

**Decision:** Do not auto-delete. Duplicate clusters are co-located within a single partition by the split algorithm.

## Task 2 — Title Analysis

- 1,290,942 unique titles across 2,231,142 recipes
- 49.286% of rows share a title with another recipe
- Of the 15 most common titles, 15 contain multiple distinct content hashes — **same name does not imply same recipe.**

## Task 3 — Ingredient String Structure

| Field | Recovery rate |
|---|---:|
| Quantity | 92.13% |
| Unit | 73.48% |
| State/preparation | 28.33% |
| Name | 99.95% |
| All four fields | 19.43% |

Analysed **19,471,271** ingredient strings. Quantities, units and states are embedded in free text — the Week-3 parser must handle this.

## Task 4 — Cooking-Process Vocabulary

- **85** cooking-process terms across 9 categories
- Saved to `<PROJECT_ROOT>/data/processed/cooking_process_vocab.csv`
- Unique NER terms across corpus: **198,899**

## Task 5 — NER Validation

- Checked **18,921,250** NER terms across 2,230,569 recipes
- **99.63%** grounded in the raw ingredient text
- NER is trustworthy as a Week-6 gazetteer.

## Task 6 — Source Comparison

| Metric | Gathered | Recipes1M |
|---|---:|---:|
| Recipes | 1,643,098 | 588,044 |
| Avg ingredients/recipe | 8.55 | 9.22 |
| Avg steps/recipe | 5.22 | 10.51 |
| Avg words in method | 75.8 | 114.0 |
| Unique titles | 867,187 | 476,714 |

## Task 7 — Train / Val / Test Splits

| Partition | Records | % |
|---|---:|---:|
| train | 1,786,259 | 80.1% |
| val | 222,952 | 10.0% |
| test | 221,931 | 9.9% |

- Unique content hashes: **2,231,142**
- Leakage check: **PASSED — zero hashes cross boundaries**
- Saved to `data/processed/splits.csv`

## Week 3 Recommendations

1. Ingredient parser first — 92.13% have quantities but only 19.43% parse fully.
2. Exact duplicates: 0 rows (0.0%) — remove before corpus construction.
3. NER usable as Week-6 gazetteer at 99.63% groundedness.
4. Do NOT title-deduplicate — same name ≠ same recipe.
5. Use the 85-term cooking vocabulary for Week-3 normalization.
