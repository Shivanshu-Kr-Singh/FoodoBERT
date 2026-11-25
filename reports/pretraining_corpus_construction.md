# Construction of the FoodoBERT Culinary Corpus

**Week 4 — Culinary Corpus Construction**

Recipes streamed: **2,231,142** · dropped for cross-split near-duplicate leakage: **3,618** · tokenizer: `bert-base-uncased`

> **GATE.** Token length analysis complete. `max_length` decided: **512**. Primary corpus variant chosen: **C · structured** with rationale below.

## 1. Corpus variants

Three representations are generated so FoodoBERT can be trained and later ablated (Week 14) on different views of the same recipes.

- **A · instructions_only** (`corpus/instructions/`): cooking procedure text only. Focuses the model on procedural culinary language.
- **B · recipe_full** (`corpus/final/`): title + ingredient list + instructions. Gives explicit ingredient/instruction co-occurrence.
- **C · structured** (`corpus/structured/`): a structured document with special tokens `[RECIPE] [INGREDIENT] [PROCESS] [INSTRUCTIONS]` exposing recipe structure explicitly.

Structured special tokens (added to the tokenizer): `[RECIPE]` `[INGREDIENT]` `[PROCESS]` `[INSTRUCTIONS]`.

## 2. Corpus statistics (per variant)

Documents = one recipe per line. Words = whitespace tokens. Tokens = `bert-base-uncased` sub-word tokens including `[CLS]`/`[SEP]`. Total words and total tokens are exact full-corpus figures over every training document. Token-length statistics (avg/median/p95/max and the fit rates below) are likewise measured on all training documents.

| Variant | Train docs | Val docs | Word vocab | Total words (train) | Total tokens (train) | Avg tok | Median tok | p95 tok | Max tok |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A · instructions_only | 1,782,865 | 222,728 | 504,557 | 153,228,839 | 209,835,719 | 117.7 | 86.0 | 314 | 3347 |
| B · recipe_full | 1,782,865 | 222,728 | 704,127 | 193,793,781 | 282,719,562 | 158.58 | 124.0 | 377 | 3487 |
| C · structured | 1,782,865 | 222,728 | 694,484 | 230,785,879 | 306,794,499 | 172.08 | 137.0 | 404 | 3543 |

## 3. Sequence-length analysis

Share of all training documents that fit within each candidate `max_length` (BERT tokens, incl. special tokens):

| Variant | <= 128 | <= 256 | <= 512 | overflow 512 |
| --- | ---: | ---: | ---: | ---: |
| A · instructions_only | 68.81% | 91.44% | 99.06% | 0.94% |
| B · recipe_full | 52.03% | 85.58% | 98.33% | 1.67% |
| C · structured | 46.10% | 82.62% | 97.86% | 2.14% |

**Decision — `max_length` = 512.** Smallest of [128, 256, 512] covering >=95% of the primary variant (C · structured) documents in full. At 512 tokens the primary variant covers 97.86% of documents (p95 = 404 tokens).

**Long-context check.** <= 30% of documents overflow 512 tokens; a standard 512-token BERT backbone is sufficient.

## 4. Data-leakage prevention

- **Splits.** Partitions come from the Week 2 leakage-aware split (`splits.csv`), already stamped on every cleaned record. Train and val are written to separate files; the **test** split is held out of the pretraining corpus entirely.
  Corpus partition totals: train=1,786,259, val=222,952, test=221,931.
- **Cross-split near-duplicates.** From the Week 2 near-duplicate analysis (12,349 pairs), 4,135 pairs straddled a split boundary. For each, the member on the less-protected side (train < val < test) was dropped so no near-copy of a val/test recipe remains in training — **3,618 recipes dropped**.
  Cross-split pair kinds: test/train=1,968, test/val=240, train/val=1,927.
- **Verification.** PASSED ✅ — 0 dropped ids found in any written train/val file (checked 2,005,593 documents).

## 5. Primary corpus selection

**Primary variant: C · structured.**

Decision criteria — Blended score = 0.45·coverage(fit@512) + 0.40·vocab_richness + 0.15·avg_length, each min-max normalised across variants.

| Variant | Coverage (fit@512) | Word vocab | Avg tokens | Blended score |
| --- | ---: | ---: | ---: | ---: |
| A · instructions_only | 99.06% | 504,557 | 117.7 | 0.8392 |
| B · recipe_full | 98.33% | 704,127 | 158.58 | 0.9849 |
| C · structured | 97.86% | 694,484 | 172.08 | 0.9891 |

The two non-primary variants are retained on disk for the Week 14 ablation study.

## 6. Generated corpus files

One document per line, UTF-8 text, split into train/val by the Week 2 partition.

- **A · instructions_only**
  - `train`: `corpus/instructions/train.txt`
  - `val`: `corpus/instructions/val.txt`
- **B · recipe_full**
  - `train`: `corpus/final/train.txt`
  - `val`: `corpus/final/val.txt`
- **C · structured**
  - `train`: `corpus/structured/train.txt`
  - `val`: `corpus/structured/val.txt`

Machine-readable statistics: `data/processed/week4_corpus_stats.json` (mirrored to `reports/week4_corpus_stats.json`).

## 7. Method notes

- The whole corpus is streamed from the gzipped JSONL; memory is bounded by the tokenizer plus fixed-size length histograms, never by the corpus size.
- Ingredient tokens in variants B/C use the parsed canonical ingredient name (falling back to the NER gazetteer term), de-duplicated per recipe.
- Process tokens in variant C use the canonical cooking actions extracted in Week 3 (`instruction_meta.actions`), de-duplicated.
- Token counts use `bert-base-uncased` with the four structural special tokens registered, so each structural marker counts as a single token.
- Throughput: 2046.0 recipes/s; wall time 1090.5 s.
