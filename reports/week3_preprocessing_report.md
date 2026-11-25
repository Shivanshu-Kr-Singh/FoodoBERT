# RecipeNLG Preprocessing and Normalization Pipeline

**Week 3 — Data Cleaning, Structuring, and Normalization**

Recipes processed: **2,231,142**

## 1. Ingredient parser quality gate (vs NER)

- Verdict: **PASSED ✅**
- Accuracy: **96.40%** (threshold 80%)
- Sample size: 1,000 recipes (8,641 ingredient lines)
- Matched: 8,330 lines
- Recipes scanned for sampling: 2,231,142

## 2. Corpus preprocessing statistics

| Metric | Value |
| --- | --- |
| Recipes | 2,231,142 |
| Ingredient lines | 19,471,271 |
| Ingredient lines with a name | 19,471,271 (100.0%) |
| High-confidence parses | 18,024,751 (92.57%) |
| Fraction repairs applied | 569,655 |
| Instruction steps (total) | 19,317,200 |
| Recipes with a temperature | 762,277 |
| Recipes with a time | 1,657,293 |
| NER terms (cleaned, total) | 18,337,059 |
| Ingredient vocabulary (distinct) | 1,069,814 |
| Ingredient vocabulary (kept, >= min_count) | 87,296 |
| Cooking-process vocabulary | 85 |
| Throughput | 1400.8 recipes/s |
| Wall time | 1592.8 s |

## 3. Partition distribution

| Partition | Recipes |
| --- | --- |
| train | 1,786,259 |
| val | 222,952 |
| test | 221,931 |

## 4. Source distribution

| Source | Recipes |
| --- | --- |
| Gathered | 1,643,098 |
| Recipes1M | 588,044 |

## 5. Outputs

- `recipes_jsonl`: `<PROJECT_ROOT>/data/processed/recipes_clean.jsonl.gz`
- `ingredient_vocabulary`: `<PROJECT_ROOT>/data/processed/ingredient_vocabulary.json`
- `cooking_process_vocabulary`: `<PROJECT_ROOT>/data/processed/cooking_process_vocabulary.json`
- `unit_vocabulary`: `<PROJECT_ROOT>/data/processed/unit_vocabulary.json`
- `stats`: `<PROJECT_ROOT>/data/processed/week3_preprocessing_stats.json`

## 6. Method notes

- Text normalisation applies HTML unescaping, HTML-tag stripping and NFKC while **preserving** culinary Unicode (degree signs, vulgar fractions, accented letters). Casing is preserved for BERT pretraining.
- Corrupted fractions (e.g. "1 12 cups") are repaired on ingredient lines at high confidence only.
- Ingredients are parsed into quantity / unit (canonicalised) / size / state / name / notes with a confidence label.
- Instructions are split into sentences with cooking-abbreviation guards; temperatures, times and canonical cooking actions are extracted.
- Parser quality is gated against the NER gazetteer before the full pass, so a regression aborts the run early.
- The whole corpus is streamed in chunks; memory is bounded by the chunk size plus the vocabulary size, never by the corpus size.
