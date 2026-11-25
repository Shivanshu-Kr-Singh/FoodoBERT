# Culinary Vocabulary and Tokenizer Analysis

**Week 5 — FoodoBERT**

Tokenizer analyzed: `bert-base-uncased`. All frequencies are exact full-corpus counts over 2,231,142 recipes (from the Week-3 vocabularies).

> **GATE.** Entity type schema frozen — the six-label NER set (`INGREDIENT, PROCESS, STATE, UTENSIL, CUISINE, FOOD_TERM`) is fixed and consumed unchanged by Week 6 annotation and Week 9 masking. See `ontology/concept_inventory_v0.md`.

## 1. Headline: BERT fragments culinary language

| Term set | Avg pieces/term | Frequency-weighted avg | % single-token |
| --- | ---: | ---: | ---: |
| Curated culinary probe set | 3.3333 | — | 0.0% |
| English baseline | 1.0625 | — | 93.75% |
| Full culinary vocabulary | 4.951 | 1.93 | 1.0% |

The probe set and the full culinary vocabulary fragment far more than common English, which is the core motivation for domain-adaptive pretraining (and for the optional vocabulary expansion).

## 2. Curated probe set

| Term | Pieces | WordPiece split |
| --- | ---: | --- |
| garam masala | 4 | `ga ##ram mas ##ala` |
| tandoori | 3 | `tan ##door ##i` |
| panch phoron | 5 | `pan ##ch ph ##oro ##n` |
| julienne | 2 | `julien ##ne` |
| béchamel | 3 | `be ##cha ##mel` |
| cacciatore | 4 | `ca ##cci ##ator ##e` |
| roux | 2 | `ro ##ux` |
| mise en place | 4 | `mis ##e en place` |
| al dente | 3 | `al dent ##e` |

## 3. Fragmentation at scale

- Terms analyzed: **87,371**
- Unweighted average fragmentation: **4.951** pieces/term
- Frequency-weighted average: **1.93** pieces per corpus occurrence (what the model actually sees)
- Single-token (in-vocabulary) terms: **1.0%**
- Badly fragmented (>4 pieces): **50.49%**

**Fragmentation histogram (distinct terms):**

| Pieces | # terms |
| ---: | ---: |
| 1 | 873 |
| 2 | 8,061 |
| 3 | 16,496 |
| 4 | 17,830 |
| 5 | 15,141 |
| 6 | 10,837 |
| 7 | 7,230 |
| 8 | 4,425 |
| 9 | 2,720 |
| 10 | 1,603 |
| 11 | 887 |
| 12 | 457 |
| 13 | 276 |
| 14 | 160 |
| 15 | 106 |
| 16 | 91 |
| 17 | 50 |
| 18 | 47 |
| 19 | 24 |
| 20 | 24 |
| 21 | 11 |
| 22 | 5 |
| 23 | 4 |
| 24 | 3 |
| 25 | 2 |
| 26 | 1 |
| 27 | 4 |
| 28 | 1 |
| 30 | 1 |
| 31 | 1 |

**Worst-fragmented terms (top 15):**

| Term | Pieces | Corpus count | Category |
| --- | ---: | ---: | --- |
| this recipe was provided by professional chefs and has been scaled down from a bulk recipe provided by a restaurant. the food network kitchens chefs have not tested this recipe | 31 | 92 | INGREDIENT |
| this recipe was provided by professional chefs and has been scaled down from a bulk recipe provided by a restaurant. the fn chefs have not tested this recipe | 30 | 17 | INGREDIENT |
| large rind from a hunk of parmigiano-reggiano cheese or a few small pieces rind perhaps saved-up | 28 | 5 | INGREDIENT |
| crisco butter flavor all-vegetable shortening or 1/2 stick crisco baking sticks butter flavor all-vegetable shortening | 27 | 15 | INGREDIENT |
| crisco butter flavor all-vegetable shortening or 3/4 stick crisco baking sticks butter flavor all-vegetable shortening | 27 | 11 | INGREDIENT |
| crisco butter flavor all-vegetable shortening or 1/4 stick crisco baking sticks butter flavor all-vegetable shortening | 27 | 9 | INGREDIENT |
| crisco® butter flavor all-vegetable shortening or 1 stick crisco® baking sticks butter flavor all-vegetable shortening | 27 | 5 | INGREDIENT |
| pillsbury refrigerated crescent dinner rolls or 1 can pillsbury crescent recipe creations refrigerated flaky dough sheet | 26 | 6 | INGREDIENT |
| crisco butter flavor all-vegetable shortening or 1 stick crisco baking sticks butter flavor all-vegetable shortening | 25 | 16 | INGREDIENT |
| pillsbury refrigerated crescent dinner rolls or 1 can pillsbury crescent recipe creations refrigerated seamless dough sheet | 25 | 7 | INGREDIENT |
| zest and 1 tbsp. juice from 1 lemon safeway 4 ct for $5.00 thru 02/09 | 24 | 21 | INGREDIENT |
| /2 lb. extra-lean beef king sooper's 1 lb for $3.99 thru 02/09 | 24 | 18 | INGREDIENT |
| zest and 2 tbsp. juice from 1 lemon safeway 4 ct for $5.00 thru 02/09 | 24 | 5 | INGREDIENT |
| tilapia fillets walmart supercenter 1 pkg for $10.98 thru 02/14 | 23 | 44 | INGREDIENT |
| roccos how low can you go low-fat marinara sauce or store-bought low-fat marinara sauce | 23 | 13 | INGREDIENT |

## 4. Categorized culinary vocabulary (entity type schema)

| Category | # terms | Corpus occurrences |
| --- | ---: | ---: |
| INGREDIENT | 87,247 | 18,214,504 |
| PROCESS | 85 | 18,414,660 |
| STATE | 46 | 0 |
| UTENSIL | 77 | 0 |
| CUISINE | 9 | 0 |
| FOOD_TERM | 0 | 0 |
| **Total** | **87,464** | |

**Average fragmentation by category:**

| Category | Avg pieces | Freq-weighted | % single-token |
| --- | ---: | ---: | ---: |
| INGREDIENT | 4.9588 | 2.5187 | 0.9% |
| PROCESS | 1.6988 | 1.3428 | 53.01% |
| STATE | 1.5435 | — | 54.35% |
| UTENSIL | 2.1818 | — | 14.29% |
| CUISINE | 1.0 | — | 100.0% |

## 5. Vocabulary-expansion experiment (optional, Week-14 ablation)

Candidate tokens were ranked by **value score = corpus_count × (pieces − 1)** — the number of subword tokens eliminated corpus-wide if the term becomes a single token. Each added token will be initialized as the **mean of its subword-piece embeddings** (model-side, at pretraining).

- Tokens proposed: **2,000**
- Total subword tokens saved corpus-wide: **25,722,957**
- Average pieces of added tokens: 4.226
- By category: {'INGREDIENT': 1965, 'PROCESS': 35}

This is an **experiment**, not an assumed improvement; whether it helps is decided empirically in Week 14.

## 6. Deliverables

- `tokenizer/culinary_vocab/culinary_vocabulary.{csv,json}` — categorized vocabulary
- `ontology/concept_inventory_v0.md` — frozen entity type schema + classes/properties
- `ontology/competency_questions.md` — 37 competency questions
- `reports/week5_tokenization_study.md` — this report
- `culinary_vocabulary_csv`: `<PROJECT_ROOT>/tokenizer/culinary_vocab/culinary_vocabulary.csv`
- `culinary_vocabulary_json`: `<PROJECT_ROOT>/tokenizer/culinary_vocab/culinary_vocabulary.json`
- `added_tokens`: `<PROJECT_ROOT>/tokenizer/culinary_vocab/expanded/added_tokens.json`
- `expansion_summary`: `<PROJECT_ROOT>/tokenizer/culinary_vocab/expanded/expansion_summary.json`
