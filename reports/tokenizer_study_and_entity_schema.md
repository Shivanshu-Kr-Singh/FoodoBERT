# Week 5 — Culinary Vocabulary and Tokenizer Analysis + Concept Inventory

**Project:** FoodoBERT · **Phase II** (Corpus & Labels) · **Dataset:** RecipeNLG, 2,231,142 recipes
**Status: COMPLETE.** GATE met — the entity type schema is frozen.

This document maps every Week-5 task from the plan to its implementation, the
evidence it produced, and the scale-adaptation decisions made for a
millions-scale corpus.

---

## 0. Objective (from the plan)

> Quantify how badly BERT's tokenizer handles culinary language, build a domain
> vocabulary, and freeze the entity type schema that Week 6 depends on.

All three were done, over the **full-corpus** Week-3 vocabularies (every
frequency below is an exact count across all 2,231,142 recipes, not a sample).

---

## 1. Task-by-task compliance

| # | Plan task | Status | Where |
|---|---|---|---|
| 1 | BERT tokenizer analysis (probe terms, fragmentation, average) | ✅ | `src/tokenization/fragmentation.py`, report §1–2 |
| 2 | Measure fragmentation at scale (top-N NER terms, histogram, worst, English comparison) | ✅ | `fragmentation.py`, report §3 |
| 3 | Identify problematic vocabulary (>4 pieces, rare, multiword, cuisine-specific) | ✅ | report §3 + per-category table |
| 4 | Build RecipeNLG culinary vocabulary, categorized into 6 entity types | ✅ | `src/tokenization/culinary_vocab.py` |
| 5 | Optional vocabulary-expansion experiment (mean-subword init) | ✅ | `src/tokenization/expansion.py` |
| 6 | Freeze the entity type schema (classes, properties, 20–40 CQs) | ✅ | `ontology/concept_inventory_v0.md`, `ontology/competency_questions.md` |

---

## 2. Task 1 — BERT tokenizer analysis

The curated probe set from the plan, tokenized with `bert-base-uncased`:

| Term | Pieces | WordPiece split |
|---|---:|---|
| garam masala | 4 | `['ga','##ram','mas','##ala']` |
| tandoori | 3 | `['tan','##door','##i']` |
| panch phoron | 5 | `['pan','##ch','ph','##oro','##n']` |
| julienne | 2 | `['julien','##ne']` |
| béchamel | 3 | `['be','##cha','##mel']` |
| cacciatore | 4 | `['ca','##cci','##ator','##e']` |
| roux | 2 | `['ro','##ux']` |
| mise en place | 4 | `['mis','##e','en','place']` |
| al dente | 3 | `['al','dent','##e']` |

**Average fragmentation (probe set) = 3.33 pieces/term**, versus **1.06** for a
common-English baseline (93.8% of English words are a single token). BERT
clearly does not natively "know" culinary vocabulary.

---

## 3. Task 2 & 3 — Fragmentation at scale + problematic vocabulary

Analyzed the **entire** categorized culinary vocabulary: **87,371 terms**.

### Scale-adaptation decision: report two averages

The plan says "top 1000 NER terms." With ~87K distinct ingredient names
following a Zipfian distribution, a flat top-1000 cut hides the long tail. So
every aggregate is reported **two ways**:

| Metric | Value | Meaning |
|---|---:|---|
| Unweighted average fragmentation | **4.95** pieces/term | vocabulary view (per distinct term) |
| **Frequency-weighted** average | **1.93** pieces/occurrence | corpus view (what the model actually sees) |
| Single-token (in-vocabulary) terms | 1.0% | — |
| Badly fragmented (>4 pieces) | 50.5% of distinct terms | — |

The gap between 4.95 and 1.93 is the key insight: the **frequent** ingredients
(salt, sugar, butter, eggs, flour) are already single tokens, while the
**rare** long-tail compound names fragment heavily. The frequency-weighted
1.93 is the honest number for pretraining cost.

### Fragmentation histogram (distinct terms)

| Pieces | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10+ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| # terms | 873 | 8,061 | 16,496 | 17,830 | 15,141 | 10,837 | 7,230 | 4,425 | 2,720 | 3,758 |

### Per-category fragmentation

| Category | # terms | Avg pieces | Freq-weighted | % single-token |
|---|---:|---:|---:|---:|
| INGREDIENT | 87,156 | 4.96 | 2.52 | 0.9% |
| PROCESS | 83 | 1.70 | 1.34 | 53.0% |
| STATE | 46 | 1.54 | — | 54.4% |
| UTENSIL | 77 | 2.18 | — | 14.3% |
| CUISINE | 9 | 1.00 | — | 100.0% |

### Data-quality finding (worth flagging)

The *most* fragmented "ingredients" are not real ingredients — they are
sentence fragments that survived Week-3 NER cleaning, e.g. *"this recipe was
provided by…"* (31 pieces, count 92) and long brand strings like *"crisco®
butter flavor all-vegetable…"* (27 pieces). Because they are rare, they barely
affect the frequency-weighted average — which is exactly why that metric is the
one to trust. These are flagged for an optional Week-6 gazetteer cleanup but do
**not** change the frozen schema.

---

## 4. Task 4 — Categorized culinary vocabulary

Assembled from the Week-3 artifacts (which already carry exact full-corpus
frequencies) plus the curated maps in `src/data/vocabulary.py` and the NER
term-sets in `src/data/quality.py`. No re-scan of the 2.23M corpus was needed —
the counting was done in Week 3, so this step is pure assembly and runs in
seconds.

| Category | # terms | Corpus occurrences | Source |
|---|---:|---:|---|
| INGREDIENT | 87,247 | 18,214,504 | `ingredient_vocabulary.json` |
| PROCESS | 85 | 18,414,660 | `cooking_process_vocabulary.json` |
| STATE | 46 | — | `vocabulary._STATES` |
| UTENSIL | 77 | — | `UTENSIL_GAZETTEER` (seeded Week 5) |
| CUISINE | 9 | — | `vocabulary._CUISINE_SIGNALS` |
| FOOD_TERM | 0 | — | residual fallback |
| **Total** | **87,464** | | |

Output: `tokenizer/culinary_vocab/culinary_vocabulary.csv` (5.2 MB) and
`.json` (15 MB), one row per term with `term, category, corpus_count,
recipe_count, n_pieces, source`.

Categorization precedence is `STATE > PROCESS > UTENSIL > CUISINE > INGREDIENT
> FOOD_TERM`, so preparation adjectives like "chopped"/"minced" (which inflect
to a verb) are correctly tagged `STATE`, not `PROCESS`.

---

## 5. Task 5 — Vocabulary-expansion experiment (optional)

An experiment for the **Week-14 ablation** — not assumed to help.

**Candidate selection** ranks terms by **value score = corpus_count ×
(pieces − 1)** = the number of subword tokens eliminated corpus-wide if the
term becomes one token. This beats both "most frequent" (would add already-
single-token words) and "most fragmented" (would add rare junk).

Proposing the top **2,000** tokens:

| Metric | Value |
|---|---:|
| Tokens proposed | 2,000 |
| Subword tokens saved corpus-wide | **25,722,957** |
| Avg pieces of added tokens | 4.23 |
| By category | 1,965 INGREDIENT · 35 PROCESS |

**Mean-subword initialization.** The plan requires each new token's embedding
be initialized as the **mean of its original subword pieces**, not randomly.
Because model weights live on the GPU server (Week 8+), Week 5 emits a
deterministic manifest (`tokenizer/culinary_vocab/expanded/added_tokens.json`)
listing each new token with its subword `piece_ids`, so the init is applied
model-side at load time:

```python
model.resize_token_embeddings(len(tokenizer))
for row in manifest["tokens"]:
    emb.weight[new_id] = emb.weight[row["piece_ids"]].mean(0)
```

The mean-init math is unit-tested against a reference embedding matrix.

---

## 6. Task 6 — Frozen entity type schema (THE GATE)

The entity type schema is **frozen** (`ontology/concept_inventory_v0.md`). It
is the NER label set that Week 6 annotation and Week 9 masking both consume.

**Frozen NER labels (BIO2):** `INGREDIENT, PROCESS, STATE, UTENSIL, CUISINE,
FOOD_TERM` (+ `O`).

**Ontology classes:** Recipe, Ingredient, IngredientSpecification (reified
qty/unit/state), IngredientState, CookingProcess, CookingStep, Cuisine,
Utensil, FoodCategory, DietaryAttribute (inferred), Nutrient (deferred).

**Object properties:** hasIngredient, hasStep, nextStep, usesProcess,
usesUtensil, belongsToCuisine, hasState, hasQuantity, hasUnit, transformsTo,
hasDietaryAttribute.

**Data-grounded decisions:**
- **Nutrient — excluded from v0.** RecipeNLG has no nutrition fields;
  reintroduced in Week 12 via USDA FoodData Central linking (real values).
- **DietaryAttribute — included as inferred.** Derivable by OWL reasoning over
  ingredients (vegan = no animal-product ingredient); populated by the reasoner
  (Week 11), not by annotation.
- **IngredientSpecification — reified.** Quantity/unit/state are per-recipe, so
  they attach to a per-recipe specification node, not to the shared Ingredient.
  Directly backed by Week-3 `ingredients_parsed` `{name, qty, unit, state}`.

**Competency questions:** `ontology/competency_questions.md` lists **37 CQs** in
8 themed groups (ingredient, process, utensil, cuisine, state-transition,
dietary/substitution, nutrient, retrieval). A coverage check confirms no CQ
needs a label outside the frozen v0 set.

---

## 7. Deliverables

| Deliverable (per plan) | File | Status |
|---|---|---|
| Culinary vocabulary + fragmentation analysis | `tokenizer/culinary_vocab/culinary_vocabulary.{csv,json}` | ✅ |
| Tokenization study report | `reports/week5_tokenization_study.md` | ✅ |
| Concept inventory (classes, properties, CQs) | `ontology/concept_inventory_v0.md` | ✅ |
| Competency questions | `ontology/competency_questions.md` | ✅ |
| Entity type schema (frozen) | `ontology/concept_inventory_v0.md` §1 | ✅ |
| **Extra:** expansion manifest | `tokenizer/culinary_vocab/expanded/added_tokens.json` | ✅ |
| **Extra:** machine-readable stats | `data/processed/week5_tokenization_stats.json` (+ `reports/`) | ✅ |

**Code:** `src/tokenization/{fragmentation,culinary_vocab,expansion,analysis}.py`,
`notebooks/06_week5_tokenization.py`.
**Tests:** `tests/test_tokenization.py` — 21 tests. Full suite: **337 passed**.

---

## 8. How to reproduce

```bash
# full analysis (uses cached bert-base-uncased, offline)
python notebooks/06_week5_tokenization.py

# with the optional vocabulary-expansion experiment
python notebooks/06_week5_tokenization.py --expand --expand-k 2000

# tests
python -m pytest tests/test_tokenization.py -q
```

Runs in ~10 seconds on the M3 (tokenizer-only; no model weights, no GPU).
`HF_HUB_OFFLINE` is set so it works air-gapped once the tokenizer is cached.

---

## 9. Scale-adaptation summary (what changed for a millions-scale dataset)

1. **Two averages, always.** Unweighted (vocabulary) *and* frequency-weighted
   (corpus) fragmentation, because a Zipfian 87K-term vocabulary makes a flat
   "top-1000" misleading. The weighted number (1.93) is the honest pretraining
   cost; the unweighted (4.95) describes the vocabulary.
2. **Reuse Week-3 counts, don't re-scan.** The ingredient/process vocabularies
   already hold exact full-corpus frequencies, so Week 5 is pure analysis — no
   second pass over 2.23M recipes.
3. **Value-based expansion selection** (`count × (pieces−1)`) instead of
   "most frequent" or "most fragmented", so added tokens maximize corpus-wide
   subword savings (25.7M tokens for 2,000 additions).
4. **Model-side mean-init via manifest**, so the expansion experiment is fully
   specified now and applied deterministically on the GPU server later —
   without needing torch or model weights on the dev machine.
5. **Surfaced a data-quality tail finding** (noisy long NER strings) that the
   weighted metric correctly down-weights, and flagged it for an optional
   Week-6 cleanup rather than touching the frozen schema.
