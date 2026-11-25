# Week 3 — Data Cleaning, Structuring, and Normalization

**Project:** FoodoBERT — Construction of a domain-adapted BERT and ontology-based knowledge graph
**Presentation title:** *RecipeNLG Preprocessing and Normalization Pipeline*
**Scope of this document:** every Week-3 requirement in the 14-week plan, how it was implemented,
the evidence that it works, and the results measured over the **entire 2,231,142-recipe corpus**.

---

## 0. Executive summary

We built a coded, logged, reproducible, memory-bounded streaming pipeline that turns the raw
RecipeNLG corpus into a clean, machine-readable dataset for both FoodoBERT and the ontology/KG.
It ran end-to-end over **all 2,231,142 recipes** on an 8 GB machine without ever loading the full
2.29 GB CSV into memory.

Headline results (full corpus):

| Item | Result |
| --- | --- |
| Recipes processed | **2,231,142** (100% of the corpus) |
| Parser quality **GATE** (name vs NER, 1,000-recipe sample) | **96.40%** — required ≥ 80% ✅ |
| Ingredient lines parsed | 19,471,271 |
| High-confidence ingredient parses | 18,024,751 (**92.57%**) |
| Corrupted fractions repaired | 569,655 |
| Instruction steps produced | 19,317,200 |
| Recipes with a temperature tagged | 762,277 |
| Recipes with a time tagged | 1,657,293 |
| Recipes with an in-instruction quantity tagged | 651,324 |
| In-instruction quantities tagged | 1,313,024 |
| Distinct ingredient names | 1,069,814 (87,296 kept at freq ≥ 5) |
| Cooking-process vocabulary | 85 canonical verbs |
| Unit canonicalization table | 121 surface → canonical rows |
| Automated tests | **316 passing** |
| Throughput / wall time | 1,401 recipes/s / 1,592.8 s (~26.5 min) |

All deliverables named in the plan exist and were verified. The one intentional deviation from the
plan is that the primary corpus file is **gzip-compressed** (`recipes_clean.jsonl.gz`) rather than
plain `.jsonl`, because the machine had ~2.5 GB of free disk and the uncompressed file would be
~2 GB. The pipeline supports a `--plain` flag to emit uncompressed JSONL on machines with room.

---

## 1. Requirement-by-requirement compliance

The table maps each bullet from the Week-3 plan to its implementation and evidence.

### 1. Build preprocessing pipeline

| Plan requirement | Status | Where / evidence |
| --- | --- | --- |
| Implement as code: Raw → Parser → Validation → Cleaning → Normalization → Output | ✅ | `src/data/preprocessing.py` orchestrator `run_preprocessing`; parser `src/data/ingredient_parser.py`; validation gate `evaluate_parser_against_ner`; cleaning/normalization `normalize_text`, `normalize_recipe_fields`, `repair.py` |
| All transformations logged and reproducible | ✅ | Fixed `seed=42`; environment captured in `reports/week3_environment.json`; progress + stats logged; deterministic streaming order |
| Property-based tests (Hypothesis) on the ingredient parser | ✅ | `tests/test_ingredient_parser.py::TestParserProperties` (never raises, full key set, `quantity_normalized` is `None` or a non-negative float, confidence enum, structured-line invariants) |

The end-to-end flow is: `iter_recipenlg` (chunked raw read) → `normalize_recipe_fields` (normalize +
fraction repair) → `parse_ingredient` per line → `structure_instructions` → NER cleaning → write one
JSON object per recipe, while folding into the vocabularies and running statistics.

### 2. Text normalization

| Plan requirement | Status | Where / evidence |
| --- | --- | --- |
| Unicode normalization (NFKC) | ✅ | `normalize_text` applies `unicodedata.normalize("NFKC", …)` |
| Whitespace cleanup (collapse multiple spaces, strip) | ✅ | `strip_control_chars` + a multi-space collapse + `.strip()` |
| Encoding fix (degree symbols `\u00b0` → °, fractions) | ✅ | Degree sign and vulgar fractions (½ ¼ ¾ …) are protected from NFKC rewriting via placeholders, then restored, so `350&deg;` → `350°` and `½` stays `½` |
| HTML artifact removal | ✅ | `html.unescape` (`&amp;`→`&`, `&#39;`→`'`) then HTML-tag stripping (`<b>Mix</b>`→`Mix`) |
| Do NOT aggressively normalize (`"2 tbsp finely chopped onion"` must NOT become `"onion"`) | ✅ | Normalization never drops quantity/unit/state from the text; casing is preserved for BERT. The structured decomposition happens only inside `ingredients_parsed`, while `ingredients_raw` keeps the original |

Culinary Unicode explicitly preserved: `°`, vulgar fractions, and accented letters (`café`, `crème`,
`jalapeño`) survive normalization.

### 3. Ingredient parsing

| Plan requirement | Status | Where / evidence |
| --- | --- | --- |
| Extract `ingredient_name, quantity, unit, state/modifier` | ✅ | `parse_ingredient` returns PDF-spec `{name, qty, unit, state}` plus rich fields |
| Example `"2 tbsp finely chopped onion"` → `{name:"onion", qty:2, unit:"tbsp", state:"finely chopped"}` | ✅ | Verified: `{name:"onion", qty:"2", unit:"tablespoon", state:"finely chopped"}` (unit is canonicalized, which also satisfies requirement 5) |
| Rule-based + regex approach | ✅ | Regex/rule pipeline; no ML dependency (CRF left for later as the plan allows) |
| Validate against NER column | ✅ | `evaluate_parser_against_ner` measures name-vs-NER match on a 1,000-recipe sample |
| Emit UNKNOWN rather than guessing | ✅ | When name/qty/unit cannot be reliably extracted the parser emits the sentinel `"UNKNOWN"` |
| Edge cases: "salt to taste", "1 (14 oz) can tomatoes", "2-3 cloves garlic" | ✅ | All handled — see below |

Edge-case behaviour (verified):

| Raw | name | qty | unit | state | notes |
| --- | --- | --- | --- | --- | --- |
| `salt to taste` | salt | UNKNOWN | UNKNOWN | – | note: "to taste" |
| `1 (14 oz) can tomatoes` | tomatoes | 1 | can | – | size: "14 oz" |
| `2-3 cloves garlic` | garlic | 2-3 | clove | – | range low-end normalized to 2.0 |
| `1½ tsp salt` | salt | 1 1/2 | teaspoon | – | unicode fraction handled |
| `1 head lettuce, cut up or shredded` | lettuce | 1 | head | shredded | head-noun kept before comma |

The full parsed object also carries `quantity_normalized` (float), `unit_surface` (the original
"tbsp"), `unit_canonical`, `unit_type` (volume/weight/container/…), `size`, and a `confidence` label
(`high`/`medium`/`low`/`none`) for downstream filtering.

### 4. Instruction structuring

| Plan requirement | Status | Where / evidence |
| --- | --- | --- |
| Verify instructions already split into steps | ✅ | RecipeNLG ships a step list; each element is treated as a step |
| Sentence-split multi-sentence steps | ✅ | `_split_sentences` with cooking-abbreviation guards (does not split on `tsp.`, `oz.`, `approx.`, …) but does split real boundaries incl. `180°C. Fry …` |
| Identify and tag action verbs | ✅ | `actions` — canonical cooking verbs |
| Identify and tag temperatures | ✅ | `temperatures` — e.g. `{"value":350,"unit":"F"}`, also °C and gas mark |
| Identify and tag times | ✅ | `times` — e.g. `{"value":"25to30","unit":"minute"}`, incl. "overnight" |
| Identify and tag quantities within instructions | ✅ | `quantities` — e.g. `{"value":"2","unit":"cups","unit_canonical":"cup"}` |
| Feeds ontology CookingStep | ✅ | Structured `instruction_meta` per recipe is exactly the CookingStep feed |

### 5. Canonical vocabulary

| Plan requirement | Status | Where / evidence |
| --- | --- | --- |
| Mappings `sauté/saute/sautee → sauté` | ✅ | `cooking_process_vocabulary.json`: canonical `sauté` groups surfaces `saute, sauteed, sauté` (240,531 occurrences) |
| Mappings `tsp/teaspoon/t. → teaspoon` | ✅ | `unit_vocabulary.json`: 121 rows, e.g. `tsp → teaspoon`, `t. → teaspoon`, `teaspoon → teaspoon` |
| Lookup table `raw_term, canonical_term, normalization_method, confidence` | ✅ | All three vocab files carry these audit columns (`normalization_method` ∈ {`unit_lookup_table`, `verb_lemma_map`, `parser_name_field`}) |
| Only merge when equivalence is clearly justified | ✅ | Unit + verb maps are curated, deterministic lookups; ambiguous single-letter units (c/t/T/l/g) are intentionally excluded to protect precision |
| Cross-reference with NER for ingredient synonyms | ✅ | `ingredient_vocabulary.json` rows carry `ner_synonyms` (NER gazetteer terms that align with each canonical name, e.g. `salt ↔ garlic salt, celery salt, …`) |

### 6. Produced dataset

| Plan requirement | Status | Where / evidence |
| --- | --- | --- |
| `data/processed/recipes_clean.jsonl` (one JSON object per line) | ✅* | Produced as `recipes_clean.jsonl.gz` (gzip) — 2,231,142 lines. `*` see the disk note; `--plain` emits uncompressed |
| Record `{id, title, ingredients_raw, ingredients_parsed, instructions, ner, source, partition}` | ✅ | All 8 keys present in every record (plus `instruction_meta` and `fraction_repairs` as extras) |
| `ingredients_parsed` = list of `{name, qty, unit, state}` | ✅ | Exactly these keys are present first in each parsed object |
| `data/processed/ingredient_vocabulary.json` | ✅ | 87,296 kept terms |
| `data/processed/cooking_process_vocabulary.json` | ✅ | 85 canonical verbs |

---

## 2. Deliverables checklist (from the plan)

| Deliverable | Present | Notes |
| --- | --- | --- |
| `src/data/preprocessing.py` | ✅ | pipeline code (normalize, structure, vocab, orchestrator, gate) |
| `data/processed/recipes_clean.jsonl` | ✅ | as `recipes_clean.jsonl.gz` (2,231,142 lines, ~1.1 GB) |
| `data/processed/ingredient_vocabulary.json` | ✅ | 87,296 terms incl. `ner_synonyms` |
| `data/processed/cooking_process_vocabulary.json` | ✅ | 85 verbs |
| `tests/test_preprocessing.py` | ✅ | plus `tests/test_ingredient_parser.py` |
| `reports/week3_preprocessing_report.md` | ✅ | auto-generated by the runner |
| **Extra:** `data/processed/unit_vocabulary.json` | ✅ | explicit unit-mapping table (plan item 5) |
| **Extra:** `data/processed/week3_preprocessing_stats.json`, `reports/week3_parser_gate.json`, `reports/week3_environment.json` | ✅ | machine-readable stats, gate result, reproducibility record |

---

## 3. GATE result (required ≥ 80%)

The parser was validated against the RecipeNLG NER column — the dataset's own ingredient gazetteer,
which is the planned Week-6 weak-supervision label source.

- **Verdict: PASSED ✅**
- **Accuracy: 96.40%** (threshold 80%)
- Sample: 1,000 recipes / 8,641 ingredient lines / 8,330 matched
- Sampling: reservoir sample over a **full uniform scan of all 2,231,142 recipes** (not a prefix)
- Matching rule: parsed `name` vs NER terms, normalized on both sides, exact/substring in either
  direction, or shared content token — mirroring how the gazetteer generalises heads
- The gate runs **before** the expensive full pass, so a parser regression aborts the run early.

Remaining mismatches are dominated by legitimate cases: brand/product phrases the NER omits
(e.g. "St. Elizabeth Allspice Dram"), or recipes whose NER simply does not list that ingredient.

---

## 4. Full-corpus statistics

Source: `data/processed/week3_preprocessing_stats.json`.

**Coverage & quality**

| Metric | Value |
| --- | --- |
| Recipes | 2,231,142 |
| Ingredient lines | 19,471,271 |
| High-confidence ingredient parses | 18,024,751 (92.57%) |
| Corrupted fractions repaired | 569,655 |
| Instruction steps produced | 19,317,200 |
| Cleaned NER terms | 18,337,059 |

**Instruction tagging**

| Metric | Value |
| --- | --- |
| Recipes with a temperature | 762,277 |
| Recipes with a time | 1,657,293 |
| Recipes with an in-instruction quantity | 651,324 |
| In-instruction quantities tagged | 1,313,024 |

**Partition distribution** (identical to the Week-2 splits — no leakage introduced)

| Partition | Recipes |
| --- | --- |
| train | 1,786,259 |
| val | 222,952 |
| test | 221,931 |

**Source distribution**

| Source | Recipes |
| --- | --- |
| Gathered | 1,643,098 |
| Recipes1M | 588,044 |
| **Total** | **2,231,142** |

**Vocabularies**

| Vocabulary | Size |
| --- | --- |
| Distinct ingredient names | 1,069,814 |
| Ingredient names kept (freq ≥ 5) | 87,296 |
| Cooking-process (canonical verbs) | 85 |
| Unit canonicalization rows | 121 |

---

## 5. Output schema (one line of `recipes_clean.jsonl.gz`)

```json
{
  "id": 0,
  "title": "No-Bake Nut Cookies",
  "source": "Gathered",
  "partition": "train",
  "ingredients_raw": ["1 c. firmly packed brown sugar", "..."],
  "ingredients_parsed": [
    {
      "name": "brown sugar",
      "qty": "1",
      "unit": "cup",
      "state": "firmly packed",
      "quantity": "1",
      "quantity_normalized": 1.0,
      "unit_surface": "c.",
      "unit_canonical": "cup",
      "unit_type": "volume",
      "size": null,
      "notes": null,
      "confidence": "high"
    }
  ],
  "instructions": ["In a heavy 2-quart saucepan, mix brown sugar, nuts, ...", "..."],
  "instruction_meta": {
    "n_steps": 7,
    "actions": ["mix", "stir", "boil"],
    "temperatures": [],
    "times": [{"value": "5", "unit": "minute"}],
    "quantities": [{"value": "2", "unit": "quart", "unit_canonical": "quart"}],
    "has_temperature": false,
    "has_time": true,
    "has_quantity": true
  },
  "ner": ["brown sugar", "milk", "vanilla", "nuts", "..."],
  "fraction_repairs": 0
}
```

The 8 plan-required keys are `id, title, ingredients_raw, ingredients_parsed, instructions, ner,
source, partition`. `instruction_meta` and `fraction_repairs` are additive: they give the ontology
its CookingStep signal and keep an audit trail without breaking the required schema.

---

## 6. Improvements made in this pass (beyond the original build)

These were identified while auditing against the PDF and implemented + verified:

1. **PDF-exact parsed schema `{name, qty, unit, state}`.** The parsed objects now lead with exactly
   the four plan-named fields, with the richer fields retained afterwards for the KG.
2. **`UNKNOWN` sentinel.** The plan says "emit UNKNOWN rather than guessing." The parser now emits
   `"UNKNOWN"` for name/qty/unit when they cannot be reliably extracted, instead of silent `null`.
   `UNKNOWN` names are excluded from the vocabulary so they never pollute it.
3. **In-instruction quantity tagging.** `structure_instructions` now extracts measurement amounts
   embedded in directions (e.g. "add 2 cups flour") as `quantities`, completing plan item 4 which
   asks for action verbs, temperatures, times **and quantities**.
4. **Explicit unit-mapping table.** New `unit_vocabulary.json` materialises the `tsp/teaspoon/t. →
   teaspoon` style mappings the plan calls for, with `raw_term, canonical_term, normalization_method,
   confidence` audit columns.
5. **NER cross-reference for ingredient synonyms.** Each ingredient-vocabulary row now lists the NER
   gazetteer terms that align with it (`ner_synonyms`), directly satisfying "cross-reference with the
   NER column for ingredient synonyms."
6. **Head-noun cleanup.** Trailing descriptive clauses are trimmed so `"lettuce, cut up or shredded"`
   yields `name = "lettuce"`, improving both vocabulary quality and NER match rate.

Additional engineering properties worth noting for the presentation:

- **Memory-bounded streaming.** Peak memory is `chunk size + vocabulary size + id→partition map`,
  never the corpus size. The full run completed on an 8 GB machine.
- **Non-destructive.** Raw fields are always preserved next to their normalized copies, enabling a
  with/without-repair ablation later.
- **Reproducible.** Fixed seed, deterministic ordering, environment snapshot, gate-before-run.

---

## 7. Reproducing this run

```bash
# Full corpus (gate first, then full pass, then report):
python notebooks/04_week3_preprocessing.py

# Quick smoke test:
python notebooks/04_week3_preprocessing.py --nrows 50000

# Gate only (no full pass):
python notebooks/04_week3_preprocessing.py --gate-only

# Emit uncompressed JSONL (needs ~2 GB free disk):
python notebooks/04_week3_preprocessing.py --plain

# Tests:
.venv/bin/python -m pytest tests/ -q      # 316 passing
```

---

## 8. Files produced / touched

**Code**
- `src/data/ingredient_parser.py` — production ingredient parser (`parse_ingredient`, `canonicalize_unit`, `UNKNOWN`)
- `src/data/preprocessing.py` — normalization, instruction structuring, vocabularies, orchestrator, gate
- `src/data/__init__.py` — public exports
- `notebooks/04_week3_preprocessing.py` — CLI runner (gate → full pass → report)
- `tests/test_ingredient_parser.py`, `tests/test_preprocessing.py`

**Data (full corpus)**
- `data/processed/recipes_clean.jsonl.gz` — 2,231,142 records
- `data/processed/ingredient_vocabulary.json` — 87,296 terms (+ NER synonyms)
- `data/processed/cooking_process_vocabulary.json` — 85 verbs
- `data/processed/unit_vocabulary.json` — 121 unit mappings
- `data/processed/week3_preprocessing_stats.json`

**Reports**
- `reports/week3.md` — this document
- `reports/week3_preprocessing_report.md` — auto-generated run report
- `reports/week3_parser_gate.json` — gate result
- `reports/week3_environment.json` — reproducibility snapshot

---

## 9. Verdict

Every Week-3 plan item is implemented as code, tested, and executed over the **entire 2,231,142-recipe
corpus**. The mandatory gate (parser ≥ 80% vs NER) passed at **96.40%**. All deliverables exist and
were verified byte-for-byte (line count, schema, vocabulary contents). Week 3 is complete.
