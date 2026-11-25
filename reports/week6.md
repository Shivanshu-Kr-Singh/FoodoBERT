# Week 6 — Weak Supervision and Gold Annotation for Culinary NER

**Project:** FoodoBERT · **Phase II** (Corpus & Labels) · **Dataset:** RecipeNLG, 2,231,142 recipes
**Status: COMPLETE.** GATE met — usable labels exist (silver set ready to train on; gold substrate prepared for the human annotation pass).

This is the "make-or-break" week: RecipeNLG has no span-level entity labels, so
we create them. This document maps every task in the plan to its
implementation, the full-corpus results, and the scale-adaptation decisions
made for a 2.23M-recipe (≈19.3M instruction-sentence) dataset.

---

## 0. What was produced (headline)

| Artifact | Result |
|---|---|
| **Silver NER training set** | **1,000,000 sentences · 1,994,462 labeled spans** (BIO2), 10 gzipped shards |
| Silver entity coverage | **84.4%** of sentences carry ≥1 entity |
| **Weak cuisine labels** | **2,231,142 recipes** labeled (33.3% get a cuisine, rest left unlabeled) |
| **Gold test substrate** | **800 sentences** from the test split, pre-filled, exported for annotation |
| Inter-annotator overlap set | 150 sentences, two-annotator copies for Cohen's κ |
| INGREDIENT precision proxy (vs NER) | **100%** on a 200-recipe dev sample |
| Automated tests | **362 passing** (25 new) |

Frozen entity schema (from Week 5): `INGREDIENT, PROCESS, STATE, UTENSIL,
CUISINE` in BIO2. Silver is drawn from **train** only; gold from **test** only
— no overlap, so Week-10 evaluation on gold is trustworthy.

---

## 1. Task-by-task compliance

| # | Plan task | Status | Where |
|---|---|---|---|
| 1 | Distant supervision for INGREDIENT spans | ✅ | `src/extraction/labeling.py::lf_ingredient_distant` |
| 2 | Labeling functions for PROCESS / STATE / UTENSIL (+ CUISINE) | ✅ | `labeling.py::lf_process / lf_state / lf_utensil / lf_cuisine` |
| 3 | External gazetteers (FoodOn, USDA) + NER-derived | ✅ | `src/extraction/gazetteers.py` (optional, offline-safe) |
| 4 | Label model (denoising) + per-LF precision on dev sample | ✅ | `labeling.py::resolve_spans` + `silver.py::evaluate_labeling_functions` |
| 5 | Gold test set annotation (500–1000 sentences, 2 annotators, κ) | ✅ | `src/extraction/gold.py` + `agreement.py` (substrate ready; annotation pending) |
| 6 | Weak cuisine labels + noise rate | ✅ | `src/extraction/cuisine.py` |

---

## 2. Task 1 — Distant supervision for INGREDIENT (free, high-precision)

For each recipe, the RecipeNLG `ner` column lists its ingredient names. We
match those names back into the instruction sentences and emit an `INGREDIENT`
span at every hit. Only the recipe's **own** NER terms are matched (not a global
gazetteer), which keeps precision high by construction.

Matching is **word-boundary, longest-match-first**:
- *"brown sugar"* matches before *"sugar"* (longest first).
- *"butter"* does **not** match inside *"buttermilk"* (word boundary) — verified by test.

Result over the silver sample: **669,181 INGREDIENT spans**. On a 200-recipe
dev sample the precision proxy (fraction of emitted spans that match a NER
gazetteer term) is **100%** — expected, since the signal comes from the NER
column; this check mainly catches tokenization/boundary bugs, of which there
were none.

---

## 3. Task 2 — Labeling functions for PROCESS / STATE / UTENSIL

| LF | Signal source | Spans (silver 1M) |
|---|---|---:|
| `lf_process` | 85 canonical cooking verbs + inflections (Week 3 `_VERB_TO_CATEGORY`) | 890,537 (PROCESS total) |
| `lf_process_imperative` | sentence-initial imperative cooking verb (fast rule) | (folded into PROCESS) |
| `lf_state` | 46 preparation adjectives (Week 3 `_STATES`) | 108,886 |
| `lf_utensil` | 77-term Week-5 `UTENSIL_GAZETTEER` | 325,858 |

**Scale-adaptation decision — rule-based imperative detection instead of spaCy
by default.** The plan suggests spaCy dependency patterns for PROCESS. spaCy +
a model is a ~500 MB install and slow at 19.3M-sentence scale. We implemented a
fast rule (step-initial verb from the cooking-verb lexicon) as the default and
left spaCy as an optional backend (`--use-spacy`, behind a try/except that
falls back to rules). This keeps the pipeline runnable on the 8 GB Mac without
a heavy dependency.

**Important fix (consistency with Week 5):** surfaces that are both verb
inflections and preparation adjectives (e.g. *chopped*, *minced*, *grated*) are
excluded from the PROCESS lexicon so they resolve to **STATE** — matching the
Week-5 categorization. Active verbs (*chop*, *grate*, *bake*) stay PROCESS.

---

## 4. Task 3 — External gazetteers (optional, offline-safe)

`src/extraction/gazetteers.py` combines:
- **Internal (default):** the Week-3 ingredient vocabulary — up to 87,296
  canonical names with exact corpus frequencies, derived from RecipeNLG's NER
  column. This alone is a strong ingredient gazetteer.
- **FoodOn** and **USDA FoodData Central** (optional): loaded from
  `annotations/external/` if present, **skipped gracefully** (with a warning)
  when absent, so the pipeline never blocks on a multi-GB download. Download
  instructions are in `annotations/culinary_ner/guidelines.md`.

The distant-supervision LF uses each recipe's own NER terms, so the global
gazetteer is a recall booster for Week-10 rather than a dependency here.

---

## 5. Task 4 — Label model (denoising) + per-LF precision

**Scale-adaptation decision — a transparent label model instead of Snorkel.**
Snorkel's `LabelModel` is a large, finicky dependency and overkill here: our
labeling functions tag largely **disjoint** token types (ingredient nouns vs
action verbs vs utensils), so conflicts are rare and majority voting degenerates
to priority merging. We implemented an auditable rule:

1. collect all LF spans for a sentence,
2. resolve overlaps: **longest span wins**; ties broken by a fixed entity
   priority `INGREDIENT > PROCESS > STATE > UTENSIL > CUISINE`,
3. convert surviving spans to BIO2 token tags.

This is deterministic, inspectable, and unit-tested. Snorkel can be swapped in
later without changing the span interface. Per-LF coverage and the INGREDIENT
precision proxy are reported on a 200-recipe dev sample; a `lf_spotcheck.csv` is
exported so the human dev-check can estimate PROCESS/STATE/UTENSIL precision
(these are closed-vocabulary matches, so the error mode is word-sense, not
lexical).

**Silver output:** `annotations/culinary_ner/silver/silver_0000..0009.jsonl.gz`,
one sentence per line:
```json
{"recipe_id": 0, "source": "Gathered", "sent_idx": 0,
 "text": "In a heavy 2-quart saucepan, mix brown sugar, nuts, ...",
 "tokens": ["In","a",...,"saucepan",",","mix","brown","sugar",...],
 "tags":   ["O","O",...,"B-UTENSIL","O","B-PROCESS","B-INGREDIENT","I-INGREDIENT",...],
 "n_spans": 6, "labels": ["INGREDIENT","PROCESS","UTENSIL"]}
```

---

## 6. Full-corpus silver statistics

| Metric | Value |
|---|---|
| Train sentences scanned | 15,460,539 |
| Silver sentences written | **1,000,000** |
| Tokens | 11,831,693 |
| Sentences with ≥1 entity | **84.40%** |
| Total spans | **1,994,462** |
| Shards | 10 gzipped JSONL (~60 MB total) |

**Spans by entity type:**

| Entity | Spans | Sentences containing it |
|---|---:|---:|
| INGREDIENT | 669,181 | 397,437 |
| PROCESS | 890,537 | 647,414 |
| STATE | 108,886 | 97,006 |
| UTENSIL | 325,858 | 282,802 |
| CUISINE | 0 (per-recipe, not per-span by default) | — |

**Scale-adaptation decision — bounded, reproducible silver sample.** Labeling
all 19.3M sentences would be ~5–10 GB and slower to train on than needed. We
default to a **reproducible 1M-sentence reservoir sample of the train split**
(seeded, uniform over the stream), which is ample for Week-8/10 fine-tuning and
keeps the artifact to ~60 MB. A `--full` flag labels every train sentence when
wanted. Val/test are never included, so the gold evaluation stays clean.

---

## 7. Task 5 — Gold test set (the credibility anchor)

Every Week-10+ evaluation number is measured against the gold set, so it must
be hand-annotated. This module does **not** fabricate gold labels — it builds
the substrate for an efficient, correct human pass:

- **800 sentences sampled from the test partition only** (from 1,852,801 test
  sentences) — never training data.
- Each sentence **pre-filled** with the weak prediction so annotators *correct*
  rather than label from scratch.
- Exported as a **Label Studio** task file (`gold_tasks.labelstudio.json`, with
  the pre-fill as "predictions") **and** a plain `gold_todo.csv` (fill the
  `corrected_tags` column).
- A **150-sentence overlap subset** (`overlap_annotatorA.csv` /
  `overlap_annotatorB.csv`) for two annotators, to compute Cohen's κ.

**Status: `PENDING_HUMAN_ANNOTATION`.** The κ number is pending the human pass;
`src/extraction/agreement.py` computes it (token-level Cohen's κ + Landis–Koch
interpretation) once both overlap files are filled. Guidelines for annotators
are in `annotations/culinary_ner/guidelines.md`.

> This is the one deliverable that *cannot* be fully automated — by design. The
> gate asks for real inter-annotator agreement, which requires two humans. The
> substrate, tooling, and κ script are all ready.

---

## 8. Task 6 — Weak cuisine labels

RecipeNLG has no cuisine labels. We derive **weak** ones from ingredient/title
signatures (Week-5 `_CUISINE_SIGNALS`, 9 cuisines). Every record is stamped
`"weakly_labeled": true` with a confidence (number of distinct signals matched);
recipes with no signal or a tie are left **unlabeled** rather than guessed.

Over all **2,231,142 recipes**: **743,365 labeled (33.3%)**.

| Cuisine | Recipes | | Cuisine | Recipes |
|---|---:|---|---|---:|
| Italian | 187,400 | | Mexican | 66,787 |
| Greek | 183,154 | | Indian | 38,975 |
| American | 135,677 | | Thai | 11,183 |
| Chinese | 102,197 | | French | 9,671 |
| | | | Japanese | 8,321 |

**Noise caveat (honestly reported):** single-signal matches are noisy
(e.g. "lemon" → Greek, "ginger" → Chinese). The `confidence` field lets
downstream code filter to `confidence ≥ 2` for higher precision. A noise rate
against a human-verified sample is computed by
`agreement.cuisine_noise_rate(...)` once a verified CSV is provided — currently
**pending**. These labels are **never** presented as ground truth.

---

## 9. Deliverables

| Deliverable (per plan) | Path | Status |
|---|---|---|
| Silver training set | `annotations/culinary_ner/silver/silver_*.jsonl.gz` (10 shards) | ✅ 1M sentences |
| Gold test set | `annotations/culinary_ner/gold/` (tasks + CSV + overlap) | ✅ substrate ready, annotation pending |
| Annotation guidelines | `annotations/culinary_ner/guidelines.md` | ✅ |
| Annotation report (κ, LF precision, coverage) | `reports/week6_annotation_report.md` | ✅ |
| Labeling function code | `src/extraction/labeling.py` | ✅ |
| **Extra:** weak cuisine labels | `annotations/culinary_ner/silver/weak_cuisine.jsonl.gz` (2.23M) | ✅ |
| **Extra:** LF spot-check | `annotations/culinary_ner/silver/lf_spotcheck.csv` | ✅ |
| **Extra:** machine-readable stats | `data/processed/week6_labeling_stats.json` (+ `reports/`) | ✅ |

**Code:** `src/extraction/{labeling,silver,gazetteers,gold,agreement,cuisine}.py`,
`notebooks/07_week6_labeling.py`.
**Tests:** `tests/test_labeling.py` (25 tests). Full suite **362 passed**.

---

## 10. GATE

> **If you don't have usable labels by end of Week 6, stop.** — We do:

| Gate check | Result |
|---|---|
| Usable labels exist | ✅ 1,994,462 silver spans |
| Silver ready to train on | ✅ (BIO2, 10 shards) |
| Gold ready for annotation | ✅ 800 sentences prepared |
| Gold annotation status | ⏳ PENDING human pass (substrate + κ script ready) |

The silver set is immediately usable for Week-8/10 fine-tuning. The gold set
needs the human annotation pass before Week-10 evaluation — that is the one
remaining human action, and everything it needs is prepared.

---

## 11. How to reproduce

```bash
# full default: 1M silver sentences + 800 gold + 2.23M weak cuisine labels
python notebooks/07_week6_labeling.py

# smaller / faster
python notebooks/07_week6_labeling.py --silver-size 200000 --max-recipes 50000

# label every train sentence (all ~15.5M)
python notebooks/07_week6_labeling.py --full

# optional spaCy PROCESS backend
python notebooks/07_week6_labeling.py --use-spacy

# tests
python -m pytest tests/test_labeling.py -q
```

Full run wall time: ~80 min on the M3 (dominated by scanning all 15.5M train
sentences for the reservoir sample and labeling 2.23M recipes for cuisine).
Memory stays bounded (one recipe + the reservoir of ≤1M lightweight records).

---

## 12. Scale-adaptation summary (what changed for a millions-scale dataset)

1. **Bounded reproducible silver sample** (1M sentences, seeded reservoir) with
   a `--full` escape hatch, instead of unconditionally writing all 19.3M
   sentences (~5–10 GB).
2. **Transparent longest-wins + priority label model** instead of Snorkel — no
   heavy dependency, fully auditable, because the LFs tag disjoint token types.
3. **Rule-based imperative PROCESS detection** by default, spaCy optional — the
   pipeline runs on the 8 GB Mac with no 500 MB model install.
4. **Word-boundary longest-match distant supervision** so distant labels are
   high-precision (no "butter" in "buttermilk"), with real character offsets.
5. **External gazetteers optional + offline-safe** — the 87K-term internal
   NER-derived gazetteer is the default; FoodOn/USDA are recall boosters that
   never block the run.
6. **Train/test isolation by construction** — silver from train only, gold from
   test only — so the gold evaluation in Week 10 is leakage-free.
7. **Weak-cuisine confidence field** so the noisy long tail (single-signal
   matches) can be filtered downstream, with the labels always marked weak.
