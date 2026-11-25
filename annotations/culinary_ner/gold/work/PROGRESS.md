# Gold NER test set (1,000 sentences) — progress

Annotator: LLM (Claude Opus 5.5), blind span annotation following
`guidelines.md` + `work/DECISIONS.md`. Re-derive status from the files below at
the start of every iteration.

## Step status

| Step | Status | Evidence |
|---|---|---|
| 1a Extend substrate to 1,000 (200 new test sentences, seed 43) | done | `work/extend_stats.json`; `src/extraction/gold.py::extend_gold_substrate` |
| 1b `work/substrate_1000.jsonl` + `work/silver_prefill.jsonl` | done | 1,000 rows each; all 997 recipe_ids in the test partition |
| 1c Blind inputs `work/inputs/a_00..a_19.txt`, `b_00..b_02.txt` | done | `work/inputs/manifest.json` (pass B order shuffled, seed 7) |
| 1d Validator / converter | done | `src/extraction/gold_annotation.py`, `tests/test_gold_annotation.py` |
| 1e DECISIONS.md + PROGRESS.md seeded | done | this file |
| 2 Pass A (20 batches x 50) | done | 20/20 batches validate; 2,961 spans (table below) |
| 3 Pass B (3 batches x 50, new iteration, blind to pass A) | done | 3/3 batches validate; 334 spans (table below) |
| 4 Agreement (kappa, entity F1) + adjudication | done | `work/agreement.json`: kappa 1.0000 (1,246 tokens), entity micro F1 1.000 (334 spans), 0 disagreeing sentences; overlap CSVs filled (150 rows each); `work/adjudication.md`; `work/adjudicated.jsonl` = 150 consensus rows |
| 5 Consistency audit | done | `work/label_inventory.md` (124 multi-label forms, every occurrence reviewed by hand); `work/consistency_audit.md`; no genuine inconsistency, `work/audit_fixes.jsonl` empty |
| 6 Final outputs (jsonl/csv/manifest, gold_ner.py, silver analysis, report, guidelines v1.1) | done | `gold/gold_test_v1.{jsonl,csv,manifest.json}` (1,000 rows, 2,961 spans); `work/silver_vs_gold.json` (silver micro F1 0.603); `reports/gold_ner_annotation.md`; guidelines.md §8 "v1.1 clarifications" appended |

## Pass A batches

| Batch | gold_id | Status | Spans | Notes |
|---|---|---|---:|---|
| a_00 | 0-49 | done, validated | 119 | new rules P9-P11, S5, S6 |
| a_01 | 50-99 | done, validated | 99 | new rules I4b, P1b, P12, I7b |
| a_02 | 100-149 | done, validated | 116 | new rules P1c, P13, P2b, S7, S9, U6, U7, U8, I11 |
| a_03 | 150-199 | done, validated | 136 | new rules P14, P15, P16, S8, I12, G1b |
| a_04 | 200-249 | done, validated | 184 | new rules P8b, P10b, I4c, I9b, I13, I14, S9b, S10, S11, U9, G3b |
| a_05 | 250-299 | done, validated | 171 | new rules P2c, I5b, S2b, G6b |
| a_06 | 300-349 | done, validated | 165 | new rules P17, S12, U10, I15, I2b, I7c, G6c, G7 |
| a_07 | 350-399 | done, validated | 147 | new rules S13, I10b, C3 |
| a_08 | 400-449 | done, validated | 157 | new rules I2c, I7d, I14b, P8c, P18, P19, U3b |
| a_09 | 450-499 | done, validated | 162 | new rules I4d, I7e, I9c, S2c, S9c, U11 |
| a_10 | 500-549 | done, validated | 144 | new rules S14, U6b, U11b, U12 |
| a_11 | 550-599 | done, validated | 146 | new rules I9d, P8d, P20 |
| a_12 | 600-649 | done, validated | 186 | new rules P21, P1d, P2d, P10c, P16b, S1b, S2d, S9d, I4e, I9e, U10b |
| a_13 | 650-699 | done, validated | 159 | new rules P3b, I2d, I7f |
| a_14 | 700-749 | done, validated | 147 | new rules P1e, P2e, P8e, P22, S9e, S15, U13, I16, I4f |
| a_15 | 750-799 | done, validated | 156 | new rule I17 (+ uses of P1e, P22, S9e) |
| a_16 | 800-849 | done, validated | 114 | new rules P1f, P2f, S2c addendum, I18, U14 |
| a_17 | 850-899 | done, validated | 137 | new rules P22b, G1c, I9f (+ uses of P1f, P2f, I18, U14) |
| a_18 | 900-949 | done, validated | 140 | new rules P23, U15, G7b, I19 (+ uses of S13, P10b) |
| a_19 | 950-999 | done, validated | 176 | new rules P2g, P8f, S16, G1c addendum (+ uses of P23, I19, U15) |

## Pass B batches (overlap gold_id 0-149, shuffled order)

| Batch | Status | Spans |
|---|---|---:|
| b_00 | done, validated | 107 |
| b_01 | done, validated | 107 |
| b_02 | done, validated | 120 |

## Tooling for steps 4-6 (written and unit-tested in iteration 1, not yet run)

- `src/extraction/gold_finalize.py` (`tests/test_gold_finalize.py`):
  `agreement` (fills overlap CSVs, kappa, entity F1, disagreeing ids ->
  `work/agreement.json`), `inventory` (audit list -> `work/label_inventory.md`),
  `assemble` (final jsonl/csv/manifest), `silver` (prefill vs gold ->
  `work/silver_vs_gold.json`). Adjudicated overlap decisions go in
  `work/adjudicated.jsonl`, audit fixes in `work/audit_fixes.jsonl` (span format).
- `src/evaluation/gold_ner.py` (`tests/test_gold_ner.py`): `load_gold_test`,
  `bio_to_spans`, `is_valid_bio2`, `span_prf` (strict, per label, micro, macro),
  `token_accuracy`, `evaluate_predictions`.

## Commands

```bash
.venv/bin/python -m src.extraction.gold_annotation validate annotations/culinary_ner/gold/work/pass_a/a_00.jsonl
.venv/bin/python -m src.extraction.gold_annotation render annotations/culinary_ner/gold/work/pass_a/a_00.jsonl
.venv/bin/python -m src.extraction.gold_finalize agreement   # after pass B
.venv/bin/python -m src.extraction.gold_finalize inventory   # consistency audit
.venv/bin/python -m src.extraction.gold_finalize assemble
.venv/bin/python -m src.extraction.gold_finalize silver      # only after final gold exists
```

## Iteration log

- Iteration 1: setup (steps 1a-1e); pass A a_00, a_01 (2 batches = the
  per-iteration cap). Next iteration: a_02, a_03.
- Iteration 2: pass A a_02, a_03 (validated; 16 new DECISIONS rules; earlier
  batches a_00/a_01 checked against the new rules, no changes needed).
  `pytest -q` 476 passed, `ruff check .` clean. Next iteration: a_04, a_05.
- Iteration 3: pass A a_04, a_05 (validated; 15 new DECISIONS rules; earlier
  batches a_00-a_03 grepped for every new pattern (purpose infinitives,
  predicative softened, double boiler, nutrition lines, `X mix`, `as`/`while`
  clauses): all consistent, no changes needed). Next iteration: a_06, a_07.
- Iteration 4: pass A a_06, a_07 (validated, 165 + 147 spans; 11 new
  DECISIONS rules; a_00-a_05 grepped for every new pattern (depictive
  participles, approximators, salt grades, powdered sugar, bare food-part
  nouns, headers, nationality words as languages, new utensil nouns): no
  changes needed). `pytest -q` 476 passed, `ruff check .` clean. Next
  iteration: a_08, a_09.
- Run interrupted at the start of iteration 5 (agent authentication error, "No
  valid token found"); no a_08/a_09 files had been written. The run was
  resumed from the files above; no finished batch (a_00-a_07) and nothing in
  `work/inputs/`, `substrate_1000.jsonl` or `silver_prefill.jsonl` was
  changed by the interruption or the resume.
- Iteration 5 (resumed run): pass A a_08, a_09 (validated, 157 + 162 spans; 13
  new DECISIONS rules). a_00-a_07 inputs grepped for every new pattern (add
  synonyms / shake / pour off / drape, food-subject browning, heat + utensil,
  bare plastic, fuel, `X of` part nouns, `sides of`, food-part participles,
  `forming`, comma-separated cut modifiers): only hits were gold 50 (`to form
  crumbs`, I7b, consistent), gold 119 (`unbuttered side`, S7, consistent with
  the new I9c), gold 223 (`cut side down`, I9b, kept) and gold 262
  (`undisturbed`, O, consistent). No earlier batch changed. `pytest -q` 476
  passed, `ruff check .` clean. Next iteration: a_10, a_11.
- Iteration 6: pass A a_10, a_11 (validated, 144 + 146 spans; 7 new
  DECISIONS rules: I9d, P8d, P20, S14, U6b, U11b, U12). a_00-a_09 grepped
  for every new pattern (bones, homemade / store-bought, `bowl of a ...
  mixer`, packaging used as a mould, bare `sheet`, `run ... through`,
  completed-state `when ... has/have <verb>ed` clauses): no hits except the
  P8d-type clauses gold 45, 270, 326, 420, 471, all already O. Interim
  read-only label inventory over gold 0-599 (82 surface forms with more than
  one label) reviewed by hand: every difference is context-dependent (verb vs
  noun, lexicalized names, P5 pan-greasing, water bath, nutrition lines); no
  earlier batch changed. Next iteration: a_12, a_13.
- Iteration 7: status re-derived from the files (a_00-a_11 present and all
  validate; the orchestrator's resume note still pointed at a_08, which was
  stale). Pass A a_12, a_13 (validated, 186 + 159 spans; 14 new DECISIONS
  rules: P21, P1d, P2d, P3b, P10c, P16b, S1b, S2d, S9d, I2d, I4e, I7f, I9e,
  U10b). a_00-a_11 checked for every new pattern (fill + vessel, scrub /
  pare / fluff / scoop / swirl / wipe / substitute / separate, `to boiling`,
  `wait for`, over- compounds, `whole` / `torn`, predicative `frozen`,
  `get coated`, `leftovers`, part noun + of / from, `excess`, `film`, noun
  `cover`): only hits were gold 279 (Fill the pie shell, PROCESS) and 304
  (water-bath fill, O), both consistent with P21. No earlier batch changed.
  Next iteration: a_14, a_15.
- Iteration 8: status re-derived from the files (a_00-a_13 present and all
  validate; the orchestrator's resume note again pointed at a_08 and was
  stale). Pass A a_14, a_15 (validated, 147 + 156 spans; 10 new DECISIONS
  rules: P1e, P2e, P8e, P22, S9e, S15, U13, I16, I4f, I17). a_00-a_13
  checked for every new pattern (scatter / slow cook / bruise / finish with,
  lift / slide / eat / assemble, over- with a food subject, passive technique
  verbs, `until reduced`, attributive crisp, deep fryer, `X and Y` dish names,
  peel / pith / vanilla seeds / starter / yeast): hits were gold 95 (`will be
  dissolved`, STATE, S2), 395 (`half and half`, one span), 527 (`finish
  cooking`, O), 587 (`easier to eat`, O), 622 (`until it reduces`, O), all
  consistent. No earlier batch changed. Next iteration: a_16, a_17.
- Iteration 9: status re-derived from the files (a_00-a_15 present and all
  validate; the orchestrator's resume note pointed at a_08 again and was
  stale). Pass A a_16, a_17 (validated, 114 + 137 spans; 8 new DECISIONS
  entries: P1f, P2f, P22b, S2c addendum, G1c, I9f, I18, U14). a_00-a_15
  inputs grepped for every new pattern (imperative soften / smooth, hold,
  hull, omit, run a knife, release, passive frozen, cube, rotary, frypan,
  pop, predicative mashed / crushed / ground, tokens with an attached dash):
  hits were gold 234 (`ice cube`, one span), 307 (`hold together`, O), 372 /
  669 (`begin to soften`, O), 403 (`BAG-` = UTENSIL), 752 (`release the
  flavour`, O), all consistent. No earlier batch changed. Interim read-only
  label inventory over gold 0-899 (114 surface forms with more than one
  label, 101 of them touching gold 600-899) reviewed by hand: every
  difference is context-dependent (verb vs noun, lexicalized names such as
  `crushed red pepper` / `pork chop` / `rice balls`, targets vs attributive
  states, `has melted` as a P8 result verb, P22b `frozen`); no earlier batch
  changed. `pytest -q` 476 passed, `ruff check .` clean. Next iteration:
  a_18, a_19.
- Iteration 10: status re-derived from the files (a_00-a_17 present and all
  validate; the orchestrator's resume note pointed at a_08 again and was
  stale). Pass A a_18, a_19 (validated, 140 + 176 spans; 8 new DECISIONS
  entries: P23, P2g, P8f, S16, I19, U15, G7b, G1c addendum). PASS A IS
  COMPLETE: 20/20 batches, 1,000 sentences, 2,961 spans. a_00-a_17 checked
  for every new pattern (french / dab / loop / gather / stamp out / loosen,
  `let ... season`, `put in`, `begins to heat`, `liquid removed`, food
  colouring, wrappers / tenders / baby / stems / scraps / ropes / gluten /
  Essence, `loaf` as food, pizza stone, microwave-proof, bare towels, cans as
  weights, silicone, attributive sauteed, `completely` + S2 state,
  granulated): hits were gold 185 (`to thicken`, PROCESS, consistent with
  `to loosen`), 884 (`completely melted`, one STATE span, consistent with
  `completely softened`), 70 (`granulated sugar`, one span), 437 (`patties`
  as food, consistent with `loaf`), and `put` (gold 170, 206, 288, 309, 424,
  432, 477, 655, 756, 840: always O, consistent with P2g). No earlier batch
  changed. Interim read-only inventory over pass A (124 forms with more
  than one label, 73 touching gold 900-999) reviewed by hand: all
  context-dependent (food + portion noun vs bare portion noun, verb vs
  noun, utensil compounds such as `pizza stone` / `loaf pan` / `pancake
  turner` / `frying pan`, P8f result conditions, S16). Dry run of
  `assemble` into a temp dir (deleted afterwards): 1,000 rows, 997
  recipes, all in the test partition, BIO2 valid; pass-A distribution
  INGREDIENT 1,371 / PROCESS 1,055 / UTENSIL 420 / STATE 115 / CUISINE 0
  spans (no explicit cuisine claim in the 1,000 sentences; C2 / C3 cases
  only). `pytest -q` 476 passed, `ruff check .` clean.
  This context has seen pass-A annotations of some overlap sentences (grep
  hits in gold 0-149), so pass B must start in a NEW iteration that reads
  only `work/inputs/b_00..b_02.txt`, guidelines.md and DECISIONS.md.
  Next iteration: pass B b_00, b_01, b_02 (blind to pass A; at most 100
  sentences per iteration, so b_02 may spill into the following iteration).
- Iteration 11 (new context, pass B): status re-derived from the files
  (pass_a a_00-a_19 present; no `work/pass_b/` yet; the orchestrator's resume
  note pointed at a_08 again and was stale). Read only PROGRESS.md,
  guidelines.md, DECISIONS.md, `work/inputs/manifest.json`, `b_00.txt`,
  `b_01.txt` and the validator source; no pass-A output, no silver
  pre-fill and no silver shard was opened. Pass B b_00, b_01 annotated
  (validated, 107 + 107 spans; existing DECISIONS rules applied, no new rule
  needed). Kept to the 100-sentences-per-iteration cap used for pass A, so
  b_02 is left for the next iteration. Blindness note: after b_00 was
  written, a `head` of `overlap_annotatorA.csv` (run to check its column
  names) also printed the pre-fill of gold 0 and 1 (all O); both were
  already annotated in b_00 and neither is in b_02, so no pass-B label was
  affected. Other work this iteration (no labels involved): guidelines.md
  heading fixed to "The five entity types" (the v1.1 clarifications section
  is still to be appended at the end); substrate re-checked by script (1,000
  rows, gold_id 0-999 unique, (recipe_id, sent_idx) unique, 997 recipes all
  in the test partition of `data/processed/splits.csv`, 11,988 tokens,
  overlap = gold 0-149); `src/extraction/agreement.py` and
  `gold_finalize.py` re-read, no bug found. `pytest -q` 476 passed, `ruff
  check .` clean. Next iteration: b_02 (still blind to pass A: do not open
  `pass_a/`, the overlap CSVs, the pre-fill or the silver shards before
  b_02 is written), then step 4 (agreement + adjudication).
- Iteration 12 (new context): status re-derived from the files (pass A
  20/20, pass B b_00/b_01 validate; the orchestrator's resume note pointed at
  a_08 again and was stale). Before b_02 was written this context read only
  PROGRESS.md, guidelines.md, DECISIONS.md, the validator source,
  `inputs/manifest.json` and `inputs/b_02.txt` (no pass-A output, overlap
  CSV, pre-fill or silver shard). Pass B b_02 annotated (validated, 120
  spans; existing rules, no new rule). PASS B IS COMPLETE (334 spans).
  Step 4: `gold_finalize agreement` filled both overlap CSVs (150 rows each);
  token kappa 1.0000 over 1,246 tokens, entity micro F1 1.000 (334/334), 0
  disagreeing sentences; checked independently by comparing the span files.
  31 overlap sentences are cited by gold_id in DECISIONS.md (2 more in this
  file), so the score is partly rule-guided; noted in `adjudication.md` and
  the report. `adjudicated.jsonl` = 150 consensus rows. Step 5: inventory of
  124 multi-label forms; every occurrence reviewed in a keyword-in-context
  listing (temp file, deleted) plus script checks of multi-token spans,
  pre-ingredient modifiers, verb lists and never-labelled forms: no genuine
  inconsistency, `audit_fixes.jsonl` empty (`consistency_audit.md`). Step 6:
  `assemble` (1,000 rows, 997 test recipes, BIO2 valid), `silver` (micro P
  0.736 / R 0.511 / F1 0.603, token accuracy 0.835), leakage checks (no gold
  recipe in silver; 236 formulaic gold sentences occur verbatim in silver),
  guidelines §8 v1.1, report `reports/gold_ner_annotation.md`. Tooling fix:
  the manifest reported agreement F1 0.0 for CUISINE although neither pass
  had a CUISINE span; it now reports null (undefined), with a test in
  `tests/test_gold_finalize.py`. 20 random final rows (seed 20261028) re-read
  by hand: all follow the rules.
