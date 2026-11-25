# Culinary NER gold test set v1: annotation report

## Provenance (read this first)

Every label in `annotations/culinary_ner/gold/gold_test_v1.jsonl` was
assigned by an LLM, Claude Opus 5.5 (annotator id `llm:claude-opus-5.5`),
reading each sentence and following `annotations/culinary_ner/guidelines.md`
plus the rule log `gold/work/DECISIONS.md` (now appended to the guidelines as
§8 "v1.1 clarifications").

- Blind to the silver pre-fill. The annotator saw only the sentence text and
  its fixed tokens (`gold/work/inputs/*.txt`). No labeling function, gazetteer,
  regex or model produced, proposed or pre-filled any tag. Scripts were used
  only to render batches, convert spans to BIO2, validate, and compute
  agreement and statistics. The silver pre-fill was not read during
  annotation (one logged, harmless exception, §3) and was used only after the
  gold set was final, to measure silver quality (§7).
- The 150-sentence overlap (gold_id 0-149) was annotated twice, in two
  independent passes (separate contexts, different order). Cohen's κ therefore
  measures the annotator's self-consistency, not human inter-annotator
  agreement.
- Not human-verified. A human should spot-check at least 100 sentences before
  the numbers are published (suggested: a random 100 plus all 115 STATE spans,
  the least stable label).
- The run was interrupted once (an agent authentication error at the start of
  iteration 5, before any a_08 / a_09 output existed) and resumed from the
  files on disk. The interruption and the resume did not change any finished
  batch, the blind inputs, the substrate or the pre-fill.

## 1. Summary

| | |
|---|---|
| Sentences / recipes / tokens | 1,000 / 997 / 11,988 |
| Entity spans | 2,961 (923 sentences have at least one) |
| INGREDIENT / PROCESS / UTENSIL / STATE / CUISINE | 1,371 / 1,055 / 420 / 115 / 0 |
| O-token share | 71.0% |
| Overlap self-agreement (150 sentences) | token κ = 1.000, entity micro F1 = 1.000, 0 disagreeing sentences |
| Consistency audit | 124 multi-label surface forms reviewed by hand, 0 fixes |
| Silver pre-fill vs gold (strict span) | micro P 0.736 / R 0.511 / F1 0.603; macro F1 0.586; token accuracy 0.835 |

## 2. Sampling and leakage checks

- gold_id 0-799: the Week-6 substrate (`gold_todo.csv`, reservoir sample of
  test-partition sentences, seed 42, min 10 characters). gold_id 800-999: 200
  new test sentences (`extend_gold_substrate`, seed 43, excluding the existing
  (recipe_id, sent_idx) pairs; 1,852,001 test sentences scanned).
- Checked on the final file: 1,000 rows; gold_id 0-999 unique; (recipe_id,
  sent_idx) unique; all 997 recipe_ids are `test` in `data/processed/splits.csv`;
  no train/val recipe shares a `content_hash` with a gold recipe;
  `len(tags) == len(tokens)` and valid BIO2 on every row; only the five
  frozen labels occur. Sources: 688 Gathered, 312 Recipes1M sentences.
- Silver: all 716,014 recipes in the 1M silver shards are train recipes; none
  of the 997 gold recipes occurs in silver.
- Exact-text overlap: 236 gold sentences (23.6%) also occur verbatim in silver.
  They are short formulaic steps (5.6 tokens on average vs 12.0 overall), e.g.
  "Set aside." (3,490 silver copies), "Remove from heat.", "Preheat oven to
  350°.". This is phrasing overlap, not recipe leakage, but it helps every
  silver-trained model equally (see §9).

## 3. Annotation process

- Pass A: 20 batches of 50 sentences in gold_id order, at most 2 batches per
  iteration. Before each batch the annotator re-read the guidelines and
  DECISIONS.md. Output in span format (`gold/work/pass_a/a_XX.jsonl`), checked
  by `src/extraction/gold_annotation.py validate` (indices, labels, overlaps,
  surface text). 322 sentences carry a short note on an ambiguity.
- Rule log: 145 numbered rules (35 seeded conventions + 110 added when a new
  ambiguous pattern first appeared). Earlier batches were re-checked against
  every new rule; each check is logged in `gold/work/PROGRESS.md`. No new rule
  changed an earlier finished batch.
- Pass B: the overlap re-annotated in 3 shuffled batches (seed 7) in new
  contexts that did not open any pass-A output, the overlap CSVs or the
  pre-fill before the batch was written. One logged incident: after b_00 was
  written, a `head` of `overlap_annotatorA.csv` printed the (all-O) pre-fill
  of gold 0 and 1, both already annotated; no pass-B label was affected.
- Agreement, adjudication, consistency audit and assembly:
  `src/extraction/gold_finalize.py` (`agreement`, `inventory`, `assemble`,
  `silver`).

## 4. Label distribution

Share of entity spans. Silver figures are from `reports/week6.md` (1M
sentences) and from the silver pre-fill of the same 1,000 gold sentences.

| Label | Gold spans | Gold share | Silver pre-fill, same 1,000 | Silver 1M share |
|---|---:|---:|---:|---:|
| INGREDIENT | 1,371 | 46.3% | 710 (34.5%) | 33.6% |
| PROCESS | 1,055 | 35.6% | 910 (44.3%) | 44.7% |
| UTENSIL | 420 | 14.2% | 325 (15.8%) | 16.3% |
| STATE | 115 | 3.9% | 110 (5.4%) | 5.5% |
| CUISINE | 0 | 0% | 0 | 0 |
| Spans per sentence | 2.96 | | 2.06 | 1.99 |
| Sentences with an entity | 92.3% | | 85.3% | 84.4% |

The pre-fill on the gold sentences matches the 1M silver distribution closely,
so the 1,000 are a representative sample. Gold has 44% more spans than silver
(2,961 vs 2,055). Most of the difference is INGREDIENT (661 of the 906 extra
spans; +93%), then PROCESS (+16%) and UTENSIL (+29%).

CUISINE: none of the 1,000 sentences makes an explicit cuisine claim. The 12
nationality or regional words that occur sit inside lexicalized names
(`Italian seasoning`, `Dutch oven` x4, `creole & cajun seasonings`,
`Worcestershire sauce` x2, `Southwest Essence`; C2), name a language (`quotes
in Japanese`; C3) or are a verb (`french the racks of lamb`; P23).

## 5. Agreement on the overlap (self-consistency)

| Measure | Value |
|---|---|
| Sentences / tokens | 150 / 1,246 |
| Token-level Cohen's κ (`agreement.token_level_agreement`) | 1.000 (observed agreement 1.000) |
| Entity-level strict-span F1 (micro) | 1.000 (334 / 334 spans) |
| Per label | INGREDIENT 146, PROCESS 139, UTENSIL 42, STATE 7 spans, all F1 1.000; CUISINE n/a (no spans) |

Read this as an upper bound, for three reasons:

1. Same annotator in both passes, so systematic errors repeat in both.
2. DECISIONS.md, which pass B was allowed to read, was written during pass A
   and cites 31 of the 150 overlap sentences by gold_id with the decision
   taken (PROGRESS.md mentions 2 more). On those 33 the rule log fixes the
   answer. On the other 117, agreement is also 100%.
3. The overlap sentences are the shortest in the set (8.3 tokens vs 12.6 for
   the rest) and contain only 7 STATE spans, so they test the hard cases least.

## 6. Adjudication and consistency audit

- Adjudication (`gold/work/adjudication.md`): no sentence disagreed, so no
  tie-break was needed. `adjudicated.jsonl` holds the 150 consensus
  annotations, so `adjudicated = true` on the overlap rows means "double
  annotated, both passes identical". 16 overlap sentences were flagged as
  ambiguous in at least one pass (e.g. `allow to melt before icing`, `and
  cream together`, `as bag instructions indicate`); both passes resolved each
  the same way.
- Consistency audit (`gold/work/consistency_audit.md`): the `inventory` script
  listed 124 lowercased surface forms with more than one label. Every
  occurrence was re-read in context against DECISIONS.md. Script checks found
  no multi-token span annotated differently elsewhere (315 distinct
  multi-token spans), no preparation word left O before an ingredient except
  the reference modifiers `prepared` / `reserved` (I3), and only
  rule-conformant labels on logistics verbs. All differences are
  context-dependent (verb vs noun, lexicalized names, result vs instruction),
  so no tag was changed (`audit_fixes.jsonl` is empty).
- 20 random final rows (seed 20261028) were re-read after assembly; all follow
  the guidelines and DECISIONS.md.

## 7. Silver vs gold: how noisy is the silver set?

Strict span matching of the silver pre-fill (the same labeling functions that
produced the 1M silver set) against final gold, on the 1,000 sentences
(`gold/work/silver_vs_gold.json`):

| Label | P | R | F1 | TP | FP | FN | Gold support |
|---|---:|---:|---:|---:|---:|---:|---:|
| INGREDIENT | 0.889 | 0.460 | 0.606 | 631 | 79 | 740 | 1,371 |
| PROCESS | 0.606 | 0.522 | 0.561 | 551 | 359 | 504 | 1,055 |
| STATE | 0.427 | 0.409 | 0.418 | 47 | 63 | 68 | 115 |
| UTENSIL | 0.871 | 0.674 | 0.760 | 283 | 42 | 137 | 420 |
| CUISINE | n/a | n/a | n/a | 0 | 0 | 0 | 0 |
| Micro (4 labels) | 0.736 | 0.511 | 0.603 | 1,512 | 543 | 1,449 | 2,961 |
| Macro (4 labels) | 0.698 | 0.516 | 0.586 | | | | |

Token accuracy (full BIO2 tag): 0.835, against 0.710 for an all-O baseline.

Where the errors come from (each gold span not matched, each silver span not
matched):

- INGREDIENT, mostly misses. 620 of 740 FN are gold spans the silver labels
  ignore entirely: `oil` (38 of 39), `water` (23), `pepper` (21), `cheese`
  (17), `dough`, `sauce` (16 each), `rice`, `salt`, plus intermediates
  (`batter`, `dressing`) and generic food nouns (`meat`, `vegetables`). This
  fits the Week-6 design, where distant supervision matches only the recipe's
  own NER-column terms, so a food missing from that list cannot be tagged.
  Silver INGREDIENT is precise (0.89) but has half the recall.
- PROCESS, systematic lexicon gaps. Silver tags none of the gold `add` (146),
  `cook` (56), `pour` (36), `cut` (27), `heat` (25), `melt` (14), `spread`,
  `top` (12 each) spans; these 8 verbs are 328 of the 456 complete misses. On
  the other side, 214 silver PROCESS spans land on gold-O tokens where the
  guidelines say O: `serve` / `serving` (49), the noun `boil` (19), colour and
  texture targets (`brown`, `browned`, `blended`), heat control (`reduce`
  heat), pan greasing (`grease`, `greased`), even `mixture` (10).
- Boundaries. Silver includes particles (`stir in` 30x, `mix in` 7x; gold
  P6 excludes them) and often keeps only the head noun (`mixer` for `electric
  mixer`, `shell` for `pie shell`, `garlic` for `garlic powder`).
- Homographs. Nouns that look like verbs become PROCESS (`cream` 8, `flour` 6,
  `plate` 4, `grill` 4, `roast`), and attributive participles become PROCESS
  instead of STATE (`beaten`, `cooled`, `boiling`, `sauteed`).
- STATE is the noisiest label (F1 0.42): silver tags manner adverbs on verbs
  (`lightly` 17, `slightly` 9, `thoroughly` 5) and `room temperature` (7), and
  misses temperature states of water (`cold` 6, `hot` 4), `homemade` (3) and
  post-nominal or depictive states (`topped`, `spooned`, `scraped`).

What this means: the silver set is a precision-leaning, low-recall weak label.
About half of the gold entities are absent from it, and a large part of the
remaining disagreement is convention (particles, `serve`, targets), not random
noise. A model trained on silver is taught that `oil`, `water`, `add` and
`cook` are O, so its gold recall, especially for INGREDIENT and PROCESS, will
be capped by the labels rather than by the encoder. A model that generalizes
beyond its weak labels can score above the silver pre-fill. Absolute F1 values
should be read with that ceiling in mind.

## 8. Hard and ambiguous cases

The cases that needed most rules (ids refer to guidelines §8):

- Verb vs noun homographs: `heat`, `boil`, `cream`, `roast`, `top`, `cover`,
  `spoon`, `grill`, `whisk`, `microwave` (G4, P3, P9, P19).
- Pan-preparation verbs: `grease`, `butter`, `flour`, `line`, `spray` with a pan
  object are O; with a food object they are PROCESS (P5).
- Result verbs vs techniques in `until` / `when` / `as` clauses: `until the
  butter has melted` and `begins to heat` are O, `As the chicken roasts` is
  PROCESS (P8, P8b, P8d, P8f).
- Predicative states: only phase-change states are STATE (`until melted`,
  `once frozen`, `until chopped`); all other doneness, texture and colour
  targets are O (S2, S2c, S2d, S3).
- Lexicalized participles: `ground beef`, `evaporated milk`, `crushed red
  pepper`, `powdered sugar` are one INGREDIENT span; other `ground X`,
  `crushed X` are STATE + INGREDIENT (I10, I10b).
- Portion and part nouns: bare `pieces`, `slices`, `halves`, `balls` are O;
  `lemon slices`, `rice balls`, `tortilla half` are one INGREDIENT span (I7,
  I7c, I7d).
- Generic references (`mixture`, `ingredients`, `dish`, `leftovers`) are O
  (I4, I4b, I4e).
- Water as an ingredient vs a heating medium (double boiler, water bath)
  (I5, I5b).
- Packaging vs vessel: `the can` as a mould is UTENSIL, `1 can` is O (U4,
  U11b).
- Typos labelled as the intended word: `St` (stir), `kithen towel`, `blendar`,
  `over` (oven), `cold` (cool), `mao` (mayo) (G7).

## 9. Notes for the downstream model comparison

- Load and score with `src.evaluation.gold_ner`:

  ```python
  from src.evaluation.gold_ner import SILVER_LABELS, evaluate_predictions, load_gold_test

  gold = load_gold_test()  # validates length, BIO2 and label set
  # predictions: {gold_id: [BIO2 tag per gold token]}
  headline = evaluate_predictions(gold, predictions, labels=SILVER_LABELS)
  ```

  Predict on the fixed gold tokens (one tag per token, e.g. the first-subword
  label), never re-tokenize.
- Headline metric: strict span micro F1 over the four silver labels
  (INGREDIENT, PROCESS, STATE, UTENSIL), with per-label F1 and macro F1.
  CUISINE is reported separately: it has no silver training spans and no gold
  spans, so it cannot be evaluated on this set. Report it as n/a and list any
  predicted CUISINE spans as false positives.
- All four models (FoodoBERT-v1, bert-base-uncased, RecipeBERT, CookBERT) are
  fine-tuned on the same silver labels, so the comparison is fair in relative
  terms, but the silver ceiling (§7) compresses the differences. Use a paired
  bootstrap over sentences for confidence intervals before calling a gap of a
  point or two real.
- STATE has only 115 gold spans, so one span is 0.9 points of STATE recall.
  Treat STATE differences with care.
- Also report scores on the 764 sentences whose text does not occur verbatim
  in silver (§2), to show the ranking is not driven by memorized boilerplate.

## 10. Limitations

- One LLM annotator, no human verification yet; the κ of 1.0 is
  self-consistency under a shared rule log (§5), not evidence of correctness.
- Many rules are conventions chosen for consistency (e.g. `serve` = O, no
  particles in PROCESS, only phase-change states are predicative STATE). A
  different reasonable convention would change the silver-vs-gold numbers.
- No CUISINE spans, so the gold set cannot measure CUISINE tagging at all.
- STATE is small (115 spans) and is the label where rule boundaries matter
  most.
- Sentences are from the RecipeNLG test partition only (English, US-centric
  home cooking); 3 recipes contribute 2 sentences each.

## Files

| File | Content |
|---|---|
| `annotations/culinary_ner/gold/gold_test_v1.jsonl` / `.csv` | final 1,000 rows (gold_id, recipe_id, source, sent_idx, text, tokens, tags, labels, n_spans, overlap_subset, adjudicated, annotator, annotation_mode) |
| `annotations/culinary_ner/gold/gold_test_v1.manifest.json` | counts, label distribution, agreement, provenance, sha256 |
| `annotations/culinary_ner/gold/overlap_annotator{A,B}.csv` | `corrected_tags` filled from pass A / pass B |
| `annotations/culinary_ner/gold/work/` | blind inputs, pass A/B span files, DECISIONS.md, PROGRESS.md, agreement.json, adjudication.md, adjudicated.jsonl, label_inventory.md, consistency_audit.md, audit_fixes.jsonl, silver_vs_gold.json |
| `annotations/culinary_ner/guidelines.md` | §8 v1.1 clarifications (the full rule set) |
| `annotations/culinary_ner/gold/gold_todo.csv` | unchanged Week-6 substrate |
