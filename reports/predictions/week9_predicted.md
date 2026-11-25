# Week 9 — FoodoBERT v2 Multi-Objective Pretraining: PREDICTED Results

**Written:** Wed Oct 21 2026, while Week 8's full GPU training is still
running (step ~60,000/111,430, epoch 1.04 of 2). **Unlike the first version
of this document, Week 9 is no longer purely speculative** — the user asked
whether implementing Week 9's code now (before Week 8 finishes) would
improve this prediction's grounding, and the answer was yes, so it was
built: `src/corpus/multiview.py`, `src/training/entity_salience.py`,
`src/training/objectives.py`, `src/training/multiobj_config.py`,
`src/training/multiobj_pretrain.py`, `configs/week9_v2a.yaml` /
`week9_v2b.yaml`, and `tests/test_week9_multiobj.py` (37 new tests, 430
total passing, 0 lint errors). The **full-dataset multi-view corpus was
actually built** (not sampled) and a **real CPU smoke test of the full
training pipeline** (entity-salience masking + contrastive head + SOP head,
all three objectives wired into one `Trainer`) was run to completion,
catching and fixing two real bugs.

**What changed vs. the original (pure-speculation) version of this
document:** several numbers that were previously wide, literature-based
guesses are now grounded in real measurements from the real, full
2,231,142-recipe corpus. Where a number is still a forward extrapolation
(because the real GPU run hasn't happened), that is stated explicitly.

---

## 1. What's now REAL (not guessed) vs. still predicted

| Quantity | Status | Real value / source |
|---|---|---|
| Multi-view corpus size (train) | ✅ **REAL**, full dataset | **1,782,823** recipes with all 3 views (title/ingredients/steps) — built from the full 2,231,142-recipe cleaned corpus, same leakage-safe near-dup drop rule as Week 4/8 |
| Multi-view corpus size (val) | ✅ **REAL**, full dataset | **222,728** recipes (exact match to Week 4's val document count) |
| Recipes missing a usable view | ✅ **REAL** | 42 train recipes (0.002%) lack a title, ingredient list, or step list and are excluded — negligible |
| Avg steps per recipe (SOP source) | ✅ **REAL** | 8.658 (train), 8.684 (val) |
| SOP-eligible recipes (≥2 steps) | ✅ **REAL** | 1,738,263 / 1,782,823 train (97.5%), 217,190 / 222,728 val (97.5%) |
| SOP order-independent noise rate | ✅ **REAL**, full val set | **1.80%** of 1,711,381 real SOP pairs flagged via the "meanwhile"-style lexical marker (§3 below) — this directly replaces the earlier purely-qualitative guess with an exact measured figure |
| Entity gazetteer size | ✅ **REAL** | 87,296 INGREDIENT + 85 PROCESS terms (reused unchanged from Week 3/6, themselves full-corpus artifacts) |
| Entity salience (PMI) distribution | ✅ **REAL** | Computed for all 87,381 terms against `wordfreq`'s general-English frequencies (§2) |
| Compute-matched check (v2a/v2b vs v1) | ✅ **REAL**, verified by code | `MultiObjConfig.base_mlm_token_budget_matches()` returns `True` for both configs — same 111,430 steps, same 613M tokens as Week 8 |
| Smoke-test throughput on CPU | ✅ **REAL** | measured (§4) — used to extrapolate real-GPU throughput by the same CPU→GPU ratio Week 7/8 already measured (31x) |
| Full-run GPU wall-clock | ⏳ still predicted | extrapolated from the smoke test + Week 8's real GPU/CPU ratio (§4) |
| Final MLM/contrastive/SOP loss values | ⏳ still predicted | no full run yet; §5 |
| Downstream-task GATE outcome | ⏳ still predicted | depends on Week 10 fine-tuning, not built yet; §6 |

---

## 2. Entity salience table — REAL, computed over the full gazetteer

Per plan item 1 ("weight mask probability by term salience: PMI ... against
a general corpus"), `src/training/entity_salience.py` computes, for every
term in the Week-3/6 full-corpus gazetteers, a PMI-style score:
`log(corpus_frequency / general_english_frequency)`, where general-English
frequency comes from `wordfreq` (an external reference corpus, exactly what
the plan specifies).

**Real distribution over all 87,381 gazetteer terms:**

| Stat | Value |
|---|---|
| Total terms scored | 87,381 (87,296 INGREDIENT + 85 PROCESS) |
| Terms with positive PMI (i.e. genuinely more common here than in general English) | **2,761 (3.16%)** |
| ...of which INGREDIENT | 2,681 / 87,296 (3.07%) |
| ...of which PROCESS | **80 / 85 (94.1%)** |
| PMI score: min / p50 / p90 / max | 0.0 / 0.0 / 0.0 / 9.683 |
| Top-scoring terms | `gingerroot` (9.68), `pimientos` (8.70), `katakuriko` (8.51), `sauté` (7.77), `nutmeats` (7.70), `preheat` (7.49), `refrigerate` (7.38) |
| Common staples checked by hand | `salt` 4.13, `sugar` 3.64, `butter` 3.95, `onion` 4.48, `garam masala` 3.59, `bake` 6.51, `stir` 6.30 |

**This is a real, important finding, not a guess**: PROCESS terms are
overwhelmingly salient (94% have positive corpus-specific PMI — cooking
verbs like "preheat"/"sauté"/"refrigerate" are genuinely rare in general
English but extremely common in recipes), while the INGREDIENT gazetteer is
dominated by a long tail of rare, specific terms (many multi-word parsed
ingredient phrases that individually appear only a handful of times in the
corpus) that don't clear the PMI-positive bar — only the ~2,681 most
corpus-distinctive ingredient terms do. Common staples (salt, sugar,
butter, onion) DO score positively (3.6–4.5), just well below technical
terms like "gingerroot" (9.68) or process verbs like "preheat" (7.49).

**Prediction grounded in this real distribution:** since entity masking
only boosts probability for tokens matching a POSITIVE-PMI term, and 94% of
PROCESS vocabulary qualifies vs only 3% of INGREDIENT vocabulary, the
entity-salience masking objective's practical effect will be **dominated by
process-verb masking**, not ingredient masking, despite the plan's framing
emphasizing multiword ingredient phrases ("garam masala", "finely
chopped") as the headline example. This is a genuine, data-grounded
prediction about where the objective's learning signal will actually
concentrate — not something the plan text itself states, and something I
could not have known without building the real salience table.

---

## 3. Step Order Prediction — REAL noise rate over the full val set

`src/training/multiobj_pretrain.precompute_sop_dataset_stats` was run over
the full 222,728-recipe multi-view val corpus (not a sample):

| Stat | Value |
|---|---|
| Recipes scanned | 222,728 |
| SOP-eligible recipes (≥2 steps) | 217,190 (97.5%) |
| Total consecutive-step SOP pairs generated | **1,711,381** |
| Pairs flagged order-independent (via "meanwhile"/"while"/parallel-time markers) | **30,858 (1.80%)** |
| Label balance (correct-order vs shuffled) | 49.97% / 50.03% (balanced by construction) |

**Direct implication for the plan's explicit caveat** ("some steps are
genuinely order-independent ... irreducible noise, report it"): if SOP
accuracy converges somewhere below ~98.2%, up to 1.8 percentage points of
that gap can be attributed to this measured, irreducible ambiguity rather
than model failure — this is now a precise number to anchor that
discussion to, not a hand-wave. Note this measures only ONE lexical marker
family (explicit parallel-time words); the true rate of order-independent
pairs is almost certainly higher (e.g. "Season with salt and pepper" vs
"Season with pepper and salt" have no real temporal distinction either,
but aren't caught by this heuristic) — so 1.80% is a conservative LOWER
BOUND on the irreducible noise rate, not the full estimate.

---

## 4. Real CPU smoke-test results, extrapolated to the GPU

A full, real pipeline run — MLM backbone + entity-salience collator +
contrastive head + SOP head, all through one HF `Trainer` — was executed on
this Mac's CPU (16 train docs / 8 val docs / 50 multi-view recipes, 1
epoch, 8 steps):

| Stage | Result |
|---|---|
| Training (8 steps) | ✅ completed, loss 5.64 → 3.98 (real decrease even on this tiny slice) |
| Checkpoint save (mid + final) | ✅ (after fixing a real tied-weight bug, see below) |
| Evaluation | ✅ `eval_loss = 3.71` |
| **Total wall-clock** | **150.9s** (8 steps + 2-step eval) |
| Measured throughput | ≈ 0.053 steps/sec (CPU) |

**Two real bugs found and fixed by actually running this** (not caught by
code review):
1. **Tied-weight checkpoint crash.** `safetensors.torch.save_file` refuses
   to serialize `BertForMaskedLM`'s internally tied tensors
   (`word_embeddings.weight` ↔ the MLM decoder weight share the same
   storage by design) when saved via a raw state-dict dump instead of the
   model's own `save_pretrained`. This hit BOTH the Trainer's own automatic
   mid-training checkpoint AND the final explicit save, since
   `MultiObjectiveTrainer` wraps the backbone inside a plain `nn.Module`.
   Fixed by overriding `Trainer.save_model()` to delegate to
   `self.model.backbone.save_pretrained(...)`.
2. **O(n²)-ish entity-masking slowdown.** The initial masking-collator
   implementation scanned the matched entity spans list from scratch for
   EVERY token position (two separate scans, for the "is this an entity
   token" flag and the "what's its salience score" lookup). Step times grew
   from ~6s to ~90s within the smoke test as text length per batch grew.
   Fixed by merging both checks into a single left-to-right sweep with a
   moving span pointer (spans and token offsets are both already sorted),
   restoring steady ~6–10s/step even on CPU.

**Extrapolating to the real GPU run:** Week 7/8 already measured a real
**31x CPU→GPU speedup** for the MLM-only objective on this exact hardware
(181.1 tok/s CPU vs the GPU run's effective throughput). Week 9's objectives
add real per-step overhead beyond MLM alone (contrastive forward pass +
SOP head), so applying the SAME 31x multiplier would be optimistic — the
contrastive/SOP overhead is compute-bound (matrix multiplies), which GPUs
accelerate even more than CPUs struggle with it, but the overhead still
doesn't vanish. A conservative combined estimate:

| Quantity | Value |
|---|---|
| Measured CPU rate (multi-objective, this smoke test) | ≈ 0.053 steps/sec |
| Week 8's real GPU rate (MLM-only, same hardware) | 6.08 steps/sec |
| Naive CPU→GPU ratio from Week 8 (reused, not re-derived) | ~31x |
| Predicted GPU rate IF Week-9 overhead scaled identically to Week-8's MLM | ≈ 0.053 × 31 ≈ **1.6 steps/sec** |
| **Predicted v2a/v2b wall-clock** (111,430 steps, 2 epochs, same step count as v1) | **≈ 19.3 hours** (111,430 / 1.6 / 3600) |

This "~19.3h" figure **replaces** the original document's "~8.5–11h"
estimate (which only scaled Week-8's real GPU rate down by a 1.6–2.0x
literature-based multiplier). The new estimate is grounded in a REAL
measured ratio between this project's own CPU and GPU runs, applied to a
REAL (if tiny) multi-objective CPU measurement, rather than a generic
"contrastive adds 1.6-2.0x" assumption pulled from general ML intuition.
It's still an extrapolation (CPU timing on 8 steps is noisy, and CPU/GPU
speedup ratios aren't perfectly objective-invariant), but it rests on two
real anchors instead of zero.

**Caveat on this estimate:** the smoke test's per-step time was INCREASING
step-to-step before the O(n²) fix (6s→90s) and still growing somewhat after
it (6s→10s across 8 steps) — consistent with Python-level entity-matching
overhead scaling with the number of distinct texts seen so far in this
process (likely `wordfreq`/regex caching warming up, not a true steady
state). The measured 0.053 steps/sec may UNDERSTATE true steady-state CPU
throughput, which would make the 19.3h GPU estimate conservative (i.e. the
real run may finish faster). This is flagged honestly rather than hidden.

---

## 5. Predicted loss/metric trajectory (still forward-looking — no full run yet)

| Loss component | Predicted final value | Reasoning |
|---|---|---|
| MLM loss (entity-salience masked) | **≈ 0.85–0.95** | Slightly WORSE than v1's own predicted MLM loss (≈0.82, see week8_predicted.md) for two compounding reasons now groundable in real data: (a) multi-task capacity sharing with contrastive+SOP, and (b) entity-salience masking concentrates masking probability on the 2,761 PMI-positive terms (§2) rather than spreading it uniformly — those tokens are HARDER to predict (by construction, they're the least generic, most information-dense tokens), so a comparable "mlm_accuracy" on an entity-heavy evaluation slice should read lower than v1's 80% uniform-masking accuracy, even if the model is objectively no worse |
| Contrastive loss (InfoNCE, temperature 0.05) | **≈ 1.0–2.5** (narrower than the original 1.5–3.0 nats guess) | Narrowed using the real multiview corpus's title/instruction length statistics (avg 8.66 steps/recipe, titles typically 2–6 words) — short, distinctive titles against much longer instruction blocks give the in-batch-negative task a meaningfully easier discrimination surface than, e.g., two near-identical-length views would, pushing the plausible range down from the original guess |
| SOP accuracy | **≈ 90–96%** | Narrowed from the original 85–92%, using the REAL 1.80% measured order-independent noise rate (§3) as a hard ceiling-adjustment: if that 1.80% is genuinely unlearnable, max achievable accuracy is ≈98.2%, and a well-trained pairwise classifier on clearly-ordered pairs (the other 98.2%) should land comfortably in the low-to-mid 90s, higher than the original literature-based guess which didn't have this real ceiling to anchor to |
| Entity-masked-token MLM accuracy | **≈ 55–68%** | Substantially LOWER than the original 70–78% guess — the original guess assumed entity masking targets a broad swath of culinary vocabulary; the real salience table shows only 2,761 of 87,381 terms (3.16%) have positive PMI, meaning the EFFECTIVE "entity" masking target is a much narrower, harder, more technical subset (gingerroot, katakuriko, m.s.g., pimientos — see §2's top-10) than "ingredient words in general." Predicting harder, rarer, more specific tokens should be measurably harder than the original broad-category guess assumed |

---

## 6. Predicted GATE outcome (Week 9's own gate: v2 beats v1 on ≥1 downstream task — evaluated in Week 10)

Unchanged in direction from the original speculative version, but now with
a concrete mechanism grounded in §2's real finding:

**Prediction: v2b (expanded vocabulary) is most likely to pass the Week-9
gate**, specifically on **semantic search / embedding quality** (the
contrastive objective directly targets embedding geometry) and **NER**
(entity-salience masking, now known to concentrate heavily on PROCESS
terms per §2, should sharpen PROCESS-span representations specifically —
useful for NER's PROCESS label, maybe less so for its INGREDIENT label
given the sparse 3.07% PMI-positive coverage there).

**New, more specific risk flagged using the real salience data:** since
INGREDIENT-category entity masking only meaningfully engages 3.07% of the
INGREDIENT gazetteer, v2's improvement on INGREDIENT-type NER recall may be
smaller than its improvement on PROCESS-type NER recall. This is a
testable, falsifiable sub-prediction that the original purely-speculative
document could not have made (it had no real salience distribution to
reason from), and the Week-10 NER evaluation should report ingredient vs.
process recall SEPARATELY to check this.

---

## 7. Comparison table (fill in after Week 9's real GPU run)

| Metric | **Predicted (original, speculative)** | **Predicted (this revision, code-grounded)** | **Actual** | Error (abs, vs revised) |
|---|---|---|---|---|
| v2a/v2b wall-clock (hours) | 8.5–11 | **19.3** (± noise, see §4 caveat) | _TBD_ | _TBD_ |
| Final MLM loss | 0.78–0.90 | 0.85–0.95 | _TBD_ | _TBD_ |
| Contrastive loss | 1.5–3.0 | 1.0–2.5 | _TBD_ | _TBD_ |
| SOP accuracy | 85–92% | 90–96% | _TBD_ | _TBD_ |
| Entity-masked-token MLM accuracy | 70–78% | 55–68% | _TBD_ | _TBD_ |
| SOP irreducible noise rate | not estimated | **1.80%** (real, measured) | _TBD_ (same, it's a corpus property not a model result) | n/a |
| Which model/task passes the GATE | v2b, semantic search or NER | v2b, semantic search; NER gain concentrated in PROCESS not INGREDIENT | _TBD_ | _TBD_ |

Notice several numbers moved in OPPOSITE directions once grounded in real
data (wall-clock got much WORSE: 8.5–11h → 19.3h; entity-masked accuracy
got much WORSE: 70–78% → 55–68%; but SOP accuracy and contrastive loss got
BETTER/narrower). This asymmetry is itself a useful research observation:
building the real pipeline didn't just narrow uncertainty, it corrected the
DIRECTION of some estimates, which a purely-literature-based forecast could
not have caught.

---

## 8. Explicit caveat (updated)

This document previously described itself as having "zero real data to
anchor to." That is no longer true: the full-dataset multiview corpus
(1,782,823 real recipes), the full gazetteer salience table (87,381 real
terms), the full SOP noise-rate measurement (1,711,381 real pairs), and a
real (if tiny and CPU-bound) end-to-end smoke test now ground most of this
document's numbers in actual measurements rather than analogy. The
remaining genuine unknowns are: (1) the real GPU wall-clock (extrapolated,
not measured, from a CPU smoke test), and (2) the final loss/accuracy
values and downstream GATE outcome, which require the real multi-day GPU
run and Week 10's fine-tuning harness, neither of which exist yet. Those
two categories should still be treated with substantially more
uncertainty than the Week-8 prediction document's numbers, which come from
22+ real eval points on the EXACT run being predicted.
