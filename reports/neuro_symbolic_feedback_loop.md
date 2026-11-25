# Week 13b: neuro-symbolic loop
Code: `src/pipeline/loop.py`, test `tests/test_loop.py` (3 tests pass), raw results `experiments/loop/results.json`.

## Setup (all run locally on the Mac, CPU, one process at a time)
- Start model: `models/foodobert_v1_ner_small` (gold micro F1 0.6114). The GPU model `foodobert_v1_ner` (0.6211) never finished copying (12 of 436 MB), so it was **not used**.
- Pool: 2000 unlabeled silver sentences per iteration (tokens only, silver tags ignored; seed 7; iteration 2 uses a disjoint slice). Same pool for both arms.
- Constraints (span level, on model predictions): R1 INGREDIENT span that is a process/utensil word (and not also an ingredient word) -> relabel PROCESS/UTENSIL; R2 STATE span not in the state vocabulary -> O; R3 PROCESS span not in the process vocabulary -> UTENSIL if a utensil, else O.
- SHACL: 40 graphs of 10 sentences each, built with `forward.run_forward`, validated against `ontology/shapes.ttl`. Counts only; no repair is derived from SHACL.
- Training per iteration: continue from previous model, 1 epoch, lr 2e-5, batch 8 (about 2 min each). Constrained arm trains on repaired pseudo-labels, plain arm on raw predictions. Single seed (42).

## Violations on the pool (iteration-0 model, 2000 sentences)
| | Count |
|---|---|
| Violations detected | 166 (in 154 sentences) |
| R3 PROCESS not in vocab / R2 STATE not in vocab / R1 ingredient-disjoint | 141 / 23 / 2 |
| Violations with span confidence > 0.9 | 38 (all R3) |
| SHACL | Original run: 40 of 40 graphs non-conforming (59 violations), all from a graph/shape mismatch (forward graphs lacked IngredientSpecification nodes and type triples for process/utensil objects). Fixed in `src/pipeline/forward.py`; rerun (`scripts/shacl_recheck.py`, `reports/week13_shacl_recheck.json`): 0 of 40 non-conforming, 0 violations. The SHACL check therefore finds no model errors on these graphs. |

Common flagged spans: "stir in" (31, multiword phrase of an in-vocab verb), "slices" (19), "temperature" as STATE (10), "reserve", "servings". Many R3 hits are inflections or particles missing from the vocabulary, so part of the 166 is vocabulary coverage, not model error. R1 is rare (2): the model almost never calls a process word an ingredient.

## Gold micro F1 (1000 gold sentences)
| Iteration | Constrained (repaired) | Plain self-training |
|---|---|---|
| 0 (start) | 0.6114 | 0.6114 |
| 1 | 0.6262 | 0.6137 |
| 2 | 0.6341 | 0.6259 |

Violations in the pool before each training step: iteration 1 is identical for both arms (166 / 38 high-confidence). Iteration 2 (fresh slice): constrained 14 / 4 high-confidence, plain 168 / 133 high-confidence. Plain self-training makes the model more confident in its own violations (38 -> 133 high-confidence); the constrained arm removes them.

## Caveats
- One seed, one run. The constrained-minus-plain gap is +0.012 at iteration 1 and +0.008 at iteration 2, and both arms also gain from simply continuing training on extra data. This is not enough to claim a significant improvement.
- The gain over plain could come from the repaired labels being closer to the gold annotation vocabulary, not from "ontology reasoning" in general.
- Not run: SHACL-derived repairs, the GPU model `foodobert_v1_ner`, multiple seeds, larger pools.
