# Week 13 integration report
Summary of `week13_forward_pipeline.md`, `week13_loop.md`, `week13_substitution_retrieval.md`, `week13_serving.md` and `week13_gpu_todo.md`. All numbers are copied from those reports. Everything ran locally on the Mac CPU.

## What was built
| Part | Code | What it does |
|---|---|---|
| Forward pipeline | `src/pipeline/forward.py`, `eval_forward.py` | NER -> normalize -> link (KG, USDA, process vocabulary) -> graph triples |
| Neuro-symbolic loop | `src/pipeline/loop.py` | Self-training where rules R1-R3 repair NER pseudo-labels; SHACL violations are counted |
| Substitution v2 | `src/pipeline/eval_substitute.py` | Nearest-neighbour candidates, then a KG filter on FoodCategory and dietary attributes |
| Hybrid retrieval | same module family | score = alpha*KG overlap + (1-alpha)*embedding cosine, alpha=0.5, with a "why" string per hit |
| API / UI | `src/serving/api.py`, `app.py`, `benchmark.py` | FastAPI (`/health`, `/extract`, `/substitute`, `/retrieve`) and a Streamlit UI |

NER model used throughout: `models/foodobert_v1_ner_small` (gold micro F1 0.6114).

## Key numbers
**Forward pipeline** (200 held-out recipes, seed 2024)
- Triples: 38362 (191.8 per recipe). Entities: 5744 (INGREDIENT 2586, PROCESS 1989, UTENSIL 656, STATE 513).
- Mean entity confidence 0.7533.
- Link rates: KG 92.6%, USDA 78.7%, process 91.2%.
- Agreement with parsed ingredient lists (P / R / F1): ingredient lines + instructions 0.5232 / 0.4734 / 0.4971; ingredient lines only 0.5958 / 0.4139 / 0.4885.

**Loop** (2000-sentence pool, 1000 gold sentences, single seed 42)
- Violations at iteration 0: 166 in 154 sentences (R3 141, R2 23, R1 2); 38 with confidence > 0.9.
- SHACL: 40 of 40 graphs non-conforming, 59 violations (40 `hasIngredient` missing, 19 `usesUtensil` class).

| Iteration | Constrained | Plain |
|---|---|---|
| 0 | 0.6114 | 0.6114 |
| 1 | 0.6262 | 0.6137 |
| 2 | 0.6341 | 0.6259 |

- Iteration 2 pool violations: constrained 14 (4 high-confidence), plain 168 (133 high-confidence).

**Substitution v2** (top-10, 300 most frequent ingredients, `kg.nt`: 3000 recipes, 6351 ingredients)

| source | same-category before | diet preserved before | mean candidates after | queries with none | random same-category |
|---|---|---|---|---|---|
| cooccurrence | 0.176 | 0.781 | 6.18 | 10 | 0.092 |
| foodobert | 0.586 | 0.907 | 8.94 | 0 | 0.092 |

After the filter both rates are 1.00 by construction.

**Hybrid retrieval**: demo only. For the query chicken, garlic, lemon, bake, gluten free, the top hit is "Chicken With Lemons And Olives Emshmel" at score 0.802. Tests: 4 in `tests/test_substitute_retrieve.py`.

**Serving benchmark** (50 sequential requests per endpoint, Mac CPU)

| Endpoint | p50 ms | p95 ms | req/s |
|---|---|---|---|
| health | 0.8 | 1.0 | 348.6 |
| extract | 19.4 | 20.4 | 44.8 |
| substitute | 1.2 | 1.5 | 290.4 |
| retrieve | 25.4 | 70.7 | 30.8 |

Peak server RSS: 998 MB.

## Not run or skipped, and why
- **GPU NER model `foodobert_v1_ner` (F1 0.6211):** the copy to the Mac stalled (about 9 of 436 MB in the forward report, 12 of 436 MB in the loop report). The local 2000-sentence fallback was used instead.
- **GPU loop run, more seeds, larger pools:** deferred. `week13_gpu_todo.md` holds the command (`src.pipeline.loop --device cuda --iters 2`) and says it is optional. The pool is capped at 2000 (`MAX_N`) on purpose.
- **SHACL-derived repairs:** only violation counts are reported.
- **RotatE substitution:** the RotatE vectors are not local (only `results.json`), and its first-run same-category@10 (0.118 vs random 0.093) was near chance; the longer run reaches 0.321 vs 0.099 (`reports/week13_gpu_rerun.md`), but vectors from that run are on the GPU server and not used in the demo. Co-occurrence and FoodoBERT embeddings were used instead.
- **NL-to-SPARQL:** skipped, as it was optional.
- **Streamlit UI:** not launched during verification. The API test stubs the pipeline calls.
- **Retrieval relevance evaluation:** none exists.

## Caveats
- The loop gain is one seed and one run. The constrained-minus-plain gap is +0.012 (iteration 1) and +0.008 (iteration 2), so no significant improvement can be claimed. Both arms gain from extra training, and the repairs may simply move labels closer to the gold vocabulary.
- Part of the 166 violations comes from vocabulary gaps (inflections, "stir in"), not model error.
- The SHACL result is a shape/graph mismatch (`hasIngredient` vs `containsIngredient`), not a model error.
- The forward-pipeline "agreement" is measured against a rule-based parser, not human gold. Low recall is expected.
- Substitution rates after the KG filter use the KG's own labels, so they are not independent validation. FoodoBERT neighbours are mostly name variants (`onion` -> `red_onion`), a weak substitute signal. Co-occurrence neighbours are complements, so the filter leaves few candidates.
- Hybrid retrieval can promote loosely related recipes (the demo hit "Boiled Artichokes" matches only garlic and lemon).
- The benchmark uses a single client with no concurrency and excludes model and KG load time.
- `/extract` runs with USDA linking off.
