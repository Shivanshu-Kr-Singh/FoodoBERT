# Week 13 GPU rerun: feedback loop (3 seeds) and long KG embeddings

Model `foodobert_v1_ner` (gold micro F1 0.6211 at iteration 0), 10,000 new unlabeled sentences per iteration, 3 iterations, seeds 42/43/44 (pool seeds 7/8/9), batch 32, GPU. Gold set is the 1,000 LLM-annotated sentences (not human verified).

## Gold micro F1 (mean ± sd over 3 seeds)

| Iteration | Constrained (repaired labels) | Plain self-training | Gap (paired) |
|---|---|---|---|
| 0 | 0.6211 ± 0.0000 | 0.6211 ± 0.0000 | +0.0000 |
| 1 | 0.6381 ± 0.0023 | 0.6245 ± 0.0022 | +0.0136 |
| 2 | 0.6406 ± 0.0026 | 0.6286 ± 0.0030 | +0.0120 |
| 3 | 0.6435 ± 0.0043 | 0.6297 ± 0.0040 | +0.0138 |

Final gap per seed: +0.0153, +0.0133, +0.0129. Constrained is ahead in all 3 seeds. Three seeds are too few for a significance test; treat this as a consistent direction, not proof.

## Violations in the pool before each iteration's training (total / high-confidence >0.9, mean of 3 seeds)

| Arm | iter1 | iter2 | iter3 |
|---|---|---|---|
| constrained | 1147 / 1081 | 56 / 24 | 34 / 18 |
| plain | 1147 / 1081 | 1156 / 1123 | 1136 / 1114 |

Most violations are PROCESS spans outside the process vocabulary (about 900 per 10,000 sentences, e.g. "stir in", "slices", "serves") plus about 150 STATE spans outside the state vocabulary. Part of this is vocabulary coverage, not model error. The constrained arm learns the vocabulary's boundary, so its violations fall; the gold gain may come from that boundary matching the gold annotation vocabulary rather than from general ontology reasoning.

SHACL on 40 forward graphs (iteration 0): seed 42: 1 non-conforming, seed 43: 0 non-conforming, seed 44: 0 non-conforming (seed 42 had one graph missing `hasIngredient`, probably a graph with no ingredient span).

## KG embeddings, longer training (24,157 entities, test 31,267 triples)

| Model | Epochs | MRR | Hits@1 | Hits@3 | Hits@10 | Substitution same-category@10 (random) |
|---|---|---|---|---|---|---|
| RotatE (40 ep, before) | 40 | 0.034 | 0.009 | 0.026 | 0.079 | 0.118 (0.093) |
| **RotatE (long)** | 300 | 0.173 | 0.110 | 0.189 | 0.305 | 0.321 (0.099) |
| ComplEx (40 ep, before) | 40 | 0.000 | 0.000 | 0.000 | 0.000 | 0.100 (0.093) |
| **ComplEx (long)** | 150 | 0.088 | 0.047 | 0.090 | 0.172 | 0.223 (0.092) |

MRR per relation (RotatE long / ComplEx long / popularity baseline):

| Relation | RotatE | ComplEx | Popularity |
|---|---|---|---|
| containsIngredient | 0.097 | 0.035 | 0.127 |
| hasDietaryAttribute | 0.489 | 0.314 | 0.906 |
| recipeUsesProcess | 0.188 | 0.098 | 0.271 |

Longer training raises RotatE MRR from 0.034 to 0.173 and ComplEx from 0.0003 to 0.088 (ComplEx now trained with cross-entropy over all entities). The popularity baseline still wins on every relation, so these embeddings do not beat "always predict the most common answer" at link prediction. Where they do help is substitution: RotatE neighbours share the ingredient's food category 32% of the time versus 10% by chance.
