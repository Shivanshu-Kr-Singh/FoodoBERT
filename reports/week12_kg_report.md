# Week 12: Knowledge graph report

## What was built
- `src/kg/build_kg.py` builds the graph from recipes. The KG is built from a **20K random-recipe sample**, not the full corpus: 3,385,055 triples, 27,027 distinct ingredients (`knowledge_graph/kg_stats.json`). A 3K-recipe version (`kg.nt`, 530,045 triples) is used for local rdflib work.
- Checks, run on `kg.nt`: 37/37 competency queries pass. SHACL validation is clean and catches 4/4 injected errors.
- HermiT vs rule-based dietary labels on 100 recipes: no reasoner false positives. Agreement is limited (vegan 0.93 agreement, vegetarian 0.72, gluten-free 1.0), because the rules label some recipes that HermiT does not infer.
- Provenance: `knowledge_graph/provenance.ttl` (PROV-O activities for parser, weak cuisine, gazetteer, dietary rules).

## USDA linking
- 226 of the top 500 ingredients are linked (about 72% recipe-weighted coverage).
- **Precision from a 50-link random audit (seed 42): 38/50 = 0.76** (`reports/usda_link_audit.md`). Overlap matches 12/12, exact 21/30, alias 5/8. Main error: a generic ingredient linked to a specific variant. The audit was done by an AI agent, so a human spot-check is advisable.

## KG embeddings (run on a GPU server)
Trained on 312,670 clean triples, 24,157 entities, 5 relations (`experiments/kg_embeddings/results.json`).

| Model | Epochs | MRR | Hits@1 | Hits@3 | Hits@10 | Same-category@10 (random) |
|---|---|---|---|---|---|---|
| RotatE, first run | 40 | 0.034 | 0.009 | 0.026 | 0.079 | 0.118 (0.093) |
| ComplEx, first run | 40 | 0.0003 | 0.000 | 0.0001 | 0.0003 | 0.100 (0.093) |
| **RotatE, long run** | 300 | **0.173** | 0.110 | 0.189 | 0.305 | 0.321 (0.099) |
| **ComplEx, long run** (cross-entropy over all entities) | 150 | **0.088** | 0.047 | 0.090 | 0.172 | 0.223 (0.092) |

Long-run MRR per relation (RotatE / ComplEx / popularity baseline): containsIngredient 0.097 / 0.035 / 0.127; hasDietaryAttribute 0.489 / 0.314 / 0.906; recipeUsesProcess 0.188 / 0.098 / 0.271. Source: `experiments/kg_embeddings/{results,rotate_long,complex_long}.json`, `reports/week13_gpu_rerun.md`.

**Honest reading:** the first 40-epoch run was undertrained. After longer training RotatE reaches MRR 0.173 and ComplEx 0.088, but the popularity baseline still beats both on every relation, so link prediction remains a negative result. RotatE neighbors are useful for substitution (same-category@10 0.32 vs 0.10 by chance). Single seed each.

## Other caveats
- Weak cuisine labels (heuristic, unaudited; 6,878 of 20,000 recipes labelled).
- Rule-based category lexicon with 17% `OtherFood` (4,609 of 27,027 ingredients).
- Reification instead of RDF-star.
- Embeddings are from the 20K sample only, and the 3.4M-triple file was never loaded on the Mac.
