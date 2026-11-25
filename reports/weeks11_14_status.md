# Weeks 11-14 status against the plan gates

Plan: `FoodoBERT_Project_Plan.pdf`. Checks on the Mac CPU: `make lint` (ruff on `src/` and `tests/`) passes, and the full pytest suite gives 811 passed, 0 failed.

## Gates

| Week | Gate (plan wording) | Verdict | Evidence |
|---|---|---|---|
| 11 | Reasoner confirms consistency | PASS (weak evidence) | `src/kg/reasoning.py` checks the ontology plus a test ABox for inconsistency and unsatisfiable classes. `knowledge_graph/reasoner_agreement.json` ran HermiT over 100 recipes with 0 false positives. No separate consistency log file was saved, so the evidence is the passing run, not an archived report. |
| 11 | All Week 5 competency questions can be answered | PASS | 37 of 37 CQs pass on `kg.nt` (`knowledge_graph/cq_results.json`, queries in `knowledge_graph/queries/cq01-cq37.rq`). The 37 CQs were not rerun on `kg_20k.nt` here (never loaded on the Mac). |
| 12 | CQs answerable | PASS | Same 37 of 37. |
| 12 | Link prediction MRR reported | PASS (reported, results poor) | `experiments/kg_embeddings/results.json`: RotatE MRR 0.0338, Hits@1 0.0088, Hits@10 0.0789. ComplEx MRR 0.0003. The popularity baseline beats both on every relation (containsIngredient MRR 0.127, hasDietaryAttribute 0.906, recipeUsesProcess 0.271). The embeddings are undertrained (40 epochs). The gate asks for the number to be reported, not for it to be good. |
| 12 | At least 100K triples generated | PASS | `knowledge_graph/kg_stats.json`: 3,385,055 triples from a 20K-recipe sample (`kg_20k.nt`). The local `kg.nt` has 530,129 triples. The 20K file is not in git. |
| 13 | Forward pipeline runs end-to-end | PASS | `reports/week13_forward_pipeline.md`: 200 held-out recipes, 38,362 triples. Agreement with parsed ingredient lists F1 0.4971 (rule-based reference, not human gold). |
| 13 | Neuro-symbolic loop detects at least some errors | PASS | `reports/week13_loop.md`: 166 rule violations in 154 sentences on a 2000-sentence pool (38 with confidence above 0.9). Loop gold micro F1, constrained vs plain: iteration 0 0.6114 / 0.6114, iteration 1 0.6262 / 0.6137, iteration 2 0.6341 / 0.6259. One seed, so no significance claim. |
| 13 | Demo is functional | PASS | `src/serving/api.py` (FastAPI: `/health`, `/extract`, `/substitute`, `/retrieve`) plus `app.py` (Streamlit). `tests/test_serving_api.py` passes with stubbed pipeline calls. Benchmark in `reports/week13_serving.md` (extract p50 19.4 ms, retrieve p50 25.4 ms, peak RSS 998 MB). The Streamlit UI was not launched during verification. |
| 14 | No formal gate. Deliverables: evaluation/, ablation table, MODEL_CARD.md, DATASHEET.md, complete reports | PARTIAL | `evaluation/final_results.md`, `evaluation/ablations/ablation_table.md` (A and C done; B, D, H partial; E, F, G, I not run), `evaluation/honesty_checks.{md,json}`, `MODEL_CARD.md`, `DATASHEET.md` all exist. Final slides do not exist. |

## GPU rerun update (`reports/week13_gpu_rerun.md`)

- **Feedback loop, real GPU model, 3 seeds, 10,000 sentences per iteration:** final gold micro F1 0.6435 ± 0.0043 (constrained) vs 0.6297 ± 0.0040 (plain), from a start of 0.6211. Constrained is ahead in all 3 seeds (+0.013 to +0.015). High-confidence violations fall from about 1,080 to 18 in the constrained arm and stay near 1,100 in the plain arm. Three seeds are too few for a significance test, and the gain may come from matching the process/state vocabulary boundary rather than general reasoning.
- **KG embeddings, longer training:** RotatE MRR 0.173 (300 epochs), ComplEx 0.088 (150 epochs, cross-entropy). The popularity baseline still wins on every relation. RotatE neighbours share the food category 32% of the time (random 10%), so substitution is the useful use.
- This replaces the earlier "undertrained, one seed" caveats for these two items.

## Not run or skipped, and why

- **NL-to-SPARQL (Week 13 item 5):** skipped. It was optional and needs an external LLM.
- **GPU loop iterations:** the loop ran on the Mac with `foodobert_v1_ner_small` (gold F1 0.6114). The GPU model run (`foodobert_v1_ner`, 0.6211), more seeds and larger pools are deferred. The command is in `reports/week13_gpu_todo.md`.
- **KG-embedding vectors in the demo:** the longer GPU run is done (RotatE MRR 0.173), but its entity vectors are on the server, so the demo's substitution still uses FoodoBERT embeddings plus the KG filter. Link prediction stays below the popularity baseline.
- **Honesty checks skipped** (`evaluation/honesty_checks.md`): GLUE forgetting (needs GPU GLUE fine-tuning), CKA (needs side-by-side hidden-state runs), Foodoscope OOD (data not in the workspace; `evaluation/ood_foodoscope/` is empty).
- **Honesty checks done on the NER head, inference only:** per-cuisine F1 (weak keyword cuisine labels), token-level ECE 0.0979 (no temperature scaling), robustness (typos -0.0516 F1, punctuation removed -0.0354), error taxonomy. Note `evaluation/final_results.md` section 5 still lists some of these as not run. It was written before the honesty step.
- **Ablations not run:** E (vocabulary expansion; `models/foodobert_v2a/` and `v2b/` are empty), F (corpus A/B/C), G (deduplication), I (Recipes1M subset). B, D and H are partial, single seed.
- **Week 14 evaluation gaps:** retrieval baselines (keyword, TF-IDF) and P@K / NDCG@K; human judgment for substitution; human triple-correctness sample with kappa (the USDA link audit, 38/50 = 0.76, was done by an AI agent); end-to-end query-answer accuracy; multi-seed runs for the Phase-3 arms, the loop and KG embeddings.
- **SHACL-derived repairs in the loop:** none; SHACL only reports counts. The forward graphs initially failed SHACL (40 of 40) from a graph/shape mismatch; fixed in `src/pipeline/forward.py`, now 0 of 40 fail.
- **`kg_20k.nt` on the Mac:** never loaded, by the memory rule. The 37 CQs and reasoner checks used the 3K-recipe `kg.nt`.
- **`models/foodobert_v1_ner` on the Mac:** the weights copy is truncated, so local results use `foodobert_v1_ner_small`. Weights are not committed.
- **Final presentation slides:** not produced.
