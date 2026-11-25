# FoodoBERT: Final Results (Week 14)

All numbers are copied from existing reports. Nothing was retrained or re-run for this file. Sources are named under each table.
Significance values come from `src/evaluation/significance.py` (paired bootstrap, 2000 resamples, 95% percentile CI, seed 1; McNemar exact test for cuisine). They were produced earlier and stored in `reports/phase1_significance.md`. A difference is significant when its CI excludes 0.

Models: **BERT-base** (stock), **FoodoBERT-v1** (ours, Week 8 DAPT), **RecipeBERT** (external), **CookBERT** (external). There is no "v2" model: `models/foodobert_v2a`, `v2b` and `foodobert_final` are empty directories (never trained).

## 1. Model evaluation

### 1.1 NER on the gold test set (1000 sentences, strict span F1, 3 seeds, mean ± std)
Source: `reports/phase1_significance.md`, `reports/week10_model_comparison.md`.

| Model | micro F1 | macro F1 | INGREDIENT | PROCESS | STATE | UTENSIL |
|---|---|---|---|---|---|---|
| BERT-base | 0.6169 ± 0.0008 | 0.5956 ± 0.0017 | 0.6335 | 0.5665 | 0.4224 | 0.7602 |
| FoodoBERT-v1 | 0.6121 ± 0.0006 | 0.5921 ± 0.0010 | 0.6222 | 0.5662 | 0.4178 | 0.7621 |
| RecipeBERT | 0.6145 ± 0.0012 | 0.5946 ± 0.0025 | 0.6279 | 0.5658 | 0.4224 | 0.7623 |
| CookBERT | 0.6153 ± 0.0007 | 0.5938 ± 0.0011 | 0.6307 | 0.5656 | 0.4178 | 0.7613 |

Paired bootstrap, Δ micro F1 (A − B):

| A − B | Δ [95% CI] | significant |
|---|---|---|
| BERT-base − FoodoBERT-v1 | +0.0049 [+0.0018, +0.0080] | yes |
| BERT-base − RecipeBERT | +0.0024 [-0.0009, +0.0059] | no |
| BERT-base − CookBERT | +0.0016 [-0.0015, +0.0047] | no |
| FoodoBERT-v1 − RecipeBERT | -0.0025 [-0.0054, +0.0003] | no |
| FoodoBERT-v1 − CookBERT | -0.0032 [-0.0062, -0.0006] | yes |
| RecipeBERT − CookBERT | -0.0008 [-0.0037, +0.0023] | no |

Reading: all four models are within 0.005 F1. Stock BERT-base is slightly ahead of FoodoBERT-v1, and the difference is significant. Domain pretraining did not help full-data silver-trained NER on the gold set.

The GPU-trained `foodobert_v1_ner` (gold micro F1 0.6211, single run, `models/foodobert_v1_ner/gold_metrics.json`) is a separate fine-tune and is not part of the 3-seed table.

### 1.2 Few-shot gold NER (5-fold grouped CV, seeds 42/43, micro F1 mean ± std)
Source: `reports/phase1_gold_kfold.md`, `reports/comparison_v2.md`. Size 800 uses 3 of 5 folds.

| Model | 100 | 300 | 800 |
|---|---|---|---|
| BERT-base | 0.7722 ± 0.0319 | 0.9056 ± 0.0100 | 0.9362 ± 0.0096 |
| FoodoBERT-v1 | 0.7367 ± 0.0365 | 0.9358 ± 0.0081 | 0.9637 ± 0.0071 |
| RecipeBERT | 0.7034 ± 0.0258 | 0.9349 ± 0.0061 | 0.9647 ± 0.0083 |
| CookBERT | 0.8152 ± 0.0276 | 0.9450 ± 0.0047 | 0.9661 ± 0.0075 |

FoodoBERT-v1 beats BERT-base at 300 and 800 sentences (about +0.03) and loses at 100. CookBERT leads at 100.

### 1.3 Cuisine classification (weak keyword labels, 3 seeds, 1000 eval recipes)
Source: `reports/phase1_significance.md`. Labels are not hand-verified, so these numbers measure fit to a heuristic.

| Model | accuracy | macro F1 |
|---|---|---|
| BERT-base | 0.8543 ± 0.0063 | 0.8422 ± 0.0070 |
| FoodoBERT-v1 | 0.8680 ± 0.0050 | 0.8562 ± 0.0047 |
| RecipeBERT | 0.8583 ± 0.0012 | 0.8451 ± 0.0029 |
| CookBERT | 0.8673 ± 0.0039 | 0.8564 ± 0.0069 |

Note: `reports/comparison_v2.md` and `reports/week10_model_comparison.md` print slightly different cuisine means (e.g. FoodoBERT-v1 0.8703 ± 0.0039). The cause is not documented in the reports. The paired tests below use the 3000 pooled predictions behind the table above.

| A − B | Δ accuracy [95% CI] | significant | McNemar p |
|---|---|---|---|
| BERT-base − FoodoBERT-v1 | -0.0137 [-0.0206, -0.0060] | yes | 0.000527 |
| BERT-base − RecipeBERT | -0.0040 [-0.0110, +0.0034] | no | 0.3193 |
| BERT-base − CookBERT | -0.0130 [-0.0207, -0.0050] | yes | 0.001631 |
| FoodoBERT-v1 − RecipeBERT | +0.0097 [+0.0030, +0.0157] | yes | 0.004226 |
| FoodoBERT-v1 − CookBERT | +0.0007 [-0.0063, +0.0073] | no | 0.9248 |
| RecipeBERT − CookBERT | -0.0090 [-0.0163, -0.0020] | yes | 0.01586 |

FoodoBERT-v1 and CookBERT tie. Both beat BERT-base.

### 1.4 Masked-language-model quality (single deterministic pass, 256 tokens, 2000 val docs)
Source: `reports/comparison_v2.md`. This protocol matches FoodoBERT-v1's structured text format. It is unfair to models trained on other formats.

| Model | eval loss | perplexity | top-1 acc |
|---|---|---|---|
| BERT-base | 5.8469 | 346.15 | 0.1749 |
| RecipeBERT | 2.6512 | 14.17 | 0.5277 |
| CookBERT | 2.8408 | 17.13 | 0.5036 |
| FoodoBERT-v1 | 0.8386 | 2.31 | 0.7992 |

Top-5 accuracy and multi-seed MLM were not computed (MLM has no seed loop, one pass per model).

### 1.5 Retrieval (zero-shot, frozen encoder, 2000 test recipes, MRR [95% CI])
Source: `reports/phase1_probes.md`, `reports/comparison_v2.md`. P@K, NDCG@K, keyword and TF-IDF baselines were not run (not in any report). R@1 and R@10 are in the source files.

| Model | title→instructions | ingredients→instructions | title→ingredients |
|---|---|---|---|
| BERT-base | 0.0180 [0.0144, 0.0220] | 0.0298 [0.0244, 0.0355] | 0.0465 [0.0391, 0.0542] |
| RecipeBERT | 0.0617 [0.0539, 0.0697] | 0.0969 [0.0863, 0.1075] | 0.1043 [0.0933, 0.1155] |
| CookBERT | 0.0355 [0.0302, 0.0413] | 0.1145 [0.1045, 0.1252] | 0.0635 [0.0549, 0.0721] |
| FoodoBERT-v1 | 0.1060 [0.0962, 0.1165] | 0.1043 [0.0943, 0.1146] | 0.1356 [0.1235, 0.1480] |

FoodoBERT-v1 is significantly above BERT-base on all three directions (paired Δ title→instructions +0.0880). It is above CookBERT on title→instructions (+0.0705) and below it on ingredients→instructions (-0.0103). Against RecipeBERT, ingredients→instructions is not significant (+0.0074 [-0.0032, +0.0177]). Retrieval is single-run (no seeds); uncertainty is bootstrap over recipes.

### 1.6 Probes (frozen encoder + logistic head, single run, 95% bootstrap CI)
Source: `reports/comparison_v2.md`.

| Model | step-order acc (chance 0.5) | grounding AUC | swap-detection AUC |
|---|---|---|---|
| BERT-base | 0.5980 [0.5848, 0.6128] | 0.7792 [0.7705, 0.7887] | 0.7457 [0.7233, 0.7647] |
| RecipeBERT | 0.6346 [0.6215, 0.6483] | 0.8442 [0.8360, 0.8524] | 0.8335 [0.8156, 0.8514] |
| CookBERT | 0.6313 [0.6180, 0.6450] | 0.8525 [0.8444, 0.8606] | 0.8422 [0.8242, 0.8572] |
| FoodoBERT-v1 | 0.6315 [0.6182, 0.6458] | 0.8432 [0.8346, 0.8514] | 0.8231 [0.8041, 0.8406] |

FoodoBERT-v1 is clearly above BERT-base and about level with RecipeBERT and CookBERT. Absolute AUCs are inflated by ingredient-name priors.

### 1.7 FoodBase NER (CookBERT's protocol, 10-fold, F1 %)
Source: `reports/phase1_cookbert_suite.md`. 999 of 1000 FoodBase recipes have a near-duplicate in RecipeNLG (Jaccard ≥ 0.5), so these numbers are contaminated.

| Scheme | CookBERT (published) | BERT-base | FoodoBERT-v1 |
|---|---|---|---|
| food-classification | 94.47 | 93.74 ± 0.61 | 94.12 ± 0.61 |
| foodon | 73.42 | 72.91 ± 2.31 | 75.55 ± 2.53 |
| hansard-parent | 85.83 | 85.70 ± 1.27 | 85.97 ± 1.33 |
| hansard-closest | 76.08 | 77.71 ± 1.71 | 79.12 ± 1.63 |
| snomedct | 71.87 | 71.12 ± 2.98 | 72.60 ± 2.66 |

### 1.8 Substitution
Source: `reports/week13_substitution_retrieval.md` (kg.nt only, 300 most frequent ingredients, top 10). Human judgment was not collected.

| Source | same-category before KG filter | diet preserved before filter | mean candidates after filter | queries with none |
|---|---|---|---|---|
| co-occurrence (PPMI+SVD) | 0.176 | 0.781 | 6.18 | 10 |
| FoodoBERT input embeddings | 0.586 | 0.907 | 8.94 | 0 |
| random same-category | 0.092 | | | |

After the filter both rates are 1.0 by construction, so they carry no information. The filter only enforces the KG's own labels. RotatE vectors were not used here (not copied to the Mac); the RotatE neighbor test in 3.4 gives same-category@10 0.321.

## 2. Phase-3 continuation arms (single seed 42 per arm)
Source: `reports/comparison_v2.md`, `reports/phase3_p0.md`, `reports/phase3_p1.md`. These are one training run each, so seed variance is unmeasured.

| Arm | MRR title→instr | few-shot NER @100 | grounding AUC | swap AUC |
|---|---|---|---|---|
| FoodoBERT-v1 + 10k MLM only (control) | 0.1387 | 0.7340 | 0.8692 | 0.8402 |
| FoodoBERT-v1 + MLM + contrastive | 0.6988 | 0.6800 | 0.8248 | 0.7777 |
| CookBERT + MLM + contrastive | 0.7022 | 0.7354 | 0.8232 | 0.7785 |
| bert-base + MLM + contrastive | 0.6689 | 0.7515 | 0.7907 | 0.6990 |
| FoodoBERT-v1 + MLM + grounding/swap (P2) | 0.0500 | 0.7212 | 0.9609 | 0.9802 |

Paired Δ, contrastive minus MLM-only control: MRR title→instr +0.5601 [+0.5421, +0.5790]; few-shot NER @100 -0.0540 [-0.0612, -0.0474]; grounding AUC -0.0444 [-0.0517, -0.0373]. Contrastive training raises retrieval a lot and costs few-shot NER and probe accuracy. FoodoBERT-v1 and CookBERT are tied after the same contrastive stage (title→instr -0.0034 [-0.0121, +0.0053]).

## 3. Ontology and KG evaluation
Sources: `reports/week11_ontology_report.md`, `reports/week12_kg_report.md`, `knowledge_graph/reasoner_agreement.json`, `reports/usda_link_audit.md`.

### 3.1 Ontology
| Check | Result |
|---|---|
| Competency questions | 37 of 37 pass (run on `kg.nt`) |
| SHACL validation (`ontology/shapes.ttl`) | clean on the KG, catches 4 of 4 injected errors |
| OOPS! pitfall scan | no "Important" pitfalls |
| FoodOn mappings (SSSOM) | 202 exact matches |
| Reasoner consistency (HermiT) | no false positives on 100 recipes |

### 3.2 Reasoner vs rule-based dietary labels (100 recipes)
| Class | agreement | reasoner false positives |
|---|---|---|
| VeganRecipe | 0.93 | 0 |
| VegetarianRecipe | 0.72 | 0 |
| GlutenFreeRecipe | 1.00 | 0 |

Agreement is below 1 because the rules label some recipes that HermiT does not infer (35 cases traced to `OtherFood` ingredients).

### 3.3 KG size and linking
- 20K-recipe KG: 3,385,055 triples, 27,027 distinct ingredients. The 3K-recipe `kg.nt` (530,045 triples) is the file used locally. `kg_20k.nt` was not loaded for this report.
- USDA linking: 226 of the top 500 ingredients linked (about 72% recipe-weighted coverage).
- USDA link precision: **38/50 = 0.76** (random audit, seed 42). By method: overlap 12/12, exact 21/30, alias 5/8. The audit was done by an AI agent, not a human. The main error is a generic ingredient linked to a specific variant. A human check and a kappa value are not available.
- Triple correctness by human evaluation: not run.

### 3.4 KG embeddings (link prediction)
Source: `experiments/kg_embeddings/results.json`. 312,670 triples, 24,157 entities, 5 relations; split 250,136 / 31,267 / 31,267. Two runs on the GPU server (40 epochs, then longer), single seed each.

| Model | Epochs | MRR | Hits@1 | Hits@3 | Hits@10 | Same-category@10 (random) |
|---|---|---|---|---|---|---|
| RotatE, first run | 40 | 0.034 | 0.009 | 0.026 | 0.079 | 0.118 (0.093) |
| ComplEx, first run | 40 | 0.0003 | 0.000 | 0.0001 | 0.0003 | 0.100 (0.093) |
| **RotatE, long run** | 300 | **0.173** | 0.110 | 0.189 | 0.305 | 0.321 (0.099) |
| **ComplEx, long run** (cross-entropy over all entities) | 150 | **0.088** | 0.047 | 0.090 | 0.172 | 0.223 (0.092) |

Long-run MRR per relation (RotatE / ComplEx / popularity baseline): containsIngredient 0.097 / 0.035 / 0.127; hasDietaryAttribute 0.489 / 0.314 / 0.906; recipeUsesProcess 0.188 / 0.098 / 0.271. Source: `experiments/kg_embeddings/{results,rotate_long,complex_long}.json`, `reports/week13_gpu_rerun.md`.

Reading: longer training raised RotatE from MRR 0.034 to 0.173 and made ComplEx learn (0.0003 to 0.088). The popularity baseline (always predict the most common answer) is still stronger on every relation, so link prediction stays a negative result. The vectors are useful for substitution: RotatE neighbors share the ingredient's food category 32% of the time versus 10% by chance. Both runs are single seeds.

## 4. End-to-end evaluation
Sources: `reports/week13_forward_pipeline.md`, `reports/week13_loop.md`.

### 4.1 Forward pipeline (NER → normalize → link → graph)
200 held-out recipes (seed 2024), not in the 20K KG sample. NER model: `foodobert_v1_ner_small` (gold micro F1 0.6114). Rerun with `foodobert_v1_ner` (0.6211) is not done.

| Metric | Value |
|---|---|
| Triples produced | 38,362 (191.8 per recipe) |
| Entities | 5,744 (INGREDIENT 2,586; PROCESS 1,989; UTENSIL 656; STATE 513) |
| Mean entity confidence | 0.7533 |
| KG link rate (ingredients in kg.nt vocabulary) | 92.6% |
| USDA link rate (ingredient mentions) | 78.7% |
| Process link rate | 91.2% |
| Agreement with parsed ingredient list, lines + instructions (P / R / F1) | 0.5232 / 0.4734 / 0.4971 |
| Agreement, ingredient lines only (P / R / F1) | 0.5958 / 0.4139 / 0.4885 |

The parsed list is rule-based output, not human gold, so these are agreement figures and not extraction accuracy. Triple correctness and query-answer accuracy on unseen recipes were not measured.

### 4.2 Neuro-symbolic loop (gold micro F1, 1000 gold sentences, one seed)
| Iteration | Constrained (repaired labels) | Plain self-training |
|---|---|---|
| 0 | 0.6114 | 0.6114 |
| 1 | 0.6262 | 0.6137 |
| 2 | 0.6341 | 0.6259 |

Gap constrained − plain: +0.012 (iter 1), +0.008 (iter 2). One seed, so no significance claim. Both arms gain from extra training data. In iteration 2, high-confidence rule violations are 4 for the constrained arm and 133 for plain self-training. SHACL on the forward graphs: 40 of 40 were non-conforming at first, all from a graph/shape mismatch. After fixing `forward.py` (adds IngredientSpecification nodes and type triples), 0 of 40 are non-conforming (`reports/week13_shacl_recheck.json`).

## 4b. GPU rerun (3 seeds, long embeddings)
See `reports/week13_gpu_rerun.md`: loop final gold F1 0.6435 ± 0.0043 (constrained) vs 0.6297 ± 0.0040 (plain), 3 seeds; RotatE MRR 0.173, ComplEx 0.088, both below the popularity baseline. These supersede the one-seed loop numbers and the 40-epoch embedding numbers above.

## 5. Not run in this step
- Retrieval baselines (keyword, TF-IDF) and P@K / NDCG@K.
- Human judgment for substitution; human triple-correctness sample with kappa.
- Honesty sections still not run: GLUE forgetting, CKA, Foodoscope OOD (`evaluation/ood_foodoscope/` is empty). Per-cuisine bias audit, calibration, stress tests and error taxonomy were done later: see `evaluation/honesty_checks.md`.
- Multi-seed training for the Phase-3 arms, the loop, and KG embeddings.
- Ablation status is in `evaluation/ablations/ablation_table.md`.
