# Phase 1 / E1 — Significance of the FoodoBERT model comparison

Paired bootstrap: 2000 resamples, 95% percentile CI, seed 1. A difference is **significant** when its CI excludes 0. NER resampling unit = gold sentence; cuisine unit = eval recipe; seeds pooled.

## NER (gold test set, span-level F1)

Pooled sentence-instances: 3000.

### Per-model point estimates (mean±std over seeds)

| Model | micro F1 | macro F1 | INGREDIENT | PROCESS | STATE | UTENSIL |
| --- | --- | --- | --- | --- | --- | --- |
| BERT-base (uncased, stock) | 0.6169 ± 0.0008 | 0.5956 ± 0.0017 | 0.6335 ± 0.0016 | 0.5665 ± 0.0004 | 0.4224 ± 0.0066 | 0.7602 ± 0.0017 |
| FoodoBERT-v1 (ours, Week 8 DAPT) | 0.6121 ± 0.0006 | 0.5921 ± 0.0010 | 0.6222 ± 0.0017 | 0.5662 ± 0.0004 | 0.4178 ± 0.0058 | 0.7621 ± 0.0005 |
| RecipeBERT (alexdseo, Recipe1M+) | 0.6145 ± 0.0012 | 0.5946 ± 0.0025 | 0.6279 ± 0.0026 | 0.5658 ± 0.0003 | 0.4224 ± 0.0087 | 0.7623 ± 0.0013 |
| CookBERT (Strobelt, RecipeNLG) | 0.6153 ± 0.0007 | 0.5938 ± 0.0011 | 0.6307 ± 0.0017 | 0.5656 ± 0.0004 | 0.4178 ± 0.0058 | 0.7613 ± 0.0016 |

### Paired-bootstrap differences (micro F1)

| Model A − Model B | Δ micro F1 [95% CI] | significant |
| --- | --- | --- |
| BERT-base (uncased, stock) − FoodoBERT-v1 (ours, Week 8 DAPT) | +0.0049 [+0.0018, +0.0080] | **yes** |
| BERT-base (uncased, stock) − RecipeBERT (alexdseo, Recipe1M+) | +0.0024 [-0.0009, +0.0059] | no |
| BERT-base (uncased, stock) − CookBERT (Strobelt, RecipeNLG) | +0.0016 [-0.0015, +0.0047] | no |
| FoodoBERT-v1 (ours, Week 8 DAPT) − RecipeBERT (alexdseo, Recipe1M+) | -0.0025 [-0.0054, +0.0003] | no |
| FoodoBERT-v1 (ours, Week 8 DAPT) − CookBERT (Strobelt, RecipeNLG) | -0.0032 [-0.0062, -0.0006] | **yes** |
| RecipeBERT (alexdseo, Recipe1M+) − CookBERT (Strobelt, RecipeNLG) | -0.0008 [-0.0037, +0.0023] | no |

### Paired-bootstrap differences (per-entity F1)

| Model A − Model B | INGREDIENT | PROCESS | STATE | UTENSIL |
| --- | --- | --- | --- | --- |
| BERT-base (uncased, stock) − FoodoBERT-v1 (ours, Week 8 DAPT) | +0.0113* | +0.0003 | +0.0047 | -0.0019 |
| BERT-base (uncased, stock) − RecipeBERT (alexdseo, Recipe1M+) | +0.0057 | +0.0007 | +0.0000 | -0.0021 |
| BERT-base (uncased, stock) − CookBERT (Strobelt, RecipeNLG) | +0.0028 | +0.0009 | +0.0047 | -0.0011 |
| FoodoBERT-v1 (ours, Week 8 DAPT) − RecipeBERT (alexdseo, Recipe1M+) | -0.0056 | +0.0004 | -0.0047 | -0.0002 |
| FoodoBERT-v1 (ours, Week 8 DAPT) − CookBERT (Strobelt, RecipeNLG) | -0.0085* | +0.0006 | +0.0000 | +0.0008 |
| RecipeBERT (alexdseo, Recipe1M+) − CookBERT (Strobelt, RecipeNLG) | -0.0029 | +0.0002 | +0.0047 | +0.0010 |

`*` = CI excludes 0 (significant).

## Cuisine (weak-label eval split)

> Cuisine labels are WEAK (keyword-matched, never hand-verified). Every number below inherits that ceiling; a significant difference here is a difference in fitting the weak-label heuristic, not verified ground truth.

Pooled recipe-instances: 3000.

### Per-model point estimates (mean±std over seeds)

| Model | accuracy | macro F1 |
| --- | --- | --- |
| BERT-base (uncased, stock) | 0.8543 ± 0.0063 | 0.8422 ± 0.0070 |
| FoodoBERT-v1 (ours, Week 8 DAPT) | 0.8680 ± 0.0050 | 0.8562 ± 0.0047 |
| RecipeBERT (alexdseo, Recipe1M+) | 0.8583 ± 0.0012 | 0.8451 ± 0.0029 |
| CookBERT (Strobelt, RecipeNLG) | 0.8673 ± 0.0039 | 0.8564 ± 0.0069 |

### Paired-bootstrap differences + McNemar

| Model A − Model B | Δ accuracy [95% CI] | sig | Δ macro F1 [95% CI] | sig | McNemar p | discordant (A-only/B-only) |
| --- | --- | --- | --- | --- | --- | --- |
| BERT-base (uncased, stock) − FoodoBERT-v1 (ours, Week 8 DAPT) | -0.0137 [-0.0206, -0.0060] | **yes** | -0.0140 [-0.0271, -0.0022] | **yes** | 0.000527 | 47/88 |
| BERT-base (uncased, stock) − RecipeBERT (alexdseo, Recipe1M+) | -0.0040 [-0.0110, +0.0034] | no | -0.0028 [-0.0142, +0.0083] | no | 0.3193 | 55/67 |
| BERT-base (uncased, stock) − CookBERT (Strobelt, RecipeNLG) | -0.0130 [-0.0207, -0.0050] | **yes** | -0.0140 [-0.0266, -0.0019] | **yes** | 0.001631 | 54/93 |
| FoodoBERT-v1 (ours, Week 8 DAPT) − RecipeBERT (alexdseo, Recipe1M+) | +0.0097 [+0.0030, +0.0157] | **yes** | +0.0112 [+0.0018, +0.0214] | **yes** | 0.004226 | 63/34 |
| FoodoBERT-v1 (ours, Week 8 DAPT) − CookBERT (Strobelt, RecipeNLG) | +0.0007 [-0.0063, +0.0073] | no | +0.0000 [-0.0095, +0.0102] | no | 0.9248 | 57/55 |
| RecipeBERT (alexdseo, Recipe1M+) − CookBERT (Strobelt, RecipeNLG) | -0.0090 [-0.0163, -0.0020] | **yes** | -0.0112 [-0.0228, -0.0002] | **yes** | 0.01586 | 45/72 |
