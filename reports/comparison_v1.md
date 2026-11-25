# FoodoBERT model comparison v1 (statistical)

The single, honest, defensible comparison of the four models across every Phase-1 metric, each with mean±std over seeds and 95% paired-bootstrap CIs where available. This is **comparison v1**; Phase 3 extends it to v2 by adding the improved FoodoBERT.

Models: `BERT-base (uncased, stock)`, `FoodoBERT-v1 (ours, Week 8 DAPT)`, `RecipeBERT (alexdseo, Recipe1M+)`, `CookBERT (Strobelt, RecipeNLG)`

## Source runs

- `week10_model_comparison.json`: ✅ present
- `phase1_significance.json`: ✅ present
- `phase1_gold_kfold.json`: ✅ present
- `phase1_cookbert_suite.json`: ✅ present
- `phase1_probes.json`: ✅ present

## NER — gold test set (strict span F1)

Point estimates: mean±std over seeds (`week10`). Paired 95% CIs: `phase1_significance`.

| Model | micro F1 | macro F1 | INGREDIENT | PROCESS | STATE | UTENSIL | token acc |
| --- | --- | --- | --- | --- | --- | --- | --- |
| BERT-base (uncased, stock) | 0.6169 ± 0.0008 | 0.5956 ± 0.0017 | 0.6335 ± 0.0016 | 0.5665 ± 0.0004 | 0.4224 ± 0.0066 | 0.7602 ± 0.0017 | 0.8421 ± 0.0002 |
| FoodoBERT-v1 (ours, Week 8 DAPT) | 0.6121 ± 0.0006 | 0.5921 ± 0.0010 | 0.6222 ± 0.0017 | 0.5662 ± 0.0004 | 0.4178 ± 0.0058 | 0.7621 ± 0.0005 | 0.8403 ± 0.0004 |
| RecipeBERT (alexdseo, Recipe1M+) | 0.6145 ± 0.0012 | 0.5946 ± 0.0025 | 0.6279 ± 0.0026 | 0.5658 ± 0.0003 | 0.4224 ± 0.0087 | 0.7623 ± 0.0013 | 0.8411 ± 0.0005 |
| CookBERT (Strobelt, RecipeNLG) | 0.6153 ± 0.0007 | 0.5938 ± 0.0011 | 0.6307 ± 0.0017 | 0.5656 ± 0.0004 | 0.4178 ± 0.0058 | 0.7613 ± 0.0016 | 0.8409 ± 0.0001 |

### Paired micro-F1 differences (95% bootstrap CI)

| Model A − Model B | Δ micro F1 [95% CI] | significant |
| --- | --- | --- |
| BERT-base (uncased, stock) − FoodoBERT-v1 (ours, Week 8 DAPT) | +0.0049 [+0.0018, +0.0080] | **yes** |
| BERT-base (uncased, stock) − RecipeBERT (alexdseo, Recipe1M+) | +0.0024 [-0.0009, +0.0059] | no |
| BERT-base (uncased, stock) − CookBERT (Strobelt, RecipeNLG) | +0.0016 [-0.0015, +0.0047] | no |
| FoodoBERT-v1 (ours, Week 8 DAPT) − RecipeBERT (alexdseo, Recipe1M+) | -0.0025 [-0.0054, +0.0003] | no |
| FoodoBERT-v1 (ours, Week 8 DAPT) − CookBERT (Strobelt, RecipeNLG) | -0.0032 [-0.0062, -0.0006] | **yes** |
| RecipeBERT (alexdseo, Recipe1M+) − CookBERT (Strobelt, RecipeNLG) | -0.0008 [-0.0037, +0.0023] | no |

## Few-shot gold-NER learning curves (micro F1)

Mean±std of gold span micro-F1 over (folds × seeds) at each training size (grouped k-fold by recipe).

| Model | size 100 | size 300 | size 800 |
| --- | --- | --- | --- |
| BERT-base (uncased, stock) | 0.7722 ± 0.0319 | 0.9056 ± 0.0100 | 0.9362 ± 0.0096 |
| FoodoBERT-v1 (ours, Week 8 DAPT) | 0.7367 ± 0.0365 | 0.9358 ± 0.0081 | 0.9637 ± 0.0071 |
| RecipeBERT (alexdseo, Recipe1M+) | 0.7034 ± 0.0258 | 0.9349 ± 0.0061 | 0.9647 ± 0.0083 |
| CookBERT (Strobelt, RecipeNLG) | 0.8152 ± 0.0276 | 0.9450 ± 0.0047 | 0.9661 ± 0.0075 |

## FoodBase NER (CookBERT's exact protocol) — overall F1 %

F1 as a percentage (seqeval overall, mean±std over 10 folds). CookBERT's published F1 is the target; `bert_base` is the calibration row.

| Scheme | CookBERT (pub.) | BERT-base (uncased, stock) | FoodoBERT-v1 (ours, Week 8 DAPT) |
| --- | --- | --- | --- |
| food-classification | 94.47 | 93.7400 ± 0.6100 | 94.1200 ± 0.6100 |
| foodon | 73.42 | 72.9100 ± 2.3100 | 75.5500 ± 2.5300 |
| hansard-parent | 85.83 | 85.7000 ± 1.2700 | 85.9700 ± 1.3300 |
| hansard-closest | 76.08 | 77.7100 ± 1.7100 | 79.1200 ± 1.6300 |
| snomedct | 71.87 | 71.1200 ± 2.9800 | 72.6000 ± 2.6600 |

**Contamination:** 999/1000 FoodBase recipes have a RecipeNLG near-dup at Jaccard ≥ 0.5.

## Cross-view retrieval (zero-shot, frozen encoder)

### title->instructions

| Model | R@1 | R@10 | MRR [95% CI] |
| --- | --- | --- | --- |
| BERT-base (uncased, stock) | 0.0060 | 0.0320 | 0.0180 [0.0144, 0.0220] |
| FoodoBERT-v1 (ours, Week 8 DAPT) | 0.0500 | 0.2180 | 0.1060 [0.0962, 0.1165] |
| RecipeBERT (alexdseo, Recipe1M+) | 0.0260 | 0.1330 | 0.0617 [0.0539, 0.0697] |
| CookBERT (Strobelt, RecipeNLG) | 0.0130 | 0.0660 | 0.0355 [0.0302, 0.0413] |

Paired MRR differences: BERT-base (uncased, stock)−FoodoBERT-v1 (ours, Week 8 DAPT) -0.0880 [-0.0977, -0.0788]*; BERT-base (uncased, stock)−RecipeBERT (alexdseo, Recipe1M+) -0.0437 [-0.0513, -0.0365]*; BERT-base (uncased, stock)−CookBERT (Strobelt, RecipeNLG) -0.0175 [-0.0230, -0.0118]*; FoodoBERT-v1 (ours, Week 8 DAPT)−RecipeBERT (alexdseo, Recipe1M+) +0.0443 [+0.0357, +0.0532]*; FoodoBERT-v1 (ours, Week 8 DAPT)−CookBERT (Strobelt, RecipeNLG) +0.0705 [+0.0611, +0.0796]*; RecipeBERT (alexdseo, Recipe1M+)−CookBERT (Strobelt, RecipeNLG) +0.0262 [+0.0189, +0.0336]*

### ingredients->instructions

| Model | R@1 | R@10 | MRR [95% CI] |
| --- | --- | --- | --- |
| BERT-base (uncased, stock) | 0.0140 | 0.0500 | 0.0298 [0.0244, 0.0355] |
| FoodoBERT-v1 (ours, Week 8 DAPT) | 0.0515 | 0.2060 | 0.1043 [0.0943, 0.1146] |
| RecipeBERT (alexdseo, Recipe1M+) | 0.0540 | 0.1740 | 0.0969 [0.0863, 0.1075] |
| CookBERT (Strobelt, RecipeNLG) | 0.0520 | 0.2335 | 0.1145 [0.1045, 0.1252] |

Paired MRR differences: BERT-base (uncased, stock)−FoodoBERT-v1 (ours, Week 8 DAPT) -0.0745 [-0.0839, -0.0651]*; BERT-base (uncased, stock)−RecipeBERT (alexdseo, Recipe1M+) -0.0671 [-0.0764, -0.0579]*; BERT-base (uncased, stock)−CookBERT (Strobelt, RecipeNLG) -0.0848 [-0.0949, -0.0748]*; FoodoBERT-v1 (ours, Week 8 DAPT)−RecipeBERT (alexdseo, Recipe1M+) +0.0074 [-0.0032, +0.0177]; FoodoBERT-v1 (ours, Week 8 DAPT)−CookBERT (Strobelt, RecipeNLG) -0.0103 [-0.0192, -0.0014]*; RecipeBERT (alexdseo, Recipe1M+)−CookBERT (Strobelt, RecipeNLG) -0.0177 [-0.0273, -0.0081]*

### title->ingredients

| Model | R@1 | R@10 | MRR [95% CI] |
| --- | --- | --- | --- |
| BERT-base (uncased, stock) | 0.0255 | 0.0775 | 0.0465 [0.0391, 0.0542] |
| FoodoBERT-v1 (ours, Week 8 DAPT) | 0.0785 | 0.2400 | 0.1356 [0.1235, 0.1480] |
| RecipeBERT (alexdseo, Recipe1M+) | 0.0595 | 0.1900 | 0.1043 [0.0933, 0.1155] |
| CookBERT (Strobelt, RecipeNLG) | 0.0330 | 0.1100 | 0.0635 [0.0549, 0.0721] |

Paired MRR differences: BERT-base (uncased, stock)−FoodoBERT-v1 (ours, Week 8 DAPT) -0.0892 [-0.0994, -0.0788]*; BERT-base (uncased, stock)−RecipeBERT (alexdseo, Recipe1M+) -0.0579 [-0.0672, -0.0483]*; BERT-base (uncased, stock)−CookBERT (Strobelt, RecipeNLG) -0.0171 [-0.0250, -0.0088]*; FoodoBERT-v1 (ours, Week 8 DAPT)−RecipeBERT (alexdseo, Recipe1M+) +0.0313 [+0.0229, +0.0398]*; FoodoBERT-v1 (ours, Week 8 DAPT)−CookBERT (Strobelt, RecipeNLG) +0.0721 [+0.0622, +0.0821]*; RecipeBERT (alexdseo, Recipe1M+)−CookBERT (Strobelt, RecipeNLG) +0.0408 [+0.0313, +0.0502]*

`*` = 95% CI excludes 0.

## Step-order probe (frozen encoder + logistic head)

15904 step-pair examples; chance = 0.5.

| Model | step-order accuracy [95% CI] |
| --- | --- |
| BERT-base (uncased, stock) | 0.5980 [0.5848, 0.6128] |
| FoodoBERT-v1 (ours, Week 8 DAPT) | 0.6315 [0.6182, 0.6458] |
| RecipeBERT (alexdseo, Recipe1M+) | 0.6346 [0.6215, 0.6483] |
| CookBERT (Strobelt, RecipeNLG) | 0.6313 [0.6180, 0.6450] |

## MLM perplexity / accuracy (no fine-tuning)

Single deterministic pass per model at a common 256-token window (a fair CROSS-MODEL window, not any one model's own best — FoodoBERT-v1 trained at 512).

| Model | eval_loss | perplexity | top-1 accuracy |
| --- | --- | --- | --- |
| BERT-base (uncased, stock) | 5.8469 | 346.1502 | 0.1749 |
| FoodoBERT-v1 (ours, Week 8 DAPT) | 0.8386 | 2.3132 | 0.7992 |
| RecipeBERT (alexdseo, Recipe1M+) | 2.6512 | 14.1708 | 0.5277 |
| CookBERT (Strobelt, RecipeNLG) | 2.8408 | 17.1297 | 0.5036 |

## Cuisine classification (WEAK labels)

> Cuisine labels are keyword-matched, never hand-verified — a significant difference here is a difference in fitting the weak-label heuristic, not verified ground truth.

| Model | accuracy | macro F1 |
| --- | --- | --- |
| BERT-base (uncased, stock) | 0.8547 ± 0.0033 | 0.8456 ± 0.0027 |
| FoodoBERT-v1 (ours, Week 8 DAPT) | 0.8703 ± 0.0039 | 0.8595 ± 0.0032 |
| RecipeBERT (alexdseo, Recipe1M+) | 0.8613 ± 0.0017 | 0.8471 ± 0.0007 |
| CookBERT (Strobelt, RecipeNLG) | 0.8680 ± 0.0016 | 0.8552 ± 0.0025 |

### Paired accuracy differences + McNemar

| Model A − Model B | Δ accuracy [95% CI] | sig | McNemar p |
| --- | --- | --- | --- |
| BERT-base (uncased, stock) − FoodoBERT-v1 (ours, Week 8 DAPT) | -0.0137 [-0.0206, -0.0060] | **yes** | 0.000527 |
| BERT-base (uncased, stock) − RecipeBERT (alexdseo, Recipe1M+) | -0.0040 [-0.0110, +0.0034] | no | 0.3193 |
| BERT-base (uncased, stock) − CookBERT (Strobelt, RecipeNLG) | -0.0130 [-0.0207, -0.0050] | **yes** | 0.001631 |
| FoodoBERT-v1 (ours, Week 8 DAPT) − RecipeBERT (alexdseo, Recipe1M+) | +0.0097 [+0.0030, +0.0157] | **yes** | 0.004226 |
| FoodoBERT-v1 (ours, Week 8 DAPT) − CookBERT (Strobelt, RecipeNLG) | +0.0007 [-0.0063, +0.0073] | no | 0.9248 |
| RecipeBERT (alexdseo, Recipe1M+) − CookBERT (Strobelt, RecipeNLG) | -0.0090 [-0.0163, -0.0020] | **yes** | 0.01586 |

## Caveats (carried from the source runs)

- **Cuisine labels are weak**, never hand-verified.
- **FoodBase/retrieval exposure**: CookBERT and RecipeBERT likely saw much of this text as unlabelled pretraining data; FoodoBERT saw 0 retrieval test recipes. Interpret external-model wins/losses with that in mind.
- **MLM eval is at a common 256-token window**, not any model's own best.
- **FoodBase recipes may overlap RecipeNLG** (Allrecipes); see the near-dup check.
- The **Mereddy similarity benchmark is intentionally excluded** (its test set leaks 99.9% into training).
