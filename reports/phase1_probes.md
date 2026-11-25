# Phase 1 / E5 — Label-free probes (retrieval + step-order)

Models: `bert_base`, `foodobert_v1`, `recipebert`, `cookbert`

> **Note (brief):** the Mereddy PDF similarity benchmark is deliberately NOT run — its test set leaks 99.9% into training (research report §1.4). Cited, not reproduced.

> **Exposure caveat:** FoodoBERT saw 0 of these test recipes; CookBERT saw ~95% of RecipeNLG instructions and RecipeBERT up to ~27%. A FoodoBERT win on title directions despite that points to its structured training format, not exposure (report §5.1).

## Cross-view retrieval (zero-shot, frozen encoder)

Sampled 2000 test-partition recipes; 2000 bootstrap resamples, 95% CI.

### title->instructions

| Model | R@1 | R@10 | MRR [95% CI] |
| --- | --- | --- | --- |
| BERT-base (uncased, stock) | 0.0060 | 0.0320 | 0.0180 [0.0144, 0.0220] |
| FoodoBERT-v1 (ours, Week 8 DAPT) | 0.0500 | 0.2180 | 0.1060 [0.0962, 0.1165] |
| RecipeBERT (alexdseo, Recipe1M+) | 0.0260 | 0.1330 | 0.0617 [0.0539, 0.0697] |
| CookBERT (Strobelt, RecipeNLG) | 0.0130 | 0.0660 | 0.0355 [0.0302, 0.0413] |

Paired MRR differences:

| Model A − Model B | Δ MRR [95% CI] | significant |
| --- | --- | --- |
| BERT-base (uncased, stock) − FoodoBERT-v1 (ours, Week 8 DAPT) | -0.0880 [-0.0977, -0.0788] | **yes** |
| BERT-base (uncased, stock) − RecipeBERT (alexdseo, Recipe1M+) | -0.0437 [-0.0513, -0.0365] | **yes** |
| BERT-base (uncased, stock) − CookBERT (Strobelt, RecipeNLG) | -0.0175 [-0.0230, -0.0118] | **yes** |
| FoodoBERT-v1 (ours, Week 8 DAPT) − RecipeBERT (alexdseo, Recipe1M+) | +0.0443 [+0.0357, +0.0532] | **yes** |
| FoodoBERT-v1 (ours, Week 8 DAPT) − CookBERT (Strobelt, RecipeNLG) | +0.0705 [+0.0611, +0.0796] | **yes** |
| RecipeBERT (alexdseo, Recipe1M+) − CookBERT (Strobelt, RecipeNLG) | +0.0262 [+0.0189, +0.0336] | **yes** |

### ingredients->instructions

| Model | R@1 | R@10 | MRR [95% CI] |
| --- | --- | --- | --- |
| BERT-base (uncased, stock) | 0.0140 | 0.0500 | 0.0298 [0.0244, 0.0355] |
| FoodoBERT-v1 (ours, Week 8 DAPT) | 0.0515 | 0.2060 | 0.1043 [0.0943, 0.1146] |
| RecipeBERT (alexdseo, Recipe1M+) | 0.0540 | 0.1740 | 0.0969 [0.0863, 0.1075] |
| CookBERT (Strobelt, RecipeNLG) | 0.0520 | 0.2335 | 0.1145 [0.1045, 0.1252] |

Paired MRR differences:

| Model A − Model B | Δ MRR [95% CI] | significant |
| --- | --- | --- |
| BERT-base (uncased, stock) − FoodoBERT-v1 (ours, Week 8 DAPT) | -0.0745 [-0.0839, -0.0651] | **yes** |
| BERT-base (uncased, stock) − RecipeBERT (alexdseo, Recipe1M+) | -0.0671 [-0.0764, -0.0579] | **yes** |
| BERT-base (uncased, stock) − CookBERT (Strobelt, RecipeNLG) | -0.0848 [-0.0949, -0.0748] | **yes** |
| FoodoBERT-v1 (ours, Week 8 DAPT) − RecipeBERT (alexdseo, Recipe1M+) | +0.0074 [-0.0032, +0.0177] | no |
| FoodoBERT-v1 (ours, Week 8 DAPT) − CookBERT (Strobelt, RecipeNLG) | -0.0103 [-0.0192, -0.0014] | **yes** |
| RecipeBERT (alexdseo, Recipe1M+) − CookBERT (Strobelt, RecipeNLG) | -0.0177 [-0.0273, -0.0081] | **yes** |

### title->ingredients

| Model | R@1 | R@10 | MRR [95% CI] |
| --- | --- | --- | --- |
| BERT-base (uncased, stock) | 0.0255 | 0.0775 | 0.0465 [0.0391, 0.0542] |
| FoodoBERT-v1 (ours, Week 8 DAPT) | 0.0785 | 0.2400 | 0.1356 [0.1235, 0.1480] |
| RecipeBERT (alexdseo, Recipe1M+) | 0.0595 | 0.1900 | 0.1043 [0.0933, 0.1155] |
| CookBERT (Strobelt, RecipeNLG) | 0.0330 | 0.1100 | 0.0635 [0.0549, 0.0721] |

Paired MRR differences:

| Model A − Model B | Δ MRR [95% CI] | significant |
| --- | --- | --- |
| BERT-base (uncased, stock) − FoodoBERT-v1 (ours, Week 8 DAPT) | -0.0892 [-0.0994, -0.0788] | **yes** |
| BERT-base (uncased, stock) − RecipeBERT (alexdseo, Recipe1M+) | -0.0579 [-0.0672, -0.0483] | **yes** |
| BERT-base (uncased, stock) − CookBERT (Strobelt, RecipeNLG) | -0.0171 [-0.0250, -0.0088] | **yes** |
| FoodoBERT-v1 (ours, Week 8 DAPT) − RecipeBERT (alexdseo, Recipe1M+) | +0.0313 [+0.0229, +0.0398] | **yes** |
| FoodoBERT-v1 (ours, Week 8 DAPT) − CookBERT (Strobelt, RecipeNLG) | +0.0721 [+0.0622, +0.0821] | **yes** |
| RecipeBERT (alexdseo, Recipe1M+) − CookBERT (Strobelt, RecipeNLG) | +0.0408 [+0.0313, +0.0502] | **yes** |

## Step-order probe (frozen encoder + logistic head)

15904 consecutive step-pair examples (11090 train / 4814 test, recipe-disjoint). Chance = 0.5.

| Model | step-order accuracy [95% CI] |
| --- | --- |
| BERT-base (uncased, stock) | 0.5980 [0.5848, 0.6128] |
| FoodoBERT-v1 (ours, Week 8 DAPT) | 0.6315 [0.6182, 0.6458] |
| RecipeBERT (alexdseo, Recipe1M+) | 0.6346 [0.6215, 0.6483] |
| CookBERT (Strobelt, RecipeNLG) | 0.6313 [0.6180, 0.6450] |
