# Phase 3 / P2 — frozen-encoder grounding + replaced-ingredient probe

5463 grounding / 5318 swap examples from held-out test recipes; fresh logistic head per model on a recipe-disjoint split; ROC-AUC with 95% bootstrap CI.

| Model | grounding AUC [95% CI] | swap-detection AUC [95% CI] |
| --- | --- | --- |
| BERT-base (uncased, stock) | 0.7792 [0.7705, 0.7887] | 0.7457 [0.7233, 0.7647] |
| RecipeBERT (alexdseo, Recipe1M+) | 0.8442 [0.8360, 0.8524] | 0.8335 [0.8156, 0.8514] |
| CookBERT (Strobelt, RecipeNLG) | 0.8525 [0.8444, 0.8606] | 0.8422 [0.8242, 0.8572] |
| FoodoBERT-v1 (ours, Week 8 DAPT) | 0.8432 [0.8346, 0.8514] | 0.8231 [0.8041, 0.8406] |
| FoodoBERT-v1 + 25k MLM, Week-8 style (P0 control) | 0.8390 [0.8306, 0.8463] | 0.8240 [0.8078, 0.8423] |
| FoodoBERT-v1 + 25k MLM, hygiene (P0) | 0.8371 [0.8287, 0.8453] | 0.8316 [0.8144, 0.8480] |
| FoodoBERT-v1 + 10k MLM only (P1 control) | 0.8692 [0.8615, 0.8759] | 0.8402 [0.8221, 0.8574] |
| FoodoBERT-v1 + MLM + contrastive (P1) | 0.8248 [0.8157, 0.8332] | 0.7777 [0.7584, 0.7950] |
| CookBERT + MLM + contrastive (P1 baseline) | 0.8232 [0.8144, 0.8310] | 0.7785 [0.7585, 0.7995] |
| bert-base + MLM + contrastive (P1 baseline) | 0.7907 [0.7812, 0.8003] | 0.6990 [0.6777, 0.7215] |
| FoodoBERT-v1 + MLM + grounding/swap (P2) | 0.9609 [0.9572, 0.9642] | 0.9802 [0.9760, 0.9841] |