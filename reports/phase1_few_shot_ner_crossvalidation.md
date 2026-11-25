# Phase 1 / E2 — Few-shot gold-NER learning curves

Models: `bert_base`, `foodobert_v1`, `recipebert`, `cookbert`

> **COMPLETE.** Every feasible (model, size, fold, seed) ran. Per-test-sentence predictions saved under `experiments/gold_kfold/` for Phase-2 significance.

## Protocol

- Grouped 5-fold CV over the 1000-sentence gold set (997 recipes), grouped by `recipe_id` (no recipe split across folds).
- Training sizes: [100, 300, 800]; seeds: [42, 43]; fold_seed 42.
- Fine-tune: 10 epochs, lr 3e-05, batch 16, max_length 128 (identical across all 4 models — only the model/tokenizer differs).
- Metric: strict span-level F1 on the held-out fold (micro over the 4 silver labels; CUISINE has 0 gold spans).

## Fold feasibility (per size)

| Training size | Feasible folds | Runs/model (× seeds) |
| --- | --- | --- |
| 100 | 5/5 | 10 |
| 300 | 5/5 | 10 |
| 800 | 3/5 ⚠ some folds too small | 6 |

Per-fold train-pool sizes: fold 0=799, fold 1=799, fold 2=801, fold 3=800, fold 4=801
 (test sizes: 201, 201, 199, 200, 199).

**Total feasible runs per model: 26** (× 4 models = 104).

## Learning curves — micro F1 (mean±std over folds × seeds)

| Model | size 100 | size 300 | size 800 |
| --- | --- | --- | --- |
| BERT-base (uncased, stock) | 0.7722 ± 0.0319 | 0.9056 ± 0.0100 | 0.9362 ± 0.0096 |
| FoodoBERT-v1 (ours, Week 8 DAPT) | 0.7367 ± 0.0365 | 0.9358 ± 0.0081 | 0.9637 ± 0.0071 |
| RecipeBERT (alexdseo, Recipe1M+) | 0.7034 ± 0.0258 | 0.9349 ± 0.0061 | 0.9647 ± 0.0083 |
| CookBERT (Strobelt, RecipeNLG) | 0.8152 ± 0.0276 | 0.9450 ± 0.0047 | 0.9661 ± 0.0075 |

### INGREDIENT F1 (mean±std)

| Model | size 100 | size 300 | size 800 |
| --- | --- | --- | --- |
| BERT-base (uncased, stock) | 0.7665 ± 0.0621 | 0.9200 ± 0.0131 | 0.9416 ± 0.0130 |
| FoodoBERT-v1 (ours, Week 8 DAPT) | 0.7127 ± 0.0564 | 0.9494 ± 0.0077 | 0.9738 ± 0.0113 |
| RecipeBERT (alexdseo, Recipe1M+) | 0.6590 ± 0.0386 | 0.9530 ± 0.0083 | 0.9738 ± 0.0137 |
| CookBERT (Strobelt, RecipeNLG) | 0.8276 ± 0.0399 | 0.9533 ± 0.0046 | 0.9698 ± 0.0068 |

### PROCESS F1 (mean±std)

| Model | size 100 | size 300 | size 800 |
| --- | --- | --- | --- |
| BERT-base (uncased, stock) | 0.8999 ± 0.0149 | 0.9397 ± 0.0080 | 0.9596 ± 0.0038 |
| FoodoBERT-v1 (ours, Week 8 DAPT) | 0.8893 ± 0.0186 | 0.9595 ± 0.0071 | 0.9738 ± 0.0043 |
| RecipeBERT (alexdseo, Recipe1M+) | 0.8963 ± 0.0193 | 0.9547 ± 0.0086 | 0.9764 ± 0.0056 |
| CookBERT (Strobelt, RecipeNLG) | 0.9305 ± 0.0189 | 0.9642 ± 0.0074 | 0.9762 ± 0.0069 |

### STATE F1 (mean±std)

| Model | size 100 | size 300 | size 800 |
| --- | --- | --- | --- |
| BERT-base (uncased, stock) | 0.0083 ± 0.0250 | 0.5296 ± 0.0863 | 0.7348 ± 0.0343 |
| FoodoBERT-v1 (ours, Week 8 DAPT) | 0.0077 ± 0.0231 | 0.6568 ± 0.0826 | 0.8148 ± 0.0517 |
| RecipeBERT (alexdseo, Recipe1M+) | 0.0000 ± 0.0000 | 0.6104 ± 0.0975 | 0.7922 ± 0.0132 |
| CookBERT (Strobelt, RecipeNLG) | 0.0000 ± 0.0000 | 0.6724 ± 0.0832 | 0.8505 ± 0.0454 |

### UTENSIL F1 (mean±std)

| Model | size 100 | size 300 | size 800 |
| --- | --- | --- | --- |
| BERT-base (uncased, stock) | 0.5792 ± 0.0448 | 0.8731 ± 0.0367 | 0.9144 ± 0.0374 |
| FoodoBERT-v1 (ours, Week 8 DAPT) | 0.5421 ± 0.0454 | 0.9063 ± 0.0316 | 0.9465 ± 0.0225 |
| RecipeBERT (alexdseo, Recipe1M+) | 0.4344 ± 0.1282 | 0.9033 ± 0.0363 | 0.9533 ± 0.0281 |
| CookBERT (Strobelt, RecipeNLG) | 0.5975 ± 0.0748 | 0.9394 ± 0.0226 | 0.9613 ± 0.0301 |

## Per-run appendix

| Model | size | fold | seed | micro F1 | macro F1 | token acc | wall (s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| BERT-base (uncased, stock) | 100 | 0 | 42 | 0.8086 | 0.5841 | 0.9256 | 7.3 |
| BERT-base (uncased, stock) | 100 | 0 | 43 | 0.7590 | 0.5634 | 0.9207 | 4.7 |
| BERT-base (uncased, stock) | 300 | 0 | 42 | 0.9082 | 0.8326 | 0.9651 | 8.8 |
| BERT-base (uncased, stock) | 300 | 0 | 43 | 0.9188 | 0.8435 | 0.9692 | 7.5 |
| BERT-base (uncased, stock) | 100 | 1 | 42 | 0.7962 | 0.5884 | 0.9312 | 5.1 |
| BERT-base (uncased, stock) | 100 | 1 | 43 | 0.7547 | 0.5614 | 0.9257 | 5.1 |
| BERT-base (uncased, stock) | 300 | 1 | 42 | 0.9133 | 0.8270 | 0.9681 | 8.4 |
| BERT-base (uncased, stock) | 300 | 1 | 43 | 0.8994 | 0.8142 | 0.9580 | 8.5 |
| BERT-base (uncased, stock) | 100 | 2 | 42 | 0.6956 | 0.5114 | 0.8872 | 5.0 |
| BERT-base (uncased, stock) | 100 | 2 | 43 | 0.7658 | 0.5519 | 0.9210 | 4.7 |
| BERT-base (uncased, stock) | 300 | 2 | 42 | 0.9174 | 0.8315 | 0.9636 | 8.5 |
| BERT-base (uncased, stock) | 300 | 2 | 43 | 0.9129 | 0.7933 | 0.9640 | 8.0 |
| BERT-base (uncased, stock) | 800 | 2 | 42 | 0.9506 | 0.9016 | 0.9782 | 17.2 |
| BERT-base (uncased, stock) | 800 | 2 | 43 | 0.9473 | 0.8890 | 0.9765 | 17.2 |
| BERT-base (uncased, stock) | 100 | 3 | 42 | 0.8074 | 0.5793 | 0.9239 | 5.1 |
| BERT-base (uncased, stock) | 100 | 3 | 43 | 0.7684 | 0.5498 | 0.9211 | 4.8 |
| BERT-base (uncased, stock) | 300 | 3 | 42 | 0.8998 | 0.8339 | 0.9576 | 8.5 |
| BERT-base (uncased, stock) | 300 | 3 | 43 | 0.9057 | 0.8204 | 0.9585 | 8.5 |
| BERT-base (uncased, stock) | 800 | 3 | 42 | 0.9242 | 0.8697 | 0.9659 | 15.9 |
| BERT-base (uncased, stock) | 800 | 3 | 43 | 0.9285 | 0.8810 | 0.9659 | 17.2 |
| BERT-base (uncased, stock) | 100 | 4 | 42 | 0.7971 | 0.5918 | 0.9321 | 4.8 |
| BERT-base (uncased, stock) | 100 | 4 | 43 | 0.7687 | 0.5531 | 0.9256 | 4.9 |
| BERT-base (uncased, stock) | 300 | 4 | 42 | 0.8871 | 0.7944 | 0.9608 | 8.1 |
| BERT-base (uncased, stock) | 300 | 4 | 43 | 0.8936 | 0.7656 | 0.9643 | 8.1 |
| BERT-base (uncased, stock) | 800 | 4 | 42 | 0.9325 | 0.8850 | 0.9748 | 17.2 |
| BERT-base (uncased, stock) | 800 | 4 | 43 | 0.9343 | 0.8995 | 0.9761 | 17.3 |
| FoodoBERT-v1 (ours, Week 8 DAPT) | 100 | 0 | 42 | 0.7899 | 0.5680 | 0.9326 | 3.2 |
| FoodoBERT-v1 (ours, Week 8 DAPT) | 100 | 0 | 43 | 0.7356 | 0.5484 | 0.9199 | 3.0 |
| FoodoBERT-v1 (ours, Week 8 DAPT) | 300 | 0 | 42 | 0.9445 | 0.8813 | 0.9770 | 6.5 |
| FoodoBERT-v1 (ours, Week 8 DAPT) | 300 | 0 | 43 | 0.9375 | 0.8698 | 0.9762 | 6.5 |
| FoodoBERT-v1 (ours, Week 8 DAPT) | 100 | 1 | 42 | 0.7448 | 0.5468 | 0.9250 | 2.8 |
| FoodoBERT-v1 (ours, Week 8 DAPT) | 100 | 1 | 43 | 0.6945 | 0.5225 | 0.9176 | 3.2 |
| FoodoBERT-v1 (ours, Week 8 DAPT) | 300 | 1 | 42 | 0.9198 | 0.8328 | 0.9728 | 6.4 |
| FoodoBERT-v1 (ours, Week 8 DAPT) | 300 | 1 | 43 | 0.9227 | 0.8280 | 0.9728 | 5.6 |
| FoodoBERT-v1 (ours, Week 8 DAPT) | 100 | 2 | 42 | 0.7067 | 0.5241 | 0.9076 | 2.8 |
| FoodoBERT-v1 (ours, Week 8 DAPT) | 100 | 2 | 43 | 0.6986 | 0.5088 | 0.9076 | 2.7 |
| FoodoBERT-v1 (ours, Week 8 DAPT) | 300 | 2 | 42 | 0.9390 | 0.8888 | 0.9778 | 5.9 |
| FoodoBERT-v1 (ours, Week 8 DAPT) | 300 | 2 | 43 | 0.9377 | 0.8662 | 0.9774 | 5.8 |
| FoodoBERT-v1 (ours, Week 8 DAPT) | 800 | 2 | 42 | 0.9739 | 0.9424 | 0.9907 | 15.4 |
| FoodoBERT-v1 (ours, Week 8 DAPT) | 800 | 2 | 43 | 0.9705 | 0.9431 | 0.9880 | 15.4 |
| FoodoBERT-v1 (ours, Week 8 DAPT) | 100 | 3 | 42 | 0.7555 | 0.5398 | 0.9231 | 3.2 |
| FoodoBERT-v1 (ours, Week 8 DAPT) | 100 | 3 | 43 | 0.7000 | 0.5157 | 0.9108 | 3.2 |
| FoodoBERT-v1 (ours, Week 8 DAPT) | 300 | 3 | 42 | 0.9366 | 0.8948 | 0.9725 | 6.5 |
| FoodoBERT-v1 (ours, Week 8 DAPT) | 300 | 3 | 43 | 0.9334 | 0.8684 | 0.9692 | 6.0 |
| FoodoBERT-v1 (ours, Week 8 DAPT) | 800 | 3 | 42 | 0.9560 | 0.9100 | 0.9807 | 15.2 |
| FoodoBERT-v1 (ours, Week 8 DAPT) | 800 | 3 | 43 | 0.9554 | 0.8946 | 0.9807 | 15.2 |
| FoodoBERT-v1 (ours, Week 8 DAPT) | 100 | 4 | 42 | 0.8047 | 0.5801 | 0.9404 | 2.8 |
| FoodoBERT-v1 (ours, Week 8 DAPT) | 100 | 4 | 43 | 0.7370 | 0.5252 | 0.9186 | 2.9 |
| FoodoBERT-v1 (ours, Week 8 DAPT) | 300 | 4 | 42 | 0.9407 | 0.8585 | 0.9752 | 5.8 |
| FoodoBERT-v1 (ours, Week 8 DAPT) | 300 | 4 | 43 | 0.9460 | 0.8911 | 0.9778 | 6.4 |
| FoodoBERT-v1 (ours, Week 8 DAPT) | 800 | 4 | 42 | 0.9664 | 0.9384 | 0.9861 | 13.9 |
| FoodoBERT-v1 (ours, Week 8 DAPT) | 800 | 4 | 43 | 0.9599 | 0.9348 | 0.9848 | 15.4 |
| RecipeBERT (alexdseo, Recipe1M+) | 100 | 0 | 42 | 0.7482 | 0.5120 | 0.9137 | 4.2 |
| RecipeBERT (alexdseo, Recipe1M+) | 100 | 0 | 43 | 0.7154 | 0.5144 | 0.9133 | 4.2 |
| RecipeBERT (alexdseo, Recipe1M+) | 300 | 0 | 42 | 0.9318 | 0.8823 | 0.9712 | 7.7 |
| RecipeBERT (alexdseo, Recipe1M+) | 300 | 0 | 43 | 0.9414 | 0.8830 | 0.9762 | 7.6 |
| RecipeBERT (alexdseo, Recipe1M+) | 100 | 1 | 42 | 0.6773 | 0.4931 | 0.9110 | 4.1 |
| RecipeBERT (alexdseo, Recipe1M+) | 100 | 1 | 43 | 0.6902 | 0.5114 | 0.9125 | 4.2 |
| RecipeBERT (alexdseo, Recipe1M+) | 300 | 1 | 42 | 0.9390 | 0.8359 | 0.9786 | 7.1 |
| RecipeBERT (alexdseo, Recipe1M+) | 300 | 1 | 43 | 0.9282 | 0.8448 | 0.9732 | 7.1 |
| RecipeBERT (alexdseo, Recipe1M+) | 100 | 2 | 42 | 0.6650 | 0.3952 | 0.8854 | 4.1 |
| RecipeBERT (alexdseo, Recipe1M+) | 100 | 2 | 43 | 0.6950 | 0.4985 | 0.9045 | 4.0 |
| RecipeBERT (alexdseo, Recipe1M+) | 300 | 2 | 42 | 0.9332 | 0.8530 | 0.9742 | 7.5 |
| RecipeBERT (alexdseo, Recipe1M+) | 300 | 2 | 43 | 0.9431 | 0.8272 | 0.9782 | 7.2 |
| RecipeBERT (alexdseo, Recipe1M+) | 800 | 2 | 42 | 0.9766 | 0.9370 | 0.9907 | 16.3 |
| RecipeBERT (alexdseo, Recipe1M+) | 800 | 2 | 43 | 0.9758 | 0.9363 | 0.9889 | 15.2 |
| RecipeBERT (alexdseo, Recipe1M+) | 100 | 3 | 42 | 0.6906 | 0.4996 | 0.8984 | 4.3 |
| RecipeBERT (alexdseo, Recipe1M+) | 100 | 3 | 43 | 0.6876 | 0.4991 | 0.9017 | 4.1 |
| RecipeBERT (alexdseo, Recipe1M+) | 300 | 3 | 42 | 0.9262 | 0.8555 | 0.9688 | 7.2 |
| RecipeBERT (alexdseo, Recipe1M+) | 300 | 3 | 43 | 0.9431 | 0.8872 | 0.9749 | 7.6 |
| RecipeBERT (alexdseo, Recipe1M+) | 800 | 3 | 42 | 0.9562 | 0.9129 | 0.9819 | 15.1 |
| RecipeBERT (alexdseo, Recipe1M+) | 800 | 3 | 43 | 0.9593 | 0.9103 | 0.9831 | 16.2 |
| RecipeBERT (alexdseo, Recipe1M+) | 100 | 4 | 42 | 0.7367 | 0.5326 | 0.9221 | 4.1 |
| RecipeBERT (alexdseo, Recipe1M+) | 100 | 4 | 43 | 0.7276 | 0.5182 | 0.9130 | 4.0 |
| RecipeBERT (alexdseo, Recipe1M+) | 300 | 4 | 42 | 0.9357 | 0.8615 | 0.9752 | 7.0 |
| RecipeBERT (alexdseo, Recipe1M+) | 300 | 4 | 43 | 0.9278 | 0.8232 | 0.9726 | 7.6 |
| RecipeBERT (alexdseo, Recipe1M+) | 800 | 4 | 42 | 0.9615 | 0.9293 | 0.9848 | 15.2 |
| RecipeBERT (alexdseo, Recipe1M+) | 800 | 4 | 43 | 0.9589 | 0.9179 | 0.9839 | 16.2 |
| CookBERT (Strobelt, RecipeNLG) | 100 | 0 | 42 | 0.8295 | 0.5950 | 0.9392 | 3.1 |
| CookBERT (Strobelt, RecipeNLG) | 100 | 0 | 43 | 0.8128 | 0.5972 | 0.9388 | 3.0 |
| CookBERT (Strobelt, RecipeNLG) | 300 | 0 | 42 | 0.9443 | 0.8891 | 0.9778 | 6.7 |
| CookBERT (Strobelt, RecipeNLG) | 300 | 0 | 43 | 0.9459 | 0.8879 | 0.9786 | 6.5 |
| CookBERT (Strobelt, RecipeNLG) | 100 | 1 | 42 | 0.8525 | 0.6278 | 0.9506 | 2.9 |
| CookBERT (Strobelt, RecipeNLG) | 100 | 1 | 43 | 0.8118 | 0.5982 | 0.9479 | 3.2 |
| CookBERT (Strobelt, RecipeNLG) | 300 | 1 | 42 | 0.9404 | 0.8581 | 0.9794 | 6.7 |
| CookBERT (Strobelt, RecipeNLG) | 300 | 1 | 43 | 0.9473 | 0.8740 | 0.9778 | 6.2 |
| CookBERT (Strobelt, RecipeNLG) | 100 | 2 | 42 | 0.7624 | 0.5302 | 0.9143 | 3.3 |
| CookBERT (Strobelt, RecipeNLG) | 100 | 2 | 43 | 0.8127 | 0.5946 | 0.9347 | 3.2 |
| CookBERT (Strobelt, RecipeNLG) | 300 | 2 | 42 | 0.9361 | 0.8713 | 0.9765 | 6.7 |
| CookBERT (Strobelt, RecipeNLG) | 300 | 2 | 43 | 0.9505 | 0.8719 | 0.9818 | 6.6 |
| CookBERT (Strobelt, RecipeNLG) | 800 | 2 | 42 | 0.9699 | 0.9499 | 0.9898 | 15.4 |
| CookBERT (Strobelt, RecipeNLG) | 800 | 2 | 43 | 0.9739 | 0.9416 | 0.9898 | 14.3 |
| CookBERT (Strobelt, RecipeNLG) | 100 | 3 | 42 | 0.8233 | 0.5839 | 0.9359 | 3.3 |
| CookBERT (Strobelt, RecipeNLG) | 100 | 3 | 43 | 0.8310 | 0.5877 | 0.9416 | 3.2 |
| CookBERT (Strobelt, RecipeNLG) | 300 | 3 | 42 | 0.9507 | 0.9217 | 0.9786 | 6.7 |
| CookBERT (Strobelt, RecipeNLG) | 300 | 3 | 43 | 0.9485 | 0.8927 | 0.9753 | 6.7 |
| CookBERT (Strobelt, RecipeNLG) | 800 | 3 | 42 | 0.9569 | 0.9170 | 0.9831 | 15.3 |
| CookBERT (Strobelt, RecipeNLG) | 800 | 3 | 43 | 0.9570 | 0.9173 | 0.9819 | 14.2 |
| CookBERT (Strobelt, RecipeNLG) | 100 | 4 | 42 | 0.8457 | 0.6215 | 0.9526 | 3.1 |
| CookBERT (Strobelt, RecipeNLG) | 100 | 4 | 43 | 0.7706 | 0.5526 | 0.9282 | 3.1 |
| CookBERT (Strobelt, RecipeNLG) | 300 | 4 | 42 | 0.9474 | 0.9018 | 0.9778 | 6.7 |
| CookBERT (Strobelt, RecipeNLG) | 300 | 4 | 43 | 0.9393 | 0.8548 | 0.9774 | 6.2 |
| CookBERT (Strobelt, RecipeNLG) | 800 | 4 | 42 | 0.9756 | 0.9650 | 0.9896 | 15.4 |
| CookBERT (Strobelt, RecipeNLG) | 800 | 4 | 43 | 0.9635 | 0.9459 | 0.9861 | 14.3 |
