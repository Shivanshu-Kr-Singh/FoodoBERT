# Phase 1 / E2 — Few-shot gold-NER learning curves

Models: `foodobert_p0_control`, `foodobert_p0_hygiene`, `foodobert_p1_mlm_control`, `foodobert_p1_contrastive`, `cookbert_p1_contrastive`, `bertbase_p1_contrastive`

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

**Total feasible runs per model: 26** (× 6 models = 156).

## Learning curves — micro F1 (mean±std over folds × seeds)

| Model | size 100 | size 300 | size 800 |
| --- | --- | --- | --- |
| FoodoBERT-v1 + 25k MLM, Week-8 style (P0 control) | 0.7248 ± 0.0416 | 0.9341 ± 0.0070 | 0.9624 ± 0.0086 |
| FoodoBERT-v1 + 25k MLM, hygiene (P0) | 0.7244 ± 0.0391 | 0.9342 ± 0.0039 | 0.9637 ± 0.0105 |
| FoodoBERT-v1 + 10k MLM only (P1 control) | 0.7340 ± 0.0294 | 0.9351 ± 0.0066 | 0.9644 ± 0.0075 |
| FoodoBERT-v1 + MLM + contrastive (P1) | 0.6800 ± 0.0165 | 0.9248 ± 0.0069 | 0.9606 ± 0.0128 |
| CookBERT + MLM + contrastive (P1 baseline) | 0.7354 ± 0.0206 | 0.9397 ± 0.0079 | 0.9646 ± 0.0087 |
| bert-base + MLM + contrastive (P1 baseline) | 0.7515 ± 0.0259 | 0.9238 ± 0.0049 | 0.9556 ± 0.0084 |

### INGREDIENT F1 (mean±std)

| Model | size 100 | size 300 | size 800 |
| --- | --- | --- | --- |
| FoodoBERT-v1 + 25k MLM, Week-8 style (P0 control) | 0.7028 ± 0.0595 | 0.9493 ± 0.0051 | 0.9681 ± 0.0098 |
| FoodoBERT-v1 + 25k MLM, hygiene (P0) | 0.6985 ± 0.0634 | 0.9467 ± 0.0086 | 0.9711 ± 0.0129 |
| FoodoBERT-v1 + 10k MLM only (P1 control) | 0.6942 ± 0.0519 | 0.9476 ± 0.0103 | 0.9727 ± 0.0107 |
| FoodoBERT-v1 + MLM + contrastive (P1) | 0.6611 ± 0.0329 | 0.9446 ± 0.0104 | 0.9724 ± 0.0141 |
| CookBERT + MLM + contrastive (P1 baseline) | 0.7064 ± 0.0336 | 0.9540 ± 0.0123 | 0.9748 ± 0.0123 |
| bert-base + MLM + contrastive (P1 baseline) | 0.7236 ± 0.0391 | 0.9378 ± 0.0081 | 0.9608 ± 0.0117 |

### PROCESS F1 (mean±std)

| Model | size 100 | size 300 | size 800 |
| --- | --- | --- | --- |
| FoodoBERT-v1 + 25k MLM, Week-8 style (P0 control) | 0.8759 ± 0.0258 | 0.9572 ± 0.0077 | 0.9734 ± 0.0047 |
| FoodoBERT-v1 + 25k MLM, hygiene (P0) | 0.8701 ± 0.0328 | 0.9591 ± 0.0077 | 0.9775 ± 0.0040 |
| FoodoBERT-v1 + 10k MLM only (P1 control) | 0.9113 ± 0.0151 | 0.9606 ± 0.0081 | 0.9771 ± 0.0036 |
| FoodoBERT-v1 + MLM + contrastive (P1) | 0.8228 ± 0.0271 | 0.9555 ± 0.0072 | 0.9751 ± 0.0035 |
| CookBERT + MLM + contrastive (P1 baseline) | 0.8969 ± 0.0106 | 0.9671 ± 0.0080 | 0.9759 ± 0.0052 |
| bert-base + MLM + contrastive (P1 baseline) | 0.9062 ± 0.0155 | 0.9569 ± 0.0069 | 0.9739 ± 0.0077 |

### STATE F1 (mean±std)

| Model | size 100 | size 300 | size 800 |
| --- | --- | --- | --- |
| FoodoBERT-v1 + 25k MLM, Week-8 style (P0 control) | 0.0000 ± 0.0000 | 0.6365 ± 0.0667 | 0.8282 ± 0.0495 |
| FoodoBERT-v1 + 25k MLM, hygiene (P0) | 0.0000 ± 0.0000 | 0.6176 ± 0.0535 | 0.8165 ± 0.0437 |
| FoodoBERT-v1 + 10k MLM only (P1 control) | 0.0000 ± 0.0000 | 0.6163 ± 0.0643 | 0.8123 ± 0.0228 |
| FoodoBERT-v1 + MLM + contrastive (P1) | 0.0000 ± 0.0000 | 0.6089 ± 0.0839 | 0.7823 ± 0.0370 |
| CookBERT + MLM + contrastive (P1 baseline) | 0.0308 ± 0.0923 | 0.6392 ± 0.0852 | 0.7935 ± 0.0589 |
| bert-base + MLM + contrastive (P1 baseline) | 0.0220 ± 0.0453 | 0.5784 ± 0.0867 | 0.7870 ± 0.0466 |

### UTENSIL F1 (mean±std)

| Model | size 100 | size 300 | size 800 |
| --- | --- | --- | --- |
| FoodoBERT-v1 + 25k MLM, Week-8 style (P0 control) | 0.5204 ± 0.0497 | 0.9041 ± 0.0244 | 0.9538 ± 0.0279 |
| FoodoBERT-v1 + 25k MLM, hygiene (P0) | 0.5337 ± 0.0491 | 0.9110 ± 0.0279 | 0.9470 ± 0.0316 |
| FoodoBERT-v1 + 10k MLM only (P1 control) | 0.5286 ± 0.0557 | 0.9136 ± 0.0278 | 0.9483 ± 0.0236 |
| FoodoBERT-v1 + MLM + contrastive (P1) | 0.4783 ± 0.0706 | 0.8683 ± 0.0346 | 0.9362 ± 0.0325 |
| CookBERT + MLM + contrastive (P1 baseline) | 0.5466 ± 0.0380 | 0.9038 ± 0.0464 | 0.9517 ± 0.0273 |
| bert-base + MLM + contrastive (P1 baseline) | 0.5773 ± 0.0653 | 0.8888 ± 0.0288 | 0.9369 ± 0.0267 |

## Per-run appendix

| Model | size | fold | seed | micro F1 | macro F1 | token acc | wall (s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FoodoBERT-v1 + 25k MLM, Week-8 style (P0 control) | 100 | 0 | 42 | 0.8010 | 0.5761 | 0.9322 | 5.7 |
| FoodoBERT-v1 + 25k MLM, Week-8 style (P0 control) | 100 | 0 | 43 | 0.7242 | 0.5383 | 0.9129 | 3.0 |
| FoodoBERT-v1 + 25k MLM, Week-8 style (P0 control) | 300 | 0 | 42 | 0.9442 | 0.8741 | 0.9762 | 6.1 |
| FoodoBERT-v1 + 25k MLM, Week-8 style (P0 control) | 300 | 0 | 43 | 0.9361 | 0.8575 | 0.9745 | 6.2 |
| FoodoBERT-v1 + 25k MLM, Week-8 style (P0 control) | 100 | 1 | 42 | 0.7210 | 0.5276 | 0.9211 | 2.9 |
| FoodoBERT-v1 + 25k MLM, Week-8 style (P0 control) | 100 | 1 | 43 | 0.6725 | 0.4986 | 0.9079 | 3.3 |
| FoodoBERT-v1 + 25k MLM, Week-8 style (P0 control) | 300 | 1 | 42 | 0.9212 | 0.8295 | 0.9708 | 5.6 |
| FoodoBERT-v1 + 25k MLM, Week-8 style (P0 control) | 300 | 1 | 43 | 0.9233 | 0.8456 | 0.9716 | 6.6 |
| FoodoBERT-v1 + 25k MLM, Week-8 style (P0 control) | 100 | 2 | 42 | 0.6986 | 0.4976 | 0.9063 | 3.0 |
| FoodoBERT-v1 + 25k MLM, Week-8 style (P0 control) | 100 | 2 | 43 | 0.6834 | 0.4958 | 0.9001 | 3.2 |
| FoodoBERT-v1 + 25k MLM, Week-8 style (P0 control) | 300 | 2 | 42 | 0.9339 | 0.8790 | 0.9751 | 6.2 |
| FoodoBERT-v1 + 25k MLM, Week-8 style (P0 control) | 300 | 2 | 43 | 0.9349 | 0.8438 | 0.9774 | 6.2 |
| FoodoBERT-v1 + 25k MLM, Week-8 style (P0 control) | 800 | 2 | 42 | 0.9721 | 0.9394 | 0.9889 | 15.5 |
| FoodoBERT-v1 + 25k MLM, Week-8 style (P0 control) | 800 | 2 | 43 | 0.9681 | 0.9483 | 0.9876 | 14.3 |
| FoodoBERT-v1 + 25k MLM, Week-8 style (P0 control) | 100 | 3 | 42 | 0.7361 | 0.5263 | 0.9165 | 3.2 |
| FoodoBERT-v1 + 25k MLM, Week-8 style (P0 control) | 100 | 3 | 43 | 0.6924 | 0.5035 | 0.9046 | 3.1 |
| FoodoBERT-v1 + 25k MLM, Week-8 style (P0 control) | 300 | 3 | 42 | 0.9307 | 0.8679 | 0.9725 | 6.7 |
| FoodoBERT-v1 + 25k MLM, Week-8 style (P0 control) | 300 | 3 | 43 | 0.9356 | 0.8805 | 0.9708 | 6.2 |
| FoodoBERT-v1 + 25k MLM, Week-8 style (P0 control) | 800 | 3 | 42 | 0.9527 | 0.9113 | 0.9819 | 15.3 |
| FoodoBERT-v1 + 25k MLM, Week-8 style (P0 control) | 800 | 3 | 43 | 0.9487 | 0.8974 | 0.9778 | 15.5 |
| FoodoBERT-v1 + 25k MLM, Week-8 style (P0 control) | 100 | 4 | 42 | 0.7967 | 0.5743 | 0.9399 | 3.1 |
| FoodoBERT-v1 + 25k MLM, Week-8 style (P0 control) | 100 | 4 | 43 | 0.7219 | 0.5096 | 0.9130 | 3.0 |
| FoodoBERT-v1 + 25k MLM, Week-8 style (P0 control) | 300 | 4 | 42 | 0.9391 | 0.8784 | 0.9748 | 6.0 |
| FoodoBERT-v1 + 25k MLM, Week-8 style (P0 control) | 300 | 4 | 43 | 0.9419 | 0.8610 | 0.9761 | 6.5 |
| FoodoBERT-v1 + 25k MLM, Week-8 style (P0 control) | 800 | 4 | 42 | 0.9646 | 0.9386 | 0.9848 | 14.1 |
| FoodoBERT-v1 + 25k MLM, Week-8 style (P0 control) | 800 | 4 | 43 | 0.9682 | 0.9502 | 0.9848 | 15.4 |
| FoodoBERT-v1 + 25k MLM, hygiene (P0) | 100 | 0 | 42 | 0.7907 | 0.5568 | 0.9277 | 2.7 |
| FoodoBERT-v1 + 25k MLM, hygiene (P0) | 100 | 0 | 43 | 0.7063 | 0.5231 | 0.8981 | 3.0 |
| FoodoBERT-v1 + 25k MLM, hygiene (P0) | 300 | 0 | 42 | 0.9324 | 0.8575 | 0.9733 | 6.0 |
| FoodoBERT-v1 + 25k MLM, hygiene (P0) | 300 | 0 | 43 | 0.9327 | 0.8453 | 0.9741 | 5.7 |
| FoodoBERT-v1 + 25k MLM, hygiene (P0) | 100 | 1 | 42 | 0.7329 | 0.5373 | 0.9203 | 3.0 |
| FoodoBERT-v1 + 25k MLM, hygiene (P0) | 100 | 1 | 43 | 0.6869 | 0.5151 | 0.9090 | 3.1 |
| FoodoBERT-v1 + 25k MLM, hygiene (P0) | 300 | 1 | 42 | 0.9373 | 0.8596 | 0.9759 | 6.0 |
| FoodoBERT-v1 + 25k MLM, hygiene (P0) | 300 | 1 | 43 | 0.9339 | 0.8459 | 0.9743 | 5.8 |
| FoodoBERT-v1 + 25k MLM, hygiene (P0) | 100 | 2 | 42 | 0.6954 | 0.4930 | 0.9014 | 2.8 |
| FoodoBERT-v1 + 25k MLM, hygiene (P0) | 100 | 2 | 43 | 0.6946 | 0.5152 | 0.9028 | 2.8 |
| FoodoBERT-v1 + 25k MLM, hygiene (P0) | 300 | 2 | 42 | 0.9317 | 0.8717 | 0.9738 | 6.3 |
| FoodoBERT-v1 + 25k MLM, hygiene (P0) | 300 | 2 | 43 | 0.9290 | 0.8509 | 0.9747 | 5.8 |
| FoodoBERT-v1 + 25k MLM, hygiene (P0) | 800 | 2 | 42 | 0.9772 | 0.9374 | 0.9898 | 14.1 |
| FoodoBERT-v1 + 25k MLM, hygiene (P0) | 800 | 2 | 43 | 0.9765 | 0.9497 | 0.9898 | 13.9 |
| FoodoBERT-v1 + 25k MLM, hygiene (P0) | 100 | 3 | 42 | 0.7465 | 0.5326 | 0.9182 | 3.0 |
| FoodoBERT-v1 + 25k MLM, hygiene (P0) | 100 | 3 | 43 | 0.6892 | 0.5127 | 0.8980 | 3.1 |
| FoodoBERT-v1 + 25k MLM, hygiene (P0) | 300 | 3 | 42 | 0.9397 | 0.8764 | 0.9753 | 6.1 |
| FoodoBERT-v1 + 25k MLM, hygiene (P0) | 300 | 3 | 43 | 0.9304 | 0.8518 | 0.9700 | 6.1 |
| FoodoBERT-v1 + 25k MLM, hygiene (P0) | 800 | 3 | 42 | 0.9528 | 0.8984 | 0.9827 | 15.3 |
| FoodoBERT-v1 + 25k MLM, hygiene (P0) | 800 | 3 | 43 | 0.9505 | 0.9128 | 0.9819 | 14.1 |
| FoodoBERT-v1 + 25k MLM, hygiene (P0) | 100 | 4 | 42 | 0.7967 | 0.5736 | 0.9356 | 3.0 |
| FoodoBERT-v1 + 25k MLM, hygiene (P0) | 100 | 4 | 43 | 0.7050 | 0.4963 | 0.9012 | 2.9 |
| FoodoBERT-v1 + 25k MLM, hygiene (P0) | 300 | 4 | 42 | 0.9420 | 0.8722 | 0.9756 | 6.3 |
| FoodoBERT-v1 + 25k MLM, hygiene (P0) | 300 | 4 | 43 | 0.9330 | 0.8546 | 0.9752 | 6.1 |
| FoodoBERT-v1 + 25k MLM, hygiene (P0) | 800 | 4 | 42 | 0.9599 | 0.9301 | 0.9852 | 15.2 |
| FoodoBERT-v1 + 25k MLM, hygiene (P0) | 800 | 4 | 43 | 0.9655 | 0.9396 | 0.9852 | 12.7 |
| FoodoBERT-v1 + 10k MLM only (P1 control) | 100 | 0 | 42 | 0.7828 | 0.5578 | 0.9281 | 3.0 |
| FoodoBERT-v1 + 10k MLM only (P1 control) | 100 | 0 | 43 | 0.7359 | 0.5491 | 0.9166 | 2.7 |
| FoodoBERT-v1 + 10k MLM only (P1 control) | 300 | 0 | 42 | 0.9389 | 0.8668 | 0.9749 | 6.5 |
| FoodoBERT-v1 + 10k MLM only (P1 control) | 300 | 0 | 43 | 0.9339 | 0.8733 | 0.9737 | 5.8 |
| FoodoBERT-v1 + 10k MLM only (P1 control) | 100 | 1 | 42 | 0.7363 | 0.5262 | 0.9234 | 3.1 |
| FoodoBERT-v1 + 10k MLM only (P1 control) | 100 | 1 | 43 | 0.7057 | 0.5370 | 0.9207 | 3.0 |
| FoodoBERT-v1 + 10k MLM only (P1 control) | 300 | 1 | 42 | 0.9288 | 0.8418 | 0.9740 | 6.5 |
| FoodoBERT-v1 + 10k MLM only (P1 control) | 300 | 1 | 43 | 0.9251 | 0.8290 | 0.9712 | 6.0 |
| FoodoBERT-v1 + 10k MLM only (P1 control) | 100 | 2 | 42 | 0.7057 | 0.4992 | 0.9072 | 2.8 |
| FoodoBERT-v1 + 10k MLM only (P1 control) | 100 | 2 | 43 | 0.7009 | 0.5103 | 0.9041 | 2.7 |
| FoodoBERT-v1 + 10k MLM only (P1 control) | 300 | 2 | 42 | 0.9481 | 0.8834 | 0.9778 | 6.5 |
| FoodoBERT-v1 + 10k MLM only (P1 control) | 300 | 2 | 43 | 0.9313 | 0.8309 | 0.9765 | 6.1 |
| FoodoBERT-v1 + 10k MLM only (P1 control) | 800 | 2 | 42 | 0.9773 | 0.9434 | 0.9907 | 15.2 |
| FoodoBERT-v1 + 10k MLM only (P1 control) | 800 | 2 | 43 | 0.9707 | 0.9440 | 0.9885 | 14.2 |
| FoodoBERT-v1 + 10k MLM only (P1 control) | 100 | 3 | 42 | 0.7375 | 0.5349 | 0.9194 | 3.1 |
| FoodoBERT-v1 + 10k MLM only (P1 control) | 100 | 3 | 43 | 0.7137 | 0.5281 | 0.9141 | 2.7 |
| FoodoBERT-v1 + 10k MLM only (P1 control) | 300 | 3 | 42 | 0.9325 | 0.8676 | 0.9716 | 6.2 |
| FoodoBERT-v1 + 10k MLM only (P1 control) | 300 | 3 | 43 | 0.9314 | 0.8541 | 0.9692 | 6.0 |
| FoodoBERT-v1 + 10k MLM only (P1 control) | 800 | 3 | 42 | 0.9585 | 0.9198 | 0.9844 | 15.2 |
| FoodoBERT-v1 + 10k MLM only (P1 control) | 800 | 3 | 43 | 0.9552 | 0.9129 | 0.9823 | 14.0 |
| FoodoBERT-v1 + 10k MLM only (P1 control) | 100 | 4 | 42 | 0.7899 | 0.5704 | 0.9343 | 3.1 |
| FoodoBERT-v1 + 10k MLM only (P1 control) | 100 | 4 | 43 | 0.7321 | 0.5225 | 0.9143 | 2.9 |
| FoodoBERT-v1 + 10k MLM only (P1 control) | 300 | 4 | 42 | 0.9437 | 0.8674 | 0.9765 | 6.1 |
| FoodoBERT-v1 + 10k MLM only (P1 control) | 300 | 4 | 43 | 0.9369 | 0.8805 | 0.9739 | 6.5 |
| FoodoBERT-v1 + 10k MLM only (P1 control) | 800 | 4 | 42 | 0.9626 | 0.9237 | 0.9848 | 14.3 |
| FoodoBERT-v1 + 10k MLM only (P1 control) | 800 | 4 | 43 | 0.9618 | 0.9219 | 0.9856 | 15.4 |
| FoodoBERT-v1 + MLM + contrastive (P1) | 100 | 0 | 42 | 0.6940 | 0.4840 | 0.8977 | 2.9 |
| FoodoBERT-v1 + MLM + contrastive (P1) | 100 | 0 | 43 | 0.6759 | 0.4895 | 0.8965 | 2.9 |
| FoodoBERT-v1 + MLM + contrastive (P1) | 300 | 0 | 42 | 0.9153 | 0.8475 | 0.9675 | 5.9 |
| FoodoBERT-v1 + MLM + contrastive (P1) | 300 | 0 | 43 | 0.9173 | 0.8307 | 0.9704 | 6.4 |
| FoodoBERT-v1 + MLM + contrastive (P1) | 100 | 1 | 42 | 0.6597 | 0.4853 | 0.9036 | 3.0 |
| FoodoBERT-v1 + MLM + contrastive (P1) | 100 | 1 | 43 | 0.6830 | 0.5231 | 0.9094 | 2.9 |
| FoodoBERT-v1 + MLM + contrastive (P1) | 300 | 1 | 42 | 0.9208 | 0.8323 | 0.9751 | 6.1 |
| FoodoBERT-v1 + MLM + contrastive (P1) | 300 | 1 | 43 | 0.9243 | 0.8347 | 0.9724 | 6.4 |
| FoodoBERT-v1 + MLM + contrastive (P1) | 100 | 2 | 42 | 0.6564 | 0.4464 | 0.8854 | 3.0 |
| FoodoBERT-v1 + MLM + contrastive (P1) | 100 | 2 | 43 | 0.6768 | 0.4921 | 0.8983 | 2.8 |
| FoodoBERT-v1 + MLM + contrastive (P1) | 300 | 2 | 42 | 0.9378 | 0.8609 | 0.9760 | 6.6 |
| FoodoBERT-v1 + MLM + contrastive (P1) | 300 | 2 | 43 | 0.9331 | 0.8575 | 0.9756 | 6.5 |
| FoodoBERT-v1 + MLM + contrastive (P1) | 800 | 2 | 42 | 0.9831 | 0.9478 | 0.9925 | 14.2 |
| FoodoBERT-v1 + MLM + contrastive (P1) | 800 | 2 | 43 | 0.9715 | 0.9373 | 0.9889 | 15.5 |
| FoodoBERT-v1 + MLM + contrastive (P1) | 100 | 3 | 42 | 0.6752 | 0.4846 | 0.8997 | 2.9 |
| FoodoBERT-v1 + MLM + contrastive (P1) | 100 | 3 | 43 | 0.6757 | 0.4942 | 0.8976 | 3.0 |
| FoodoBERT-v1 + MLM + contrastive (P1) | 300 | 3 | 42 | 0.9222 | 0.8740 | 0.9704 | 6.1 |
| FoodoBERT-v1 + MLM + contrastive (P1) | 300 | 3 | 43 | 0.9194 | 0.8134 | 0.9683 | 5.9 |
| FoodoBERT-v1 + MLM + contrastive (P1) | 800 | 3 | 42 | 0.9495 | 0.8962 | 0.9782 | 14.4 |
| FoodoBERT-v1 + MLM + contrastive (P1) | 800 | 3 | 43 | 0.9487 | 0.8945 | 0.9799 | 13.3 |
| FoodoBERT-v1 + MLM + contrastive (P1) | 100 | 4 | 42 | 0.7182 | 0.5153 | 0.9099 | 2.8 |
| FoodoBERT-v1 + MLM + contrastive (P1) | 100 | 4 | 43 | 0.6849 | 0.4909 | 0.8973 | 2.8 |
| FoodoBERT-v1 + MLM + contrastive (P1) | 300 | 4 | 42 | 0.9299 | 0.8512 | 0.9730 | 5.9 |
| FoodoBERT-v1 + MLM + contrastive (P1) | 300 | 4 | 43 | 0.9282 | 0.8413 | 0.9721 | 6.4 |
| FoodoBERT-v1 + MLM + contrastive (P1) | 800 | 4 | 42 | 0.9507 | 0.9023 | 0.9830 | 14.3 |
| FoodoBERT-v1 + MLM + contrastive (P1) | 800 | 4 | 43 | 0.9599 | 0.9207 | 0.9843 | 14.0 |
| CookBERT + MLM + contrastive (P1 baseline) | 100 | 0 | 42 | 0.7663 | 0.5546 | 0.9228 | 2.9 |
| CookBERT + MLM + contrastive (P1 baseline) | 100 | 0 | 43 | 0.7330 | 0.5413 | 0.9129 | 3.0 |
| CookBERT + MLM + contrastive (P1 baseline) | 300 | 0 | 42 | 0.9403 | 0.8654 | 0.9749 | 6.5 |
| CookBERT + MLM + contrastive (P1 baseline) | 300 | 0 | 43 | 0.9502 | 0.8977 | 0.9790 | 6.1 |
| CookBERT + MLM + contrastive (P1 baseline) | 100 | 1 | 42 | 0.7476 | 0.5609 | 0.9285 | 3.1 |
| CookBERT + MLM + contrastive (P1 baseline) | 100 | 1 | 43 | 0.7118 | 0.5327 | 0.9191 | 3.0 |
| CookBERT + MLM + contrastive (P1 baseline) | 300 | 1 | 42 | 0.9378 | 0.8429 | 0.9786 | 6.1 |
| CookBERT + MLM + contrastive (P1 baseline) | 300 | 1 | 43 | 0.9320 | 0.8357 | 0.9728 | 5.8 |
| CookBERT + MLM + contrastive (P1 baseline) | 100 | 2 | 42 | 0.7097 | 0.5098 | 0.9036 | 3.1 |
| CookBERT + MLM + contrastive (P1 baseline) | 100 | 2 | 43 | 0.7202 | 0.5239 | 0.9116 | 3.0 |
| CookBERT + MLM + contrastive (P1 baseline) | 300 | 2 | 42 | 0.9393 | 0.8590 | 0.9769 | 6.4 |
| CookBERT + MLM + contrastive (P1 baseline) | 300 | 2 | 43 | 0.9504 | 0.8560 | 0.9787 | 5.9 |
| CookBERT + MLM + contrastive (P1 baseline) | 800 | 2 | 42 | 0.9757 | 0.9195 | 0.9911 | 14.1 |
| CookBERT + MLM + contrastive (P1 baseline) | 800 | 2 | 43 | 0.9774 | 0.9224 | 0.9911 | 14.3 |
| CookBERT + MLM + contrastive (P1 baseline) | 100 | 3 | 42 | 0.7179 | 0.5240 | 0.9145 | 3.2 |
| CookBERT + MLM + contrastive (P1 baseline) | 100 | 3 | 43 | 0.7261 | 0.5331 | 0.9153 | 3.0 |
| CookBERT + MLM + contrastive (P1 baseline) | 300 | 3 | 42 | 0.9448 | 0.8775 | 0.9749 | 6.2 |
| CookBERT + MLM + contrastive (P1 baseline) | 300 | 3 | 43 | 0.9320 | 0.8626 | 0.9720 | 6.2 |
| CookBERT + MLM + contrastive (P1 baseline) | 800 | 3 | 42 | 0.9571 | 0.9123 | 0.9807 | 15.0 |
| CookBERT + MLM + contrastive (P1 baseline) | 800 | 3 | 43 | 0.9619 | 0.9233 | 0.9848 | 14.2 |
| CookBERT + MLM + contrastive (P1 baseline) | 100 | 4 | 42 | 0.7627 | 0.5512 | 0.9295 | 3.1 |
| CookBERT + MLM + contrastive (P1 baseline) | 100 | 4 | 43 | 0.7592 | 0.6205 | 0.9208 | 3.0 |
| CookBERT + MLM + contrastive (P1 baseline) | 300 | 4 | 42 | 0.9451 | 0.9063 | 0.9774 | 6.1 |
| CookBERT + MLM + contrastive (P1 baseline) | 300 | 4 | 43 | 0.9247 | 0.8572 | 0.9700 | 5.9 |
| CookBERT + MLM + contrastive (P1 baseline) | 800 | 4 | 42 | 0.9564 | 0.9253 | 0.9826 | 14.3 |
| CookBERT + MLM + contrastive (P1 baseline) | 800 | 4 | 43 | 0.9590 | 0.9411 | 0.9839 | 15.5 |
| bert-base + MLM + contrastive (P1 baseline) | 100 | 0 | 42 | 0.7956 | 0.5780 | 0.9297 | 2.9 |
| bert-base + MLM + contrastive (P1 baseline) | 100 | 0 | 43 | 0.7745 | 0.5772 | 0.9281 | 3.0 |
| bert-base + MLM + contrastive (P1 baseline) | 300 | 0 | 42 | 0.9270 | 0.8594 | 0.9729 | 6.1 |
| bert-base + MLM + contrastive (P1 baseline) | 300 | 0 | 43 | 0.9279 | 0.8556 | 0.9725 | 6.4 |
| bert-base + MLM + contrastive (P1 baseline) | 100 | 1 | 42 | 0.7750 | 0.5867 | 0.9339 | 3.1 |
| bert-base + MLM + contrastive (P1 baseline) | 100 | 1 | 43 | 0.7490 | 0.5982 | 0.9323 | 3.0 |
| bert-base + MLM + contrastive (P1 baseline) | 300 | 1 | 42 | 0.9283 | 0.8483 | 0.9743 | 6.5 |
| bert-base + MLM + contrastive (P1 baseline) | 300 | 1 | 43 | 0.9188 | 0.8183 | 0.9681 | 5.9 |
| bert-base + MLM + contrastive (P1 baseline) | 100 | 2 | 42 | 0.7220 | 0.5194 | 0.9059 | 2.7 |
| bert-base + MLM + contrastive (P1 baseline) | 100 | 2 | 43 | 0.7307 | 0.5388 | 0.9183 | 3.0 |
| bert-base + MLM + contrastive (P1 baseline) | 300 | 2 | 42 | 0.9260 | 0.8466 | 0.9716 | 5.4 |
| bert-base + MLM + contrastive (P1 baseline) | 300 | 2 | 43 | 0.9219 | 0.8135 | 0.9702 | 6.5 |
| bert-base + MLM + contrastive (P1 baseline) | 800 | 2 | 42 | 0.9707 | 0.9360 | 0.9889 | 14.2 |
| bert-base + MLM + contrastive (P1 baseline) | 800 | 2 | 43 | 0.9613 | 0.9063 | 0.9845 | 15.4 |
| bert-base + MLM + contrastive (P1 baseline) | 100 | 3 | 42 | 0.7216 | 0.5236 | 0.9137 | 3.0 |
| bert-base + MLM + contrastive (P1 baseline) | 100 | 3 | 43 | 0.7179 | 0.5227 | 0.9149 | 2.8 |
| bert-base + MLM + contrastive (P1 baseline) | 300 | 3 | 42 | 0.9274 | 0.8728 | 0.9716 | 6.1 |
| bert-base + MLM + contrastive (P1 baseline) | 300 | 3 | 43 | 0.9273 | 0.8548 | 0.9675 | 6.5 |
| bert-base + MLM + contrastive (P1 baseline) | 800 | 3 | 42 | 0.9481 | 0.9131 | 0.9766 | 14.2 |
| bert-base + MLM + contrastive (P1 baseline) | 800 | 3 | 43 | 0.9552 | 0.9199 | 0.9790 | 15.5 |
| bert-base + MLM + contrastive (P1 baseline) | 100 | 4 | 42 | 0.7671 | 0.5753 | 0.9321 | 3.2 |
| bert-base + MLM + contrastive (P1 baseline) | 100 | 4 | 43 | 0.7616 | 0.5526 | 0.9273 | 2.9 |
| bert-base + MLM + contrastive (P1 baseline) | 300 | 4 | 42 | 0.9204 | 0.8404 | 0.9708 | 6.4 |
| bert-base + MLM + contrastive (P1 baseline) | 300 | 4 | 43 | 0.9128 | 0.7952 | 0.9687 | 6.1 |
| bert-base + MLM + contrastive (P1 baseline) | 800 | 4 | 42 | 0.9523 | 0.9158 | 0.9817 | 15.4 |
| bert-base + MLM + contrastive (P1 baseline) | 800 | 4 | 43 | 0.9459 | 0.8968 | 0.9795 | 14.2 |
