# FoodoBERT model comparison v2 (statistical)

Comparison v1's four models plus the Phase-3 checkpoints (P0 hygiene, P1 contrastive and its baselines, and P2 when evaluated). Sections where the Phase-3 arms were not re-run show only the v1 models and say so. The Mereddy similarity benchmark remains excluded.

## Source runs

- `week10_model_comparison.json`: ✅ present
- `phase1_significance.json`: ✅ present
- `phase1_gold_kfold.json`: ✅ present
- `phase1_cookbert_suite.json`: ✅ present
- `phase1_probes.json`: ✅ present

## Key contrasts (paired, 95% bootstrap CI)

Each row is A − B on the SAME held-out items; `*` = the CI excludes 0. Retrieval: Δ MRR over 2,000 test recipes. Few-shot NER: Δ micro-F1 over the gold sentences both models were scored on at that training size (folds × seeds pooled).

**P1: contrastive vs its MLM-only control**  (`foodobert_p1_contrastive` − `foodobert_p1_mlm_control`)

| metric | Δ [95% CI] |
| --- | --- |
| retrieval MRR title->instructions | +0.5601 [+0.5421, +0.5790]* |
| retrieval MRR ingredients->instructions | +0.6441 [+0.6264, +0.6606]* |
| retrieval MRR title->ingredients | +0.4970 [+0.4783, +0.5156]* |
| frozen-probe grounding AUC | -0.0444 [-0.0517, -0.0373]* |
| frozen-probe swap-detection AUC | -0.0625 [-0.0811, -0.0446]* |
| few-shot NER micro-F1, size 100 | -0.0540 [-0.0612, -0.0474]* |
| few-shot NER micro-F1, size 300 | -0.0102 [-0.0150, -0.0057]* |
| few-shot NER micro-F1, size 800 | -0.0038 [-0.0078, +0.0004] |

**P1: FoodoBERT vs CookBERT (both contrastive)**  (`foodobert_p1_contrastive` − `cookbert_p1_contrastive`)

| metric | Δ [95% CI] |
| --- | --- |
| retrieval MRR title->instructions | -0.0034 [-0.0121, +0.0053] |
| retrieval MRR ingredients->instructions | +0.0099 [+0.0020, +0.0169]* |
| retrieval MRR title->ingredients | +0.0071 [-0.0021, +0.0161] |
| frozen-probe grounding AUC | +0.0017 [-0.0058, +0.0089] |
| frozen-probe swap-detection AUC | -0.0008 [-0.0223, +0.0205] |
| few-shot NER micro-F1, size 100 | -0.0553 [-0.0626, -0.0482]* |
| few-shot NER micro-F1, size 300 | -0.0151 [-0.0196, -0.0100]* |
| few-shot NER micro-F1, size 800 | -0.0041 [-0.0091, +0.0008] |

**P1: FoodoBERT vs bert-base (both contrastive)**  (`foodobert_p1_contrastive` − `bertbase_p1_contrastive`)

| metric | Δ [95% CI] |
| --- | --- |
| retrieval MRR title->instructions | +0.0299 [+0.0201, +0.0400]* |
| retrieval MRR ingredients->instructions | +0.0169 [+0.0083, +0.0254]* |
| retrieval MRR title->ingredients | +0.0205 [+0.0106, +0.0305]* |
| frozen-probe grounding AUC | +0.0342 [+0.0252, +0.0421]* |
| frozen-probe swap-detection AUC | +0.0786 [+0.0561, +0.1031]* |
| few-shot NER micro-F1, size 100 | -0.0718 [-0.0802, -0.0642]* |
| few-shot NER micro-F1, size 300 | +0.0007 [-0.0048, +0.0064] |
| few-shot NER micro-F1, size 800 | +0.0048 [-0.0002, +0.0099] |

**P0: hygiene vs Week-8-style continuation**  (`foodobert_p0_hygiene` − `foodobert_p0_control`)

| metric | Δ [95% CI] |
| --- | --- |
| retrieval MRR title->instructions | -0.0077 [-0.0159, +0.0003] |
| retrieval MRR ingredients->instructions | +0.0078 [+0.0004, +0.0161]* |
| retrieval MRR title->ingredients | -0.0457 [-0.0537, -0.0378]* |
| frozen-probe grounding AUC | -0.0019 [-0.0066, +0.0042] |
| frozen-probe swap-detection AUC | +0.0076 [-0.0049, +0.0206] |
| few-shot NER micro-F1, size 100 | -0.0002 [-0.0048, +0.0046] |
| few-shot NER micro-F1, size 300 | +0.0002 [-0.0032, +0.0042] |
| few-shot NER micro-F1, size 800 | +0.0015 [-0.0033, +0.0061] |

**Reference: +10k plain-text MLM vs v1**  (`foodobert_p1_mlm_control` − `foodobert_v1`)

| metric | Δ [95% CI] |
| --- | --- |
| retrieval MRR title->instructions | +0.0327 [+0.0253, +0.0400]* |
| retrieval MRR ingredients->instructions | +0.0823 [+0.0724, +0.0930]* |
| retrieval MRR title->ingredients | +0.0026 [-0.0042, +0.0091] |
| frozen-probe grounding AUC | +0.0260 [+0.0209, +0.0310]* |
| frozen-probe swap-detection AUC | +0.0171 [+0.0035, +0.0316]* |
| few-shot NER micro-F1, size 100 | -0.0024 [-0.0072, +0.0025] |
| few-shot NER micro-F1, size 300 | -0.0007 [-0.0044, +0.0031] |
| few-shot NER micro-F1, size 800 | +0.0008 [-0.0036, +0.0050] |

**P2: grounding+swap vs its MLM-only control**  (`foodobert_p2_grounding` − `foodobert_p1_mlm_control`)

| metric | Δ [95% CI] |
| --- | --- |
| retrieval MRR title->instructions | -0.0887 [-0.0994, -0.0787]* |
| retrieval MRR ingredients->instructions | -0.1742 [-0.1880, -0.1616]* |
| retrieval MRR title->ingredients | -0.0980 [-0.1087, -0.0877]* |
| frozen-probe grounding AUC | +0.0917 [+0.0859, +0.0985]* |
| frozen-probe swap-detection AUC | +0.1401 [+0.1231, +0.1570]* |
| few-shot NER micro-F1, size 100 | -0.0127 [-0.0185, -0.0073]* |
| few-shot NER micro-F1, size 300 | -0.0002 [-0.0047, +0.0038] |
| few-shot NER micro-F1, size 800 | +0.0057 [+0.0006, +0.0105]* |

## Cross-view retrieval (zero-shot, frozen encoder)

### title->instructions

| Model | R@1 | R@10 | MRR [95% CI] |
| --- | --- | --- | --- |
| BERT-base (uncased, stock) | 0.0060 | 0.0320 | 0.0180 [0.0144, 0.0220] |
| RecipeBERT (alexdseo, Recipe1M+) | 0.0260 | 0.1330 | 0.0617 [0.0539, 0.0697] |
| CookBERT (Strobelt, RecipeNLG) | 0.0130 | 0.0660 | 0.0355 [0.0302, 0.0413] |
| FoodoBERT-v1 (ours, Week 8 DAPT) | 0.0500 | 0.2180 | 0.1060 [0.0962, 0.1165] |
| FoodoBERT-v1 + 25k MLM, Week-8 style (P0 control) | 0.0560 | 0.2055 | 0.1064 [0.0963, 0.1169] |
| FoodoBERT-v1 + 25k MLM, hygiene (P0) | 0.0510 | 0.1890 | 0.0987 [0.0887, 0.1088] |
| FoodoBERT-v1 + 10k MLM only (P1 control) | 0.0730 | 0.2675 | 0.1387 [0.1267, 0.1503] |
| FoodoBERT-v1 + MLM + contrastive (P1) | 0.5840 | 0.9105 | 0.6988 [0.6820, 0.7152] |
| CookBERT + MLM + contrastive (P1 baseline) | 0.5900 | 0.9115 | 0.7022 [0.6858, 0.7185] |
| bert-base + MLM + contrastive (P1 baseline) | 0.5505 | 0.8875 | 0.6689 [0.6522, 0.6860] |
| FoodoBERT-v1 + MLM + grounding/swap (P2) | 0.0160 | 0.1055 | 0.0500 [0.0440, 0.0564] |

### ingredients->instructions

| Model | R@1 | R@10 | MRR [95% CI] |
| --- | --- | --- | --- |
| BERT-base (uncased, stock) | 0.0140 | 0.0500 | 0.0298 [0.0244, 0.0355] |
| RecipeBERT (alexdseo, Recipe1M+) | 0.0540 | 0.1740 | 0.0969 [0.0863, 0.1075] |
| CookBERT (Strobelt, RecipeNLG) | 0.0520 | 0.2335 | 0.1145 [0.1045, 0.1252] |
| FoodoBERT-v1 (ours, Week 8 DAPT) | 0.0515 | 0.2060 | 0.1043 [0.0943, 0.1146] |
| FoodoBERT-v1 + 25k MLM, Week-8 style (P0 control) | 0.0395 | 0.1665 | 0.0842 [0.0752, 0.0933] |
| FoodoBERT-v1 + 25k MLM, hygiene (P0) | 0.0415 | 0.1920 | 0.0920 [0.0829, 0.1018] |
| FoodoBERT-v1 + 10k MLM only (P1 control) | 0.1070 | 0.3475 | 0.1866 [0.1733, 0.2009] |
| FoodoBERT-v1 + MLM + contrastive (P1) | 0.7640 | 0.9465 | 0.8307 [0.8173, 0.8442] |
| CookBERT + MLM + contrastive (P1 baseline) | 0.7485 | 0.9475 | 0.8208 [0.8069, 0.8346] |
| bert-base + MLM + contrastive (P1 baseline) | 0.7440 | 0.9380 | 0.8138 [0.7996, 0.8280] |
| FoodoBERT-v1 + MLM + grounding/swap (P2) | 0.0020 | 0.0200 | 0.0124 [0.0102, 0.0150] |

### title->ingredients

| Model | R@1 | R@10 | MRR [95% CI] |
| --- | --- | --- | --- |
| BERT-base (uncased, stock) | 0.0255 | 0.0775 | 0.0465 [0.0391, 0.0542] |
| RecipeBERT (alexdseo, Recipe1M+) | 0.0595 | 0.1900 | 0.1043 [0.0933, 0.1155] |
| CookBERT (Strobelt, RecipeNLG) | 0.0330 | 0.1100 | 0.0635 [0.0549, 0.0721] |
| FoodoBERT-v1 (ours, Week 8 DAPT) | 0.0785 | 0.2400 | 0.1356 [0.1235, 0.1480] |
| FoodoBERT-v1 + 25k MLM, Week-8 style (P0 control) | 0.0855 | 0.2570 | 0.1436 [0.1310, 0.1563] |
| FoodoBERT-v1 + 25k MLM, hygiene (P0) | 0.0540 | 0.1775 | 0.0979 [0.0877, 0.1083] |
| FoodoBERT-v1 + 10k MLM only (P1 control) | 0.0775 | 0.2530 | 0.1383 [0.1260, 0.1503] |
| FoodoBERT-v1 + MLM + contrastive (P1) | 0.5085 | 0.8770 | 0.6352 [0.6175, 0.6524] |
| CookBERT + MLM + contrastive (P1 baseline) | 0.5010 | 0.8650 | 0.6281 [0.6103, 0.6455] |
| bert-base + MLM + contrastive (P1 baseline) | 0.4865 | 0.8630 | 0.6147 [0.5967, 0.6318] |
| FoodoBERT-v1 + MLM + grounding/swap (P2) | 0.0175 | 0.0780 | 0.0402 [0.0340, 0.0467] |

`*` = 95% CI excludes 0.

## Step-order probe (frozen encoder + logistic head)

15904 step-pair examples; chance = 0.5.

| Model | step-order accuracy [95% CI] |
| --- | --- |
| BERT-base (uncased, stock) | 0.5980 [0.5848, 0.6128] |
| RecipeBERT (alexdseo, Recipe1M+) | 0.6346 [0.6215, 0.6483] |
| CookBERT (Strobelt, RecipeNLG) | 0.6313 [0.6180, 0.6450] |
| FoodoBERT-v1 (ours, Week 8 DAPT) | 0.6315 [0.6182, 0.6458] |
| FoodoBERT-v1 + 25k MLM, Week-8 style (P0 control) | 0.6334 [0.6203, 0.6473] |
| FoodoBERT-v1 + 25k MLM, hygiene (P0) | 0.6253 [0.6126, 0.6390] |
| FoodoBERT-v1 + 10k MLM only (P1 control) | 0.6346 [0.6217, 0.6481] |
| FoodoBERT-v1 + MLM + contrastive (P1) | 0.6140 [0.6005, 0.6278] |
| CookBERT + MLM + contrastive (P1 baseline) | 0.6186 [0.6051, 0.6317] |
| bert-base + MLM + contrastive (P1 baseline) | 0.6097 [0.5964, 0.6232] |
| FoodoBERT-v1 + MLM + grounding/swap (P2) | 0.6410 [0.6273, 0.6545] |

## Few-shot gold-NER learning curves (micro F1)

Mean±std of gold span micro-F1 over (folds × seeds) at each training size (grouped k-fold by recipe).

| Model | size 100 | size 300 | size 800 |
| --- | --- | --- | --- |
| BERT-base (uncased, stock) | 0.7722 ± 0.0319 | 0.9056 ± 0.0100 | 0.9362 ± 0.0096 |
| RecipeBERT (alexdseo, Recipe1M+) | 0.7034 ± 0.0258 | 0.9349 ± 0.0061 | 0.9647 ± 0.0083 |
| CookBERT (Strobelt, RecipeNLG) | 0.8152 ± 0.0276 | 0.9450 ± 0.0047 | 0.9661 ± 0.0075 |
| FoodoBERT-v1 (ours, Week 8 DAPT) | 0.7367 ± 0.0365 | 0.9358 ± 0.0081 | 0.9637 ± 0.0071 |
| FoodoBERT-v1 + 25k MLM, Week-8 style (P0 control) | 0.7248 ± 0.0416 | 0.9341 ± 0.0070 | 0.9624 ± 0.0086 |
| FoodoBERT-v1 + 25k MLM, hygiene (P0) | 0.7244 ± 0.0391 | 0.9342 ± 0.0039 | 0.9637 ± 0.0105 |
| FoodoBERT-v1 + 10k MLM only (P1 control) | 0.7340 ± 0.0294 | 0.9351 ± 0.0066 | 0.9644 ± 0.0075 |
| FoodoBERT-v1 + MLM + contrastive (P1) | 0.6800 ± 0.0165 | 0.9248 ± 0.0069 | 0.9606 ± 0.0128 |
| CookBERT + MLM + contrastive (P1 baseline) | 0.7354 ± 0.0206 | 0.9397 ± 0.0079 | 0.9646 ± 0.0087 |
| bert-base + MLM + contrastive (P1 baseline) | 0.7515 ± 0.0259 | 0.9238 ± 0.0049 | 0.9556 ± 0.0084 |
| FoodoBERT-v1 + MLM + grounding/swap (P2) | 0.7212 ± 0.0233 | 0.9348 ± 0.0069 | 0.9700 ± 0.0064 |

## Frozen-encoder grounding / replaced-ingredient probe (P2 evidence)

5463 grounding / 5318 swap examples from held-out test recipes; a fresh logistic head per model on a recipe-disjoint split; ROC-AUC with 95% bootstrap CI. Absolute levels are inflated by ingredient-name priors; the between-model differences on identical rows are the evidence.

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

## MLM perplexity / accuracy (no fine-tuning)

Single deterministic pass per model at a common 256-token window (a fair CROSS-MODEL window, not any one model's own best — FoodoBERT-v1 trained at 512).

| Model | eval_loss | perplexity | top-1 accuracy |
| --- | --- | --- | --- |
| BERT-base (uncased, stock) | 5.8469 | 346.1502 | 0.1749 |
| RecipeBERT (alexdseo, Recipe1M+) | 2.6512 | 14.1708 | 0.5277 |
| CookBERT (Strobelt, RecipeNLG) | 2.8408 | 17.1297 | 0.5036 |
| FoodoBERT-v1 (ours, Week 8 DAPT) | 0.8386 | 2.3132 | 0.7992 |
| FoodoBERT-v1 + 25k MLM, Week-8 style (P0 control) | 0.8415 | 2.3198 | 0.7992 |
| FoodoBERT-v1 + 25k MLM, hygiene (P0) | 1.027 | 2.7927 | 0.757 |
| FoodoBERT-v1 + 10k MLM only (P1 control) | 1.0365 | 2.8192 | 0.75 |
| FoodoBERT-v1 + MLM + contrastive (P1) | 1.0397 | 2.8284 | 0.7474 |
| CookBERT + MLM + contrastive (P1 baseline) | 2.7323 | 15.3686 | 0.5081 |
| bert-base + MLM + contrastive (P1 baseline) | 3.4525 | 31.5801 | 0.3884 |
| FoodoBERT-v1 + MLM + grounding/swap (P2) | 1.0522 | 2.864 | 0.7464 |

> The sections below were NOT re-run for the Phase-3 arms (silver-NER and weak-label cuisine fine-tunes, and the 10-fold FoodBase protocol, are hours per model); they are the v1 results for the original models.

## NER — gold test set (strict span F1)

Point estimates: mean±std over seeds (`week10`). Paired 95% CIs: `phase1_significance`.

| Model | micro F1 | macro F1 | INGREDIENT | PROCESS | STATE | UTENSIL | token acc |
| --- | --- | --- | --- | --- | --- | --- | --- |
| BERT-base (uncased, stock) | 0.6169 ± 0.0008 | 0.5956 ± 0.0017 | 0.6335 ± 0.0016 | 0.5665 ± 0.0004 | 0.4224 ± 0.0066 | 0.7602 ± 0.0017 | 0.8421 ± 0.0002 |
| RecipeBERT (alexdseo, Recipe1M+) | 0.6145 ± 0.0012 | 0.5946 ± 0.0025 | 0.6279 ± 0.0026 | 0.5658 ± 0.0003 | 0.4224 ± 0.0087 | 0.7623 ± 0.0013 | 0.8411 ± 0.0005 |
| CookBERT (Strobelt, RecipeNLG) | 0.6153 ± 0.0007 | 0.5938 ± 0.0011 | 0.6307 ± 0.0017 | 0.5656 ± 0.0004 | 0.4178 ± 0.0058 | 0.7613 ± 0.0016 | 0.8409 ± 0.0001 |
| FoodoBERT-v1 (ours, Week 8 DAPT) | 0.6121 ± 0.0006 | 0.5921 ± 0.0010 | 0.6222 ± 0.0017 | 0.5662 ± 0.0004 | 0.4178 ± 0.0058 | 0.7621 ± 0.0005 | 0.8403 ± 0.0004 |

### Paired micro-F1 differences (95% bootstrap CI)

| Model A − Model B | Δ micro F1 [95% CI] | significant |
| --- | --- | --- |
| BERT-base (uncased, stock) − FoodoBERT-v1 (ours, Week 8 DAPT) | +0.0049 [+0.0018, +0.0080] | **yes** |
| BERT-base (uncased, stock) − RecipeBERT (alexdseo, Recipe1M+) | +0.0024 [-0.0009, +0.0059] | no |
| BERT-base (uncased, stock) − CookBERT (Strobelt, RecipeNLG) | +0.0016 [-0.0015, +0.0047] | no |
| FoodoBERT-v1 (ours, Week 8 DAPT) − RecipeBERT (alexdseo, Recipe1M+) | -0.0025 [-0.0054, +0.0003] | no |
| FoodoBERT-v1 (ours, Week 8 DAPT) − CookBERT (Strobelt, RecipeNLG) | -0.0032 [-0.0062, -0.0006] | **yes** |
| RecipeBERT (alexdseo, Recipe1M+) − CookBERT (Strobelt, RecipeNLG) | -0.0008 [-0.0037, +0.0023] | no |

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

## Cuisine classification (WEAK labels)

> Cuisine labels are keyword-matched, never hand-verified — a significant difference here is a difference in fitting the weak-label heuristic, not verified ground truth.

| Model | accuracy | macro F1 |
| --- | --- | --- |
| BERT-base (uncased, stock) | 0.8547 ± 0.0033 | 0.8456 ± 0.0027 |
| RecipeBERT (alexdseo, Recipe1M+) | 0.8613 ± 0.0017 | 0.8471 ± 0.0007 |
| CookBERT (Strobelt, RecipeNLG) | 0.8680 ± 0.0016 | 0.8552 ± 0.0025 |
| FoodoBERT-v1 (ours, Week 8 DAPT) | 0.8703 ± 0.0039 | 0.8595 ± 0.0032 |

### Paired accuracy differences + McNemar

| Model A − Model B | Δ accuracy [95% CI] | sig | McNemar p |
| --- | --- | --- | --- |
| BERT-base (uncased, stock) − FoodoBERT-v1 (ours, Week 8 DAPT) | -0.0137 [-0.0206, -0.0060] | **yes** | 0.000527 |
| BERT-base (uncased, stock) − RecipeBERT (alexdseo, Recipe1M+) | -0.0040 [-0.0110, +0.0034] | no | 0.3193 |
| BERT-base (uncased, stock) − CookBERT (Strobelt, RecipeNLG) | -0.0130 [-0.0207, -0.0050] | **yes** | 0.001631 |
| FoodoBERT-v1 (ours, Week 8 DAPT) − RecipeBERT (alexdseo, Recipe1M+) | +0.0097 [+0.0030, +0.0157] | **yes** | 0.004226 |
| FoodoBERT-v1 (ours, Week 8 DAPT) − CookBERT (Strobelt, RecipeNLG) | +0.0007 [-0.0063, +0.0073] | no | 0.9248 |
| RecipeBERT (alexdseo, Recipe1M+) − CookBERT (Strobelt, RecipeNLG) | -0.0090 [-0.0163, -0.0020] | **yes** | 0.01586 |

## Caveats

- **MLM here is the Week-10 protocol**: structured text, whole-word 100%-[MASK], 256 tokens. Checkpoints trained on plain text with 80/10/10 masking are off-distribution for it, so a higher perplexity there is expected and does not measure their quality on their own format.
- **bert-base + contrastive is not 'contrastive alone'**: that arm also received the same 10k steps of recipe-text MLM as every other P1 arm, so it is a small recipe adaptation plus contrastive.
- **Retrieval is zero-shot and scored on plain-text views**; FoodoBERT-v1 was trained on a structured format, so its own continuation on plain text (the P1 MLM-only control) already moves it; the matched control, not v1, is the right reference for the contrastive effect.
- **Few-shot size 800 runs on 3 of 5 folds**, so its pooled set is smaller.
- Cuisine labels are weak (keyword-matched); FoodBase overlaps RecipeNLG (999/1000 near-duplicates).
