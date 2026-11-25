# Phase 1 / E5 — Label-free probes (retrieval + step-order)

Models: `bert_base`, `recipebert`, `cookbert`, `foodobert_v1`, `foodobert_p0_control`, `foodobert_p0_hygiene`, `foodobert_p1_mlm_control`, `foodobert_p1_contrastive`, `cookbert_p1_contrastive`, `bertbase_p1_contrastive`, `foodobert_p2_grounding`

> **Note (brief):** the Mereddy PDF similarity benchmark is deliberately NOT run — its test set leaks 99.9% into training (research report §1.4). Cited, not reproduced.

> **Exposure caveat:** FoodoBERT saw 0 of these test recipes; CookBERT saw ~95% of RecipeNLG instructions and RecipeBERT up to ~27%. A FoodoBERT win on title directions despite that points to its structured training format, not exposure (report §5.1).

## Cross-view retrieval (zero-shot, frozen encoder)

Sampled 2000 test-partition recipes; 2000 bootstrap resamples, 95% CI.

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

Paired MRR differences:

| Model A − Model B | Δ MRR [95% CI] | significant |
| --- | --- | --- |
| BERT-base (uncased, stock) − RecipeBERT (alexdseo, Recipe1M+) | -0.0437 [-0.0513, -0.0365] | **yes** |
| BERT-base (uncased, stock) − CookBERT (Strobelt, RecipeNLG) | -0.0175 [-0.0230, -0.0118] | **yes** |
| BERT-base (uncased, stock) − FoodoBERT-v1 (ours, Week 8 DAPT) | -0.0880 [-0.0977, -0.0788] | **yes** |
| BERT-base (uncased, stock) − FoodoBERT-v1 + 25k MLM, Week-8 style (P0 control) | -0.0884 [-0.0985, -0.0787] | **yes** |
| BERT-base (uncased, stock) − FoodoBERT-v1 + 25k MLM, hygiene (P0) | -0.0807 [-0.0903, -0.0712] | **yes** |
| BERT-base (uncased, stock) − FoodoBERT-v1 + 10k MLM only (P1 control) | -0.1207 [-0.1316, -0.1096] | **yes** |
| BERT-base (uncased, stock) − FoodoBERT-v1 + MLM + contrastive (P1) | -0.6808 [-0.6976, -0.6643] | **yes** |
| BERT-base (uncased, stock) − CookBERT + MLM + contrastive (P1 baseline) | -0.6842 [-0.7005, -0.6678] | **yes** |
| BERT-base (uncased, stock) − bert-base + MLM + contrastive (P1 baseline) | -0.6509 [-0.6677, -0.6340] | **yes** |
| BERT-base (uncased, stock) − FoodoBERT-v1 + MLM + grounding/swap (P2) | -0.0320 [-0.0382, -0.0259] | **yes** |
| RecipeBERT (alexdseo, Recipe1M+) − CookBERT (Strobelt, RecipeNLG) | +0.0262 [+0.0189, +0.0336] | **yes** |
| RecipeBERT (alexdseo, Recipe1M+) − FoodoBERT-v1 (ours, Week 8 DAPT) | -0.0443 [-0.0532, -0.0357] | **yes** |
| RecipeBERT (alexdseo, Recipe1M+) − FoodoBERT-v1 + 25k MLM, Week-8 style (P0 control) | -0.0447 [-0.0545, -0.0350] | **yes** |
| RecipeBERT (alexdseo, Recipe1M+) − FoodoBERT-v1 + 25k MLM, hygiene (P0) | -0.0370 [-0.0462, -0.0275] | **yes** |
| RecipeBERT (alexdseo, Recipe1M+) − FoodoBERT-v1 + 10k MLM only (P1 control) | -0.0770 [-0.0869, -0.0670] | **yes** |
| RecipeBERT (alexdseo, Recipe1M+) − FoodoBERT-v1 + MLM + contrastive (P1) | -0.6371 [-0.6554, -0.6191] | **yes** |
| RecipeBERT (alexdseo, Recipe1M+) − CookBERT + MLM + contrastive (P1 baseline) | -0.6405 [-0.6586, -0.6231] | **yes** |
| RecipeBERT (alexdseo, Recipe1M+) − bert-base + MLM + contrastive (P1 baseline) | -0.6072 [-0.6251, -0.5892] | **yes** |
| RecipeBERT (alexdseo, Recipe1M+) − FoodoBERT-v1 + MLM + grounding/swap (P2) | +0.0117 [+0.0028, +0.0206] | **yes** |
| CookBERT (Strobelt, RecipeNLG) − FoodoBERT-v1 (ours, Week 8 DAPT) | -0.0705 [-0.0796, -0.0611] | **yes** |
| CookBERT (Strobelt, RecipeNLG) − FoodoBERT-v1 + 25k MLM, Week-8 style (P0 control) | -0.0709 [-0.0801, -0.0615] | **yes** |
| CookBERT (Strobelt, RecipeNLG) − FoodoBERT-v1 + 25k MLM, hygiene (P0) | -0.0632 [-0.0728, -0.0536] | **yes** |
| CookBERT (Strobelt, RecipeNLG) − FoodoBERT-v1 + 10k MLM only (P1 control) | -0.1032 [-0.1139, -0.0927] | **yes** |
| CookBERT (Strobelt, RecipeNLG) − FoodoBERT-v1 + MLM + contrastive (P1) | -0.6633 [-0.6807, -0.6457] | **yes** |
| CookBERT (Strobelt, RecipeNLG) − CookBERT + MLM + contrastive (P1 baseline) | -0.6667 [-0.6835, -0.6497] | **yes** |
| CookBERT (Strobelt, RecipeNLG) − bert-base + MLM + contrastive (P1 baseline) | -0.6334 [-0.6507, -0.6160] | **yes** |
| CookBERT (Strobelt, RecipeNLG) − FoodoBERT-v1 + MLM + grounding/swap (P2) | -0.0144 [-0.0217, -0.0072] | **yes** |
| FoodoBERT-v1 (ours, Week 8 DAPT) − FoodoBERT-v1 + 25k MLM, Week-8 style (P0 control) | -0.0004 [-0.0059, +0.0054] | no |
| FoodoBERT-v1 (ours, Week 8 DAPT) − FoodoBERT-v1 + 25k MLM, hygiene (P0) | +0.0073 [+0.0000, +0.0149] | **yes** |
| FoodoBERT-v1 (ours, Week 8 DAPT) − FoodoBERT-v1 + 10k MLM only (P1 control) | -0.0327 [-0.0400, -0.0253] | **yes** |
| FoodoBERT-v1 (ours, Week 8 DAPT) − FoodoBERT-v1 + MLM + contrastive (P1) | -0.5928 [-0.6110, -0.5753] | **yes** |
| FoodoBERT-v1 (ours, Week 8 DAPT) − CookBERT + MLM + contrastive (P1 baseline) | -0.5962 [-0.6148, -0.5784] | **yes** |
| FoodoBERT-v1 (ours, Week 8 DAPT) − bert-base + MLM + contrastive (P1 baseline) | -0.5629 [-0.5815, -0.5442] | **yes** |
| FoodoBERT-v1 (ours, Week 8 DAPT) − FoodoBERT-v1 + MLM + grounding/swap (P2) | +0.0561 [+0.0468, +0.0658] | **yes** |
| FoodoBERT-v1 + 25k MLM, Week-8 style (P0 control) − FoodoBERT-v1 + 25k MLM, hygiene (P0) | +0.0077 [-0.0003, +0.0159] | no |
| FoodoBERT-v1 + 25k MLM, Week-8 style (P0 control) − FoodoBERT-v1 + 10k MLM only (P1 control) | -0.0323 [-0.0404, -0.0239] | **yes** |
| FoodoBERT-v1 + 25k MLM, Week-8 style (P0 control) − FoodoBERT-v1 + MLM + contrastive (P1) | -0.5924 [-0.6106, -0.5749] | **yes** |
| FoodoBERT-v1 + 25k MLM, Week-8 style (P0 control) − CookBERT + MLM + contrastive (P1 baseline) | -0.5958 [-0.6146, -0.5785] | **yes** |
| FoodoBERT-v1 + 25k MLM, Week-8 style (P0 control) − bert-base + MLM + contrastive (P1 baseline) | -0.5625 [-0.5810, -0.5439] | **yes** |
| FoodoBERT-v1 + 25k MLM, Week-8 style (P0 control) − FoodoBERT-v1 + MLM + grounding/swap (P2) | +0.0564 [+0.0468, +0.0669] | **yes** |
| FoodoBERT-v1 + 25k MLM, hygiene (P0) − FoodoBERT-v1 + 10k MLM only (P1 control) | -0.0400 [-0.0476, -0.0323] | **yes** |
| FoodoBERT-v1 + 25k MLM, hygiene (P0) − FoodoBERT-v1 + MLM + contrastive (P1) | -0.6001 [-0.6180, -0.5823] | **yes** |
| FoodoBERT-v1 + 25k MLM, hygiene (P0) − CookBERT + MLM + contrastive (P1 baseline) | -0.6035 [-0.6216, -0.5860] | **yes** |
| FoodoBERT-v1 + 25k MLM, hygiene (P0) − bert-base + MLM + contrastive (P1 baseline) | -0.5702 [-0.5887, -0.5527] | **yes** |
| FoodoBERT-v1 + 25k MLM, hygiene (P0) − FoodoBERT-v1 + MLM + grounding/swap (P2) | +0.0487 [+0.0396, +0.0581] | **yes** |
| FoodoBERT-v1 + 10k MLM only (P1 control) − FoodoBERT-v1 + MLM + contrastive (P1) | -0.5601 [-0.5790, -0.5421] | **yes** |
| FoodoBERT-v1 + 10k MLM only (P1 control) − CookBERT + MLM + contrastive (P1 baseline) | -0.5635 [-0.5828, -0.5457] | **yes** |
| FoodoBERT-v1 + 10k MLM only (P1 control) − bert-base + MLM + contrastive (P1 baseline) | -0.5302 [-0.5490, -0.5114] | **yes** |
| FoodoBERT-v1 + 10k MLM only (P1 control) − FoodoBERT-v1 + MLM + grounding/swap (P2) | +0.0887 [+0.0787, +0.0994] | **yes** |
| FoodoBERT-v1 + MLM + contrastive (P1) − CookBERT + MLM + contrastive (P1 baseline) | -0.0034 [-0.0121, +0.0053] | no |
| FoodoBERT-v1 + MLM + contrastive (P1) − bert-base + MLM + contrastive (P1 baseline) | +0.0299 [+0.0201, +0.0400] | **yes** |
| FoodoBERT-v1 + MLM + contrastive (P1) − FoodoBERT-v1 + MLM + grounding/swap (P2) | +0.6488 [+0.6319, +0.6665] | **yes** |
| CookBERT + MLM + contrastive (P1 baseline) − bert-base + MLM + contrastive (P1 baseline) | +0.0333 [+0.0234, +0.0435] | **yes** |
| CookBERT + MLM + contrastive (P1 baseline) − FoodoBERT-v1 + MLM + grounding/swap (P2) | +0.6523 [+0.6355, +0.6699] | **yes** |
| bert-base + MLM + contrastive (P1 baseline) − FoodoBERT-v1 + MLM + grounding/swap (P2) | +0.6189 [+0.6022, +0.6372] | **yes** |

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

Paired MRR differences:

| Model A − Model B | Δ MRR [95% CI] | significant |
| --- | --- | --- |
| BERT-base (uncased, stock) − RecipeBERT (alexdseo, Recipe1M+) | -0.0671 [-0.0764, -0.0579] | **yes** |
| BERT-base (uncased, stock) − CookBERT (Strobelt, RecipeNLG) | -0.0848 [-0.0949, -0.0748] | **yes** |
| BERT-base (uncased, stock) − FoodoBERT-v1 (ours, Week 8 DAPT) | -0.0745 [-0.0839, -0.0651] | **yes** |
| BERT-base (uncased, stock) − FoodoBERT-v1 + 25k MLM, Week-8 style (P0 control) | -0.0544 [-0.0631, -0.0453] | **yes** |
| BERT-base (uncased, stock) − FoodoBERT-v1 + 25k MLM, hygiene (P0) | -0.0622 [-0.0705, -0.0546] | **yes** |
| BERT-base (uncased, stock) − FoodoBERT-v1 + 10k MLM only (P1 control) | -0.1569 [-0.1703, -0.1441] | **yes** |
| BERT-base (uncased, stock) − FoodoBERT-v1 + MLM + contrastive (P1) | -0.8009 [-0.8155, -0.7862] | **yes** |
| BERT-base (uncased, stock) − CookBERT + MLM + contrastive (P1 baseline) | -0.7911 [-0.8052, -0.7764] | **yes** |
| BERT-base (uncased, stock) − bert-base + MLM + contrastive (P1 baseline) | -0.7841 [-0.7991, -0.7697] | **yes** |
| BERT-base (uncased, stock) − FoodoBERT-v1 + MLM + grounding/swap (P2) | +0.0174 [+0.0127, +0.0223] | **yes** |
| RecipeBERT (alexdseo, Recipe1M+) − CookBERT (Strobelt, RecipeNLG) | -0.0177 [-0.0273, -0.0081] | **yes** |
| RecipeBERT (alexdseo, Recipe1M+) − FoodoBERT-v1 (ours, Week 8 DAPT) | -0.0074 [-0.0177, +0.0032] | no |
| RecipeBERT (alexdseo, Recipe1M+) − FoodoBERT-v1 + 25k MLM, Week-8 style (P0 control) | +0.0127 [+0.0021, +0.0238] | **yes** |
| RecipeBERT (alexdseo, Recipe1M+) − FoodoBERT-v1 + 25k MLM, hygiene (P0) | +0.0049 [-0.0046, +0.0138] | no |
| RecipeBERT (alexdseo, Recipe1M+) − FoodoBERT-v1 + 10k MLM only (P1 control) | -0.0897 [-0.1019, -0.0785] | **yes** |
| RecipeBERT (alexdseo, Recipe1M+) − FoodoBERT-v1 + MLM + contrastive (P1) | -0.7338 [-0.7496, -0.7175] | **yes** |
| RecipeBERT (alexdseo, Recipe1M+) − CookBERT + MLM + contrastive (P1 baseline) | -0.7239 [-0.7392, -0.7077] | **yes** |
| RecipeBERT (alexdseo, Recipe1M+) − bert-base + MLM + contrastive (P1 baseline) | -0.7170 [-0.7331, -0.7004] | **yes** |
| RecipeBERT (alexdseo, Recipe1M+) − FoodoBERT-v1 + MLM + grounding/swap (P2) | +0.0845 [+0.0747, +0.0946] | **yes** |
| CookBERT (Strobelt, RecipeNLG) − FoodoBERT-v1 (ours, Week 8 DAPT) | +0.0103 [+0.0014, +0.0192] | **yes** |
| CookBERT (Strobelt, RecipeNLG) − FoodoBERT-v1 + 25k MLM, Week-8 style (P0 control) | +0.0304 [+0.0217, +0.0393] | **yes** |
| CookBERT (Strobelt, RecipeNLG) − FoodoBERT-v1 + 25k MLM, hygiene (P0) | +0.0225 [+0.0139, +0.0311] | **yes** |
| CookBERT (Strobelt, RecipeNLG) − FoodoBERT-v1 + 10k MLM only (P1 control) | -0.0721 [-0.0836, -0.0608] | **yes** |
| CookBERT (Strobelt, RecipeNLG) − FoodoBERT-v1 + MLM + contrastive (P1) | -0.7161 [-0.7321, -0.7006] | **yes** |
| CookBERT (Strobelt, RecipeNLG) − CookBERT + MLM + contrastive (P1 baseline) | -0.7063 [-0.7217, -0.6913] | **yes** |
| CookBERT (Strobelt, RecipeNLG) − bert-base + MLM + contrastive (P1 baseline) | -0.6993 [-0.7151, -0.6833] | **yes** |
| CookBERT (Strobelt, RecipeNLG) − FoodoBERT-v1 + MLM + grounding/swap (P2) | +0.1021 [+0.0924, +0.1123] | **yes** |
| FoodoBERT-v1 (ours, Week 8 DAPT) − FoodoBERT-v1 + 25k MLM, Week-8 style (P0 control) | +0.0201 [+0.0152, +0.0257] | **yes** |
| FoodoBERT-v1 (ours, Week 8 DAPT) − FoodoBERT-v1 + 25k MLM, hygiene (P0) | +0.0123 [+0.0052, +0.0192] | **yes** |
| FoodoBERT-v1 (ours, Week 8 DAPT) − FoodoBERT-v1 + 10k MLM only (P1 control) | -0.0823 [-0.0930, -0.0724] | **yes** |
| FoodoBERT-v1 (ours, Week 8 DAPT) − FoodoBERT-v1 + MLM + contrastive (P1) | -0.7264 [-0.7424, -0.7106] | **yes** |
| FoodoBERT-v1 (ours, Week 8 DAPT) − CookBERT + MLM + contrastive (P1 baseline) | -0.7165 [-0.7319, -0.7009] | **yes** |
| FoodoBERT-v1 (ours, Week 8 DAPT) − bert-base + MLM + contrastive (P1 baseline) | -0.7095 [-0.7260, -0.6938] | **yes** |
| FoodoBERT-v1 (ours, Week 8 DAPT) − FoodoBERT-v1 + MLM + grounding/swap (P2) | +0.0919 [+0.0820, +0.1014] | **yes** |
| FoodoBERT-v1 + 25k MLM, Week-8 style (P0 control) − FoodoBERT-v1 + 25k MLM, hygiene (P0) | -0.0078 [-0.0161, -0.0004] | **yes** |
| FoodoBERT-v1 + 25k MLM, Week-8 style (P0 control) − FoodoBERT-v1 + 10k MLM only (P1 control) | -0.1025 [-0.1140, -0.0917] | **yes** |
| FoodoBERT-v1 + 25k MLM, Week-8 style (P0 control) − FoodoBERT-v1 + MLM + contrastive (P1) | -0.7465 [-0.7615, -0.7312] | **yes** |
| FoodoBERT-v1 + 25k MLM, Week-8 style (P0 control) − CookBERT + MLM + contrastive (P1 baseline) | -0.7367 [-0.7514, -0.7218] | **yes** |
| FoodoBERT-v1 + 25k MLM, Week-8 style (P0 control) − bert-base + MLM + contrastive (P1 baseline) | -0.7297 [-0.7452, -0.7139] | **yes** |
| FoodoBERT-v1 + 25k MLM, Week-8 style (P0 control) − FoodoBERT-v1 + MLM + grounding/swap (P2) | +0.0718 [+0.0633, +0.0805] | **yes** |
| FoodoBERT-v1 + 25k MLM, hygiene (P0) − FoodoBERT-v1 + 10k MLM only (P1 control) | -0.0946 [-0.1044, -0.0853] | **yes** |
| FoodoBERT-v1 + 25k MLM, hygiene (P0) − FoodoBERT-v1 + MLM + contrastive (P1) | -0.7387 [-0.7534, -0.7231] | **yes** |
| FoodoBERT-v1 + 25k MLM, hygiene (P0) − CookBERT + MLM + contrastive (P1 baseline) | -0.7288 [-0.7438, -0.7137] | **yes** |
| FoodoBERT-v1 + 25k MLM, hygiene (P0) − bert-base + MLM + contrastive (P1 baseline) | -0.7218 [-0.7376, -0.7064] | **yes** |
| FoodoBERT-v1 + 25k MLM, hygiene (P0) − FoodoBERT-v1 + MLM + grounding/swap (P2) | +0.0796 [+0.0711, +0.0884] | **yes** |
| FoodoBERT-v1 + 10k MLM only (P1 control) − FoodoBERT-v1 + MLM + contrastive (P1) | -0.6441 [-0.6606, -0.6264] | **yes** |
| FoodoBERT-v1 + 10k MLM only (P1 control) − CookBERT + MLM + contrastive (P1 baseline) | -0.6342 [-0.6508, -0.6169] | **yes** |
| FoodoBERT-v1 + 10k MLM only (P1 control) − bert-base + MLM + contrastive (P1 baseline) | -0.6272 [-0.6440, -0.6089] | **yes** |
| FoodoBERT-v1 + 10k MLM only (P1 control) − FoodoBERT-v1 + MLM + grounding/swap (P2) | +0.1742 [+0.1616, +0.1880] | **yes** |
| FoodoBERT-v1 + MLM + contrastive (P1) − CookBERT + MLM + contrastive (P1 baseline) | +0.0099 [+0.0020, +0.0169] | **yes** |
| FoodoBERT-v1 + MLM + contrastive (P1) − bert-base + MLM + contrastive (P1 baseline) | +0.0169 [+0.0083, +0.0254] | **yes** |
| FoodoBERT-v1 + MLM + contrastive (P1) − FoodoBERT-v1 + MLM + grounding/swap (P2) | +0.8183 [+0.8046, +0.8323] | **yes** |
| CookBERT + MLM + contrastive (P1 baseline) − bert-base + MLM + contrastive (P1 baseline) | +0.0070 [-0.0012, +0.0157] | no |
| CookBERT + MLM + contrastive (P1 baseline) − FoodoBERT-v1 + MLM + grounding/swap (P2) | +0.8084 [+0.7946, +0.8222] | **yes** |
| bert-base + MLM + contrastive (P1 baseline) − FoodoBERT-v1 + MLM + grounding/swap (P2) | +0.8014 [+0.7871, +0.8155] | **yes** |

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

Paired MRR differences:

| Model A − Model B | Δ MRR [95% CI] | significant |
| --- | --- | --- |
| BERT-base (uncased, stock) − RecipeBERT (alexdseo, Recipe1M+) | -0.0579 [-0.0672, -0.0483] | **yes** |
| BERT-base (uncased, stock) − CookBERT (Strobelt, RecipeNLG) | -0.0171 [-0.0250, -0.0088] | **yes** |
| BERT-base (uncased, stock) − FoodoBERT-v1 (ours, Week 8 DAPT) | -0.0892 [-0.0994, -0.0788] | **yes** |
| BERT-base (uncased, stock) − FoodoBERT-v1 + 25k MLM, Week-8 style (P0 control) | -0.0971 [-0.1078, -0.0863] | **yes** |
| BERT-base (uncased, stock) − FoodoBERT-v1 + 25k MLM, hygiene (P0) | -0.0514 [-0.0604, -0.0423] | **yes** |
| BERT-base (uncased, stock) − FoodoBERT-v1 + 10k MLM only (P1 control) | -0.0918 [-0.1018, -0.0816] | **yes** |
| BERT-base (uncased, stock) − FoodoBERT-v1 + MLM + contrastive (P1) | -0.5888 [-0.6068, -0.5703] | **yes** |
| BERT-base (uncased, stock) − CookBERT + MLM + contrastive (P1 baseline) | -0.5816 [-0.5994, -0.5629] | **yes** |
| BERT-base (uncased, stock) − bert-base + MLM + contrastive (P1 baseline) | -0.5682 [-0.5859, -0.5500] | **yes** |
| BERT-base (uncased, stock) − FoodoBERT-v1 + MLM + grounding/swap (P2) | +0.0062 [-0.0005, +0.0140] | no |
| RecipeBERT (alexdseo, Recipe1M+) − CookBERT (Strobelt, RecipeNLG) | +0.0408 [+0.0313, +0.0502] | **yes** |
| RecipeBERT (alexdseo, Recipe1M+) − FoodoBERT-v1 (ours, Week 8 DAPT) | -0.0313 [-0.0398, -0.0229] | **yes** |
| RecipeBERT (alexdseo, Recipe1M+) − FoodoBERT-v1 + 25k MLM, Week-8 style (P0 control) | -0.0393 [-0.0482, -0.0308] | **yes** |
| RecipeBERT (alexdseo, Recipe1M+) − FoodoBERT-v1 + 25k MLM, hygiene (P0) | +0.0064 [-0.0015, +0.0145] | no |
| RecipeBERT (alexdseo, Recipe1M+) − FoodoBERT-v1 + 10k MLM only (P1 control) | -0.0339 [-0.0422, -0.0257] | **yes** |
| RecipeBERT (alexdseo, Recipe1M+) − FoodoBERT-v1 + MLM + contrastive (P1) | -0.5309 [-0.5495, -0.5121] | **yes** |
| RecipeBERT (alexdseo, Recipe1M+) − CookBERT + MLM + contrastive (P1 baseline) | -0.5238 [-0.5418, -0.5045] | **yes** |
| RecipeBERT (alexdseo, Recipe1M+) − bert-base + MLM + contrastive (P1 baseline) | -0.5104 [-0.5291, -0.4909] | **yes** |
| RecipeBERT (alexdseo, Recipe1M+) − FoodoBERT-v1 + MLM + grounding/swap (P2) | +0.0641 [+0.0546, +0.0743] | **yes** |
| CookBERT (Strobelt, RecipeNLG) − FoodoBERT-v1 (ours, Week 8 DAPT) | -0.0721 [-0.0821, -0.0622] | **yes** |
| CookBERT (Strobelt, RecipeNLG) − FoodoBERT-v1 + 25k MLM, Week-8 style (P0 control) | -0.0801 [-0.0907, -0.0700] | **yes** |
| CookBERT (Strobelt, RecipeNLG) − FoodoBERT-v1 + 25k MLM, hygiene (P0) | -0.0344 [-0.0439, -0.0250] | **yes** |
| CookBERT (Strobelt, RecipeNLG) − FoodoBERT-v1 + 10k MLM only (P1 control) | -0.0747 [-0.0845, -0.0648] | **yes** |
| CookBERT (Strobelt, RecipeNLG) − FoodoBERT-v1 + MLM + contrastive (P1) | -0.5717 [-0.5894, -0.5537] | **yes** |
| CookBERT (Strobelt, RecipeNLG) − CookBERT + MLM + contrastive (P1 baseline) | -0.5646 [-0.5828, -0.5470] | **yes** |
| CookBERT (Strobelt, RecipeNLG) − bert-base + MLM + contrastive (P1 baseline) | -0.5512 [-0.5695, -0.5328] | **yes** |
| CookBERT (Strobelt, RecipeNLG) − FoodoBERT-v1 + MLM + grounding/swap (P2) | +0.0233 [+0.0152, +0.0311] | **yes** |
| FoodoBERT-v1 (ours, Week 8 DAPT) − FoodoBERT-v1 + 25k MLM, Week-8 style (P0 control) | -0.0079 [-0.0135, -0.0025] | **yes** |
| FoodoBERT-v1 (ours, Week 8 DAPT) − FoodoBERT-v1 + 25k MLM, hygiene (P0) | +0.0378 [+0.0305, +0.0451] | **yes** |
| FoodoBERT-v1 (ours, Week 8 DAPT) − FoodoBERT-v1 + 10k MLM only (P1 control) | -0.0026 [-0.0091, +0.0042] | no |
| FoodoBERT-v1 (ours, Week 8 DAPT) − FoodoBERT-v1 + MLM + contrastive (P1) | -0.4996 [-0.5181, -0.4806] | **yes** |
| FoodoBERT-v1 (ours, Week 8 DAPT) − CookBERT + MLM + contrastive (P1 baseline) | -0.4924 [-0.5106, -0.4739] | **yes** |
| FoodoBERT-v1 (ours, Week 8 DAPT) − bert-base + MLM + contrastive (P1 baseline) | -0.4791 [-0.4977, -0.4601] | **yes** |
| FoodoBERT-v1 (ours, Week 8 DAPT) − FoodoBERT-v1 + MLM + grounding/swap (P2) | +0.0954 [+0.0853, +0.1065] | **yes** |
| FoodoBERT-v1 + 25k MLM, Week-8 style (P0 control) − FoodoBERT-v1 + 25k MLM, hygiene (P0) | +0.0457 [+0.0378, +0.0537] | **yes** |
| FoodoBERT-v1 + 25k MLM, Week-8 style (P0 control) − FoodoBERT-v1 + 10k MLM only (P1 control) | +0.0053 [-0.0024, +0.0130] | no |
| FoodoBERT-v1 + 25k MLM, Week-8 style (P0 control) − FoodoBERT-v1 + MLM + contrastive (P1) | -0.4917 [-0.5102, -0.4729] | **yes** |
| FoodoBERT-v1 + 25k MLM, Week-8 style (P0 control) − CookBERT + MLM + contrastive (P1 baseline) | -0.4845 [-0.5033, -0.4660] | **yes** |
| FoodoBERT-v1 + 25k MLM, Week-8 style (P0 control) − bert-base + MLM + contrastive (P1 baseline) | -0.4711 [-0.4892, -0.4519] | **yes** |
| FoodoBERT-v1 + 25k MLM, Week-8 style (P0 control) − FoodoBERT-v1 + MLM + grounding/swap (P2) | +0.1033 [+0.0926, +0.1147] | **yes** |
| FoodoBERT-v1 + 25k MLM, hygiene (P0) − FoodoBERT-v1 + 10k MLM only (P1 control) | -0.0404 [-0.0478, -0.0324] | **yes** |
| FoodoBERT-v1 + 25k MLM, hygiene (P0) − FoodoBERT-v1 + MLM + contrastive (P1) | -0.5374 [-0.5554, -0.5187] | **yes** |
| FoodoBERT-v1 + 25k MLM, hygiene (P0) − CookBERT + MLM + contrastive (P1 baseline) | -0.5302 [-0.5486, -0.5117] | **yes** |
| FoodoBERT-v1 + 25k MLM, hygiene (P0) − bert-base + MLM + contrastive (P1 baseline) | -0.5168 [-0.5347, -0.4984] | **yes** |
| FoodoBERT-v1 + 25k MLM, hygiene (P0) − FoodoBERT-v1 + MLM + grounding/swap (P2) | +0.0576 [+0.0490, +0.0673] | **yes** |
| FoodoBERT-v1 + 10k MLM only (P1 control) − FoodoBERT-v1 + MLM + contrastive (P1) | -0.4970 [-0.5156, -0.4783] | **yes** |
| FoodoBERT-v1 + 10k MLM only (P1 control) − CookBERT + MLM + contrastive (P1 baseline) | -0.4898 [-0.5078, -0.4716] | **yes** |
| FoodoBERT-v1 + 10k MLM only (P1 control) − bert-base + MLM + contrastive (P1 baseline) | -0.4764 [-0.4944, -0.4572] | **yes** |
| FoodoBERT-v1 + 10k MLM only (P1 control) − FoodoBERT-v1 + MLM + grounding/swap (P2) | +0.0980 [+0.0877, +0.1087] | **yes** |
| FoodoBERT-v1 + MLM + contrastive (P1) − CookBERT + MLM + contrastive (P1 baseline) | +0.0071 [-0.0021, +0.0161] | no |
| FoodoBERT-v1 + MLM + contrastive (P1) − bert-base + MLM + contrastive (P1 baseline) | +0.0205 [+0.0106, +0.0305] | **yes** |
| FoodoBERT-v1 + MLM + contrastive (P1) − FoodoBERT-v1 + MLM + grounding/swap (P2) | +0.5950 [+0.5772, +0.6131] | **yes** |
| CookBERT + MLM + contrastive (P1 baseline) − bert-base + MLM + contrastive (P1 baseline) | +0.0134 [+0.0033, +0.0234] | **yes** |
| CookBERT + MLM + contrastive (P1 baseline) − FoodoBERT-v1 + MLM + grounding/swap (P2) | +0.5878 [+0.5694, +0.6064] | **yes** |
| bert-base + MLM + contrastive (P1 baseline) − FoodoBERT-v1 + MLM + grounding/swap (P2) | +0.5745 [+0.5558, +0.5919] | **yes** |

## Step-order probe (frozen encoder + logistic head)

15904 consecutive step-pair examples (11090 train / 4814 test, recipe-disjoint). Chance = 0.5.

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
