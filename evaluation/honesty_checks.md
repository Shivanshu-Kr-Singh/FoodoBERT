# Week 14 honesty checks (NER head)

Model: `models/foodobert_v1_ner_small`. Gold test: 1000 sentences, LLM-annotated (not human-verified). Scoring: strict span match, labels INGREDIENT, PROCESS, STATE, UTENSIL. Base micro F1 **0.6114**. Inference only, CPU, batch 8, seed 13.

Note: `models/foodobert_v1_ner` (F1 0.6211) has a truncated model.safetensors on this machine (12 MB), so the documented fallback `foodobert_v1_ner_small` was used.

## 1. Per-cuisine audit
Groups come from the **weak** keyword-based cuisine label of the sentence's recipe, not from human annotation. Small groups give noisy F1.

| Cuisine (weak) | Sentences | Gold spans | F1 |
|---|---|---|---|
| (no weak label) | 640 | 1828 | 0.6193 |
| Italian | 95 | 306 | 0.5736 |
| Greek | 82 | 248 | 0.5986 |
| American | 64 | 168 | 0.6531 |
| Chinese | 55 | 191 | 0.5959 |
| Mexican | 32 | 110 | 0.6105 |
| Indian | 21 | 71 | 0.5714 |
| Thai | 5 | 23 | 0.5556 |
| French | 4 | 16 | 0.6154 |
| Japanese | 2 | 0 | 0.0 |

## 2. Calibration (token level)
ECE (10 equal-width bins, all 11988 tokens, confidence = softmax max of the first subword): **0.0979**. Mean confidence 0.9433 vs token accuracy 0.8467. ECE on gold-entity tokens only (3472): 0.2912.

| Bin | n | Mean conf | Accuracy |
|---|---|---|---|
| (0.0,0.1] | 0 | None | None |
| (0.1,0.2] | 0 | None | None |
| (0.2,0.3] | 5 | 0.2697 | 0.4 |
| (0.3,0.4] | 49 | 0.3597 | 0.3265 |
| (0.4,0.5] | 161 | 0.4625 | 0.5031 |
| (0.5,0.6] | 330 | 0.5494 | 0.5061 |
| (0.6,0.7] | 365 | 0.6504 | 0.5233 |
| (0.7,0.8] | 454 | 0.7529 | 0.6982 |
| (0.8,0.9] | 658 | 0.8539 | 0.6869 |
| (0.9,1.0] | 9966 | 0.9927 | 0.8954 |

## 3. Robustness (micro F1 on perturbed gold tokens, tags kept aligned)
Case changes have zero effect because the tokenizer lowercases its input (uncased vocabulary), so this is not evidence of case robustness learned by the model.

| Perturbation | F1 | Change |
|---|---|---|
| lowercase | 0.6114 | +0.0000 |
| uppercase | 0.6114 | +0.0000 |
| typos_15pct | 0.5598 | -0.0516 |
| quantity_unit_noise | 0.6058 | -0.0056 |
| punctuation_removed | 0.576 | -0.0354 |

## 4. Error taxonomy (span level, 4 silver labels)

| Type | Count |
|---|---|
| correct | 1559 |
| missed | 1127 |
| spurious | 228 |
| boundary_error | 178 |
| type_confusion | 69 |
| boundary_and_type | 28 |

Examples (gold/pred spans are `(label, start, end)` token indices):
- **missed**: "Let stand in fridge for at least 1 week ." gold=['UTENSIL', 3, 3] pred=[]
- **missed**: "Pour melted butter on top of cake mix ." gold=['PROCESS', 0, 0] pred=[]
- **missed**: "Thaw , wash and remove giblets from hens ." gold=['PROCESS', 0, 0] pred=[]
- **boundary_and_type**: "Pour melted butter on top of cake mix ." gold=['INGREDIENT', 6, 7] pred=[['PROCESS', 7, 7]]
- **boundary_and_type**: "Pour into prepared pie shell ." gold=['INGREDIENT', 3, 4] pred=[['UTENSIL', 3, 3], ['UTENSIL', 4, 4]]
- **boundary_and_type**: "Spread cool whip on top ." gold=['INGREDIENT', 1, 2] pred=[['PROCESS', 1, 1], ['PROCESS', 2, 2]]
- **spurious**: "Sprinkle lightly with more cheese ." gold=None pred=[['PROCESS', 1, 1]]
- **spurious**: "Bake at 350 ° for 30 minutes or until brown ." gold=None pred=[['PROCESS', 9, 9]]
- **spurious**: "Keep the surface lightly dusted with flour if the dough is too sticky to handle ." gold=None pred=[['STATE', 3, 3]]
- **boundary_error**: "Sprinkle with lettuce , black olives and cheese ." gold=['INGREDIENT', 4, 5] pred=[['INGREDIENT', 4, 4]]
- **boundary_error**: "Stir in tomato sauce , Italian seasoning and Tabasco ." gold=['PROCESS', 0, 0] pred=[['PROCESS', 0, 1]]
- **boundary_error**: "Stir in tomato sauce , Italian seasoning and Tabasco ." gold=['INGREDIENT', 5, 6] pred=[['INGREDIENT', 5, 5], ['PROCESS', 6, 6]]
- **type_confusion**: "Dissolve Jell-O in boiling water ; stir in remaining ingredients ." gold=['STATE', 3, 3] pred=[['PROCESS', 3, 3]]
- **type_confusion**: "Add to creamed mixture ." gold=['STATE', 2, 2] pred=[['PROCESS', 2, 2]]
- **type_confusion**: "Salt and pepper chicken ." gold=['PROCESS', 0, 0] pred=[['INGREDIENT', 0, 0]]

## Skipped
- **GLUE forgetting**: SKIPPED. Needs the pre-/post-adaptation BERT GLUE fine-tuning runs (training/GPU).
- **CKA**: SKIPPED. Needs hidden states from baseline and adapted models side by side plus a layer-wise comparison run, out of scope for NER-head-only inference.
- **Foodoscope OOD**: SKIPPED. Needs the external Foodoscope data, which is not in this workspace.
