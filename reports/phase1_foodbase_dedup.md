# Phase 1 / E3 prerequisite — FoodBase ↔ RecipeNLG near-duplicate check

FoodBase (CookBERT's NER benchmark) recipes come from Allrecipes; RecipeNLG (FoodoBERT's pretraining corpus) includes many Allrecipes recipes. This measures how many FoodBase recipes have a near-duplicate in RecipeNLG — a contamination caveat on any FoodoBERT win on FoodBase (the NER LABELS are never seen in pretraining, but the raw text may be).

- FoodBase recipes: 1000
- RecipeNLG recipes streamed: 2,231,142
- MinHash/LSH params: {'num_perm': 128, 'bands': 32, 'shingle_size': 3}
- Near-duplicates at Jaccard ≥ 0.5: **999 (99.9%)**

### Best-match Jaccard distribution (per FoodBase recipe)

| Threshold | FoodBase recipes with a RecipeNLG match ≥ threshold |
| --- | --- |
| >=0.9 | 994 |
| >=0.7 | 999 |
| >=0.5 | 999 |
| >=0.3 | 999 |
