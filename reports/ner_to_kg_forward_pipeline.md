# Week 13a: forward pipeline (NER -> normalize -> link -> graph)

Code: `src/pipeline/forward.py` (`run_forward`), evaluation `src/pipeline/eval_forward.py`, test `tests/test_forward_pipeline.py`.
NER model: `models/foodobert_v1_ner_small` (local fallback: foodobert_v1 fine-tuned on 2000 silver sentences, 1 epoch, gold micro F1 0.6114). The GPU model `foodobert_v1_ner` (F1 0.6211) could not be copied: the link to the GPU host stalled at about 9 of 436 MB. Re-run with `--model models/foodobert_v1_ner` once it arrives. Run on CPU.

## Held-out sample
200 recipes, seed 2024. Candidates are drawn by byte-offset sampling of `recipes_clean.jsonl` (same method as the KG build). Any recipe whose id is in the 20k KG sample (`sample_lines(20000, 13)`, a superset of the 3K sample behind `kg.nt`) is skipped. Recipes need non-empty ingredient and instruction lists.

## Results
| Metric | Value |
|---|---|
| Triples produced | 38362 (191.8 per recipe) |
| Entities | 5744 {'INGREDIENT': 2586, 'PROCESS': 1989, 'UTENSIL': 656, 'STATE': 513} |
| Mean entity confidence | 0.7533 |
| Ingredient mentions | 2586 |
| KG link rate (ingredient in `kg.nt` vocabulary) | 92.6% |
| USDA link rate (ingredient mentions) | 78.7% |
| Process link rate (surface form in process vocabulary) | 91.2% |

## Agreement with parsed ingredient lists
Recipe-level set comparison of normalized names against `normalize_name(ingredients_parsed[].name)`, micro-averaged.

| Predicted from | Precision | Recall | F1 |
|---|---|---|---|
| ingredient lines + instructions | 0.5232 | 0.4734 | 0.4971 |
| ingredient lines only | 0.5958 | 0.4139 | 0.4885 |

The parsed list is a rule-based parser's output, not human gold, so this measures agreement and not accuracy. Low recall is expected: the NER head is trained on short silver sentences, misses many ingredient-line names, and the parser name is often a longer phrase than the NER span.
