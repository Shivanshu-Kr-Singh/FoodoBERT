# Week 10 — CPU smoke test (all reachable models x all 3 tasks)

**Gate:** `week10_harness_runs_end_to_end_per_model_per_task` — **PASSED**

Sizes used: {'n_silver_sentences': 40, 'n_train_recipes': 40, 'n_eval_recipes': 20, 'n_mlm_docs': 20}

## Model x task matrix

| Model | Task | Pass/Fail | Wall clock (s) | Numbers (meaningless at this scale) |
| --- | --- | --- | --- | --- |
| BERT-base (uncased, stock) | ner | PASS | 23.74 | micro_f1=0.0007, macro_f1=0.0005, process_f1=0.0019, n_train_sentences=40, n_gold_eval_sentences=1000, wall_clock_seconds=7.8 |
| BERT-base (uncased, stock) | cuisine | PASS | 103.27 | accuracy=0.25, macro_f1=0.05, n_train_recipes=40, n_eval_recipes=20, wall_clock_seconds=11.2 |
| BERT-base (uncased, stock) | mlm | PASS | 7.55 | eval_loss=6.0096, perplexity=407.3143, top1_accuracy=0.1649, n_docs=20, wall_clock_seconds=1.6 |
| FoodoBERT-v1 (ours, Week 8 DAPT) | ner | PASS | 14.56 | micro_f1=0.0094, macro_f1=0.0065, process_f1=0.0261, n_train_sentences=40, n_gold_eval_sentences=1000, wall_clock_seconds=4.3 |
| FoodoBERT-v1 (ours, Week 8 DAPT) | cuisine | PASS | 11.64 | accuracy=0.25, macro_f1=0.0568, n_train_recipes=40, n_eval_recipes=20, wall_clock_seconds=8.3 |
| FoodoBERT-v1 (ours, Week 8 DAPT) | mlm | PASS | 5.68 | eval_loss=0.9846, perplexity=2.6766, top1_accuracy=0.7636, n_docs=20, wall_clock_seconds=2.1 |
| RecipeBERT (alexdseo, Recipe1M+) | ner | PASS | 16.45 | micro_f1=0.0, macro_f1=0.0, process_f1=0.0, n_train_sentences=40, n_gold_eval_sentences=1000, wall_clock_seconds=4.7 |
| RecipeBERT (alexdseo, Recipe1M+) | cuisine | PASS | 13.56 | accuracy=0.1, macro_f1=0.0263, n_train_recipes=40, n_eval_recipes=20, wall_clock_seconds=9.1 |
| RecipeBERT (alexdseo, Recipe1M+) | mlm | PASS | 6.07 | eval_loss=2.5909, perplexity=13.3412, top1_accuracy=0.5503, n_docs=20, wall_clock_seconds=1.8 |
| CookBERT (Strobelt, RecipeNLG) | ner | PASS | 15.16 | micro_f1=0.0, macro_f1=0.0, process_f1=0.0, n_train_sentences=40, n_gold_eval_sentences=1000, wall_clock_seconds=5.2 |
| CookBERT (Strobelt, RecipeNLG) | cuisine | PASS | 11.89 | accuracy=0.25, macro_f1=0.05, n_train_recipes=40, n_eval_recipes=20, wall_clock_seconds=8.5 |
| CookBERT (Strobelt, RecipeNLG) | mlm | PASS | 5.46 | eval_loss=2.893, perplexity=18.0482, top1_accuracy=0.5085, n_docs=20, wall_clock_seconds=1.8 |

**Total wall-clock across all stages: 235.0s (3.9 min).**
