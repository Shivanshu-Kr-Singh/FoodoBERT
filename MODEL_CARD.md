# Model Card: FoodoBERT-v1

## Model
- Base: `bert-base-uncased`, continued with masked-language-model pretraining (Week 8, 2 epochs, max length 512) on the structured RecipeNLG corpus (1,782,865 training documents). Added tokens: `[RECIPE]`, `[INGREDIENT]`, `[PROCESS]`, `[INSTRUCTIONS]`.
- Task heads: NER (INGREDIENT, PROCESS, STATE, UTENSIL), fine-tuned on silver labels. Checkpoints: `models/foodobert_v1_ner` (gold micro F1 0.6211, single run) and `models/foodobert_v1_ner_small` (0.6114). There is no v2 model.
- Intended use: research on recipe text, extracting entities into the knowledge graph. Not for dietary, allergy or health decisions.

## Results (details: `evaluation/final_results.md`)
| Test | BERT-base | FoodoBERT-v1 | CookBERT | RecipeBERT |
|---|---|---|---|---|
| Gold NER micro F1 (3 seeds) | 0.6169 | 0.6121 | 0.6153 | 0.6145 |
| Few-shot NER F1, 300 sentences | 0.9056 | 0.9358 | 0.9450 | 0.9349 |
| Cuisine accuracy (weak labels) | 0.8543 | 0.8680 | 0.8673 | 0.8583 |
| Retrieval MRR, title to instructions | 0.0180 | 0.1060 | 0.0355 | 0.0617 |

- Full-data gold NER: all models are within 0.005 F1. Stock BERT-base is slightly ahead of FoodoBERT-v1 and the gap is significant.
- MLM perplexity is 2.31 for FoodoBERT-v1. This protocol uses FoodoBERT's own text format and is unfair to the other models.
- Honesty checks (`evaluation/honesty_checks.md`): token ECE 0.0979, ECE on gold-entity tokens 0.2912, F1 0.5598 with 15% typos, F1 0.576 with punctuation removed. Most errors are missed entities (1127 missed vs 1559 correct).

## Limitations
- The gold set is annotated by an LLM and is not human-verified.
- Cuisine labels are weak keyword labels. Cuisine scores measure fit to a heuristic.
- NER is trained on silver labels. Silver pre-fill scores 0.603 F1 against gold, and the NER models land near 0.61. This is a ceiling set by label quality.
- Downstream transfer was negative in Week 9 and Phase 3. Adding contrastive training raised retrieval MRR (title to instructions 0.1387 to 0.6988) and cut few-shot NER at 100 sentences (0.7340 to 0.6800) and grounding AUC (0.8692 to 0.8248). These arms are single seed.
- The ingredient category lexicon is rule-based. 17% of ingredients (4,609 of 27,027) fall in `OtherFood`.
- The KG is built from a 20K random-recipe sample.
- KG embeddings after longer GPU training: RotatE MRR 0.173, ComplEx 0.088 (first 40-epoch run: 0.034 and 0.0003). The popularity baseline is still better on every relation, so link prediction is a negative result. RotatE neighbors share the food category 32% of the time (chance 10%), which suits substitution, but the demo's substitution currently uses FoodoBERT embeddings filtered by the KG.
- No fair comparison against other backbones (for example ModernBERT) was done. External models use their published checkpoints, not a matched training budget.
- Not run: GLUE forgetting, CKA, Foodoscope OOD, human substitution judgment.
- English text only. Case changes have no effect because the tokenizer is uncased.
