# Week 10 — FoodoBERT 4-model comparison

Models: `bert_base`, `foodobert_v1`, `recipebert`, `cookbert`

> **COMPLETE.** Every (model, seed) combination below actually ran. See the appendix for per-seed raw numbers.

## Headline table

| Model | NER F1 (mean±std) | Process F1 (mean±std) | Classification F1 (mean±std) |
| --- | --- | --- | --- |
| BERT-base (uncased, stock) | 0.62 ± 0.00 | 0.57 ± 0.00 | 0.85 ± 0.00 |
| FoodoBERT-v1 (ours, Week 8 DAPT) | 0.61 ± 0.00 | 0.57 ± 0.00 | 0.86 ± 0.00 |
| RecipeBERT (alexdseo, Recipe1M+) | 0.61 ± 0.00 | 0.57 ± 0.00 | 0.85 ± 0.00 |
| CookBERT (Strobelt, RecipeNLG) | 0.62 ± 0.00 | 0.57 ± 0.00 | 0.86 ± 0.00 |

NER F1 = micro F1 over the 4 silver labels (INGREDIENT, PROCESS, STATE, UTENSIL) on the 1,000-sentence gold test set. Process F1 = the PROCESS label's own F1 (the entity type most central to the "does entity-aware masking help" research question). Classification F1 = macro F1 on the weak-label cuisine eval split. CUISINE is reported as `n/a` everywhere in the NER breakdown -- there are no silver training spans or gold spans for it.

## Per-entity-type NER breakdown

| Model | INGREDIENT | PROCESS | STATE | UTENSIL | micro | macro | token acc |
| --- | --- | --- | --- | --- | --- | --- | --- |
| BERT-base (uncased, stock) | 0.63 ± 0.00 | 0.57 ± 0.00 | 0.42 ± 0.01 | 0.76 ± 0.00 | 0.62 ± 0.00 | 0.60 ± 0.00 | 0.84 ± 0.00 |
| FoodoBERT-v1 (ours, Week 8 DAPT) | 0.62 ± 0.00 | 0.57 ± 0.00 | 0.42 ± 0.01 | 0.76 ± 0.00 | 0.61 ± 0.00 | 0.59 ± 0.00 | 0.84 ± 0.00 |
| RecipeBERT (alexdseo, Recipe1M+) | 0.63 ± 0.00 | 0.57 ± 0.00 | 0.42 ± 0.01 | 0.76 ± 0.00 | 0.61 ± 0.00 | 0.59 ± 0.00 | 0.84 ± 0.00 |
| CookBERT (Strobelt, RecipeNLG) | 0.63 ± 0.00 | 0.57 ± 0.00 | 0.42 ± 0.01 | 0.76 ± 0.00 | 0.62 ± 0.00 | 0.59 ± 0.00 | 0.84 ± 0.00 |

CUISINE: `n/a` for every model -- zero gold spans, zero silver training spans (never predicted or scored).

## Compute-matched confirmation

- **NER:** every model/seed fine-tunes on the IDENTICAL 100,000 silver sentences (silver_seed=42, sampled once across all 10 shards) for 3 epoch(s) at lr=3e-05, batch=16, max_length=128 -- only the model/tokenizer differs.
- **Cuisine:** every model/seed fine-tunes on the IDENTICAL 100,000-recipe stratified-capped sample (sample_seed=42, max_class_share=0.4) for 2 epoch(s) at lr=3e-05, batch=16, max_length=256 -- only the model/tokenizer differs. WEAK LABELS -- no hand-verified gold cuisine set exists.
- **MLM eval:** every model gets ONE deterministic pass (mask_seed=42, no fine-tuning, no seed averaging) over the IDENTICAL 2,000 held-out val documents at max_length=256 -- shorter than FoodoBERT-v1's own 512 DAPT training length, so this is a fair CROSS-MODEL comparison at 256 tokens, not any one model's own best achievable score.

Total fine-tune runs this comparison launches: 24 (12 NER + 12 cuisine), plus 4 MLM evals (one per model, no seed loop).

## MLM perplexity / accuracy (no fine-tuning)

| Model | eval_loss | perplexity | top-1 accuracy | n_docs | n_tokens_masked |
| --- | --- | --- | --- | --- | --- |
| BERT-base (uncased, stock) | 5.8469 | 346.1502 | 0.1749 | 2000 | 51027 |
| FoodoBERT-v1 (ours, Week 8 DAPT) | 0.8386 | 2.3132 | 0.7992 | 2000 | 39266 |
| RecipeBERT (alexdseo, Recipe1M+) | 2.6512 | 14.1708 | 0.5277 | 2000 | 51027 |
| CookBERT (Strobelt, RecipeNLG) | 2.8408 | 17.1297 | 0.5036 | 2000 | 48018 |

Single deterministic pass per model (mask_seed=42), not averaged over seeds -- there is no fine-tuning in this task.

## Caveats

- **Cuisine labels are weak, not hand-verified.** They come from keyword-matching title + ingredient signatures (`src/extraction/cuisine.py`), not human annotation. Unlike the 1,000-sentence hand-curated gold NER test set, no gold cuisine test set exists.
- **CookBERT and RecipeBERT have likely seen much of this eval text before, as unlabeled pretraining data.** CookBERT was itself pretrained on most of RecipeNLG's instructions (the same source corpus this project's gold NER sentences and cuisine eval recipes come from); RecipeBERT was pretrained on Recipe1M+, which RecipeNLG derives from. Neither saw these as LABELED gold/training pairs, but both plausibly saw the raw text as unlabeled pretraining data -- a real caveat on how to interpret any external-model win or loss here.
- **MLM eval max_length=256 is shorter than FoodoBERT-v1's own 512 DAPT training length** (and likely longer than CookBERT's native training length) -- chosen as a fair common context window for a CROSS-MODEL comparison, not anyone's own best achievable score.
- **NER/cuisine predictions never re-tokenize gold text**: NER predicts on the FIXED gold tokens via the first-subword convention; cuisine trains/evaluates on instructions text only (title/ingredient names excluded on purpose -- see `src/evaluation/cuisine_finetune.py`).

## Appendix — per-seed raw numbers

### NER
| Model | Seed | micro F1 | macro F1 | INGREDIENT | PROCESS | STATE | UTENSIL | token acc | wall clock (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BERT-base (uncased, stock) | 42 | 0.6180 | 0.5954 | 0.6358 | 0.5666 | 0.4178 | 0.7614 | 0.8423 | 513.5 |
| BERT-base (uncased, stock) | 43 | 0.6161 | 0.5937 | 0.6324 | 0.5670 | 0.4178 | 0.7577 | 0.8421 | 471.3 |
| BERT-base (uncased, stock) | 44 | 0.6167 | 0.5978 | 0.6323 | 0.5660 | 0.4317 | 0.7614 | 0.8418 | 516.3 |
| FoodoBERT-v1 (ours, Week 8 DAPT) | 42 | 0.6127 | 0.5923 | 0.6239 | 0.5662 | 0.4178 | 0.7614 | 0.8399 | 475.7 |
| FoodoBERT-v1 (ours, Week 8 DAPT) | 43 | 0.6124 | 0.5907 | 0.6229 | 0.5667 | 0.4107 | 0.7624 | 0.8408 | 485.2 |
| FoodoBERT-v1 (ours, Week 8 DAPT) | 44 | 0.6112 | 0.5932 | 0.6199 | 0.5657 | 0.4248 | 0.7624 | 0.8401 | 506.4 |
| RecipeBERT (alexdseo, Recipe1M+) | 42 | 0.6161 | 0.5959 | 0.6315 | 0.5660 | 0.4248 | 0.7614 | 0.8413 | 451.6 |
| RecipeBERT (alexdseo, Recipe1M+) | 43 | 0.6133 | 0.5910 | 0.6267 | 0.5654 | 0.4107 | 0.7614 | 0.8416 | 503.2 |
| RecipeBERT (alexdseo, Recipe1M+) | 44 | 0.6142 | 0.5968 | 0.6254 | 0.5660 | 0.4317 | 0.7641 | 0.8405 | 519.6 |
| CookBERT (Strobelt, RecipeNLG) | 42 | 0.6143 | 0.5932 | 0.6284 | 0.5657 | 0.4178 | 0.7608 | 0.8407 | 458.3 |
| CookBERT (Strobelt, RecipeNLG) | 43 | 0.6159 | 0.5929 | 0.6326 | 0.5651 | 0.4107 | 0.7634 | 0.8410 | 491.9 |
| CookBERT (Strobelt, RecipeNLG) | 44 | 0.6157 | 0.5954 | 0.6312 | 0.5660 | 0.4248 | 0.7597 | 0.8409 | 511.6 |

### Cuisine
| Model | Seed | accuracy | macro F1 | micro F1 | n_train | n_eval | wall clock (s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| BERT-base (uncased, stock) | 42 | 0.8590 | 0.8490 | 0.8590 | 100000 | 1000 | 1012.2 |
| BERT-base (uncased, stock) | 43 | 0.8510 | 0.8454 | 0.8510 | 100000 | 1000 | 1013.7 |
| BERT-base (uncased, stock) | 44 | 0.8540 | 0.8424 | 0.8540 | 100000 | 1000 | 1013.5 |
| FoodoBERT-v1 (ours, Week 8 DAPT) | 42 | 0.8740 | 0.8612 | 0.8740 | 100000 | 1000 | 1014.0 |
| FoodoBERT-v1 (ours, Week 8 DAPT) | 43 | 0.8650 | 0.8550 | 0.8650 | 100000 | 1000 | 1015.6 |
| FoodoBERT-v1 (ours, Week 8 DAPT) | 44 | 0.8720 | 0.8623 | 0.8720 | 100000 | 1000 | 1014.5 |
| RecipeBERT (alexdseo, Recipe1M+) | 42 | 0.8590 | 0.8466 | 0.8590 | 100000 | 1000 | 1015.6 |
| RecipeBERT (alexdseo, Recipe1M+) | 43 | 0.8620 | 0.8466 | 0.8620 | 100000 | 1000 | 1016.0 |
| RecipeBERT (alexdseo, Recipe1M+) | 44 | 0.8630 | 0.8480 | 0.8630 | 100000 | 1000 | 1016.1 |
| CookBERT (Strobelt, RecipeNLG) | 42 | 0.8660 | 0.8518 | 0.8660 | 100000 | 1000 | 1007.0 |
| CookBERT (Strobelt, RecipeNLG) | 43 | 0.8680 | 0.8558 | 0.8680 | 100000 | 1000 | 1007.9 |
| CookBERT (Strobelt, RecipeNLG) | 44 | 0.8700 | 0.8579 | 0.8700 | 100000 | 1000 | 1005.4 |
