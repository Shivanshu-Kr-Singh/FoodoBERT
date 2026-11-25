# Datasheet: FoodoBERT data

## Source corpus
- RecipeNLG (Bień et al., INLG 2020), 2,231,142 recipes, 7 columns (id, title, ingredients, instructions, link, source, ner). File `full_dataset.csv`, about 2.29 GB.
- License: CC BY-NC-SA. Research use only. Code is MIT.
- Sources: web-scraped ("Gathered", about 74%) and Recipes1M (about 26%).
- Reports: `reports/week1_dataset_report.md`, `reports/week2_quality_report.md`, `reports/week3_preprocessing_report.md`, `reports/week4_corpus_report.md`.

## Derived data
| Item | Description | Report |
|---|---|---|
| Structured corpus | `corpus/structured/train.txt`, 1,782,865 training documents | `reports/week4_corpus_report.md` |
| Splits | train, val, test by recipe, no shared content hash between gold and train/val | `reports/gold_ner_annotation.md` |
| Silver NER set | Weak-supervision labels from train partition only | `reports/week6_annotation_report.md` |
| Gold NER set | 1,000 test sentences, 997 recipes, 11,988 tokens, 2,961 spans (INGREDIENT 1,371; PROCESS 1,055; UTENSIL 420; STATE 115; CUISINE 0) | `reports/gold_ner_annotation.md` |
| Knowledge graph | `knowledge_graph/triples/kg.nt` (3K recipes, 530,045 triples) and `kg_20k.nt` (20K recipes, 3,385,055 triples, 27,027 ingredients) | `reports/week12_kg_report.md` |
| USDA links | 226 of top 500 ingredients linked, audited precision 38/50 = 0.76 | `reports/usda_link_audit.md` |

## Known issues
- Gold labels were produced by an LLM and were not human-verified. The self-agreement on the 150-sentence overlap is 1.000, which does not measure correctness.
- Silver labels are noisy. Against gold they score micro F1 0.603.
- Cuisine labels are weak keyword labels. 640 of 1,000 gold sentences have none.
- The KG comes from a 20K random-recipe sample, not the full corpus.
- Ingredient categories come from a rule-based lexicon. 17% are `OtherFood`.
- The USDA link audit was done by an AI agent, not a human.
- 999 of 1,000 FoodBase recipes have a near-duplicate in RecipeNLG, so FoodBase NER scores are contaminated.
- Recipes may contain scraped text from third-party sites. Do not redistribute the raw data.
- `kg_20k.nt` is 486 MB and is not tracked in the repo (see `.gitignore`).
