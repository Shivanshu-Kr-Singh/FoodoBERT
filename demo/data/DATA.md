# Data files

Everything here is small and read-only at run time. Nothing is downloaded when the app starts, except the optional NER model.

| File | What it is | Origin |
|---|---|---|
| `sample_kg.nt` | Knowledge graph of 300 recipes in N-Triples (about 66,000 triples, 9.5 MB). Recipes, reified ingredient specifications, ordered steps, processes, utensils, dietary labels, cuisine labels. | Sample of the FoodoBERT knowledge graph, copied unchanged. |
| `ontology.ttl` | The FoodoBERT recipe ontology (OWL, Turtle). The Explore tab shows its class tree. | Copied unchanged. |
| `usda_links.tsv` | The 500 most frequent ingredient names linked to a USDA FoodData Central food (exact or alias match). | Copied unchanged. |
| `usda_nutrients.json` | Per 100 g Energy, Protein, Fat, Carbohydrate, Fiber, Sugar and Sodium for the linked foods. | Copied unchanged (USDA FoodData Central, public domain). |
| `vocab_slim.json` | Top 5,000 ingredient terms by recipe count, plus every canonical ingredient name in `sample_kg.nt`: `{"terms": [[name, recipe_count], ...]}`. Used only to report whether an extracted ingredient is a known vocabulary term. | Derived from the full ingredient vocabulary (about 59 MB, not shipped) by `scripts/build_slim_data.py`. |
| `process_vocab.json` | 85 cooking-process terms with surface forms (bake, baked, baking, ...), category, confidence and corpus count. The rule-based extractor and the model path use it to map surface words to a canonical process. Terms are kept when confidence is "high" or corpus count is at least 1000. | Derived from the full cooking-process vocabulary by `scripts/build_slim_data.py`. |
| `examples.json` | Four recipes written by hand for this demo (not copied from any dataset). | Original. |
| `gold_metrics.json` | Optional. Metrics file of the FoodoBERT NER model (small CPU run). The About tab reads the micro F1 from it. | Copied from the model folder. |

## Rebuild the slim files

```
python scripts/build_slim_data.py \
    --ingredient-vocab <path>/ingredient_vocabulary.json \
    --process-vocab <path>/cooking_process_vocabulary.json \
    --sample-kg data/sample_kg.nt --out-dir data --top-n 5000
```

## Licences

- The sample knowledge graph and the vocabularies derive from RecipeNLG (CC BY-NC-SA, research use only). Only recipe titles and derived triples are shipped, no raw recipe text. Keep that licence in mind before any commercial use of the data files.
- USDA FoodData Central data is in the public domain.
- The code is MIT (see `LICENSE`).
