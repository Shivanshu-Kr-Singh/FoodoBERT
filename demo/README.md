# FoodoBERT demo (lite)

A small Streamlit app for [FoodoBERT](https://github.com/Shivanshu-Kr-Singh/FoodoBERT), a recipe-text NER model with an ontology and a knowledge graph (KG) behind it. It works on a 300-recipe sample KG, so the whole folder is about 9 MB.

**Live demo:** see the link in the [root README](../README.md). Deployment steps for Streamlit Community Cloud are in [DEPLOY_STREAMLIT.md](DEPLOY_STREAMLIT.md).

## Tabs

- **Extract:** paste a recipe and get ingredients, cooking processes, states and utensils, USDA nutrient matches and a recipe graph.
- **Substitute:** suggest replacements for an ingredient, filtered by the KG (vegetarian, vegan, gluten free).
- **Retrieve:** find sample recipes for a set of ingredients, with an explanation for each hit.
- **Explore:** run ready-made SPARQL queries on the sample KG.
- **About:** limits, model metrics, data licence, how to enable the model locally.

## Run it locally

```bash
cd demo
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && streamlit run app.py
```

Python 3.12 is recommended (3.11 also works). `requirements.txt` has no torch, so the install is small.

## Rule-based extractor on Streamlit Cloud

The FoodoBERT NER model needs torch and transformers, which do not fit in the memory of the free Streamlit Community Cloud. The hosted demo therefore runs the **rule-based extractor** (ingredient parser, cooking-process vocabulary, word lists). It never invents model output: confidence shows as `rule`, and a banner says "Running the rule-based fallback; the FoodoBERT NER model is not loaded". Substitute, Retrieve and Explore do not use the model and behave the same either way.

## Use the NER model locally (optional)

Train or obtain a token-classification model folder (see the root README, step "NER head"), then:

```bash
pip install torch transformers
FOODOBERT_NER_MODEL=/path/to/foodobert_v1_ner streamlit run app.py
```

`FOODOBERT_NER_MODEL` can also be a Hugging Face Hub model id. If it is unset or the model cannot be loaded, the app uses the rules and the banner says why.

## Layout

- `app.py`: the Streamlit app
- `foodobert_demo/`: parser, NER wrapper, KG index, substitution, retrieval, graph drawing, queries
- `data/`: sample KG (`sample_kg.nt`), ontology, slim vocabulary, USDA links, examples, metrics (see `data/DATA.md`)
- `scripts/build_slim_data.py`: rebuilds the slim vocabulary from the full one
- `.python-version`: recommended Python version (3.12). Streamlit Cloud takes the version from Advanced settings, not from this file.

## Licence and data

Code: MIT (see the [LICENSE](../LICENSE) in the repository root). The sample KG derives from RecipeNLG, which is licensed CC BY-NC-SA, so the data is for research and non-commercial use. See `data/DATA.md`.

Author: Shivanshu Kumar Singh.
