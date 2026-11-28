# FoodoBERT

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)
[![CI](https://github.com/Shivanshu-Kr-Singh/FoodoBERT/actions/workflows/ci.yml/badge.svg)](https://github.com/Shivanshu-Kr-Singh/FoodoBERT/actions/workflows/ci.yml)

**A BERT model adapted to recipe text, plus a food ontology and knowledge graph that check its output.**

Full title: *FoodoBERT: Construction of a Domain-Adapted BERT and Ontology-Based Knowledge Graph using RecipeDB*. B.Tech Research Project, IIIT-Delhi. Advisor: Prof. Ganesh Bhimanna Bagler.

<!-- Replace demo.gif with a screen recording of the Streamlit demo, or with a screenshot of the KG viewer (save it in docs/images/ and update the path). -->
![demo](demo.gif)

**Live demo:** [placeholder: add the streamlit.app link here after deploying `demo/`, see `demo/DEPLOY_STREAMLIT.md`. It will be hosted on Streamlit Community Cloud and runs the rule-based extractor.]

![System overview](docs/images/architecture_overview.png)

## Features
- **Domain-adapted BERT.** FoodoBERT-v1 is BERT further pretrained on recipe text from Recipe2M+ (also known as RecipeNLG).
- **Ontology with checks.** An OWL ontology (a formal vocabulary of foods, steps and relations), checked by the HermiT reasoner and SHACL shapes (rules that flag invalid data).
- **Knowledge graph.** Recipes stored as subject-predicate-object triples, with USDA nutrient links: 3.4M triples from 20K recipes.
- **NER-to-graph pipeline with a feedback loop.** The model extracts ingredients and actions, links them to the graph, and ontology rules repair its wrong labels before retraining.
- **Demo.** A FastAPI service and a Streamlit UI for extraction, ingredient substitution and explainable retrieval.
## Results

All numbers come from [`evaluation/final_results.md`](evaluation/final_results.md) and the reports in [`reports/`](reports/).

| Area | Result |
|---|---|
| Masked-word task (predict a hidden word) | 80.25% accuracy, perplexity 2.20 for FoodoBERT-v1 |
| Zero-shot retrieval, MRR (rank of the right answer, title to steps) | FoodoBERT-v1 0.106, RecipeBERT 0.062, CookBERT 0.036, BERT 0.018 |
| NER micro F1 (finding ingredient and tool names in text) | BERT 0.617, RecipeBERT 0.615, CookBERT 0.615, FoodoBERT-v1 0.612 |
| Ontology | HermiT reasoner reports it consistent; 37/37 competency questions (test queries) pass; SHACL catches 4/4 injected errors |
| Knowledge graph | 3,385,055 triples from 20K recipes |
| Neuro-symbolic loop, gold F1 | 0.6435 with the loop vs 0.6297 plain (3 seeds) |
| API latency (median) | 19 ms extract, 25 ms retrieve |

## Honest limitations

- FoodoBERT-v1 wins at its own masked-word task and at zero-shot retrieval. On downstream tasks such as NER it mostly ties with the baselines.
- The contrastive, order-aware, grounding and salience training variants did not transfer to downstream tasks.
- The gold NER set was annotated by an LLM and has not been verified by humans.
- The knowledge graph is built from a 20K-recipe sample, not the full dataset.
- Model comparisons use a single seed. A controlled comparison under identical conditions is future work.

## Tech stack
PyTorch, Hugging Face Transformers, rdflib, owlready2 / HermiT, pySHACL, PyKEEN (optional GPU extra), FastAPI, Streamlit.
## Run it locally
Needs Python 3.10+. Java is needed only for the reasoner step. Steps 1 to 5 use the light dependencies (no torch) and work on a fresh clone without any model weights.
For a lightweight demo without torch, see [`demo/`](demo/) (`cd demo && pip install -r requirements.txt && streamlit run app.py`).
1. Clone the repo.
```bash
git clone https://github.com/Shivanshu-Kr-Singh/FoodoBERT.git
cd FoodoBERT
```
2. Create an environment and install the light dependencies (`make setup` does the same).
```bash
python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements-ci.txt
```
3. Run the unit tests. Some tests skip on a fresh clone because they need data or torch that are not in the repo.
```bash
python -m pytest -q --tb=short
```
4. View the included 300-recipe sample knowledge graph. This writes `reports/kg_view.html` and opens it in your browser (add `--no-open` to skip that).
```bash
python scripts/view_kg.py --kg knowledge_graph/triples/sample_kg.nt --title "Chilled Blueberry Soup"
```
5. Check the ontology and the sample graph: HermiT reasoner, competency questions and SHACL (needs Java). On the sample, 36 of the 37 competency questions can be answered; question 36 needs the full graph, so the check treats it as expected.
```bash
make kg-check
```
6. Install the full dependencies for the API and the UI. This pulls in torch, spaCy and Jupyter, so it is large.
```bash
pip install -r requirements.txt
```
7. Start the API, then the Streamlit app in a second terminal (set `FOODOBERT_API` if the API is not at `http://127.0.0.1:8000`).
```bash
python -m uvicorn src.serving.api:app --port 8000
streamlit run src/serving/app.py
```
The demo does not run out of the box, because three things it loads are not in the repo:
- **NER head (needed by Extract).** The API looks for a fine-tuned token-classification model in `models/foodobert_v1_ner`, or `models/foodobert_v1_ner_small` if the first has no tokenizer, or the folder in `FOODOBERT_NER_DIR`. There is no other fallback: without one, `/extract` returns an error. `/health` does not need it. Weights are not in the repo (`models/foodobert_v1/` holds only config and tokenizer files). The command that produces a head is below. It needs the pretrained FoodoBERT-v1 weights and the silver label shards (both not in the repo), and a GPU is advised for the default 20,000 sentences and 2 epochs. The reports describe a smaller CPU run (`--n 2000 --epochs 1 --out models/foodobert_v1_ner_small`) that the API picks up automatically.
- **Graph index (needed by Substitute and Retrieve).** These two tabs read `knowledge_graph/triples/kg.nt` (3K recipes, gitignored). Only the 300-recipe `sample_kg.nt` is in the repo. `python -m src.kg.build_kg` rebuilds a graph from `data/processed/recipes_clean.jsonl`, which is also not in the repo.
```bash
python -m src.pipeline.train_ner --model foodobert_v1 --n 20000 --epochs 2 --out models/foodobert_v1_ner
```
## Repository map

| Folder | Contents |
|---|---|
| `src/` | Python package: data, corpus, tokenization, training, extraction (NER), entity linking, KG, pipeline, serving, evaluation |
| `ontology/` | OWL ontology, SHACL shapes, FoodOn mappings |
| `knowledge_graph/` | SPARQL queries, competency-question results, `triples/sample_kg.nt` (300-recipe sample; the full graph is not included) |
| `evaluation/` | Final results, honesty checks, ablations, probes, ontology and KG evaluation |
| `scripts/` | Viewer, sample-KG builder, GPU launch scripts, slide helpers |
| `FoodoBERT_BTP_Report.pdf` | Project report (PDF, at the repo root) |
| `docs/` | Architecture page, images, planning notes |
| `tests/` | Unit tests (run in CI) |
| `configs/` | YAML configs for each training and evaluation run |

Other folders: `annotations/` (NER labels), `corpus/` and `tokenizer/` (corpus and vocabulary files), `reports/` (one report per project stage, raw result files), `experiments/` (run outputs), `notebooks/`.

## Author
Shivanshu Kumar Singh (2024533). This project was done by Shivanshu Kumar Singh under the guidance of Prof. Ganesh Bhimanna Bagler, IIIT-Delhi.

Advisor: Prof. Ganesh Bhimanna Bagler, IIIT-Delhi.
## Documentation

- [Project report (PDF)](FoodoBERT_BTP_Report.pdf)
- [Final slides (PPTX)](docs/FoodoBERT_final_slides.pptx)
- [Architecture](docs/architecture.md)
- [Model card](MODEL_CARD.md)
- [Datasheet](DATASHEET.md)
- [Documentation index](docs/README.md) and [Contributing](CONTRIBUTING.md)

Demo screenshots are not included yet. Add them under `docs/images/`.

## What I'd add next
- A controlled re-pretraining of all models under identical conditions, evaluated on human-verified gold labels.
- A hosted live demo with a larger sample knowledge graph, and more seeds for the feedback loop.

## Citation

Singh, S. K. *FoodoBERT: Construction of a Domain-Adapted BERT and Ontology-Based Knowledge Graph using RecipeDB*. B.Tech Research Project, IIIT-Delhi. Advisor: Prof. Ganesh Bhimanna Bagler.

## License and third-party data

Code is MIT licensed ([LICENSE](LICENSE)). Datasets and external models keep their own licenses and are not redistributed here:

- USDA FoodData Central: public domain.
- Recipe2M+ / RecipeNLG: used under its own terms (RecipeNLG is CC BY-NC-SA); the dataset is not included.
- FoodOn: its own open license; only mappings to it are included.
- CookBERT and RecipeBERT checkpoints: owned by their authors, fetched with `scripts/fetch_external_models.sh`, not included.
