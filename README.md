# FoodoBERT

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)
[![CI](https://github.com/<YOUR-GITHUB-USER>/<REPO>/actions/workflows/ci.yml/badge.svg)](https://github.com/<YOUR-GITHUB-USER>/<REPO>/actions/workflows/ci.yml)

**A BERT model adapted to recipe text, plus a food ontology and knowledge graph that check its output.**

Full title: *FoodoBERT: Construction of a Domain-Adapted BERT and Ontology-Based Knowledge Graph using RecipeDB*. B.Tech Research Project, IIIT-Delhi. Advisor: Prof. Ganesh Bhimanna Bagler.

![System overview](docs/images/architecture_overview.png)

## What it does

- **Domain-adapted BERT.** FoodoBERT-v1 is BERT further pretrained on recipe text from Recipe2M+ (also known as RecipeNLG), so it knows cooking vocabulary better than general BERT.
- **Ontology and knowledge graph.** An OWL ontology (a formal vocabulary of foods, steps and relations) and a knowledge graph (recipes stored as subject-predicate-object triples), with SHACL shapes (rules that flag invalid data).
- **Neuro-symbolic pipeline.** The model extracts ingredients and actions from recipe text, links them to the graph, and the ontology rules find errors that feed back into training. A FastAPI service and a Streamlit UI expose it.

## Results

All numbers come from [`evaluation/final_results.md`](evaluation/final_results.md) and the weekly reports in [`reports/`](reports/).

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

## Quick start

Needs Python 3.10+. Java is needed only for the reasoner step.

```bash
# 1. Create an environment and install the light dependencies (no torch)
python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements-ci.txt

# 2. Run the unit tests
python -m pytest -q --tb=short

# 3. View the included 300-recipe sample knowledge graph (writes an HTML page)
python scripts/view_kg.py --kg knowledge_graph/triples/sample_kg.nt --title chicken

# 4. Check ontology and graph: reasoner, competency questions, SHACL (needs Java)
make kg-check
```

On a fresh clone some tests skip because they need data or torch that are not in the repo. `make setup` does step 1.

To run the API and UI, install the full set (`pip install -r requirements.txt`) and put a FoodoBERT NER checkpoint in `models/foodobert_v1_ner` (weights are not in this repo):

```bash
python -m uvicorn src.serving.api:app --port 8000
streamlit run src/serving/app.py     # set FOODOBERT_API to change the API URL
```

## Repository map

| Folder | Contents |
|---|---|
| `src/` | Python package: data, corpus, tokenization, training, extraction (NER), entity linking, KG, pipeline, serving, evaluation |
| `ontology/` | OWL ontology, SHACL shapes, FoodOn mappings |
| `knowledge_graph/` | SPARQL queries, competency-question results, `triples/sample_kg.nt` (300-recipe sample; the full graph is not included) |
| `evaluation/` | Final results, honesty checks, ablations, probes, ontology and KG evaluation |
| `scripts/` | Viewer, sample-KG builder, GPU launch scripts, slide helpers |
| `report/` | LaTeX source and PDF of the project report |
| `docs/` | Architecture page, images, planning notes |
| `tests/` | Unit tests (run in CI) |
| `configs/` | YAML configs for each training and evaluation run |

Other folders: `annotations/` (NER labels), `corpus/` and `tokenizer/` (corpus and vocabulary files), `reports/` (weekly reports, raw result files, slides), `experiments/` (run outputs), `notebooks/`.

## Team and roles

| Name | Roll no. | Track |
|---|---|---|
| Shivanshu Kumar Singh | 2024533 | Model: pretraining, baselines, evaluation of the language model |
| Naveen Jangra | 2024375 | Knowledge: ontology, knowledge graph, embeddings |
| Ayush Bathra | 2024144 | Data and integration: data and labels, pipeline, demo, honesty checks |

Advisor: Prof. Ganesh Bhimanna Bagler, IIIT-Delhi.

## Documentation

- [Project report (PDF)](report/FoodoBERT_BTP_Report.pdf)
- [Final slides (PPTX)](reports/FoodoBERT_final_slides.pptx)
- [Architecture](docs/architecture.md)
- [Model card](MODEL_CARD.md)
- [Datasheet](DATASHEET.md)
- [Documentation index](docs/README.md) and [Contributing](CONTRIBUTING.md)

Demo screenshots are not included. See [`docs/images/README.md`](docs/images/README.md) for where to add them.

## Citation

See [`CITATION.cff`](CITATION.cff). GitHub shows a "Cite this repository" button from it.

## License and third-party data

Code is MIT licensed ([LICENSE](LICENSE)). Datasets and external models keep their own licenses and are not redistributed here:

- USDA FoodData Central: public domain.
- Recipe2M+ / RecipeNLG: used under its own terms (RecipeNLG is CC BY-NC-SA); the dataset is not included.
- FoodOn: its own open license; only mappings to it are included.
- CookBERT and RecipeBERT checkpoints: owned by their authors, fetched with `scripts/fetch_external_models.sh`, not included.
