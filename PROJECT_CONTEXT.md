# FoodoBERT: Project Context

See `README.md` for the overview. Limits of the results are in `MODEL_CARD.md` and `DATASHEET.md`.

## Weeks 11-14

What exists:
- Ontology (`ontology/`, SHACL shapes, FoodOn mappings), 37 of 37 competency questions pass.
- Knowledge graph (`src/kg/`): 3K-recipe `kg.nt` locally, 20K-recipe `kg_20k.nt` on the GPU server.
- Entity linking to USDA (`src/linking/`), 226 of the top 500 ingredients linked.
- KG embeddings (RotatE, ComplEx) trained on the GPU server. After longer training RotatE reaches MRR 0.173 and ComplEx 0.088; both stay below the popularity baseline on link prediction. RotatE neighbors are useful for substitution (same-category@10 0.32 vs 0.10).
- Forward pipeline (NER, normalize, link, graph): `src/pipeline/forward.py`.
- Neuro-symbolic loop (`src/pipeline/loop.py`), substitution v2 and hybrid retrieval (`substitute.py`, `retrieve.py`).
- FastAPI service and Streamlit UI (`src/serving/`).
- Final evaluation and honesty checks.

Reports:
- Results: `evaluation/final_results.md`, `evaluation/honesty_checks.md`.
- Weekly: `reports/week11_ontology_report.md`, `reports/week12_kg_report.md`, `reports/week13_*.md`.
- Cards: `MODEL_CARD.md`, `DATASHEET.md`.

Run:
- API: `.venv/bin/python -m uvicorn src.serving.api:app --port 8000`
- UI: `.venv/bin/streamlit run src/serving/app.py` (set `FOODOBERT_API` to change the API URL)
- KG checks: `make kg-check` (reasoner, competency questions and SHACL on `kg.nt`)
