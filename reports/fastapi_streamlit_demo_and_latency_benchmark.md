# Week 13e: serving (FastAPI + Streamlit)
Code: `src/serving/api.py`, `app.py`, `benchmark.py`; test `tests/test_serving_api.py` (TestClient, pipeline calls stubbed; passes).
## Endpoints
`GET /health`, `POST /extract` (text or ingredients/instructions -> entities), `POST /substitute` (ingredient, k), `POST /retrieve` (ingredients, processes, diet, k, alpha). The NER model and the `kg.nt` index (3K recipes, co-occurrence vectors) load lazily on first use and are cached. NER dir: `models/foodobert_v1_ner` if it has a tokenizer, else `foodobert_v1_ner_small` (used here; the GPU model's tokenizer files are not on the Mac). `/extract` runs with USDA linking off.
## Run
- API: `.venv/bin/python -m uvicorn src.serving.api:app --port 8000`
- UI: `.venv/bin/streamlit run src/serving/app.py` (env `FOODOBERT_API` changes the API URL)
- Benchmark: `.venv/bin/python -m src.serving.benchmark --spawn --n 50` (starts and stops its own server), or `--pid <uvicorn pid>` against a running one.
## Benchmark (actual run, Mac CPU, 50 sequential requests per endpoint after 3 warm-ups, `foodobert_v1_ner_small`)
| Endpoint | p50 ms | p95 ms | req/s |
|---|---|---|---|
| health | 0.8 | 1.0 | 348.6 |
| extract | 19.4 | 20.4 | 44.8 |
| substitute | 1.2 | 1.5 | 290.4 |
| retrieve | 25.4 | 70.7 | 30.8 |

Peak server RSS: 998 MB. Single client, no concurrency; model and KG load time is excluded by the warm-up.
## Notes
NL-to-SPARQL was skipped (optional). No uvicorn process was left after the run. The Streamlit UI was not launched during verification.
