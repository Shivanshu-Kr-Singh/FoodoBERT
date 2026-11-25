"""FastAPI service: /extract, /substitute, /retrieve, /health.

Run: .venv/bin/python -m uvicorn src.serving.api:app --port 8000
The NER model, KG index and vectors load lazily on first use and are cached.
Env: FOODOBERT_NER_DIR (default models/foodobert_v1_ner if it has a tokenizer, else foodobert_v1_ner_small).
"""
from __future__ import annotations

import os
import threading
from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[2]
app = FastAPI(title="FoodoBERT API")
_lock = threading.Lock()
_state: dict = {}


def _ner_dir() -> Path:
    env = os.environ.get("FOODOBERT_NER_DIR")
    if env:
        return Path(env)
    full = ROOT / "models/foodobert_v1_ner"
    return full if (full / "tokenizer.json").exists() else ROOT / "models/foodobert_v1_ner_small"


def get_ner():
    with _lock:
        if "ner" not in _state:
            from src.pipeline.forward import load_ner
            _state["ner"] = load_ner(_ner_dir())
    return _state["ner"]


def get_kg():
    with _lock:
        if "ix" not in _state:
            from src.pipeline.kg_index import get_vectors, load_index
            ix = load_index()  # kg.nt (3K recipes) only
            _state["ix"], _state["vec"] = ix, get_vectors(ix, "cooccurrence")
    return _state["ix"], _state["vec"]


class ExtractIn(BaseModel):
    text: str | None = None
    ingredients: list[str] = Field(default_factory=list)
    instructions: list[str] = Field(default_factory=list)


class SubstituteIn(BaseModel):
    ingredient: str
    k: int = Field(5, ge=1, le=50)


class RetrieveIn(BaseModel):
    ingredients: list[str]
    processes: list[str] = Field(default_factory=list)
    diet: list[str] = Field(default_factory=list)
    k: int = Field(5, ge=1, le=50)
    alpha: float = Field(0.5, ge=0, le=1)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "ner_dir": _ner_dir().name,
            "ner_loaded": "ner" in _state, "kg_loaded": "ix" in _state}


@app.post("/extract")
def extract(req: ExtractIn) -> dict:
    if not (req.text or req.ingredients or req.instructions):
        raise HTTPException(422, "give text, ingredients or instructions")
    from src.pipeline.forward import run_forward
    res = run_forward(req.text, ingredients=req.ingredients, instructions=req.instructions,
                      ner=get_ner(), link_usda=False)
    return {"entities": [asdict(e) for e in res.entities], "n_triples": len(res.graph)}


@app.post("/substitute")
def substitute_ep(req: SubstituteIn) -> dict:
    from src.pipeline.substitute import substitute
    ix, vec = get_kg()
    cands = substitute(req.ingredient, ix, vec, req.k)
    return {"ingredient": req.ingredient,
            "substitutes": [{"name": n, "score": float(s)} for n, s in cands]}


@app.post("/retrieve")
def retrieve_ep(req: RetrieveIn) -> dict:
    from src.pipeline.retrieve import retrieve
    ix, vec = get_kg()
    hits = retrieve(ix, vec, req.ingredients, req.processes, req.diet, req.k, req.alpha)
    return {"hits": [asdict(h) for h in hits]}
