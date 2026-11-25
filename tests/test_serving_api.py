from pathlib import Path

import pytest

if not Path("data/processed/cooking_process_vocabulary.json").exists():
    pytest.skip("needs gitignored data/processed/ artifacts", allow_module_level=True)

from fastapi.testclient import TestClient

import src.pipeline.forward as fwd
import src.pipeline.retrieve as ret
import src.pipeline.substitute as sub
from src.pipeline.forward import Entity, ForwardResult
from src.serving import api


def test_endpoints_with_stubs(monkeypatch):
    monkeypatch.setattr(api, "get_ner", lambda: None)
    monkeypatch.setattr(api, "get_kg", lambda: (object(), {}))
    res = ForwardResult(recipe_id="x", entities=[Entity("onion", "INGREDIENT", 0.9, 0, "text")])
    monkeypatch.setattr(fwd, "run_forward", lambda *a, **k: res)
    monkeypatch.setattr(sub, "substitute", lambda *a, **k: [("margarine", 0.8)])
    monkeypatch.setattr(ret, "retrieve", lambda *a, **k: [])
    c = TestClient(api.app)
    assert c.get("/health").json()["status"] == "ok"
    assert c.post("/extract", json={"text": "onion"}).json()["entities"][0]["text"] == "onion"
    assert c.post("/extract", json={}).status_code == 422
    assert c.post("/substitute", json={"ingredient": "butter"}).json()["substitutes"][0]["name"] == "margarine"
    assert c.post("/retrieve", json={"ingredients": ["a"]}).json() == {"hits": []}
