"""Week 13c/13d: substitution filter and hybrid retrieval on a tiny synthetic index (no kg.nt, no model)."""
import numpy as np
import pytest

from src.pipeline.kg_index import KGIndex, load_index
from src.pipeline.retrieve import retrieve
from src.pipeline.substitute import kg_allows, substitute

VEG = frozenset({"vegetarian", "vegan", "gluten_free"})


def _ix():
    ix = KGIndex()
    ix.category = {"butter": "Dairy", "milk": "Dairy", "margarine": "OilFat", "ghee": "Dairy", "bread": "Grain"}
    ix.diet = {"butter": frozenset({"vegetarian", "gluten_free"}), "milk": frozenset({"vegetarian", "gluten_free"}),
               "margarine": VEG, "ghee": frozenset({"vegetarian"}), "bread": frozenset({"vegetarian", "vegan"})}
    ix.recipe_ingredients.update({"r1": {"butter", "bread"}, "r2": {"milk", "bread"}, "r3": {"margarine"}})
    ix.recipe_processes.update({"r1": {"bake"}, "r2": {"boil"}})
    ix.recipe_diet.update({"r1": {"vegetarian"}, "r2": {"vegetarian", "glutenfree"}})
    ix.title.update({"r1": "Toast", "r2": "Milk Toast", "r3": "Marg"})
    return ix


def _vecs():
    v = {"butter": [1, 0], "milk": [.9, .1], "margarine": [.95, .05], "ghee": [.99, .01], "bread": [0, 1]}
    return {k: np.array(x, float) / np.linalg.norm(x) for k, x in v.items()}


def test_kg_allows_category_and_diet():
    ix = _ix()
    assert kg_allows("butter", "milk", ix)
    assert not kg_allows("butter", "margarine", ix)   # different category
    assert not kg_allows("butter", "ghee", ix)        # loses gluten_free
    assert not kg_allows("butter", "unknown", ix)


def test_substitute_filters_neighbours():
    out = substitute("butter", _ix(), _vecs(), k=5)
    assert [n for n, _ in out] == ["milk"]


def test_retrieve_ranks_and_explains():
    hits = retrieve(_ix(), _vecs(), ["butter", "bread"], processes=["bake"], diet=["vegetarian"], k=2)
    assert hits[0].recipe_id == "r1"
    assert hits[0].shared_ingredients == ["bread", "butter"] and hits[0].shared_processes == ["bake"]
    assert "2/2 ingredients" in hits[0].explanation and len(hits) == 2


def test_load_index_rejects_20k():
    with pytest.raises(ValueError):
        load_index("knowledge_graph/triples/kg_20k.nt")
