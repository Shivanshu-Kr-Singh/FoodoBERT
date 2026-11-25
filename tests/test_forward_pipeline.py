"""Week 13a forward pipeline with a stubbed NER (no model, no USDA, no kg.nt)."""
from pathlib import Path

import pytest
from rdflib import RDF

if not Path("data/processed/cooking_process_vocabulary.json").exists():
    pytest.skip("needs gitignored data/processed/ artifacts", allow_module_level=True)


from src.kg.ontology import FO
from src.pipeline import forward

LEX = {"butter": ("INGREDIENT", 0.9), "eggs": ("INGREDIENT", 0.8), "whisk": ("PROCESS", 0.7),
       "bowl": ("UTENSIL", 0.6), "sugar": ("INGREDIENT", 0.95), "brown": ("INGREDIENT", 0.9)}


def fake_ner(batch):
    out = []
    for toks in batch:
        row, prev = [], None
        for t in toks:
            lab = LEX.get(t.lower())
            if lab is None:
                row.append(("O", 1.0))
                prev = None
            else:
                row.append((("I-" if prev == lab[0] and lab[0] == "INGREDIENT" else "B-") + lab[0], lab[1]))
                prev = lab[0]
        out.append(row)
    return out


def test_decode_spans_merges_and_averages():
    toks = ["brown", "sugar", "and", "eggs"]
    spans = forward.decode_spans(toks, [("B-INGREDIENT", 0.9), ("I-INGREDIENT", 0.7), ("O", 1.0), ("B-INGREDIENT", 0.8)])
    assert spans == [("INGREDIENT", 0, 2, 0.8), ("INGREDIENT", 3, 4, 0.8)]


def test_run_forward_links_and_builds_graph(monkeypatch):
    monkeypatch.setattr(forward, "_KG_ING", {"butter", "brown sugar"})
    res = forward.run_forward(ingredients=["1 cup brown sugar", "2 eggs", "butter"],
                              instructions=["Whisk the eggs in a bowl."],
                              recipe_id="t1", ner=fake_ner, link_usda=False)
    ings = {e.normalized: e for e in res.entities if e.label == "INGREDIENT"}
    assert set(ings) == {"brown sugar", "egg", "butter"}
    assert ings["brown sugar"].kg_linked and ings["butter"].kg_linked and not ings["egg"].kg_linked
    assert ings["brown sugar"].confidence == 0.925
    assert ings["butter"].kg_iri == str(FO["ing_butter"])
    g = res.graph
    assert (FO["recipe_t1"], FO["containsIngredient"], FO["ing_butter"]) in g
    stmts = list(g.subjects(RDF.type, RDF.Statement))
    assert stmts and all(list(g.objects(s, FO["confidence"])) for s in stmts)
    assert any(e.label == "UTENSIL" and e.normalized == "bowl" for e in res.entities)


def test_free_text_and_empty():
    res = forward.run_forward("Whisk the eggs. Add butter.", ner=fake_ner, link_usda=False)
    assert res.ingredient_names() == {"egg", "butter"}
    assert len(forward.run_forward("", ner=fake_ner).graph) == 0
