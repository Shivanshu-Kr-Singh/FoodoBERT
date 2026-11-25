"""Check that HermiT's classification agrees with the KG's rule-derived dietary flags.

Run:  python -m src.kg.reasoner_agreement --n 150
Takes N random recipes from knowledge_graph/triples/kg.nt, closes each recipe's
ingredient list (owl:allValuesFrom oneOf), runs HermiT on ontology + sample and
compares inferred Vegan/Vegetarian/GlutenFree recipe classes with the
hasDietaryAttribute triples that build_kg.py materialised by rules.

Expected, reported (not hidden) difference: ingredients in the fallback class
OtherFood are not *provably* non-animal, so the open-world reasoner refuses to
call a recipe containing one vegan, while the rule (closed world) does.
"""
from __future__ import annotations

import argparse
import json
import random
import tempfile
from pathlib import Path

from rdflib import RDF, BNode, Graph, Namespace
from rdflib.collection import Collection
from rdflib.namespace import OWL

ROOT = Path(__file__).resolve().parents[2]
FO = Namespace("http://foodobert.org/ontology#")
ATTR = {"VeganRecipe": FO.Vegan, "VegetarianRecipe": FO.Vegetarian, "GlutenFreeRecipe": FO.GlutenFree}


def run(n: int, seed: int = 7, kg_path: str = "knowledge_graph/triples/kg.nt") -> dict:
    from owlready2 import World, sync_reasoner_hermit
    kg = Graph()
    kg.parse(ROOT / kg_path, format="nt")
    recipes = sorted(set(kg.subjects(RDF.type, FO.Recipe)))
    random.Random(seed).shuffle(recipes)
    recipes = recipes[:n]
    sub = Graph()
    sub.parse(ROOT / "ontology/ontology.ttl", format="turtle")
    ings_all: set = set()
    truth: dict = {}
    for r in recipes:
        for t in kg.triples((r, None, None)):
            if t[1] in (FO.hasIngredient, RDF.type) or t[1] == FO.hasStep:
                sub.add(t)
        truth[r] = {a for a in kg.objects(r, FO.hasDietaryAttribute)}
        ings = set()
        for spec in kg.objects(r, FO.hasIngredient):
            sub.add((spec, RDF.type, FO.IngredientSpecification))
            for i in kg.objects(spec, FO.refersToIngredient):
                sub.add((spec, FO.refersToIngredient, i))
                ings.add(i)
        for i in ings:
            for t in kg.triples((i, RDF.type, None)):
                sub.add(t)
        ings_all |= ings
        # closure axiom: containsIngredient only {ings}
        res, one, lst = BNode(), BNode(), BNode()
        Collection(sub, lst, sorted(ings))
        sub.add((one, RDF.type, OWL.Class))
        sub.add((one, OWL.oneOf, lst))
        sub.add((res, RDF.type, OWL.Restriction))
        sub.add((res, OWL.onProperty, FO.containsIngredient))
        sub.add((res, OWL.allValuesFrom, one))
        sub.add((r, RDF.type, res))
        for st in kg.objects(r, FO.hasStep):
            sub.add((st, RDF.type, FO.CookingStep))
    for i in ings_all:
        sub.add((i, RDF.type, OWL.NamedIndividual))
    ad, lst = BNode(), BNode()
    Collection(sub, lst, sorted(ings_all))
    sub.add((ad, RDF.type, OWL.AllDifferent))
    sub.add((ad, OWL.distinctMembers, lst))
    tmp = Path(tempfile.mkdtemp()) / "sample.owl"
    sub.serialize(tmp, format="xml")
    w = World()
    w.get_ontology(f"file://{tmp}").load()
    sync_reasoner_hermit(w, infer_property_values=False, debug=0)
    stats = {k: {"tp": 0, "fp": 0, "fn": 0, "tn": 0} for k in ATTR}
    disagree_other = 0
    for r in recipes:
        ind = w[str(r)]
        inferred = {c.name for c in ind.INDIRECT_is_a if hasattr(c, "name")}
        for cname, attr in ATTR.items():
            rule, reas = attr in truth[r], cname in inferred
            key = "tp" if rule and reas else "fp" if reas and not rule else "fn" if rule and not reas else "tn"
            stats[cname][key] += 1
            if rule and not reas:
                if any((o, RDF.type, FO.OtherFood) in kg for s in kg.objects(r, FO.hasIngredient)
                       for o in kg.objects(s, FO.refersToIngredient)):
                    disagree_other += 1
    out = {"recipes": len(recipes), "ingredients": len(ings_all), "per_class": stats,
           "rule_yes_reasoner_no_due_to_OtherFood": disagree_other}
    for k, v in stats.items():
        tot = sum(v.values())
        out[f"{k}_agreement"] = round((v["tp"] + v["tn"]) / tot, 4)
        out[f"{k}_reasoner_false_positive"] = v["fp"]
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--kg", default="knowledge_graph/triples/kg.nt")
    ap.add_argument("--out", default="knowledge_graph/reasoner_agreement.json")
    a = ap.parse_args()
    res = run(a.n, kg_path=a.kg)
    (ROOT / a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
