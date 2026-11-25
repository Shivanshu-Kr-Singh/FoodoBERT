"""SHACL validation of ontology + KG (Week 11/12).

Run:  python -m src.kg.validate [--kg knowledge_graph/triples/kg.nt] [--inject]
--inject adds deliberately bad data first (negative control) and checks SHACL flags it.
Exit 1 if the clean KG has violations, or if the injected errors are not caught.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from pyshacl import validate
from rdflib import RDF, Graph, Literal, Namespace
from rdflib.namespace import XSD

ROOT = Path(__file__).resolve().parents[2]
FO = Namespace("http://foodobert.org/ontology#")
SH = Namespace("http://www.w3.org/ns/shacl#")


def run(kg: Path, inject: bool = False) -> dict:
    data = Graph()
    data.parse(ROOT / "ontology/ontology.ttl", format="turtle")
    data.parse(kg, format="nt")
    shapes = Graph().parse(ROOT / "ontology/shapes.ttl", format="turtle")
    injected: list[str] = []
    if inject:
        data.add((FO["recipe_BAD"], RDF.type, FO.Recipe))  # no ingredients, no steps
        data.add((FO["spec_BAD"], RDF.type, FO.IngredientSpecification))  # no ingredient
        data.add((FO["spec_BAD"], FO.hasQuantity, Literal("-5", datatype=XSD.decimal)))
        data.add((FO["step_BAD"], RDF.type, FO.CookingStep))
        data.add((FO["step_BAD"], FO.stepIndex, Literal(0, datatype=XSD.integer)))
        data.add((FO["step_BAD"], FO.hasTemperature, Literal(99999, datatype=XSD.decimal)))
        vr = FO["recipe_BAD_VEGAN"]  # vegan recipe containing chicken
        data.add((vr, RDF.type, FO.Recipe))
        data.add((vr, FO.hasDietaryAttribute, FO.Vegan))
        chick = next(data.subjects(FO.canonicalName, Literal("chicken")), None)
        if chick is not None:
            data.add((vr, FO.containsIngredient, chick))
        injected = ["recipe_BAD", "spec_BAD", "step_BAD", "recipe_BAD_VEGAN"]
    conforms, rg, _ = validate(data, shacl_graph=shapes, inference="none", advanced=True)
    viol = [(str(rg.value(r, SH.focusNode)), str(rg.value(r, SH.resultMessage)))
            for r in rg.subjects(RDF.type, SH.ValidationResult)]
    caught = sorted({k for k in injected for f, _ in viol if f.endswith("#" + k)})
    return {"conforms": bool(conforms), "n_violations": len(viol), "sample": viol[:10],
            "injected": injected, "injected_caught": caught}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--kg", default=str(ROOT / "knowledge_graph/triples/kg.nt"))
    ap.add_argument("--inject", action="store_true")
    a = ap.parse_args()
    res = run(Path(a.kg), a.inject)
    print(json.dumps(res, indent=1))
    if a.inject:
        sys.exit(0 if len(res["injected_caught"]) == len(res["injected"]) else 1)
    sys.exit(0 if res["conforms"] else 1)
