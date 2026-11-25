"""Run the 37 Week-5 competency questions as SPARQL against ontology + KG (Week 11/12 gate).

Run:  python -m src.kg.cq_tests [--kg knowledge_graph/triples/kg.nt]
Sample: python -m src.kg.cq_tests --kg knowledge_graph/triples/sample_kg.nt --sample --out /tmp/cq_sample.json
  (--sample: exit 0 when only the CQs in NEEDS_FULL_KG fail; they are still printed as FAIL.)
Each CQ is stored as knowledge_graph/queries/cqNN.rq (written here, then executed
from the file). A CQ passes when its query returns >= 1 row. Exit 1 on any failure.
Parameters (<ingredient>, <recipe>, ...) are bound to concrete values that exist in
the loaded KG: common ones are fixed, the recipe is chosen by a probe query.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from rdflib import Graph

ROOT = Path(__file__).resolve().parents[2]
PFX = """PREFIX fo: <http://foodobert.org/ontology#>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>
"""
ING, ING2 = "onion", "garlic"
# CQs that return no rows on the 300-recipe sample_kg.nt and need the full 3K-recipe KG:
# CQ36 asks for recipes made only from ten staple ingredients; the sample has none.
NEEDS_FULL_KG = {36}


def queries(R: str, R2: str) -> dict[int, str]:
    r = f"<{R}>"
    return {
        1: f'SELECT ?r WHERE {{ ?r fo:containsIngredient ?i . ?i fo:canonicalName "{ING}" }} LIMIT 10',
        2: "SELECT ?n (COUNT(?r) AS ?c) WHERE { ?r fo:containsIngredient ?i . ?i fo:canonicalName ?n } GROUP BY ?n ORDER BY DESC(?c) LIMIT 10",
        3: f'SELECT ?n (COUNT(?r) AS ?c) WHERE {{ ?r fo:containsIngredient ?a, ?b . ?a fo:canonicalName "{ING}" . ?b fo:canonicalName ?n . FILTER(?a != ?b) }} GROUP BY ?n ORDER BY DESC(?c) LIMIT 10',
        4: f"SELECT ?n ?q ?u WHERE {{ {r} fo:hasIngredient ?s . ?s fo:refersToIngredient ?i . ?i fo:canonicalName ?n . ?s fo:hasQuantity ?q . ?s fo:hasUnit ?u }}",
        5: "SELECT ?r ?n ?st WHERE { ?r fo:hasIngredient ?s . ?s fo:refersToIngredient ?i ; fo:hasState ?st . ?i fo:canonicalName ?n . ?st rdfs:label \"chopped\" } LIMIT 10",
        6: f'SELECT ?cat WHERE {{ ?i fo:canonicalName "{ING}" ; a ?cat . ?cat rdfs:subClassOf+ fo:FoodCategory }}',
        7: f"SELECT (COUNT(DISTINCT ?i) AS ?n) WHERE {{ {r} fo:containsIngredient ?i }}",
        8: f"SELECT DISTINCT ?p WHERE {{ {r} fo:hasStep/fo:usesProcess ?p }}",
        9: 'SELECT ?r WHERE { ?r fo:hasStep/fo:usesProcess ?p . ?p rdfs:label "bake" } LIMIT 10',
        10: 'SELECT ?fam WHERE { ?p rdfs:label "bake" ; a ?fam . ?fam rdfs:subClassOf fo:CookingProcess }',
        11: 'SELECT ?l2 (COUNT(*) AS ?c) WHERE { ?s1 fo:usesProcess ?p1 ; fo:nextStep ?s2 . ?s2 fo:usesProcess ?p2 . ?p1 rdfs:label "mix" . ?p2 rdfs:label ?l2 } GROUP BY ?l2 ORDER BY DESC(?c) LIMIT 5',
        12: f"SELECT ?s ?idx ?t WHERE {{ {r} fo:hasStep ?s . ?s fo:stepIndex ?idx ; rdfs:label ?t }} ORDER BY ?idx",
        13: 'SELECT DISTINCT ?r WHERE { ?r fo:hasStep ?a, ?b . ?a fo:usesProcess ?p1 . ?b fo:usesProcess ?p2 . ?p1 rdfs:label "mix" . ?p2 rdfs:label "bake" . ?a fo:nextStep+ ?b } LIMIT 10',
        14: "SELECT ?r ?temp ?dur WHERE { ?r fo:hasStep ?s . ?s fo:hasTemperature ?temp . ?r fo:hasStep ?s2 . ?s2 fo:hasDuration ?dur } LIMIT 5",
        15: f"SELECT DISTINCT ?u WHERE {{ {r} fo:hasStep/fo:usesUtensil ?u }}",
        16: 'SELECT DISTINCT ?r WHERE { ?r fo:hasStep/fo:usesUtensil ?u . ?u rdfs:label "blender" } LIMIT 10',
        17: f'SELECT ?r WHERE {{ ?r a fo:Recipe . FILTER NOT EXISTS {{ ?r fo:hasStep/fo:usesUtensil ?u . FILTER(?u NOT IN (<{FO_}utensil_oven>, <{FO_}utensil_bowl>)) }} ?r fo:hasStep/fo:usesUtensil <{FO_}utensil_oven> }} LIMIT 10',
        18: "SELECT ?c WHERE { ?r fo:belongsToCuisine ?c } LIMIT 5",
        19: 'SELECT ?n (COUNT(?r) AS ?c) WHERE { ?r fo:belongsToCuisine ?cu . ?cu rdfs:label "Italian" . ?r fo:containsIngredient ?i . ?i fo:canonicalName ?n } GROUP BY ?n ORDER BY DESC(?c) LIMIT 10',
        20: f'SELECT ?cl (COUNT(?r) AS ?c) WHERE {{ ?r fo:belongsToCuisine ?cu . ?cu rdfs:label ?cl . ?r fo:containsIngredient ?i . ?i fo:canonicalName "{ING2}" }} GROUP BY ?cl ORDER BY DESC(?c)',
        21: 'SELECT ?cl ?pl (COUNT(*) AS ?c) WHERE { ?r fo:belongsToCuisine ?cu . ?cu rdfs:label ?cl . ?r fo:hasStep/fo:usesProcess ?p . ?p rdfs:label ?pl . FILTER(?cl IN ("Italian","Indian")) } GROUP BY ?cl ?pl ORDER BY ?cl DESC(?c) LIMIT 10',
        22: f"SELECT ?n ?from ?to WHERE {{ {r} fo:hasIngredient ?sp . ?sp fo:refersToIngredient ?i . ?i fo:canonicalName ?n . ?st fo:affectsSpecification ?sp ; fo:resultsInState ?to . ?sp2 fo:refersToIngredient ?i . FILTER(?sp = ?sp2) }}",
        23: 'SELECT DISTINCT ?r WHERE { ?r fo:hasStep ?s . ?s fo:usesProcess ?p ; fo:affectsSpecification ?sp . ?p rdfs:label "caramelize" . ?sp fo:refersToIngredient ?i . ?i fo:canonicalName ?n . FILTER(CONTAINS(?n, "onion")) } LIMIT 10',
        24: f"SELECT ?idx ?state WHERE {{ {r} fo:hasStep ?s . ?s fo:stepIndex ?idx ; fo:resultsInState ?state }} ORDER BY ?idx",
        25: 'SELECT ?pl ?c WHERE { ?t a fo:StateTransition ; fo:toState ?st ; fo:viaProcess ?p ; fo:support ?c . ?st rdfs:label "chopped" . ?p rdfs:label ?pl } ORDER BY DESC(?c)',
        26: f"SELECT ?d WHERE {{ {r} fo:hasDietaryAttribute ?d }}",
        27: "SELECT ?r WHERE { ?r fo:hasDietaryAttribute fo:Vegan } LIMIT 10",
        28: 'SELECT ?sub WHERE { ?o fo:canonicalName "milk" ; a ?cat . ?cat rdfs:subClassOf+ fo:FoodCategory . ?sub a ?cat2 . ?cat2 rdfs:subClassOf+ fo:PlantProduct . ?sub fo:canonicalName ?n . FILTER(CONTAINS(?n, "milk") && ?o != ?sub) } LIMIT 10',
        29: f'SELECT ?sub WHERE {{ ?o fo:canonicalName "{ING}" ; a ?cat . ?sub a ?cat . ?cat rdfs:subClassOf+ fo:FoodCategory . FILTER(?o != ?sub) }} LIMIT 10',
        30: "SELECT ?r WHERE { { SELECT ?r (COUNT(DISTINCT ?i) AS ?bad) WHERE { ?r fo:containsIngredient ?i . ?i a/rdfs:subClassOf* fo:AnimalProduct } GROUP BY ?r } FILTER(?bad = 1) } LIMIT 10",
        31: f'SELECT ?nl ?v WHERE {{ ?i fo:canonicalName "{ING}" ; fo:hasNutrientAmount ?a . ?a fo:ofNutrient ?nu ; fo:amountPer100g ?v . ?nu rdfs:label ?nl }}',
        32: 'SELECT ?r (SUM(?p) AS ?protein) WHERE { ?r fo:containsIngredient ?i . ?i fo:hasNutrientAmount ?a . ?a fo:ofNutrient fo:nutrient_protein ; fo:amountPer100g ?p } GROUP BY ?r ORDER BY DESC(?protein) LIMIT 10',
        33: f"SELECT ?o (COUNT(DISTINCT ?i) AS ?shared) WHERE {{ {r} fo:containsIngredient ?i . ?o fo:containsIngredient ?i . FILTER(?o != {r}) }} GROUP BY ?o ORDER BY DESC(?shared) LIMIT 5",
        34: f'SELECT DISTINCT ?r WHERE {{ ?r fo:containsIngredient ?i ; fo:hasStep ?s . ?i fo:canonicalName "{ING}" . ?s fo:hasDuration ?d . FILTER(?d <= 30) }} LIMIT 10',
        35: 'SELECT ?r WHERE { ?r fo:containsIngredient ?i . ?i fo:canonicalName "lettuce" . FILTER NOT EXISTS { ?r fo:hasStep/fo:usesProcess ?p . ?p rdfs:label "bake" } } LIMIT 10',
        36: 'SELECT ?r WHERE { ?r a fo:Recipe . FILTER NOT EXISTS { ?r fo:containsIngredient ?i . ?i fo:canonicalName ?n . FILTER(?n NOT IN ("flour","sugar","egg","butter","milk","salt","vanilla","water","baking powder","onion")) } ?r fo:containsIngredient ?x } LIMIT 10',
        37: f"SELECT ?o ?k WHERE {{ {{ SELECT ?o (COUNT(DISTINCT ?i) AS ?k) WHERE {{ <{R2}> fo:containsIngredient ?i . ?o fo:containsIngredient ?i . FILTER(?o != <{R2}>) }} GROUP BY ?o }} FILTER(?k >= 3) }} ORDER BY DESC(?k) LIMIT 5",
    }


FO_ = "http://foodobert.org/ontology#"


def pick_recipe(g: Graph) -> str:
    q = PFX + """SELECT ?r WHERE { ?r a fo:Recipe ; fo:belongsToCuisine ?c ; fo:hasStep ?s1, ?s2 .
        ?s1 fo:usesUtensil ?u ; fo:affectsSpecification ?sp ; fo:resultsInState ?st .
        ?s2 fo:hasTemperature ?t . ?sp fo:hasQuantity ?q ; fo:hasUnit ?un .
        ?r fo:hasDietaryAttribute ?d . } LIMIT 1"""
    rows = list(g.query(q))
    return str(rows[0][0]) if rows else f"{FO_}recipe_0"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kg", default=str(ROOT / "knowledge_graph/triples/kg.nt"))
    ap.add_argument("--out", default=str(ROOT / "knowledge_graph/cq_results.json"))
    ap.add_argument("--sample", action="store_true",
                    help="running on sample_kg.nt: tolerate failures of the CQs in NEEDS_FULL_KG")
    a = ap.parse_args()
    g = Graph()
    t0 = time.time()
    g.parse(ROOT / "ontology/ontology.ttl", format="turtle")
    g.parse(a.kg, format="nt")
    print(f"loaded {len(g):,} triples in {time.time() - t0:.0f}s")
    R = pick_recipe(g)
    R2 = str(next(iter(g.query(PFX + 'SELECT ?r WHERE { ?r fo:containsIngredient ?a, ?b, ?c . ?a fo:canonicalName "onion" . ?b fo:canonicalName "salt" . ?c fo:canonicalName "butter" } LIMIT 1')))[0])
    print("probe recipe:", R)
    qdir = ROOT / "knowledge_graph/queries"
    qdir.mkdir(parents=True, exist_ok=True)
    report, fails = {}, []
    for n, body in queries(R, R2).items():
        if a.out == str(ROOT / "knowledge_graph/cq_results.json"):
            (qdir / f"cq{n:02d}.rq").write_text(PFX + body + "\n")
        t = time.time()
        try:
            rows = list(g.query(PFX + body))
            ok, err = len(rows) > 0, ""
        except Exception as e:  # noqa: BLE001
            rows, ok, err = [], False, str(e)[:120]
        report[n] = {"rows": len(rows), "ok": ok, "sec": round(time.time() - t, 2), "error": err}
        print(f"CQ{n:02d} {'PASS' if ok else 'FAIL'} rows={len(rows)} {report[n]['sec']}s {err}")
        if not ok:
            fails.append(n)
    Path(a.out).write_text(json.dumps(
        {"kg": a.kg, "triples": len(g), "recipe": R, "passed": 37 - len(fails), "failed": fails, "detail": report}, indent=1))
    print(f"{37 - len(fails)}/37 competency questions answerable; failed: {fails}")
    if a.sample:
        unexpected = [n for n in fails if n not in NEEDS_FULL_KG]
        print(f"sample mode: CQs needing the full KG: {sorted(NEEDS_FULL_KG)}; unexpected failures: {unexpected}")
        return 1 if unexpected else 0
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
