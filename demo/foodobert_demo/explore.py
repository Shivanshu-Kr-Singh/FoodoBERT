"""Explore tab helpers: the ontology class tree and six named SPARQL queries on the sample KG.

rdflib is imported lazily so the rest of the app does not pay for it at start-up.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
FO = "http://foodobert.org/ontology#"

PREFIXES = f"""PREFIX fo: <{FO}>
PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
PREFIX dcterms: <http://purl.org/dc/terms/>
"""

# Process and utensil nodes in the sample KG have no rdfs:label, so the queries use their IRIs.
QUERIES: dict[str, str] = {
    "Most common ingredients": PREFIXES + """SELECT ?ingredient (COUNT(?r) AS ?recipes) WHERE {
  ?r fo:containsIngredient ?i . ?i fo:canonicalName ?ingredient
} GROUP BY ?ingredient ORDER BY DESC(?recipes) LIMIT 10""",
    "Processes that come right after 'mix'": PREFIXES + """SELECT ?next_process (COUNT(*) AS ?times) WHERE {
  ?s1 fo:usesProcess fo:proc_mix ; fo:nextStep ?s2 .
  ?s2 fo:usesProcess ?p2 .
  BIND(REPLACE(STR(?p2), "^.*proc_", "") AS ?next_process)
} GROUP BY ?next_process ORDER BY DESC(?times) LIMIT 5""",
    "Recipes that mix before they bake": PREFIXES + """SELECT DISTINCT ?title WHERE {
  ?r fo:hasStep ?a, ?b ; dcterms:title ?title .
  ?a fo:usesProcess fo:proc_mix . ?b fo:usesProcess fo:proc_bake .
  ?a fo:nextStep+ ?b
} ORDER BY ?title LIMIT 10""",
    "Recipes that use a blender": PREFIXES + """SELECT DISTINCT ?title WHERE {
  ?r fo:hasStep/fo:usesUtensil fo:utensil_blender ; dcterms:title ?title
} ORDER BY ?title LIMIT 10""",
    "Vegan sample recipes": PREFIXES + """SELECT DISTINCT ?title WHERE {
  ?r fo:hasDietaryAttribute fo:Vegan ; dcterms:title ?title
} ORDER BY ?title LIMIT 15""",
    "Recipes per cuisine": PREFIXES + """SELECT ?cuisine (COUNT(DISTINCT ?r) AS ?recipes) WHERE {
  ?r fo:belongsToCuisine ?c .
  BIND(REPLACE(STR(?c), "^.*cuisine_", "") AS ?cuisine)
} GROUP BY ?cuisine ORDER BY DESC(?recipes)""",
}


def ontology_tree(path: Path = DATA_DIR / "ontology.ttl") -> tuple[list[str], pd.DataFrame]:
    """Class hierarchy from named rdfs:subClassOf links: (indented text lines, table)."""
    from rdflib import RDFS, Graph, URIRef
    from rdflib.namespace import OWL, RDF
    g = Graph().parse(path, format="turtle")
    classes = {c for c in g.subjects(RDF.type, OWL.Class) if isinstance(c, URIRef)}

    def short(u) -> str:
        return str(u).split("#")[-1]

    parent: dict[URIRef, list[URIRef]] = {c: [] for c in classes}
    for c in classes:
        for p in g.objects(c, RDFS.subClassOf):
            if isinstance(p, URIRef) and p in classes:
                parent[c].append(p)
    children: dict[URIRef, list[URIRef]] = {c: [] for c in classes}
    for c, ps in parent.items():
        for p in ps:
            children[p].append(c)
    lines: list[str] = []

    def walk(c: URIRef, depth: int, trail: tuple) -> None:
        lines.append("  " * depth + "- " + short(c))
        for ch in sorted(children[c], key=short):
            if ch not in trail:
                walk(ch, depth + 1, trail + (c,))

    for r in sorted((c for c in classes if not parent[c]), key=short):
        walk(r, 0, ())
    rows = [{"class": short(c), "parent": ", ".join(sorted(short(p) for p in parent[c])),
             "comment": str(next(g.objects(c, RDFS.comment), ""))} for c in sorted(classes, key=short)]
    return lines, pd.DataFrame(rows)


def load_rdf_graph(path: Path = DATA_DIR / "sample_kg.nt"):
    """Parse the sample KG with rdflib (about 66,000 triples)."""
    from rdflib import Graph
    if path.name == "kg_20k.nt" or path.stat().st_size > 30 * 1024 * 1024:
        raise ValueError("refusing to load a large KG file")
    return Graph().parse(path, format="nt")


def run_query(g, name: str) -> pd.DataFrame:
    res = g.query(QUERIES[name])
    cols = [str(v) for v in res.vars]
    rows = [[v.toPython() if v is not None else "" for v in row] for row in res]
    return pd.DataFrame(rows, columns=cols)
