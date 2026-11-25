"""Generate the RDF knowledge graph from cleaned recipes (Week 12).

Run:  python -m src.kg.build_kg --n 20000 --out knowledge_graph/triples/kg.nt
Samples N recipes by random byte-offset reads of data/processed/recipes_clean.jsonl
(seeded, unbiased across the file), emits N-Triples, and writes:
  knowledge_graph/entity_resolution_log.tsv   every raw-name -> canonical merge with counts
  knowledge_graph/state_graph.json            aggregated procedural state-transition DAG
  knowledge_graph/kg_stats.json               triple / entity counts
Provenance: reified assertions (rdf:Statement + fo:confidence + prov:wasGeneratedBy)
for the uncertain extractions (cuisine, ingredient state, utensil); predicate-level
PROV-O activities for rule-derived facts (see knowledge_graph/provenance.ttl).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
from collections import Counter
from pathlib import Path

from src.data.vocabulary import _STATES
from src.extraction.cuisine import weak_cuisine_label
from src.kg import lexicon as L
from src.kg.ontology import FO, slug
from src.tokenization.culinary_vocab import UTENSIL_GAZETTEER

ROOT = Path(__file__).resolve().parents[2]
RECIPES = ROOT / "data/processed/recipes_clean.jsonl"
FOS = str(FO)
RDF_TYPE = "http://www.w3.org/1999/02/22-rdf-syntax-ns#type"
RDFS_LABEL = "http://www.w3.org/2000/01/rdf-schema#label"
RDF_NS = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"
PROV = "http://www.w3.org/ns/prov#"
XSD = "http://www.w3.org/2001/XMLSchema#"
DCT_TITLE = "http://purl.org/dc/terms/title"
DCT_SOURCE = "http://purl.org/dc/terms/source"

STATE_SET = set(_STATES)
PROCESS_SURFACE: dict[str, str] = {}
for _t in json.loads((ROOT / "data/processed/cooking_process_vocabulary.json").read_text())["terms"]:
    if _t["confidence"] != "high" and _t["corpus_count"] < 1000:
        continue
    for _f in _t["surface_forms"].split(", "):
        PROCESS_SURFACE.setdefault(_f.strip().lower(), _t["canonical_term"])
_PROC_RE = re.compile(r"(?<![a-zà-ÿ-])(" + "|".join(
    re.escape(k) for k in sorted(PROCESS_SURFACE, key=len, reverse=True)) + r")(?![a-zà-ÿ-])")
_UT_RE = re.compile(r"(?<![a-z])(" + "|".join(
    re.escape(k) for k in sorted(UTENSIL_GAZETTEER, key=len, reverse=True)) + r")(?![a-z])")
_DUR_RE = re.compile(r"(\d+(?:\.\d+)?)(?:\s*(?:to|-|–)\s*(\d+(?:\.\d+)?))?\s*(hours?|hrs?|minutes?|mins?)\b")
_TEMP_RE = re.compile(r"(\d{3})\s*(?:°|degrees?|º)")

UNITS = {u["canonical_term"] for u in json.loads(
    (ROOT / "data/processed/unit_vocabulary.json").read_text())["terms"]}
ING_VOCAB: set[str] = {t["canonical_term"] for t in json.loads(
    (ROOT / "data/processed/ingredient_vocabulary.json").read_text())["terms"]}


def esc(s: str) -> str:
    return s.replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ").replace("\r", " ")


def iri(local: str) -> str:
    return f"<{FOS}{local}>"


def singular(w: str) -> str:
    if len(w) <= 3 or w.endswith(("ss", "us", "is")):
        return w
    if w.endswith("ies"):
        return w[:-3] + "y"
    if w.endswith(("oes", "ches", "shes", "xes", "sses")):
        return w[:-2]
    if w.endswith("s"):
        return w[:-1]
    return w


def normalize_name(raw: str) -> str:
    n = re.sub(r"\([^)]*\)", " ", raw.lower())
    n = re.sub(r"[^a-zà-ÿ'\- ]+", " ", n)
    n = re.sub(r"\s+", " ", n).strip()
    if not n:
        return ""
    parts = n.split(" ")
    parts[-1] = singular(parts[-1])
    return " ".join(parts)


def sample_lines(n: int, seed: int) -> list[str]:
    size = os.path.getsize(RECIPES)
    rng = random.Random(seed)
    seen, out = set(), []
    with open(RECIPES, "rb") as fh:
        while len(out) < n:
            fh.seek(rng.randrange(size))
            fh.readline()  # discard partial line
            start = fh.tell()
            line = fh.readline()
            if not line or start in seen:
                continue
            seen.add(start)
            out.append(line.decode("utf-8"))
    return out


class KGWriter:
    def __init__(self, path: Path):
        self.f = open(path, "w", encoding="utf-8")
        self.n = 0

    def t(self, s: str, p: str, o: str) -> None:
        self.f.write(f"{s} {p} {o} .\n")
        self.n += 1

    def lit(self, v, dt: str | None = None) -> str:
        if dt:
            return f'"{esc(str(v))}"^^<{dt}>'
        return f'"{esc(str(v))}"'

    def close(self) -> None:
        self.f.close()


def build(n: int, out: Path, seed: int = 13) -> dict:
    out.parent.mkdir(parents=True, exist_ok=True)
    kg = KGWriter(out)
    P = lambda name: iri(name)  # noqa: E731
    TYPE = f"<{RDF_TYPE}>"
    LABEL = f"<{RDFS_LABEL}>"
    merges: Counter[tuple[str, str]] = Counter()
    ing_seen: dict[str, str] = {}      # canonical -> category
    ing_count: Counter[str] = Counter()
    trans: Counter[tuple[str, str, str]] = Counter()
    dropped_backward = 0
    stats = Counter()
    ctr_reif = 0

    def reify(s, p, o, conf, activity):
        nonlocal ctr_reif
        b = iri(f"assertion_{ctr_reif}")
        ctr_reif += 1
        kg.t(b, TYPE, f"<{RDF_NS}Statement>")
        kg.t(b, f"<{RDF_NS}subject>", s)
        kg.t(b, f"<{RDF_NS}predicate>", p)
        kg.t(b, f"<{RDF_NS}object>", o)
        kg.t(b, P("confidence"), kg.lit(conf, XSD + "decimal"))
        kg.t(b, f"<{PROV}wasGeneratedBy>", iri(activity))

    for line in sample_lines(n, seed):
        r = json.loads(line)
        rid = r["id"]
        R = iri(f"recipe_{rid}")
        parsed = [p for p in r.get("ingredients_parsed", []) if p.get("name")]
        steps = r.get("instructions") or []
        if not parsed or not steps:
            stats["skipped_empty"] += 1
            continue
        stats["recipes"] += 1
        kg.t(R, TYPE, P("Recipe"))
        kg.t(R, LABEL, kg.lit(r.get("title", "")))
        kg.t(R, f"<{DCT_TITLE}>", kg.lit(r.get("title", "")))
        if r.get("source"):
            kg.t(R, f"<{DCT_SOURCE}>", kg.lit(r["source"]))
        # --- ingredients -------------------------------------------------
        specs: list[tuple[str, str, str]] = []  # (spec iri, canonical, state_label)
        names = []
        for i, p in enumerate(parsed):
            canon = normalize_name(p["name"])
            if not canon:
                continue
            if canon != p["name"].lower().strip():
                merges[(p["name"].lower().strip(), canon)] += 1
            names.append(canon)
            I = iri("ing_" + slug(canon))
            if canon not in ing_seen:
                cat = L.food_category(canon)
                ing_seen[canon] = cat
                kg.t(I, TYPE, P("Ingredient"))
                kg.t(I, TYPE, P(cat))
                kg.t(I, TYPE, P("GlutenSource" if L.has_gluten(canon) else "GlutenFreeIngredient"))
                if L.is_non_vegetarian(canon):
                    kg.t(I, TYPE, P("NonVegetarianIngredient"))
                kg.t(I, P("canonicalName"), kg.lit(canon))
                kg.t(I, LABEL, kg.lit(canon))
            ing_count[canon] += 1
            S = iri(f"spec_{rid}_{i}")
            kg.t(R, P("hasIngredient"), S)
            kg.t(S, TYPE, P("IngredientSpecification"))
            kg.t(S, P("refersToIngredient"), I)
            kg.t(R, P("containsIngredient"), I)
            q = p.get("quantity_normalized")
            if isinstance(q, (int, float)) and 0 < q <= 10000:
                kg.t(S, P("hasQuantity"), kg.lit(round(q, 4), XSD + "decimal"))
            u = p.get("unit_canonical")
            if u in UNITS:
                kg.t(S, P("hasUnit"), iri("unit_" + slug(u)))
            st = (p.get("state") or "").lower()
            state_label = "raw"
            for tok in re.split(r"[ ,]+", st):
                if tok in STATE_SET:
                    kg.t(S, P("hasState"), iri("state_" + slug(tok)))
                    reify(S, P("hasState"), iri("state_" + slug(tok)), 0.9, "run_parser_v1")
                    state_label = tok
                    break
            specs.append((S, canon, state_label))
        # --- dietary (rule-derived, mirrors the OWL definitions) -------------
        if names:
            animal = any(L.animal_categories(x) for x in names)
            nonveg = any(L.is_non_vegetarian(x) for x in names)
            gluten = any(L.has_gluten(x) for x in names)
            if not animal:
                kg.t(R, P("hasDietaryAttribute"), P("Vegan"))
                stats["vegan"] += 1
            if not nonveg:
                kg.t(R, P("hasDietaryAttribute"), P("Vegetarian"))
                stats["vegetarian"] += 1
            if not gluten:
                kg.t(R, P("hasDietaryAttribute"), P("GlutenFree"))
                stats["gluten_free"] += 1
        # --- cuisine (weak label) -------------------------------------------
        cz = weak_cuisine_label(r)
        if cz["cuisine"]:
            o = iri("cuisine_" + slug(cz["cuisine"]))
            kg.t(R, P("belongsToCuisine"), o)
            reify(R, P("belongsToCuisine"), o, min(1.0, 0.4 + 0.2 * cz["confidence"]), "run_weak_cuisine_v1")
            stats["cuisine_labeled"] += 1
        # --- steps ---------------------------------------------------------
        state_now = {s[0]: s[2] for s in specs}
        prev = None
        for j, text in enumerate(steps):
            T = iri(f"step_{rid}_{j}")
            kg.t(R, P("hasStep"), T)
            kg.t(T, TYPE, P("CookingStep"))
            kg.t(T, P("stepIndex"), kg.lit(j, XSD + "integer"))
            kg.t(T, LABEL, kg.lit(text[:300]))
            if prev:
                kg.t(prev, P("nextStep"), T)
            prev = T
            low = text.lower()
            procs = []
            for m in _PROC_RE.finditer(low):
                c = PROCESS_SURFACE[m.group(1)]
                if c not in procs:
                    procs.append(c)
            for c in procs:
                kg.t(T, P("usesProcess"), iri("proc_" + slug(c)))
            for m in sorted({m.group(1) for m in _UT_RE.finditer(low)}):
                o = iri("utensil_" + slug(m))
                kg.t(T, P("usesUtensil"), o)
                reify(T, P("usesUtensil"), o, 0.8, "run_gazetteer_v1")
            d = _DUR_RE.search(low)
            if d:
                v = float(d.group(2) or d.group(1))
                v = v * 60 if d.group(3).startswith("h") else v
                if 0 < v <= 10080:
                    kg.t(T, P("hasDuration"), kg.lit(v, XSD + "decimal"))
            tm = _TEMP_RE.search(low)
            if tm and 0 <= int(tm.group(1)) <= 1200:
                kg.t(T, P("hasTemperature"), kg.lit(int(tm.group(1)), XSD + "decimal"))
            # state transitions: process verb acting on ingredients named in the step
            res = next((c for c in procs if c in L.PROCESS_RESULT_STATE), None)
            if res:
                new_state = L.PROCESS_RESULT_STATE[res]
                kg.t(T, P("resultsInState"), iri("state_" + slug(new_state)))
                for S, canon, _ in specs:
                    head = canon.split(" ")[-1]
                    if canon in low or (len(head) >= 4 and re.search(rf"(?<![a-z]){re.escape(head)}", low)):
                        kg.t(T, P("affectsSpecification"), S)
                        old = state_now[S]
                        if new_state != old:
                            if L.STATE_STAGE.get(new_state, 1) >= L.STATE_STAGE.get(old, 0):
                                trans[(old, res, new_state)] += 1
                                state_now[S] = new_state
                            else:
                                dropped_backward += 1
    # --- USDA nutrients (top-500 linked ingredients that occur in the sample)
    usda_path = ROOT / "knowledge_graph/usda_nutrients.json"
    n_nut = 0
    if usda_path.exists():
        usda = json.loads(usda_path.read_text())
        for canon in ing_seen:
            u = usda.get(canon)
            if not u:
                continue
            I = iri("ing_" + slug(canon))
            kg.t(I, "<http://www.w3.org/2004/02/skos/core#closeMatch>",
                 f"<https://fdc.nal.usda.gov/fdc-app.html#/food-details/{u['fdc_id']}/nutrients>")
            n_nut += 1
            for nname, val in u["per100g"].items():
                NA = iri(f"nutramt_{slug(canon)}_{nname.lower()}")
                kg.t(I, P("hasNutrientAmount"), NA)
                kg.t(NA, TYPE, P("NutrientAmount"))
                kg.t(NA, P("ofNutrient"), iri("nutrient_" + nname.lower()))
                kg.t(NA, P("amountPer100g"), kg.lit(val, XSD + "decimal"))
    stats["usda_linked_ingredients"] = n_nut
    # --- enforce a DAG: add (from,to) edges by decreasing support unless they close a cycle
    import networkx as nx
    pair_support: Counter[tuple[str, str]] = Counter()
    for (a, via, b), c in trans.items():
        pair_support[(a, b)] += c
    G = nx.DiGraph()
    removed_cycle_support = 0
    for (a, b), c in pair_support.most_common():
        if a != b and not (G.has_node(a) and G.has_node(b) and nx.has_path(G, b, a)):
            G.add_edge(a, b, support=c, via={})
        else:
            removed_cycle_support += c
    kept = {}
    for (a, via, b), c in trans.items():
        if G.has_edge(a, b):
            G[a][b]["via"][via] = c
            kept[(a, via, b)] = c
    for k, ((a, via, b), c) in enumerate(kept.items()):
        X = iri(f"transition_{k}")
        kg.t(X, TYPE, P("StateTransition"))
        kg.t(X, P("fromState"), iri("state_" + slug(a)))
        kg.t(X, P("viaProcess"), iri("proc_" + slug(via)))
        kg.t(X, P("toState"), iri("state_" + slug(b)))
        kg.t(X, P("support"), kg.lit(c, XSD + "integer"))
    for a, b in G.edges:
        kg.t(iri("state_" + slug(a)), P("transformsTo"), iri("state_" + slug(b)))
    kg.close()
    # --- logs ----------------------------------------------------------------
    kgdir = ROOT / "knowledge_graph"
    with open(kgdir / "entity_resolution_log.tsv", "w") as fh:
        fh.write("raw_name\tcanonical\tcount\n")
        for (raw, canon), c in merges.most_common():
            fh.write(f"{raw}\t{canon}\t{c}\n")
    (kgdir / "state_graph.json").write_text(json.dumps({
        "n_nodes": G.number_of_nodes(), "n_edges": G.number_of_edges(),
        "is_dag": nx.is_directed_acyclic_graph(G),
        "dropped_backward_transitions": dropped_backward,
        "dropped_cycle_support": removed_cycle_support,
        "edges": sorted(({"from": a, "to": b, "support": d["support"], "via": d["via"]}
                         for a, b, d in G.edges(data=True)), key=lambda e: -e["support"]),
    }, indent=1))
    cat_counts = Counter(ing_seen.values())
    s = {
        "triples": kg.n, "recipes": stats["recipes"], "skipped_empty": stats["skipped_empty"],
        "distinct_ingredients": len(ing_seen), "ingredient_category_counts": dict(cat_counts),
        "entity_merges": sum(merges.values()), "distinct_merge_pairs": len(merges),
        "reified_assertions": ctr_reif, "state_transitions": len(kept),
        "state_graph_is_dag": nx.is_directed_acyclic_graph(G),
        "vegan": stats["vegan"], "vegetarian": stats["vegetarian"], "gluten_free": stats["gluten_free"],
        "cuisine_labeled": stats["cuisine_labeled"], "usda_linked_ingredients_in_kg": stats["usda_linked_ingredients"], "seed": seed,
    }
    (kgdir / "kg_stats.json").write_text(json.dumps(s, indent=1))
    return s


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--out", default=str(ROOT / "knowledge_graph/triples/kg.nt"))
    ap.add_argument("--seed", type=int, default=13)
    a = ap.parse_args()
    print(json.dumps(build(a.n, Path(a.out), a.seed), indent=1))
