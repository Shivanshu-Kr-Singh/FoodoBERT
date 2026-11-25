"""Cut a small, self-contained sample out of the 3K-recipe knowledge graph (reproducible).

Run:
  python scripts/make_sample_kg.py                       # 300 recipes, seed 42
  python scripts/make_sample_kg.py --n 300 --seed 42 --src knowledge_graph/triples/kg_with_cuisine.nt \
         --out knowledge_graph/triples/sample_kg.nt

The default source is kg_with_cuisine.nt: every triple of kg.nt plus the cuisine, dietary-attribute
and ingredient-category triples (kg.nt alone has none of those, so CQ18-21, 26-30 could not run on it).
The source file is streamed line by line (never parsed with rdflib), so memory stays tiny.
Kept: every triple whose subject is a chosen recipe, its specs and steps; the reified
assertion nodes about those steps/specs; the ingredient nodes they refer to with their
nutrient amounts; and all state / transition nodes (small, shared by every recipe).
"""
import argparse
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FO = "http://foodobert.org/ontology#"
RDF = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"
LINE = re.compile(r"^<([^>]*)> <([^>]*)> (.*) \.$")
OWNED = re.compile(r"^(?:recipe|spec|step)_(\d+)(?:_\d+)?$")


def local(uri: str) -> str:
    return uri[len(FO):] if uri.startswith(FO) else ""


def triples(path: Path):
    with open(path, encoding="utf-8") as f:
        for raw in f:
            m = LINE.match(raw.rstrip("\n"))
            if m:
                yield raw, m.group(1), m.group(2), m.group(3)


def owner(subject: str):
    m = OWNED.match(local(subject))
    return m.group(1) if m else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(ROOT / "knowledge_graph/triples/kg_with_cuisine.nt"))
    ap.add_argument("--out", default=str(ROOT / "knowledge_graph/triples/sample_kg.nt"))
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    src = Path(a.src)

    # pass 1: recipes that have steps
    with_steps = {owner(s) for _, s, p, _ in triples(src) if p == FO + "hasStep" and local(s).startswith("recipe_")}
    chosen = set(random.Random(a.seed).sample(sorted(with_steps, key=int), a.n))

    # pass 2: ingredients and reified assertions that belong to the chosen recipes
    ings, assertions = set(), set()
    for _, s, p, o in triples(src):
        if owner(s) in chosen and p in (FO + "refersToIngredient", FO + "containsIngredient"):
            ings.add(o.strip("<>"))
        elif p == RDF + "subject" and local(s).startswith("assertion_") and owner(o.strip("<>")) in chosen:
            assertions.add(s)

    # pass 3: nutrient-amount nodes of those ingredients
    nutr = {o.strip("<>") for _, s, p, o in triples(src) if s in ings and p == FO + "hasNutrientAmount"}

    # pass 4: write everything that belongs to the sample, in source order
    keep_prefix = ("state_", "transition_")
    n_lines = 0
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as w:
        for raw, s, _, _ in triples(src):
            if owner(s) in chosen or s in assertions or s in ings or s in nutr or local(s).startswith(keep_prefix):
                w.write(raw if raw.endswith("\n") else raw + "\n")
                n_lines += 1
    print(f"recipes={len(chosen)} ingredients={len(ings)} triples={n_lines} -> {a.out}")


if __name__ == "__main__":
    main()
