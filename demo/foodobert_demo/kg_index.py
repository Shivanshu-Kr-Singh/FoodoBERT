"""Light-weight index over the 300-recipe sample KG (plain N-Triples line parsing, no rdflib).

Keys are ``slug()`` strings (``ing_olive_oil`` -> ``olive_oil``). Never point this at
``kg_20k.nt``: it is meant for the small sample only.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .text import slug

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
KG_PATH = DATA_DIR / "sample_kg.nt"
MAX_BYTES = 30 * 1024 * 1024
NS = "http://foodobert.org/ontology#"
RDF_TYPE = "http://www.w3.org/1999/02/22-rdf-syntax-ns#type"
TITLE = "http://purl.org/dc/terms/title"
ANIMAL = {"Meat", "Seafood", "Dairy", "Egg", "Honey", "AnimalDerivedOther"}
CATEGORIES = ANIMAL | {"SpiceHerb", "OilFat", "Sweetener", "Legume", "NutSeed", "Grain", "Fruit",
                       "Vegetable", "Beverage", "Condiment", "BakingIngredient", "OtherFood"}


@dataclass
class KGIndex:
    category: dict[str, str] = field(default_factory=dict)       # slug -> FoodCategory
    diet: dict[str, frozenset] = field(default_factory=dict)     # slug -> {"vegetarian","vegan","gluten_free"}
    name: dict[str, str] = field(default_factory=dict)           # slug -> canonicalName (display)
    recipe_ingredients: dict[str, set] = field(default_factory=lambda: defaultdict(set))
    recipe_processes: dict[str, set] = field(default_factory=lambda: defaultdict(set))
    recipe_diet: dict[str, set] = field(default_factory=lambda: defaultdict(set))
    title: dict[str, str] = field(default_factory=dict)          # recipe id -> title
    freq: Counter = field(default_factory=Counter)               # ingredient slug -> number of recipes
    process_freq: Counter = field(default_factory=Counter)       # process slug -> number of steps
    next_process: Counter = field(default_factory=Counter)       # (process, next process) -> count
    n_recipes: int = 0


def _local(iri: str) -> str:
    return iri.strip("<>").replace(NS, "")


def _literal(o: str) -> str:
    o = o.strip()
    if o.startswith('"'):
        o = o[1:o.rfind('"')]
    return o.replace('\\"', '"').replace("\\\\", "\\")


def load_index(path: Path | str = KG_PATH) -> KGIndex:
    path = Path(path)
    if path.name == "kg_20k.nt":
        raise ValueError("kg_20k.nt is too large for this index; use the sample KG")
    if path.stat().st_size > MAX_BYTES:
        raise ValueError(f"{path.name} is larger than {MAX_BYTES // (1024 * 1024)} MB; use the sample KG")
    ix, types = KGIndex(), defaultdict(set)
    recipes: set[str] = set()
    step_recipe, step_proc, spec_ing, recipe_specs = {}, defaultdict(set), {}, defaultdict(set)
    next_step: list[tuple[str, str]] = []
    canon: dict[str, str] = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            parts = line.rstrip().rstrip(".").rstrip().split(" ", 2)
            if len(parts) < 3:
                continue
            s, p, o = parts
            p = p.strip("<>")
            if p == RDF_TYPE:
                types[_local(s)].add(_local(o))
                if _local(o) == "Recipe":
                    recipes.add(_local(s))
            elif p == TITLE:
                ix.title[_local(s)] = _literal(o)
            elif p == NS + "canonicalName":
                canon[_local(s)] = _literal(o)
            elif p == NS + "hasStep":
                step_recipe[_local(o)] = _local(s)
            elif p == NS + "usesProcess":
                step_proc[_local(s)].add(_local(o).removeprefix("proc_"))
            elif p == NS + "nextStep":
                next_step.append((_local(s), _local(o)))
            elif p == NS + "hasIngredient":
                recipe_specs[_local(s)].add(_local(o))
            elif p == NS + "refersToIngredient":
                spec_ing[_local(s)] = _local(o)
            elif p == NS + "hasDietaryAttribute":
                ix.recipe_diet[_local(s)].add(_local(o).lower())
    for name, ts in types.items():
        if not name.startswith("ing_"):
            continue
        cats = sorted(ts & CATEGORIES)
        key = slug(name.removeprefix("ing_"))
        ix.category[key] = cats[0] if cats else "OtherFood"
        d = set()
        if "NonVegetarianIngredient" not in ts:
            d.add("vegetarian")
        if not (ts & ANIMAL):
            d.add("vegan")
        if "GlutenFreeIngredient" in ts:
            d.add("gluten_free")
        ix.diet[key] = frozenset(d)
        ix.name[key] = canon.get(name, key.replace("_", " "))
    for r, specs in recipe_specs.items():
        for sp in specs:
            if sp in spec_ing:
                ix.recipe_ingredients[r].add(slug(spec_ing[sp].removeprefix("ing_")))
    for st, procs in step_proc.items():
        for p in procs:
            ix.process_freq[p] += 1
        if st in step_recipe:
            ix.recipe_processes[step_recipe[st]] |= procs
    for a, b in next_step:
        for pa in step_proc.get(a, ()):
            for pb in step_proc.get(b, ()):
                ix.next_process[(pa, pb)] += 1
    for ings in ix.recipe_ingredients.values():
        ix.freq.update(ings)
    ix.n_recipes = len([r for r in recipes if r in ix.title])
    return ix


# ------------------------------------------------------------------ vectors
def _unit(m: np.ndarray) -> np.ndarray:
    return m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-9)


def cooccurrence_vectors(ix: KGIndex, min_freq: int = 3, dim: int = 64) -> dict[str, np.ndarray]:
    """PPMI over recipe-level ingredient co-occurrence, reduced by truncated SVD."""
    names = sorted(i for i, c in ix.freq.items() if c >= min_freq)
    pos = {n: k for k, n in enumerate(names)}
    co = np.zeros((len(names), len(names)), dtype=np.float32)
    for ings in ix.recipe_ingredients.values():
        idx = [pos[i] for i in ings if i in pos]
        for a in idx:
            co[a, idx] += 1
    np.fill_diagonal(co, 0)
    tot = co.sum()
    row = co.sum(1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        ppmi = np.maximum(np.log(co * tot / (row @ row.T)), 0)
    ppmi = np.nan_to_num(ppmi, nan=0.0, posinf=0.0, neginf=0.0)
    u, s, _ = np.linalg.svd(ppmi, full_matrices=False)
    k = min(dim, len(names))
    vec = _unit(u[:, :k] * np.sqrt(s[:k]))
    return {n: vec[pos[n]] for n in names}


def get_vectors(ix: KGIndex) -> dict[str, np.ndarray]:
    return cooccurrence_vectors(ix)
