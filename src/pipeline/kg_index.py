"""Light-weight index over the 3K-recipe ``kg.nt`` (plain line parsing, no rdflib) plus ingredient vectors.

Never point this at ``kg_20k.nt``: it is meant for the small graph only.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
KG_PATH = ROOT / "knowledge_graph/triples/kg.nt"
FOODOBERT_DIR = ROOT / "models/foodobert_v1"
NS = "http://foodobert.org/ontology#"
RDF_TYPE = "http://www.w3.org/1999/02/22-rdf-syntax-ns#type"
TITLE = "http://purl.org/dc/terms/title"
ANIMAL = {"Meat", "Seafood", "Dairy", "Egg", "Honey", "AnimalDerivedOther"}
CATEGORIES = ANIMAL | {"SpiceHerb", "OilFat", "Sweetener", "Legume", "NutSeed", "Grain", "Fruit",
                       "Vegetable", "Beverage", "Condiment", "BakingIngredient", "OtherFood"}


@dataclass
class KGIndex:
    category: dict[str, str] = field(default_factory=dict)        # ingredient -> FoodCategory
    diet: dict[str, frozenset] = field(default_factory=dict)      # ingredient -> {"vegetarian","vegan","gluten_free"}
    recipe_ingredients: dict[str, set] = field(default_factory=lambda: defaultdict(set))
    recipe_processes: dict[str, set] = field(default_factory=lambda: defaultdict(set))
    recipe_diet: dict[str, set] = field(default_factory=lambda: defaultdict(set))
    title: dict[str, str] = field(default_factory=dict)
    freq: Counter = field(default_factory=Counter)                # ingredient -> #recipes


def _local(iri: str) -> str:
    return iri.strip("<>").replace(NS, "")


def load_index(path: Path | str = KG_PATH) -> KGIndex:
    path = Path(path)
    if path.name == "kg_20k.nt":
        raise ValueError("kg_20k.nt is too large for this index; use kg.nt")
    ix, types = KGIndex(), defaultdict(set)
    step_recipe, step_proc, spec_ing, recipe_specs = {}, defaultdict(set), {}, defaultdict(set)
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            parts = line.rstrip().rstrip(".").rstrip().split(" ", 2)
            if len(parts) < 3:
                continue
            s, p, o = parts
            p = p.strip("<>")
            if p == RDF_TYPE:
                types[_local(s)].add(_local(o))
            elif p == TITLE:
                ix.title[_local(s)] = o.strip().strip('"')
            elif p == NS + "hasStep":
                step_recipe[_local(o)] = _local(s)
            elif p == NS + "usesProcess":
                step_proc[_local(s)].add(_local(o).removeprefix("proc_"))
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
        ing = name.removeprefix("ing_")
        ix.category[ing] = cats[0] if cats else "OtherFood"
        d = set()
        if "NonVegetarianIngredient" not in ts:
            d.add("vegetarian")
        if not (ts & ANIMAL):
            d.add("vegan")
        if "GlutenFreeIngredient" in ts:
            d.add("gluten_free")
        ix.diet[ing] = frozenset(d)
    for r, specs in recipe_specs.items():
        for sp in specs:
            if sp in spec_ing:
                ix.recipe_ingredients[r].add(spec_ing[sp].removeprefix("ing_"))
    for st, procs in step_proc.items():
        if st in step_recipe:
            ix.recipe_processes[step_recipe[st]] |= procs
    for ings in ix.recipe_ingredients.values():
        ix.freq.update(ings)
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


def foodobert_vectors(ix: KGIndex, min_freq: int = 3, model_dir: Path | str = FOODOBERT_DIR) -> dict[str, np.ndarray]:
    """Mean of FoodoBERT's input word-piece embeddings for each ingredient name (no forward pass)."""
    from safetensors import safe_open
    from tokenizers import Tokenizer

    model_dir = Path(model_dir)
    tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    with safe_open(str(model_dir / "model.safetensors"), framework="np") as f:
        key = next(k for k in f.keys() if k.endswith("embeddings.word_embeddings.weight"))
        emb = f.get_tensor(key)
    out = {}
    for n in sorted(i for i, c in ix.freq.items() if c >= min_freq):
        ids = tok.encode(n.replace("_", " "), add_special_tokens=False).ids
        if ids:
            out[n] = emb[ids].mean(0)
    names = list(out)
    mat = _unit(np.stack([out[n] for n in names]))
    return {n: mat[k] for k, n in enumerate(names)}


def get_vectors(ix: KGIndex, source: str = "cooccurrence") -> dict[str, np.ndarray]:
    if source == "cooccurrence":
        return cooccurrence_vectors(ix)
    if source == "foodobert":
        return foodobert_vectors(ix)
    raise ValueError(f"unknown embedding source: {source}")
