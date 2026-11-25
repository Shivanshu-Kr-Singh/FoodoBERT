"""Substitution v2 (Week 13c): embedding neighbours intersected with KG constraints.

Constraints (all read from kg.nt): the substitute has the same FoodCategory as the original, and it
keeps every dietary attribute the original has (vegetarian / vegan / gluten_free).
"""
from __future__ import annotations

import numpy as np

from src.pipeline.kg_index import KGIndex


def _key(name: str) -> str:
    return name.strip().lower().replace(" ", "_")


def embedding_neighbours(ingredient: str, vectors: dict[str, np.ndarray], k: int = 10) -> list[tuple[str, float]]:
    """Top-k cosine neighbours of ``ingredient`` (vectors are unit length), best first."""
    q = _key(ingredient)
    if q not in vectors:
        return []
    names = list(vectors)
    sims = np.stack([vectors[n] for n in names]) @ vectors[q]
    order = np.argsort(-sims)
    return [(names[i], float(sims[i])) for i in order if names[i] != q][:k]


def kg_allows(original: str, candidate: str, ix: KGIndex) -> bool:
    """True if ``candidate`` shares the original's FoodCategory and keeps its dietary attributes."""
    o, c = _key(original), _key(candidate)
    if o not in ix.category or c not in ix.category:
        return False
    return ix.category[o] == ix.category[c] and ix.diet[o] <= ix.diet[c]


def substitute(ingredient: str, ix: KGIndex, vectors: dict[str, np.ndarray], k: int = 5,
               pool: int = 50) -> list[tuple[str, float]]:
    """Substitution candidates: the top ``k`` embedding neighbours (from the ``pool`` nearest) that pass the KG filter."""
    cands = embedding_neighbours(ingredient, vectors, pool)
    return [(n, s) for n, s in cands if kg_allows(ingredient, n, ix)][:k]
