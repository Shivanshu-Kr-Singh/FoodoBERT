"""Substitution: embedding neighbours filtered by the KG's own labels.

A candidate is kept when it has the same FoodCategory as the original and carries every
dietary attribute the original has, plus the attribute the user asked for (if any).
Rejected neighbours are returned with the reason so the UI can show why.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .kg_index import KGIndex
from .text import slug

DIET_LABELS = {"vegetarian": "vegetarian", "vegan": "vegan", "gluten_free": "gluten-free"}


@dataclass
class Candidate:
    key: str
    name: str
    similarity: float
    category: str
    reason: str = ""


@dataclass
class SubstituteResult:
    kept: list[Candidate] = field(default_factory=list)
    rejected: list[Candidate] = field(default_factory=list)


def embedding_neighbours(ingredient: str, vectors: dict[str, np.ndarray], k: int = 10) -> list[tuple[str, float]]:
    """Top-k cosine neighbours of ``ingredient`` (vectors are unit length), best first."""
    q = slug(ingredient)
    if q not in vectors:
        return []
    names = list(vectors)
    sims = np.stack([vectors[n] for n in names]) @ vectors[q]
    order = np.argsort(-sims)
    return [(names[i], float(sims[i])) for i in order if names[i] != q][:k]


def _required(original: str, ix: KGIndex, required_diet: str | None) -> frozenset:
    req = ix.diet.get(original, frozenset())
    if required_diet and required_diet != "none":
        req = req | {required_diet}
    return req


def reject_reason(original: str, candidate: str, ix: KGIndex, required_diet: str | None = None) -> str:
    """Empty string if the candidate passes the KG filter, else a short reason."""
    o, c = slug(original), slug(candidate)
    if o not in ix.category or c not in ix.category:
        return "not in the KG"
    if ix.category[o] != ix.category[c]:
        return f"different category: {ix.category[c]} (original is {ix.category[o]})"
    missing = sorted(_required(o, ix, required_diet) - ix.diet[c])
    if missing:
        return "not " + " / ".join(DIET_LABELS.get(m, m) for m in missing) + " in the KG's labels"
    return ""


def kg_allows(original: str, candidate: str, ix: KGIndex, required_diet: str | None = None) -> bool:
    return reject_reason(original, candidate, ix, required_diet) == ""


def substitute(ingredient: str, ix: KGIndex, vectors: dict[str, np.ndarray], k: int = 5, pool: int = 50,
               required_diet: str | None = None, max_rejected: int = 10) -> SubstituteResult:
    """Top ``k`` neighbours (from the ``pool`` nearest) that pass the KG filter, plus the nearest rejected ones."""
    res = SubstituteResult()
    for n, sim in embedding_neighbours(ingredient, vectors, pool):
        why = reject_reason(ingredient, n, ix, required_diet)
        cand = Candidate(n, ix.name.get(n, n.replace("_", " ")), sim, ix.category.get(n, "?"), why)
        if not why:
            if len(res.kept) < k:
                res.kept.append(cand)
        elif len(res.rejected) < max_rejected:
            res.rejected.append(cand)
    return res
