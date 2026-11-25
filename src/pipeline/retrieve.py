"""Explainable hybrid retrieval (Week 13d) over the 3K-recipe kg.nt.

score = alpha * kg_score + (1 - alpha) * embedding_score
  kg_score:        0.6 * ingredient overlap + 0.2 * process overlap + 0.2 * dietary match
                   (each component is the fraction of the *query's* items found in the recipe;
                   a component the query does not specify is dropped and the weights renormalised)
  embedding_score: cosine between mean ingredient vectors of query and recipe (clipped at 0)
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from src.pipeline.kg_index import KGIndex

W_ING, W_PROC, W_DIET = 0.6, 0.2, 0.2


@dataclass
class Hit:
    recipe_id: str
    title: str
    score: float
    kg_score: float
    embedding_score: float
    shared_ingredients: list[str] = field(default_factory=list)
    shared_processes: list[str] = field(default_factory=list)
    shared_diet: list[str] = field(default_factory=list)
    explanation: str = ""


def _key(name: str) -> str:
    return name.strip().lower().replace(" ", "_")


def _mean_vec(items, vectors):
    vs = [vectors[i] for i in items if i in vectors]
    if not vs:
        return None
    m = np.mean(vs, axis=0)
    n = np.linalg.norm(m)
    return m / n if n else None


def retrieve(ix: KGIndex, vectors: dict[str, np.ndarray], ingredients: list[str],
             processes: list[str] | None = None, diet: list[str] | None = None,
             k: int = 5, alpha: float = 0.5) -> list[Hit]:
    """Top-``k`` recipes for a query of ingredients (+ optional processes and dietary attributes)."""
    q_ing = {_key(i) for i in ingredients}
    q_proc = {_key(p) for p in processes or []}
    q_diet = {d.strip().lower().replace(" ", "_").replace("-", "_") for d in diet or []}
    q_diet = {"glutenfree" if d == "gluten_free" else d for d in q_diet}
    weights = {"ing": W_ING if q_ing else 0, "proc": W_PROC if q_proc else 0, "diet": W_DIET if q_diet else 0}
    wsum = sum(weights.values()) or 1.0
    qvec = _mean_vec(q_ing, vectors)

    hits = []
    for rid, r_ing in ix.recipe_ingredients.items():
        s_ing = sorted(q_ing & r_ing)
        s_proc = sorted(q_proc & ix.recipe_processes.get(rid, set()))
        s_diet = sorted(q_diet & ix.recipe_diet.get(rid, set()))
        kg = (weights["ing"] * len(s_ing) / max(len(q_ing), 1)
              + weights["proc"] * len(s_proc) / max(len(q_proc), 1)
              + weights["diet"] * len(s_diet) / max(len(q_diet), 1)) / wsum
        rvec = _mean_vec(r_ing, vectors)
        emb = max(0.0, float(qvec @ rvec)) if qvec is not None and rvec is not None else 0.0
        hits.append(Hit(rid, ix.title.get(rid, rid), alpha * kg + (1 - alpha) * emb, kg, emb,
                        s_ing, s_proc, s_diet))
    hits.sort(key=lambda h: (-h.score, h.recipe_id))
    hits = hits[:k]
    for h in hits:
        h.explanation = _explain(h, q_ing, q_proc, q_diet)
    return hits


def _explain(h: Hit, q_ing, q_proc, q_diet) -> str:
    parts = []
    if q_ing:
        parts.append(f"shares {len(h.shared_ingredients)}/{len(q_ing)} ingredients"
                     + (f" ({', '.join(h.shared_ingredients)})" if h.shared_ingredients else ""))
    if q_proc:
        parts.append(f"shares {len(h.shared_processes)}/{len(q_proc)} processes"
                     + (f" ({', '.join(h.shared_processes)})" if h.shared_processes else ""))
    if q_diet:
        parts.append("dietary: " + (", ".join(h.shared_diet) if h.shared_diet else "no requested attribute"))
    parts.append(f"embedding similarity {h.embedding_score:.2f}")
    return "; ".join(parts)
