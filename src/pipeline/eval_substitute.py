"""Evaluate substitution v2 and a retrieval demo; writes reports/week13_substitution_retrieval.{json,md}.

Run once: ``python -m src.pipeline.eval_substitute``  (uses kg.nt only).
"""
from __future__ import annotations

import json

from src.pipeline.kg_index import ROOT, get_vectors, load_index
from src.pipeline.retrieve import retrieve
from src.pipeline.substitute import embedding_neighbours, substitute

K, POOL, N_EVAL, N_EXAMPLES = 10, 50, 300, 25
DEMO = dict(ingredients=["chicken", "garlic", "lemon"], processes=["bake"], diet=["gluten free"])


def rate(pairs, fn):
    return sum(fn(o, c) for o, c in pairs) / len(pairs) if pairs else float("nan")


def main() -> None:
    ix = load_index()
    top = [i for i, _ in ix.freq.most_common() if i in ix.category][:N_EVAL]
    out = {"n_recipes": len(ix.recipe_ingredients), "n_ingredients": len(ix.category), "sources": {}}
    for src in ("cooccurrence", "foodobert"):
        vec = get_vectors(ix, src)
        queries = [i for i in top if i in vec]
        before, after, n_after, empty = [], [], [], 0
        for q in queries:
            nb = [n for n, _ in embedding_neighbours(q, vec, K)]
            fl = [n for n, _ in substitute(q, ix, vec, K, POOL)]
            before += [(q, c) for c in nb]
            after += [(q, c) for c in fl]
            n_after.append(len(fl))
            empty += not fl
        same = lambda o, c: ix.category[o] == ix.category.get(c)  # noqa: E731
        diet = lambda o, c: ix.diet[o] <= ix.diet.get(c, frozenset())  # noqa: E731
        # random baseline: same-category rate of a random ingredient pair among the evaluated vocabulary
        vocab = [i for i in vec if i in ix.category]
        base = sum(ix.category[a] == ix.category[b] for a in queries for b in vocab if a != b) / \
            sum(1 for a in queries for b in vocab if a != b)
        examples = [q for q in top[:100] if q in vec][::4][:N_EXAMPLES]
        out["sources"][src] = {
            "n_queries": len(queries), "vocab": len(vocab),
            "unfiltered@10": {"same_category": rate(before, same), "diet_preserved": rate(before, diet)},
            "filtered@10": {"same_category": rate(after, same), "diet_preserved": rate(after, diet),
                            "mean_candidates": sum(n_after) / len(n_after), "queries_with_no_candidate": empty},
            "random_same_category": base,
            "examples": [{"ingredient": q, "category": ix.category[q], "diet": sorted(ix.diet[q]),
                          "before": [n for n, _ in embedding_neighbours(q, vec, 5)],
                          "after": [n for n, _ in substitute(q, ix, vec, 5, POOL)]} for q in examples],
        }
        if src == "cooccurrence":
            out["retrieval_demo"] = {"query": DEMO, "hits": [
                {"id": h.recipe_id, "title": h.title, "score": round(h.score, 3), "why": h.explanation}
                for h in retrieve(ix, vec, k=5, **DEMO)]}
    rep = ROOT / "reports"
    (rep / "week13_substitution_retrieval.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({s: {k: v for k, v in d.items() if k != "examples"} for s, d in out["sources"].items()}, indent=1))
    print(json.dumps(out["retrieval_demo"], indent=1))


if __name__ == "__main__":
    main()
