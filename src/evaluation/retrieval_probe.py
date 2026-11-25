"""Zero-shot cross-view recipe retrieval probe (Phase 1 / E5).

This is where FoodoBERT-v1 already wins and the silver NER test could not show
it: the research report (section 5.1) measured, with no fine-tuning, that
FoodoBERT-v1 retrieves a recipe's instructions from its title far better than
CookBERT or RecipeBERT (title→instructions MRR 0.122 vs 0.038 vs 0.064), with
paired bootstrap intervals far from zero. This module reproduces that probe as
reusable code.

Setup (matches the report's Appendix B.4 so the numbers line up):

* Sample ``n`` recipes from the TEST partition of
  ``data/processed/recipes_clean.jsonl.gz`` (reservoir sample,
  ``random.Random(sample_seed)``; recipes with an empty view skipped), so no
  recipe here was in FoodoBERT's training corpus.
* Three plain-text views per recipe: ``title`` (≤64 tokens), ingredient names
  (the ``ner`` list joined with ", ", ≤128), instruction steps (joined with
  spaces, ≤256). No structural markers.
* For each DIRECTION (title→instructions, ingredients→instructions,
  title→ingredients): L2-normalised mean-pooled embeddings
  (:mod:`src.evaluation.encode`), cosine similarity S = Q·Cᵀ over all ``n``
  candidates, and the rank of each query's true matching candidate. Report
  R@1, R@10 and MRR, each with a 95% bootstrap CI over queries, and paired
  bootstrap differences between models (reusing
  :mod:`src.evaluation.significance`'s engine).

Exposure caveat (report section 5.1): FoodoBERT saw 0 of these test recipes;
CookBERT saw ~95% of RecipeNLG's instructions and RecipeBERT up to ~27%, yet
FoodoBERT still wins on title directions — evidence the gain is the structured
training FORMAT (title+ingredients+instructions in one sequence), not exposure.
That caveat must be reported with any result here.

The retrieval math (:func:`rank_metrics`, :func:`retrieval_scores`) is pure
numpy and unit-tested without any model; only :func:`run_retrieval_probe`
loads encoders.
"""

from __future__ import annotations

import gzip
import json
import logging
import random
from pathlib import Path

import numpy as np

from src.evaluation.significance import BootstrapCI, PairedBootstrapResult, paired_bootstrap

logger = logging.getLogger("phase1.retrieval_probe")

RECIPES_CLEAN_PATH = "data/processed/recipes_clean.jsonl.gz"

# (query_view, candidate_view) directions, in the report's order.
DIRECTIONS: list[tuple[str, str]] = [
    ("title", "instructions"),
    ("ingredients", "instructions"),
    ("title", "ingredients"),
]
VIEW_MAX_LENGTH = {"title": 64, "ingredients": 128, "instructions": 256}


# ──────────────────────────────────────────────────────────────────────────────
# Sampling + views (reservoir sample of the TEST partition)
# ──────────────────────────────────────────────────────────────────────────────

def _as_str(x) -> str:
    """Coerce a corpus field to a stripped string. RecipeNLG rows are not
    guaranteed to carry a string title — a numeric-looking title can arrive as
    a float (and a NaN float is truthy, so ``x or ""`` does not catch it), which
    is what crashed the first probes run. Treat NaN/None as empty."""
    if x is None:
        return ""
    if isinstance(x, float):
        # NaN != NaN; any real float title becomes its string form.
        return "" if x != x else str(x).strip()
    return str(x).strip()


def _views(row: dict) -> dict[str, str] | None:
    """The three plain-text views for a recipe, or ``None`` if any view is
    empty (the report skips such recipes so every query has all three)."""
    title = _as_str(row.get("title"))
    ingredients = ", ".join(_as_str(t) for t in (row.get("ner") or [])).strip()
    instructions = " ".join(_as_str(s) for s in (row.get("instructions") or [])).strip()
    if not title or not ingredients or not instructions:
        return None
    return {"title": title, "ingredients": ingredients, "instructions": instructions}


def sample_test_recipes(
    n: int,
    *,
    sample_seed: int = 42,
    recipes_clean_path: str | Path = RECIPES_CLEAN_PATH,
    max_scan: int | None = None,
) -> list[dict]:
    """Reservoir-sample ``n`` TEST-partition recipes that have all three
    non-empty views. Streams the corpus once; deterministic in
    ``(n, sample_seed)``. Returns a list of ``{"id", "title", "ingredients",
    "instructions"}`` dicts. ``max_scan`` caps rows scanned (smoke hook)."""
    path = Path(recipes_clean_path)
    if not path.exists():
        raise FileNotFoundError(
            f"cleaned corpus not found at {path} (Week-3 artifact, gitignored)."
        )
    rng = random.Random(sample_seed)
    reservoir: list[dict] = []
    seen = 0
    scanned = 0
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            if max_scan is not None and scanned >= max_scan:
                break
            scanned += 1
            row = json.loads(line)
            if row.get("partition") != "test":
                continue
            views = _views(row)
            if views is None:
                continue
            item = {"id": row.get("id"), **views}
            seen += 1
            if len(reservoir) < n:
                reservoir.append(item)
            else:
                j = rng.randint(0, seen - 1)
                if j < n:
                    reservoir[j] = item
    logger.info("Sampled %d test recipes (of %d eligible scanned).", len(reservoir), seen)
    return reservoir


# ──────────────────────────────────────────────────────────────────────────────
# Retrieval metrics (pure numpy, torch-free)
# ──────────────────────────────────────────────────────────────────────────────

def retrieval_ranks(query_emb: np.ndarray, cand_emb: np.ndarray) -> np.ndarray:
    """Rank of each query's TRUE candidate (diagonal match).

    ``query_emb``/``cand_emb`` are ``(n, h)`` L2-normalised; row ``i`` of each
    is the same recipe's two views, so candidate ``i`` is the gold match for
    query ``i``. Rank = 1 + number of candidates with strictly higher cosine
    than the true one (ties counted as not-higher, the report's convention).
    Returns an ``(n,)`` int array of 1-based ranks.
    """
    if query_emb.shape != cand_emb.shape:
        raise ValueError(f"shape mismatch {query_emb.shape} vs {cand_emb.shape}")
    sims = query_emb @ cand_emb.T  # (n, n) cosine (inputs normalised)
    true_sim = np.diagonal(sims).copy()
    ranks = 1 + (sims > true_sim[:, None]).sum(axis=1)
    return ranks.astype(int)


def rank_metrics(ranks: np.ndarray) -> dict:
    """R@1, R@10 and MRR from an array of 1-based true-match ranks."""
    ranks = np.asarray(ranks)
    n = len(ranks)
    if n == 0:
        return {"r@1": 0.0, "r@10": 0.0, "mrr": 0.0, "n": 0}
    return {
        "r@1": round(float((ranks <= 1).mean()), 4),
        "r@10": round(float((ranks <= 10).mean()), 4),
        "mrr": round(float((1.0 / ranks).mean()), 4),
        "n": n,
    }


def retrieval_scores(query_emb: np.ndarray, cand_emb: np.ndarray) -> dict:
    """Ranks + {R@1, R@10, MRR} for a (query_view, candidate_view) pair."""
    ranks = retrieval_ranks(query_emb, cand_emb)
    out = rank_metrics(ranks)
    out["ranks"] = ranks
    return out


# ──────────────────────────────────────────────────────────────────────────────
# Bootstrap CIs over queries (reuses the significance engine)
# ──────────────────────────────────────────────────────────────────────────────

def _mrr_ci(ranks: np.ndarray, *, n_resamples: int, ci: float, seed: int) -> BootstrapCI:
    """95% bootstrap CI on MRR by resampling queries."""
    recip = 1.0 / ranks.astype(float)
    n = len(recip)
    rng = np.random.default_rng(seed)
    samples = np.empty(n_resamples, dtype=float)
    for i in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        samples[i] = recip[idx].mean()
    alpha = 1.0 - ci
    return BootstrapCI(
        point=float(recip.mean()),
        mean=float(samples.mean()),
        std=float(samples.std(ddof=1)) if n_resamples > 1 else 0.0,
        lo=float(np.percentile(samples, 100 * alpha / 2)),
        hi=float(np.percentile(samples, 100 * (1 - alpha / 2))),
        ci=ci, n_resamples=n_resamples, n_units=n,
    )


def paired_mrr(
    ranks_a: np.ndarray, ranks_b: np.ndarray, *,
    model_a: str, model_b: str, n_resamples: int, ci: float, seed: int,
) -> PairedBootstrapResult:
    """Paired bootstrap of MRR(A) − MRR(B) over the SAME resampled queries."""
    recip_a = 1.0 / ranks_a.astype(float)
    recip_b = 1.0 / ranks_b.astype(float)
    n = len(recip_a)
    return paired_bootstrap(
        lambda idx: float(recip_a[idx].mean()),
        lambda idx: float(recip_b[idx].mean()),
        n, model_a=model_a, model_b=model_b, metric_name="mrr",
        n_resamples=n_resamples, ci=ci, seed=seed,
    )


# ──────────────────────────────────────────────────────────────────────────────
# Full probe runner (loads encoders)
# ──────────────────────────────────────────────────────────────────────────────

def run_retrieval_probe(
    model_keys: list[str],
    recipes: list[dict],
    *,
    n_resamples: int = 2000,
    ci: float = 0.95,
    bootstrap_seed: int = 1,
    batch_size: int = 64,
) -> dict:
    """Embed all three views for every model, compute per-direction R@1/R@10/
    MRR with bootstrap CIs, and paired MRR differences between models. Needs
    torch + transformers (via :mod:`src.evaluation.encode`)."""
    from src.evaluation.encode import embed_texts, load_encoder, pick_device

    device = pick_device()
    view_texts = {v: [r[v] for r in recipes] for v in ("title", "ingredients", "instructions")}

    # Embed each view once per model.
    embeddings: dict[str, dict[str, np.ndarray]] = {}
    for mk in model_keys:
        logger.info("Embedding %d recipes x 3 views with %s ...", len(recipes), mk)
        tokenizer, encoder = load_encoder(mk)
        embeddings[mk] = {
            v: embed_texts(tokenizer, encoder, view_texts[v], device=device,
                           batch_size=batch_size, max_length=VIEW_MAX_LENGTH[v])
            for v in ("title", "ingredients", "instructions")
        }
        del encoder

    per_model: dict[str, dict] = {}
    ranks_by_model_dir: dict[tuple[str, tuple], np.ndarray] = {}
    for mk in model_keys:
        per_model[mk] = {}
        for q, c in DIRECTIONS:
            res = retrieval_scores(embeddings[mk][q], embeddings[mk][c])
            ranks = res.pop("ranks")
            ranks_by_model_dir[(mk, (q, c))] = ranks
            res["mrr_ci"] = _mrr_ci(
                ranks, n_resamples=n_resamples, ci=ci, seed=bootstrap_seed).as_dict()
            per_model[mk][f"{q}->{c}"] = res

    # Paired MRR differences for every ordered model pair, per direction.
    pairs: dict[str, list[dict]] = {}
    for q, c in DIRECTIONS:
        key = f"{q}->{c}"
        pair_results = []
        for i, a in enumerate(model_keys):
            for b in model_keys[i + 1:]:
                pr = paired_mrr(
                    ranks_by_model_dir[(a, (q, c))], ranks_by_model_dir[(b, (q, c))],
                    model_a=a, model_b=b, n_resamples=n_resamples, ci=ci, seed=bootstrap_seed)
                pair_results.append(pr.as_dict())
        pairs[key] = pair_results

    return {
        "n_recipes": len(recipes),
        "directions": [f"{q}->{c}" for q, c in DIRECTIONS],
        "n_resamples": n_resamples, "ci": ci, "bootstrap_seed": bootstrap_seed,
        "per_model": per_model,
        "paired_mrr": pairs,
    }
