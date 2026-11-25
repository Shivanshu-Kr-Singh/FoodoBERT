"""Near-duplicate check: FoodBase (CookBERT's NER benchmark) vs RecipeNLG
(FoodoBERT's / CookBERT's pretraining corpus) — Phase 1 / E3 prerequisite.

FoodBase's 1,000 recipes come from Allrecipes, and allrecipes.com contributes
tens of thousands of recipes to RecipeNLG (research report section 3.2). So
some FoodBase recipes may already be in FoodoBERT's (and CookBERT's) unlabelled
pretraining text. That does not invalidate the FoodBase NER benchmark — the
NER span labels are FoodBase's own, never seen as labels during pretraining —
but any FoodoBERT win must be reported with the overlap quantified, or a
reviewer will (rightly) ask. This module measures it.

Method: build a MinHash/LSH index (reusing
:class:`src.data.duplicates.MinHashLSH`) over the ~1,000 FoodBase instruction
texts (tiny, fits in memory), then STREAM RecipeNLG's cleaned corpus
(``data/processed/recipes_clean.jsonl.gz``, 2.23M recipes) exactly once,
hashing each recipe's bands and checking collisions against the FoodBase
buckets. For every colliding (FoodBase, RecipeNLG) pair the exact MinHash
Jaccard estimate is computed and the best RecipeNLG match per FoodBase recipe
is kept. FoodBase text is instructions-only (the ``words`` column), so it is
compared against RecipeNLG's instructions joined with spaces — the like-for-
like comparison, since the concern is pretraining-text overlap.

Streaming RecipeNLG keeps RAM bounded (only the 1,000-recipe FoodBase index +
its signatures live in memory); the 2.23M RecipeNLG recipes pass through one
at a time. This is read-only: it mutates nothing and trains nothing.
"""

from __future__ import annotations

import gzip
import json
import logging
from pathlib import Path

logger = logging.getLogger("phase1.foodbase_dedup")

RECIPES_CLEAN_PATH = "data/processed/recipes_clean.jsonl.gz"


def _foodbase_index(foodbase_rows: list[dict], lsh):
    """Signatures + band buckets for the FoodBase recipes.

    Returns ``(signatures, buckets)`` where ``signatures`` maps a FoodBase
    row index to its MinHash signature and ``buckets`` maps a band-bucket key
    to the FoodBase indices in it (so a streamed RecipeNLG recipe sharing any
    band is a candidate).
    """
    from src.evaluation.cookbert_suite import recipe_text

    texts = [recipe_text(r) for r in foodbase_rows]
    ids = list(range(len(foodbase_rows)))
    signatures = {i: lsh.signature(t) for i, t in zip(ids, texts)}
    buckets = lsh.build_index(texts, ids)
    return signatures, buckets


def _recipenlg_text(row: dict) -> str:
    """RecipeNLG instruction text for a cleaned-corpus row (the ``instructions``
    list joined with spaces), matching FoodBase's instructions-only text."""
    return " ".join(row.get("instructions") or [])


def near_dup_check(
    foodbase_rows: list[dict],
    *,
    recipes_clean_path: str | Path = RECIPES_CLEAN_PATH,
    num_perm: int = 128,
    bands: int = 32,
    shingle_size: int = 3,
    min_jaccard: float = 0.5,
    max_recipenlg: int | None = None,
) -> dict:
    """Quantify FoodBase↔RecipeNLG near-duplication by streaming RecipeNLG.

    Args:
        foodbase_rows: :func:`src.evaluation.cookbert_suite.load_foodbase` output.
        recipes_clean_path: the cleaned RecipeNLG corpus to stream.
        num_perm/bands/shingle_size: MinHash/LSH params (defaults match
            :class:`src.data.duplicates.MinHashLSH`: threshold ≈ 0.74).
        min_jaccard: report a FoodBase recipe as a near-dup if its best
            RecipeNLG MinHash-Jaccard estimate is ≥ this.
        max_recipenlg: cap on RecipeNLG rows streamed (smoke-test hook); None
            = the whole corpus.

    Returns a summary dict: how many of the FoodBase recipes have a RecipeNLG
    near-dup at/above ``min_jaccard``, the Jaccard distribution, and the
    per-FoodBase best match (index, best RecipeNLG id, best Jaccard).
    """
    from src.data.duplicates import MinHashLSH

    lsh = MinHashLSH(num_perm=num_perm, bands=bands, shingle_size=shingle_size)
    fb_sigs, fb_buckets = _foodbase_index(foodbase_rows, lsh)
    n_fb = len(foodbase_rows)
    logger.info("Built FoodBase LSH index: %d recipes, %d band buckets.", n_fb, len(fb_buckets))

    # Per FoodBase recipe: best (jaccard, recipenlg_id) seen while streaming.
    best: dict[int, tuple[float, object]] = {i: (0.0, None) for i in range(n_fb)}

    path = Path(recipes_clean_path)
    if not path.exists():
        raise FileNotFoundError(
            f"RecipeNLG cleaned corpus not found at {path} — it is a Week-3 "
            f"artifact (gitignored). Run the near-dup check where that file exists."
        )

    n_streamed = 0
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            if max_recipenlg is not None and n_streamed >= max_recipenlg:
                break
            n_streamed += 1
            row = json.loads(line)
            text = _recipenlg_text(row)
            if not text:
                continue
            sig = lsh.signature(text)
            # candidate FoodBase recipes = those sharing any band bucket
            candidates: set[int] = set()
            for band_idx in range(lsh.bands):
                start = band_idx * lsh.rows
                key = tuple([band_idx] + sig[start:start + lsh.rows].tolist())
                if key in fb_buckets:
                    candidates.update(fb_buckets[key])
            for fb_i in candidates:
                jac = lsh.jaccard_estimate(fb_sigs[fb_i], sig)
                if jac > best[fb_i][0]:
                    best[fb_i] = (jac, row.get("id"))
            if n_streamed % 250_000 == 0:
                logger.info("  streamed %d RecipeNLG recipes ...", n_streamed)

    per_recipe = [
        {"foodbase_index": i, "best_jaccard": round(best[i][0], 4),
         "best_recipenlg_id": best[i][1]}
        for i in range(n_fb)
    ]
    n_near = sum(1 for r in per_recipe if r["best_jaccard"] >= min_jaccard)
    n_exact_ish = sum(1 for r in per_recipe if r["best_jaccard"] >= 0.9)
    buckets_dist = {
        ">=0.9": n_exact_ish,
        ">=0.7": sum(1 for r in per_recipe if r["best_jaccard"] >= 0.7),
        ">=0.5": sum(1 for r in per_recipe if r["best_jaccard"] >= 0.5),
        ">=0.3": sum(1 for r in per_recipe if r["best_jaccard"] >= 0.3),
    }
    return {
        "n_foodbase": n_fb,
        "n_recipenlg_streamed": n_streamed,
        "min_jaccard": min_jaccard,
        "n_near_dup": n_near,
        "frac_near_dup": round(n_near / n_fb, 4) if n_fb else 0.0,
        "jaccard_buckets": buckets_dist,
        "lsh_params": {"num_perm": num_perm, "bands": bands, "shingle_size": shingle_size},
        "per_recipe": per_recipe,
    }
