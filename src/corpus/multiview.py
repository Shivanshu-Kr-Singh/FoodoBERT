"""Multi-view recipe corpus for FoodoBERT v2 multi-objective pretraining (Week 9).

Week 9 needs two things the Week-4 single-document-per-line corpus doesn't
expose directly:

1. **Three aligned "views" of the same recipe** (title / ingredients /
   instructions) as free positive pairs for the contrastive objective
   (plan item 2 — SimCSE/InfoNCE: "Title, ingredient list, and instructions
   are three views of the same recipe — free positive pairs").
2. **The ordered list of instruction steps** (not pre-joined into one string)
   so Step Order Prediction (plan item 3) can permute them and build
   pairwise/listwise order-prediction examples.

This module streams the SAME cleaned corpus (``data/processed/recipes_clean.jsonl.gz``)
and the SAME leakage-safe train/val/test partitioning logic as Week 4's
``src/corpus/builder.py`` (same near-duplicate cross-split drop set), so the
multi-view corpus is exactly aligned with the Week 8 structured corpus: the
same recipe that is document N in ``corpus/structured/train.txt`` corresponds
to the same views here. No new leakage-prevention logic is invented; this
module reuses ``build_id_partition_map`` and ``compute_cross_split_drops``
from ``src.corpus.builder`` so a single, audited leakage rule governs every
Week-4/8/9 corpus.

Output format: JSON Lines, one recipe per line, written over the **full**
dataset (not a sample) for train/val (test is excluded from pretraining, same
rule as Week 4):

    {"id": 123, "title": "...", "ingredients": ["...", ...],
     "steps": ["...", "...", ...], "n_steps": 7}

Memory stays bounded (streaming write, no corpus held in RAM) just like the
Week-4 builder.
"""

from __future__ import annotations

import gzip
import json
import logging
import time
from pathlib import Path

from src.corpus.builder import (
    build_id_partition_map,
    compute_cross_split_drops,
    iter_clean_recipes,
    load_near_duplicate_pairs,
)

logger = logging.getLogger("week9.multiview")

DEFAULT_CLEAN_PATH = "data/processed/recipes_clean.jsonl.gz"
DEFAULT_NEAR_DUP_PATH = "data/processed/week2_near_duplicates.csv"
DEFAULT_OUT_DIR = "corpus/multiview"

# Recipes need at least this many non-empty ingredients AND steps to be usable
# for contrastive multi-view training (a 3-view positive pair needs 3 non-empty
# views) and for SOP (which needs >= 2 steps to permute).
MIN_INGREDIENTS_FOR_VIEWS = 1
MIN_STEPS_FOR_SOP = 2


def _as_str(value) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, float):
        if value != value:  # NaN
            return ""
        return repr(value)
    return str(value)


def _clean_ws(text) -> str:
    return " ".join(_as_str(text).split())


def _ingredient_names(rec: dict) -> list[str]:
    """Same extraction rule as Week 4's corpus builder (parsed name, falling
    back to the raw NER gazetteer terms), kept consistent across weeks."""
    seen: set[str] = set()
    names: list[str] = []
    for ing in rec.get("ingredients_parsed") or []:
        name = _clean_ws((ing or {}).get("name"))
        if not name or name == "UNKNOWN":
            continue
        key = name.lower()
        if key in seen:
            continue
        seen.add(key)
        names.append(name)
    if not names:
        for term in rec.get("ner") or []:
            term = _clean_ws(term)
            if not term:
                continue
            key = term.lower()
            if key in seen:
                continue
            seen.add(key)
            names.append(term)
    return names


def _steps(rec: dict) -> list[str]:
    """Ordered, cleaned instruction steps (kept as a LIST, not joined)."""
    raw_steps = rec.get("instructions") or []
    out: list[str] = []
    for s in raw_steps:
        cleaned = _clean_ws(s)
        if cleaned:
            out.append(cleaned)
    return out


def render_multiview_record(rec: dict) -> dict | None:
    """Build one multi-view record, or None if the recipe has no usable views.

    A record needs a non-empty title AND at least one ingredient AND at least
    one step to be usable as a 3-view contrastive example; recipes missing any
    view are skipped (they can't form a valid positive triplet). This mirrors
    Week 4's "skip empty docs" rule but applied per-view rather than to a
    single concatenated document.
    """
    title = _clean_ws(rec.get("title") or "")
    ingredients = _ingredient_names(rec)
    steps = _steps(rec)
    if not title or not ingredients or not steps:
        return None
    rid = rec.get("id")
    return {
        "id": int(rid) if rid is not None else None,
        "title": title,
        "ingredients": ingredients,
        "steps": steps,
        "n_ingredients": len(ingredients),
        "n_steps": len(steps),
        "sop_eligible": len(steps) >= MIN_STEPS_FOR_SOP,
    }


def build_multiview_corpus(
    clean_path: str | Path = DEFAULT_CLEAN_PATH,
    out_dir: str | Path = DEFAULT_OUT_DIR,
    near_dup_path: str | Path | None = DEFAULT_NEAR_DUP_PATH,
    write_partitions: tuple[str, ...] = ("train", "val"),
    nrows: int | None = None,
    compress: bool = True,
    log_every: int = 200_000,
) -> dict:
    """Stream the FULL cleaned corpus into the multi-view JSONL format.

    Uses the identical leakage-safe cross-split near-duplicate drop set as
    Week 4 (``src.corpus.builder.compute_cross_split_drops``), so a recipe
    dropped from the Week-8 pretraining corpus for leakage reasons is also
    dropped here — the two corpora stay consistent.

    Args:
        clean_path: Week-3 cleaned JSONL(.gz).
        out_dir: output directory (``corpus/multiview/``).
        near_dup_path: Week-2 near-duplicate pairs CSV; ``None`` disables dedup.
        write_partitions: which partitions to write (test excluded by default,
            same as Week 4 — held out for downstream evaluation, not
            pretraining).
        nrows: optional cap for quick tests; ``None`` processes the WHOLE
            dataset (required for the real run).
        compress: gzip the output files (``.jsonl.gz``) like the Week-3 clean
            corpus, or plain ``.jsonl`` if False.
        log_every: progress logging cadence in recipes.

    Returns:
        Stats dict: per-partition counts, how many recipes were usable vs.
        skipped (missing a view), and output paths.
    """
    clean_path = Path(clean_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_partitions = tuple(write_partitions)

    start = time.time()

    logger.info("Pass 0/1: mapping recipe ids to partitions (same as Week 4) ...")
    id_partition = build_id_partition_map(clean_path, nrows=nrows)

    drop_ids: set[int] = set()
    dedup_stats: dict = {"enabled": False}
    if near_dup_path is not None:
        pairs = load_near_duplicate_pairs(near_dup_path)
        drop_ids, dedup_stats = compute_cross_split_drops(pairs, id_partition)
        dedup_stats["enabled"] = True
    del id_partition

    ext = ".jsonl.gz" if compress else ".jsonl"
    opener = (lambda p: gzip.open(p, "wt", encoding="utf-8")) if compress else (
        lambda p: open(p, "w", encoding="utf-8")
    )
    handles = {part: opener(out_dir / f"{part}{ext}") for part in write_partitions}
    out_paths = {part: str(out_dir / f"{part}{ext}") for part in write_partitions}

    n_seen = 0
    n_dropped_leakage = 0
    n_skipped_missing_view = 0
    n_written: dict[str, int] = {part: 0 for part in write_partitions}
    n_sop_eligible: dict[str, int] = {part: 0 for part in write_partitions}
    step_count_total: dict[str, int] = {part: 0 for part in write_partitions}
    ingredient_count_total: dict[str, int] = {part: 0 for part in write_partitions}

    logger.info("Pass 1/1: rendering multi-view records over the FULL corpus ...")
    try:
        for rec in iter_clean_recipes(clean_path):
            if nrows is not None and n_seen >= nrows:
                break
            n_seen += 1

            rid = rec.get("id")
            partition = rec.get("partition") or "train"

            if rid is not None and int(rid) in drop_ids:
                n_dropped_leakage += 1
                continue

            h = handles.get(partition)
            if h is None:
                continue  # partition not requested for output (e.g. test)

            mv = render_multiview_record(rec)
            if mv is None:
                n_skipped_missing_view += 1
                continue

            h.write(json.dumps(mv, ensure_ascii=False))
            h.write("\n")
            n_written[partition] += 1
            if mv["sop_eligible"]:
                n_sop_eligible[partition] += 1
            step_count_total[partition] += mv["n_steps"]
            ingredient_count_total[partition] += mv["n_ingredients"]

            if n_seen % log_every == 0:
                logger.info("  processed %s recipes ...", f"{n_seen:,}")
    finally:
        for h in handles.values():
            h.close()

    elapsed = time.time() - start
    stats = {
        "clean_path": str(clean_path),
        "out_dir": str(out_dir),
        "write_partitions": list(write_partitions),
        "n_recipes_seen": n_seen,
        "n_dropped_leakage": n_dropped_leakage,
        "n_skipped_missing_view": n_skipped_missing_view,
        "n_written": n_written,
        "n_sop_eligible": n_sop_eligible,
        "avg_steps_per_recipe": {
            part: round(step_count_total[part] / n_written[part], 3)
            if n_written[part] else 0.0
            for part in write_partitions
        },
        "avg_ingredients_per_recipe": {
            part: round(ingredient_count_total[part] / n_written[part], 3)
            if n_written[part] else 0.0
            for part in write_partitions
        },
        "dedup": dedup_stats,
        "output_paths": out_paths,
        "elapsed_seconds": round(elapsed, 1),
    }
    logger.info(
        "Multi-view corpus build complete: %s recipes seen, %s written (train), "
        "%.1fs.",
        f"{n_seen:,}", f"{n_written.get('train', 0):,}", elapsed,
    )
    return stats
