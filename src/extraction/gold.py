"""Gold test-set annotation substrate for culinary NER (Week 6).

The gold set is the **credibility anchor**: every Week-10+ evaluation number is
measured against it, so it must be hand-annotated by a human. This module does
NOT fabricate gold labels. It builds everything a human needs to annotate
efficiently and correctly:

1. **Samples 500-1000 instruction sentences from the TEST partition only** — so
   the gold set never overlaps the silver training data (train split).
2. **Pre-fills each sentence with the weak-supervision prediction** as a
   starting point, so the annotator corrects rather than labels from scratch.
3. **Exports two formats**: a Label Studio task JSON (with the pre-annotations
   as "predictions") and a simple CSV form, both to
   ``annotations/culinary_ner/gold/``.
4. **Designates an overlap subset** (default ≥100 sentences) that two
   annotators both label, for the Cohen's κ inter-annotator-agreement measure.

The κ is computed later by :mod:`src.extraction.agreement` once two annotators
have filled the overlap set. Until then the gold labels are "pending".
"""

from __future__ import annotations

import csv
import json
import logging
import random
from pathlib import Path

from src.corpus.builder import iter_clean_recipes
from src.extraction.labeling import label_sentence

logger = logging.getLogger("week6.gold")

DEFAULT_CLEAN_PATH = "data/processed/recipes_clean.jsonl.gz"
DEFAULT_GOLD_DIR = "annotations/culinary_ner/gold"
GOLD_PARTITION = "test"      # NEVER sample gold from train/val


def _reservoir_sample_test_sentences(
    clean_path, *, size, seed, max_recipes=None, exclude=None,
):
    """Uniform reservoir sample of test-partition instruction sentences.

    ``exclude`` is an optional set of ``(recipe_id, sent_idx)`` keys that are
    skipped entirely (never candidates), e.g. sentences already in the gold set.
    """
    rng = random.Random(seed)
    reservoir: list[dict] = []
    exclude = exclude or set()
    n_seen = 0
    n_recipes = 0
    for rec in iter_clean_recipes(clean_path):
        if rec.get("partition") != GOLD_PARTITION:
            continue
        n_recipes += 1
        if max_recipes is not None and n_recipes > max_recipes:
            break
        ner_terms = rec.get("ner") or []
        for sent_idx, sent in enumerate(rec.get("instructions") or []):
            if not isinstance(sent, str) or len(sent.strip()) < 10:
                continue
            if (rec.get("id"), sent_idx) in exclude:
                continue
            n_seen += 1
            item = {
                "recipe_id": rec.get("id"),
                "source": rec.get("source"),
                "sent_idx": sent_idx,
                "text": sent,
                "ner_terms": ner_terms,
            }
            if len(reservoir) < size:
                reservoir.append(item)
            else:
                j = rng.randint(0, n_seen - 1)
                if j < size:
                    reservoir[j] = item
    return reservoir, n_seen


def _to_label_studio_task(item: dict, prefill: dict) -> dict:
    """One Label Studio task with the weak prediction as a pre-annotation."""
    results = []
    for span in prefill["spans"]:
        results.append({
            "from_name": "label",
            "to_name": "text",
            "type": "labels",
            "value": {
                "start": span["start"],
                "end": span["end"],
                "text": span["text"],
                "labels": [span["label"]],
            },
        })
    return {
        "data": {
            "text": item["text"],
            "recipe_id": item["recipe_id"],
            "sent_idx": item["sent_idx"],
        },
        "predictions": [{"model_version": "weak_supervision_v1", "result": results}],
    }


def build_gold_substrate(
    *,
    clean_path: str | Path = DEFAULT_CLEAN_PATH,
    out_dir: str | Path = DEFAULT_GOLD_DIR,
    gold_size: int = 800,
    overlap_size: int = 150,
    include_cuisine: bool = False,
    seed: int = 42,
    max_recipes: int | None = None,
) -> dict:
    """Build the gold-annotation substrate (sampled + pre-filled, not labeled).

    Args:
        clean_path: cleaned corpus.
        out_dir: output dir (``annotations/culinary_ner/gold``).
        gold_size: number of sentences to annotate (plan: 500-1000).
        overlap_size: subset both annotators label for κ (plan: ≥100).
        include_cuisine: include CUISINE in the pre-fill.
        seed: RNG seed.
        max_recipes: optional cap for smoke tests.

    Returns:
        A stats dict with sample sizes and output paths. Gold labels are
        PENDING human annotation.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    items, n_scanned = _reservoir_sample_test_sentences(
        clean_path, size=gold_size, seed=seed, max_recipes=max_recipes,
    )
    # Stable order for reproducible files.
    items.sort(key=lambda it: (it["recipe_id"] if it["recipe_id"] is not None else -1,
                               it["sent_idx"]))

    # Pre-fill with the weak-supervision prediction.
    tasks = []
    csv_rows = []
    overlap_ids = set(range(min(overlap_size, len(items))))
    for i, it in enumerate(items):
        prefill = label_sentence(
            it["text"], it["ner_terms"], include_cuisine=include_cuisine
        )
        tasks.append(_to_label_studio_task(it, prefill))
        csv_rows.append({
            "gold_id": i,
            "recipe_id": it["recipe_id"],
            "sent_idx": it["sent_idx"],
            "overlap_subset": i in overlap_ids,
            "text": it["text"],
            "tokens": " ".join(prefill["tokens"]),
            "prefilled_tags": " ".join(prefill["tags"]),
            "corrected_tags": "",   # annotator fills this
        })

    ls_path = out_dir / "gold_tasks.labelstudio.json"
    with open(ls_path, "w", encoding="utf-8") as fh:
        json.dump(tasks, fh, ensure_ascii=False, indent=1)

    csv_path = out_dir / "gold_todo.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(csv_rows[0].keys()) if csv_rows else [])
        writer.writeheader()
        writer.writerows(csv_rows)

    # Two per-annotator copies of the overlap subset for the κ measurement.
    overlap_rows = [r for r in csv_rows if r["overlap_subset"]]
    for ann in ("annotatorA", "annotatorB"):
        p = out_dir / f"overlap_{ann}.csv"
        with open(p, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(overlap_rows[0].keys()) if overlap_rows else [])
            writer.writeheader()
            writer.writerows(overlap_rows)

    stats = {
        "gold_partition": GOLD_PARTITION,
        "n_test_sentences_scanned": n_scanned,
        "n_gold_sentences": len(items),
        "overlap_subset_size": len(overlap_rows),
        "status": "PENDING_HUMAN_ANNOTATION",
        "outputs": {
            "label_studio_tasks": str(ls_path),
            "gold_todo_csv": str(csv_path),
            "overlap_annotatorA": str(out_dir / "overlap_annotatorA.csv"),
            "overlap_annotatorB": str(out_dir / "overlap_annotatorB.csv"),
        },
        "seed": seed,
    }
    logger.info(
        "Gold substrate: %d sentences from TEST (overlap %d), PENDING annotation.",
        len(items), len(overlap_rows),
    )
    return stats


def read_gold_todo(path: str | Path) -> list[dict]:
    """Read ``gold_todo.csv`` rows with typed ids, token lists and prefill tags."""
    rows = []
    with open(path, encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            rows.append({
                "gold_id": int(row["gold_id"]),
                "recipe_id": int(row["recipe_id"]),
                "sent_idx": int(row["sent_idx"]),
                "overlap_subset": str(row["overlap_subset"]).strip() == "True",
                "text": row["text"],
                "tokens": row["tokens"].split(),
                "prefilled_tags": (row.get("prefilled_tags") or "").split(),
            })
    return rows


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def extend_gold_substrate(
    *,
    clean_path: str | Path = DEFAULT_CLEAN_PATH,
    gold_todo_csv: str | Path = Path(DEFAULT_GOLD_DIR) / "gold_todo.csv",
    work_dir: str | Path = Path(DEFAULT_GOLD_DIR) / "work",
    n_new: int = 200,
    seed: int = 43,
    include_cuisine: bool = False,
    max_recipes: int | None = None,
) -> dict:
    """Extend the 800-sentence gold substrate with ``n_new`` fresh TEST sentences.

    The existing ``gold_todo.csv`` rows are kept unchanged (same gold_id,
    tokens and pre-fill). New sentences follow the same sampling rules as
    :func:`build_gold_substrate` (test partition only, ``len(text.strip()) >=
    10``, uniform reservoir over the stream) with a different seed, never
    re-draw an existing ``(recipe_id, sent_idx)``, get ``gold_id``s continuing
    after the existing maximum and ``overlap_subset = False``.

    Writes two files to ``work_dir`` (``gold_todo.csv`` is not modified):

    * ``substrate_1000.jsonl`` — gold_id, recipe_id, sent_idx, overlap_subset,
      text, tokens (the annotation substrate; no labels).
    * ``silver_prefill.jsonl`` — gold_id, tags: the weak-supervision pre-fill,
      kept apart so annotation can stay blind to it. It is used only afterwards
      to measure silver-label quality against the gold labels.
    """
    work_dir = Path(work_dir)
    existing = read_gold_todo(gold_todo_csv)
    exclude = {(r["recipe_id"], r["sent_idx"]) for r in existing}

    items, n_scanned = _reservoir_sample_test_sentences(
        clean_path, size=n_new, seed=seed, max_recipes=max_recipes, exclude=exclude,
    )
    items.sort(key=lambda it: (it["recipe_id"] if it["recipe_id"] is not None else -1,
                               it["sent_idx"]))

    substrate: list[dict] = []
    prefill: list[dict] = []
    for r in existing:
        substrate.append({
            "gold_id": r["gold_id"],
            "recipe_id": r["recipe_id"],
            "sent_idx": r["sent_idx"],
            "overlap_subset": r["overlap_subset"],
            "text": r["text"],
            "tokens": r["tokens"],
        })
        prefill.append({"gold_id": r["gold_id"], "tags": r["prefilled_tags"]})

    next_id = max((r["gold_id"] for r in existing), default=-1) + 1
    for offset, it in enumerate(items):
        labeled = label_sentence(it["text"], it["ner_terms"], include_cuisine=include_cuisine)
        gold_id = next_id + offset
        substrate.append({
            "gold_id": gold_id,
            "recipe_id": it["recipe_id"],
            "sent_idx": it["sent_idx"],
            "overlap_subset": False,
            "text": it["text"],
            "tokens": labeled["tokens"],
        })
        prefill.append({"gold_id": gold_id, "tags": labeled["tags"]})

    substrate_path = work_dir / "substrate_1000.jsonl"
    prefill_path = work_dir / "silver_prefill.jsonl"
    _write_jsonl(substrate_path, substrate)
    _write_jsonl(prefill_path, prefill)

    stats = {
        "gold_partition": GOLD_PARTITION,
        "n_existing": len(existing),
        "n_new": len(items),
        "n_total": len(substrate),
        "new_gold_ids": [next_id, next_id + len(items) - 1] if items else [],
        "n_test_sentences_scanned_excluding_existing": n_scanned,
        "seed": seed,
        "outputs": {
            "substrate": str(substrate_path),
            "silver_prefill": str(prefill_path),
        },
    }
    logger.info(
        "Gold substrate extended: %d existing + %d new = %d sentences (seed %d).",
        len(existing), len(items), len(substrate), seed,
    )
    return stats
