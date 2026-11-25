"""Saving and loading per-example predictions for the model comparison (E1).

The Week-10 run threw away every per-example prediction and kept only the
aggregate metrics, which made significance testing impossible after the fact
and forced a re-run to get it. This module fixes that: every NER and cuisine
fine-tune run writes its per-example predictions to disk, keyed by the
immutable example id (``gold_id`` for NER sentences, ``recipe_id`` for
cuisine recipes), so :mod:`src.evaluation.significance` can recompute paired
bootstrap / McNemar intervals offline, for any pair of models, without
touching a GPU again.

Layout (the paths E1 names in the research report):

    experiments/
      ner/<model_key>/seed<k>.jsonl       # one line per gold sentence
      cuisine/<model_key>/seed<k>.jsonl   # one line per eval recipe

Each NER line::

    {"gold_id": 0, "tokens": [...], "gold_tags": [...], "pred_tags": [...]}

Each cuisine line::

    {"recipe_id": 123, "gold": "Italian", "pred": "Italian"}

The gold tags/labels are stored ALONGSIDE the predictions (redundant with the
gold files) so a prediction file is self-contained: significance can be
recomputed from ``experiments/`` alone, and a prediction file carries its own
proof of alignment to the gold set (a loader can assert the stored gold
matches the canonical gold). The files are plain JSONL (not gzipped): they
are small (1,000 lines for NER, a few thousand for cuisine) and being
diff-able / greppable in git is worth more than the bytes here.

Alignment is by id, never by position: :func:`load_ner_predictions` and
:func:`load_cuisine_predictions` return dicts keyed by id, and the helpers
that feed :mod:`significance` re-order predictions to the canonical gold
order, so a model whose file happened to be written in a different order
still lines up correctly.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path

DEFAULT_EXPERIMENTS_DIR = "experiments"


# ──────────────────────────────────────────────────────────────────────────────
# Path helpers
# ──────────────────────────────────────────────────────────────────────────────

def ner_predictions_path(
    model_key: str, seed: int, *, experiments_dir: str | Path = DEFAULT_EXPERIMENTS_DIR,
) -> Path:
    """``experiments/ner/<model_key>/seed<seed>.jsonl``."""
    return Path(experiments_dir) / "ner" / model_key / f"seed{seed}.jsonl"


def cuisine_predictions_path(
    model_key: str, seed: int, *, experiments_dir: str | Path = DEFAULT_EXPERIMENTS_DIR,
) -> Path:
    """``experiments/cuisine/<model_key>/seed<seed>.jsonl``."""
    return Path(experiments_dir) / "cuisine" / model_key / f"seed{seed}.jsonl"


def gold_kfold_predictions_path(
    model_key: str, size: int, fold: int, seed: int,
    *, experiments_dir: str | Path = DEFAULT_EXPERIMENTS_DIR,
) -> Path:
    """``experiments/gold_kfold/<model_key>/size<size>_fold<fold>_seed<seed>.jsonl``.

    One file per (model, training size, fold, seed) few-shot run. The fold is
    part of the name because each fold predicts on a DISJOINT held-out set, so
    pooling a model's prediction across folds reconstructs predictions over
    the whole gold set at a given training size (what Phase 2 compares).
    """
    return (Path(experiments_dir) / "gold_kfold" / model_key
            / f"size{size}_fold{fold}_seed{seed}.jsonl")


# ──────────────────────────────────────────────────────────────────────────────
# Saving
# ──────────────────────────────────────────────────────────────────────────────

def save_ner_predictions(
    path: str | Path,
    gold_rows: Sequence[Mapping],
    predictions: Mapping[int, Sequence[str]],
) -> Path:
    """Write per-sentence NER predictions, one JSON line per gold sentence.

    ``gold_rows`` is :func:`src.evaluation.gold_ner.load_gold_test`'s output;
    ``predictions`` maps ``gold_id -> predicted BIO2 tags``. Every gold
    sentence must have a prediction (raises otherwise). Lines are written in
    ``gold_id`` order for a stable, diff-friendly file.
    """
    missing = [r["gold_id"] for r in gold_rows if r["gold_id"] not in predictions]
    if missing:
        raise ValueError(
            f"{len(missing)} gold sentences have no prediction, e.g. {missing[:5]}"
        )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = sorted(gold_rows, key=lambda r: r["gold_id"])
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            gid = r["gold_id"]
            pred = list(predictions[gid])
            if len(pred) != len(r["tokens"]):
                raise ValueError(
                    f"gold_id {gid}: {len(pred)} predicted tags vs {len(r['tokens'])} tokens"
                )
            fh.write(json.dumps({
                "gold_id": gid,
                "tokens": list(r["tokens"]),
                "gold_tags": list(r["tags"]),
                "pred_tags": pred,
            }, ensure_ascii=False) + "\n")
    return path


def save_cuisine_predictions(
    path: str | Path,
    eval_rows: Sequence[Mapping],
    predictions: Sequence[str],
) -> Path:
    """Write per-recipe cuisine predictions, one JSON line per eval recipe.

    ``eval_rows`` is the ``data["eval_rows"]`` list from
    :func:`src.evaluation.cuisine_finetune.prepare_cuisine_data` (each a
    ``{"id", "text", "cuisine"}`` dict); ``predictions`` is the list returned
    by :func:`predict_cuisine`, aligned 1:1 with ``eval_rows`` in order.
    Lines are written in ``recipe_id`` order.
    """
    if len(eval_rows) != len(predictions):
        raise ValueError(
            f"{len(eval_rows)} eval rows vs {len(predictions)} predictions"
        )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    paired = sorted(zip(eval_rows, predictions), key=lambda rp: rp[0]["id"])
    with open(path, "w", encoding="utf-8") as fh:
        for row, pred in paired:
            fh.write(json.dumps({
                "recipe_id": row["id"],
                "gold": row["cuisine"],
                "pred": pred,
            }, ensure_ascii=False) + "\n")
    return path


# ──────────────────────────────────────────────────────────────────────────────
# Loading
# ──────────────────────────────────────────────────────────────────────────────

def load_ner_predictions(path: str | Path) -> dict[int, dict]:
    """Load NER predictions into ``{gold_id: {tokens, gold_tags, pred_tags}}``."""
    out: dict[int, dict] = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            out[row["gold_id"]] = {
                "tokens": row["tokens"],
                "gold_tags": row["gold_tags"],
                "pred_tags": row["pred_tags"],
            }
    return out


def load_cuisine_predictions(path: str | Path) -> dict[int, dict]:
    """Load cuisine predictions into ``{recipe_id: {gold, pred}}``."""
    out: dict[int, dict] = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            out[row["recipe_id"]] = {"gold": row["gold"], "pred": row["pred"]}
    return out


# ──────────────────────────────────────────────────────────────────────────────
# Alignment helpers for significance testing
# ──────────────────────────────────────────────────────────────────────────────

def align_ner_for_significance(
    pred_files: Mapping[str, str | Path],
) -> tuple[list[list[str]], dict[str, list[list[str]]]]:
    """Load several models' NER prediction files and align them by ``gold_id``.

    Returns ``(gold_tags, {model_key: pred_tags})`` where every list is in the
    SAME ``gold_id`` order across all models, ready for
    :func:`src.evaluation.significance.all_pairs_ner`. Raises if the models
    disagree on the gold tags for any sentence (which would mean they were not
    scored against the same gold set) or on which ids are present.
    """
    loaded = {k: load_ner_predictions(p) for k, p in pred_files.items()}
    if not loaded:
        raise ValueError("no prediction files given")

    id_sets = {k: set(v) for k, v in loaded.items()}
    ref_key = next(iter(loaded))
    ref_ids = id_sets[ref_key]
    for k, ids in id_sets.items():
        if ids != ref_ids:
            only_ref = sorted(ref_ids - ids)[:5]
            only_k = sorted(ids - ref_ids)[:5]
            raise ValueError(
                f"model {k!r} and {ref_key!r} cover different gold ids "
                f"(e.g. only in {ref_key}: {only_ref}, only in {k}: {only_k})"
            )

    gold_ids = sorted(ref_ids)
    gold_tags = [loaded[ref_key][gid]["gold_tags"] for gid in gold_ids]
    for k, preds in loaded.items():
        for gid in gold_ids:
            if preds[gid]["gold_tags"] != loaded[ref_key][gid]["gold_tags"]:
                raise ValueError(
                    f"model {k!r} stored different gold tags than {ref_key!r} "
                    f"for gold_id {gid} — they were not scored on the same gold set"
                )
    preds_by_model = {
        k: [loaded[k][gid]["pred_tags"] for gid in gold_ids] for k in loaded
    }
    return gold_tags, preds_by_model


def align_cuisine_for_significance(
    pred_files: Mapping[str, str | Path],
) -> tuple[list[str], dict[str, list[str]]]:
    """Load several models' cuisine prediction files and align by ``recipe_id``.

    Returns ``(y_true, {model_key: y_pred})`` in a shared ``recipe_id`` order,
    ready for :func:`src.evaluation.significance.all_pairs_cuisine`. Raises if
    the models disagree on the gold label for any recipe or on which recipe
    ids are present.
    """
    loaded = {k: load_cuisine_predictions(p) for k, p in pred_files.items()}
    if not loaded:
        raise ValueError("no prediction files given")

    ref_key = next(iter(loaded))
    ref_ids = set(loaded[ref_key])
    for k, v in loaded.items():
        if set(v) != ref_ids:
            raise ValueError(
                f"model {k!r} and {ref_key!r} cover different recipe ids"
            )
    recipe_ids = sorted(ref_ids)
    y_true = [loaded[ref_key][rid]["gold"] for rid in recipe_ids]
    for k, preds in loaded.items():
        for rid in recipe_ids:
            if preds[rid]["gold"] != loaded[ref_key][rid]["gold"]:
                raise ValueError(
                    f"model {k!r} stored a different gold label than {ref_key!r} "
                    f"for recipe_id {rid}"
                )
    preds_by_model = {k: [loaded[k][rid]["pred"] for rid in recipe_ids] for k in loaded}
    return y_true, preds_by_model
