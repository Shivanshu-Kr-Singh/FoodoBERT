"""Paired significance for the few-shot gold-NER learning curves.

``run_gold_kfold`` saves one prediction file per (model, size, fold, seed), each
covering that fold's held-out sentences. The folds and subsamples are identical
across models, so a model's files for a given (size, seed) can be pooled back
into predictions over every sentence covered by the folds that ran, and two
models can be compared PAIRED on exactly the same sentences (the same paired
bootstrap used for the silver-NER comparison). Sentences are keyed by
``(seed, gold_id)`` so the two seeds contribute separate paired observations.

Size 800 only runs on the folds whose train pool is large enough (3 of 5), so
its pooled set is smaller than for sizes 100/300; the intersection of keys
across the two compared models is used, which is the same set for both.
"""

from __future__ import annotations

import re
from pathlib import Path

from src.evaluation.gold_ner import SILVER_LABELS
from src.evaluation.predictions import load_ner_predictions
from src.evaluation.significance import PairedBootstrapResult, paired_bootstrap_ner

_NAME = re.compile(r"size(\d+)_fold(\d+)_seed(\d+)\.jsonl$")


def load_pooled(model_key: str, size: int, *, experiments_dir: str | Path,
                seeds: list[int] | None = None) -> dict[tuple[int, int], dict]:
    """``{(seed, gold_id): {"gold_tags", "pred_tags"}}`` over every fold file
    saved for ``(model_key, size)`` (restricted to ``seeds`` if given)."""
    root = Path(experiments_dir) / "gold_kfold" / model_key
    out: dict[tuple[int, int], dict] = {}
    for path in sorted(root.glob(f"size{size}_fold*_seed*.jsonl")):
        m = _NAME.search(path.name)
        if not m:
            continue
        seed = int(m.group(3))
        if seeds is not None and seed not in seeds:
            continue
        for gid, row in load_ner_predictions(path).items():
            out[(seed, gid)] = {"gold_tags": row["gold_tags"], "pred_tags": row["pred_tags"]}
    return out


def compare_models(model_a: str, model_b: str, size: int, *, experiments_dir: str | Path,
                   scope: str = "micro", entity: str | None = None,
                   seeds: list[int] | None = None, n_resamples: int = 2000,
                   ci: float = 0.95, seed: int = 1) -> PairedBootstrapResult:
    """Paired bootstrap of ``F1(A) - F1(B)`` over the sentences both models were
    scored on at this training size."""
    a = load_pooled(model_a, size, experiments_dir=experiments_dir, seeds=seeds)
    b = load_pooled(model_b, size, experiments_dir=experiments_dir, seeds=seeds)
    keys = sorted(set(a) & set(b))
    if not keys:
        raise ValueError(f"no shared (seed, gold_id) between {model_a} and {model_b} at size {size}")
    for k in keys:
        if a[k]["gold_tags"] != b[k]["gold_tags"]:
            raise ValueError(f"gold tags differ for {k}: models were not scored on the same gold")
    return paired_bootstrap_ner(
        [a[k]["gold_tags"] for k in keys], [a[k]["pred_tags"] for k in keys],
        [b[k]["pred_tags"] for k in keys], model_a=model_a, model_b=model_b,
        scope=scope, entity=entity, labels=SILVER_LABELS,
        n_resamples=n_resamples, ci=ci, seed=seed)
