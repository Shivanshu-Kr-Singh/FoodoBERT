"""Few-shot gold-NER learning curves via grouped k-fold CV (Phase 1 / E2).

The 1,000-sentence gold set is the only HAND-ADJUDICATED NER signal in the
project (the 1,000,000-sentence silver set is rule-labelled and caps every
model at the labeller's own ~0.60 F1, which is why the Week-10 silver-trained
NER test could not separate the four models). E2 asks the sharper question:
*trained on a little real gold, which encoder learns culinary NER fastest?* —
the regime where pretraining differences survive fine-tuning (research report
section 6.1, E2).

Protocol:

* **Grouped k-fold by ``recipe_id``.** The gold set has 1,000 sentences over
  997 recipes (3 recipes contributed 2 sentences each). Splitting by
  *sentence* could put a recipe's two sentences on opposite sides of a
  train/test boundary — a small but real leak, since the two share a recipe's
  vocabulary and style. Grouping by ``recipe_id`` forbids that: every recipe
  lands wholly in one fold. Folds are built by shuffling the unique recipe ids
  with ``fold_seed`` and round-robin / contiguous-slice assignment, so they
  are deterministic and reproducible.

* **Learning curve.** For each fold, the other k-1 folds form the TRAIN POOL;
  we fine-tune on the first ``size`` sentences of a seeded shuffle of that
  pool (sizes 100 / 300 / 800), then score on the held-out fold. A size larger
  than the available pool for a fold is skipped for that fold (recorded, not
  silently clamped — clamping would mislabel a 640-sentence run as "800").

* **Aggregation.** Each (size) point is the mean±std of gold span-F1 over all
  (fold x seed) runs that actually ran at that size.

Everything that does not need a GPU — fold construction, subsampling, the
run-plan — is pure and torch-free (unit-tested); only :func:`run_gold_kfold`
imports torch, exactly like :mod:`src.evaluation.ner_finetune`.
"""

from __future__ import annotations

import logging
import random
import time
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from src.evaluation.gold_ner import SILVER_LABELS

logger = logging.getLogger("phase1.gold_kfold")


# ──────────────────────────────────────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class GoldKFoldConfig:
    """Few-shot gold-NER learning-curve config (Phase 1 / E2). Identical
    across all 4 models — only the model/tokenizer differs."""

    k_folds: int = 5
    train_sizes: list[int] = field(default_factory=lambda: [100, 300, 800])
    seeds: list[int] = field(default_factory=lambda: [42, 43])
    fold_seed: int = 42
    num_train_epochs: int = 10
    learning_rate: float = 3e-5
    per_device_train_batch_size: int = 16
    max_length: int = 128
    eval_batch_size: int = 32

    @classmethod
    def from_yaml(cls, path: str | Path) -> GoldKFoldConfig:
        with open(path, encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}
        valid = {f for f in cls.__dataclass_fields__}
        cfg = cls(**{k: v for k, v in raw.items() if k in valid})
        cfg.validate()
        return cfg

    def validate(self) -> None:
        errors: list[str] = []
        if self.k_folds < 2:
            errors.append("k_folds must be >= 2")
        if not self.train_sizes or any(s <= 0 for s in self.train_sizes):
            errors.append("train_sizes must be a non-empty list of positive ints")
        if not self.seeds:
            errors.append("seeds must be a non-empty list")
        if self.num_train_epochs <= 0:
            errors.append("num_train_epochs must be > 0")
        if self.learning_rate <= 0:
            errors.append("learning_rate must be > 0")
        if self.per_device_train_batch_size <= 0:
            errors.append("per_device_train_batch_size must be > 0")
        if self.max_length <= 0:
            errors.append("max_length must be > 0")
        if self.eval_batch_size <= 0:
            errors.append("eval_batch_size must be > 0")
        if errors:
            raise ValueError("Invalid gold k-fold config:\n  - " + "\n  - ".join(errors))


# ──────────────────────────────────────────────────────────────────────────────
# Grouped k-fold construction (torch-free, deterministic)
# ──────────────────────────────────────────────────────────────────────────────

def make_grouped_folds(
    gold_rows: list[dict], k: int, *, fold_seed: int,
) -> list[list[int]]:
    """Partition sentence INDICES into ``k`` folds, grouped by ``recipe_id``.

    Returns a list of ``k`` lists; element ``f`` holds the gold-row indices
    (into ``gold_rows``) whose recipe belongs to fold ``f``. Recipes are
    shuffled by ``fold_seed`` then assigned round-robin to folds (which
    balances fold sizes better than contiguous slicing when recipes carry
    unequal sentence counts), and every sentence of a recipe goes to that
    recipe's fold — so no recipe is split across folds. Deterministic in
    ``(gold_rows order, k, fold_seed)``.
    """
    if k < 2:
        raise ValueError(f"k must be >= 2, got {k}")
    # Group sentence indices by recipe, preserving first-seen recipe order.
    by_recipe: dict[int, list[int]] = {}
    for idx, row in enumerate(gold_rows):
        by_recipe.setdefault(row["recipe_id"], []).append(idx)
    recipe_ids = list(by_recipe)
    if k > len(recipe_ids):
        raise ValueError(f"k={k} exceeds the number of recipes ({len(recipe_ids)})")

    rng = random.Random(fold_seed)
    rng.shuffle(recipe_ids)

    folds: list[list[int]] = [[] for _ in range(k)]
    for i, rid in enumerate(recipe_ids):
        folds[i % k].extend(by_recipe[rid])
    for f in folds:
        f.sort()
    return folds


def subsample_train_pool(
    pool_indices: list[int], size: int, *, seed: int,
) -> list[int] | None:
    """Pick ``size`` sentence indices from ``pool_indices`` (a seeded shuffle,
    first ``size`` taken). Returns ``None`` if the pool is smaller than
    ``size`` (so the caller records a skip rather than training on a short
    pool and mislabelling it). Nested sizes are consistent: with the same
    seed, the 100-subsample is a prefix of the 300-subsample, so the learning
    curve adds data rather than resampling it.
    """
    if size > len(pool_indices):
        return None
    rng = random.Random(seed)
    shuffled = list(pool_indices)
    rng.shuffle(shuffled)
    return sorted(shuffled[:size])


def build_fold_plan(
    gold_rows: list[dict], cfg: GoldKFoldConfig,
) -> dict:
    """Describe (torch-free) exactly which runs would happen: per fold, the
    test size and train-pool size, and per (size) whether each fold can supply
    it. Used by the dry-run plan and to warn about skipped sizes up front."""
    folds = make_grouped_folds(gold_rows, cfg.k_folds, fold_seed=cfg.fold_seed)
    n = len(gold_rows)
    per_fold = []
    for f_idx, test_idx in enumerate(folds):
        pool = n - len(test_idx)
        per_fold.append({"fold": f_idx, "n_test": len(test_idx), "n_train_pool": pool})
    size_feasibility = {}
    for size in cfg.train_sizes:
        feasible = [pf["fold"] for pf in per_fold if pf["n_train_pool"] >= size]
        size_feasibility[size] = {
            "feasible_folds": feasible,
            "n_feasible": len(feasible),
            "n_runs": len(feasible) * len(cfg.seeds),
        }
    total_runs = sum(sf["n_runs"] for sf in size_feasibility.values())
    return {
        "n_sentences": n,
        "n_recipes": len({r["recipe_id"] for r in gold_rows}),
        "k_folds": cfg.k_folds,
        "per_fold": per_fold,
        "train_sizes": list(cfg.train_sizes),
        "seeds": list(cfg.seeds),
        "size_feasibility": size_feasibility,
        "total_runs_per_model": total_runs,
    }


# ──────────────────────────────────────────────────────────────────────────────
# Single fine-tune-on-gold run (needs torch)
# ──────────────────────────────────────────────────────────────────────────────

def _finetune_on_gold(
    model_key: str,
    train_rows: list[dict],
    test_rows: list[dict],
    *,
    seed: int,
    cfg: GoldKFoldConfig,
) -> tuple[dict, dict]:
    """Fine-tune ``model_key``'s token-classification head on ``train_rows``
    (gold sentences) and score on ``test_rows``. Returns ``(metrics,
    predictions)`` where ``predictions`` maps ``gold_id -> BIO2 tags`` for the
    test rows. Mirrors :func:`src.evaluation.ner_finetune.run_ner_finetune`'s
    machinery (same head, collator, first-subword decode)."""
    import tempfile

    import torch
    from transformers import (
        AutoModelForTokenClassification,
        DataCollatorForTokenClassification,
        Trainer,
        TrainingArguments,
    )

    from src.evaluation.gold_ner import evaluate_predictions
    from src.evaluation.head_models import build_head_model
    from src.evaluation.model_registry import get_model_spec
    from src.evaluation.ner_finetune import (
        build_label_maps,
        build_ner_dataset,
        predict_bio_tags,
    )
    from src.utils.reproducibility import set_seed

    set_seed(seed)
    label2id, id2label = build_label_maps(SILVER_LABELS)
    spec = get_model_spec(model_key)
    tokenizer, model = build_head_model(
        spec, AutoModelForTokenClassification,
        num_labels=len(label2id), id2label=id2label, label2id=label2id,
    )
    train_dataset = build_ner_dataset(train_rows, tokenizer, label2id, max_length=cfg.max_length)
    collator = DataCollatorForTokenClassification(tokenizer, label_pad_token_id=-100)

    with tempfile.TemporaryDirectory(prefix="phase1_goldkfold_") as tmp_dir:
        args = TrainingArguments(
            output_dir=tmp_dir,
            num_train_epochs=cfg.num_train_epochs,
            learning_rate=cfg.learning_rate,
            per_device_train_batch_size=cfg.per_device_train_batch_size,
            per_device_eval_batch_size=cfg.eval_batch_size,
            save_strategy="no",
            eval_strategy="no",
            logging_steps=50,
            report_to="none",
            seed=seed,
            remove_unused_columns=False,
            disable_tqdm=True,
        )
        trainer = Trainer(model=model, args=args, train_dataset=train_dataset, data_collator=collator)
        trainer.train()
        predictions = predict_bio_tags(
            trainer.model, tokenizer, test_rows, id2label,
            device=trainer.args.device, batch_size=cfg.eval_batch_size,
            max_length=cfg.max_length,
        )

    metrics = evaluate_predictions(test_rows, predictions, labels=SILVER_LABELS)
    del model, trainer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return metrics, predictions


# ──────────────────────────────────────────────────────────────────────────────
# Full learning-curve runner
# ──────────────────────────────────────────────────────────────────────────────

def run_gold_kfold(
    model_key: str,
    cfg: GoldKFoldConfig,
    gold_rows: list[dict],
    *,
    max_folds: int | None = None,
    experiments_dir: str | Path | None = None,
) -> dict:
    """Run the full grouped-k-fold learning curve for one model.

    For every (fold, size, seed) that is feasible, fine-tune on the gold
    subsample and score on the held-out fold. Returns per-run records and
    per-size aggregates (mean±std of micro/macro/per-label F1 over fold x
    seed). ``max_folds`` caps the number of folds actually run (the smoke
    test's hook — e.g. 1 fold — without changing the fold DEFINITION).
    ``experiments_dir``, if given, writes each run's per-test-sentence
    predictions to
    ``<experiments_dir>/gold_kfold/<model>/size<size>_fold<fold>_seed<seed>.jsonl``
    so Phase 2 can pool a model's predictions over folds and run paired
    significance per training size.
    """
    folds = make_grouped_folds(gold_rows, cfg.k_folds, fold_seed=cfg.fold_seed)
    n = len(gold_rows)
    folds_to_run = folds if max_folds is None else folds[:max_folds]

    runs: list[dict] = []
    skipped: list[dict] = []
    for f_idx, test_idx in enumerate(folds_to_run):
        test_rows = [gold_rows[i] for i in test_idx]
        test_set = set(test_idx)
        pool_indices = [i for i in range(n) if i not in test_set]
        for size in cfg.train_sizes:
            for seed in cfg.seeds:
                chosen = subsample_train_pool(pool_indices, size, seed=seed)
                if chosen is None:
                    skipped.append({"fold": f_idx, "size": size, "seed": seed,
                                    "reason": f"train pool {len(pool_indices)} < size {size}"})
                    continue
                train_rows = [gold_rows[i] for i in chosen]
                logger.info("[%s] fold=%d size=%d seed=%d: train %d / test %d ...",
                            model_key, f_idx, size, seed, len(train_rows), len(test_rows))
                t0 = time.time()
                metrics, predictions = _finetune_on_gold(
                    model_key, train_rows, test_rows, seed=seed, cfg=cfg)
                pred_path = None
                if experiments_dir is not None:
                    from src.evaluation.predictions import (
                        gold_kfold_predictions_path,
                        save_ner_predictions,
                    )

                    out_path = gold_kfold_predictions_path(
                        model_key, size, f_idx, seed, experiments_dir=experiments_dir)
                    save_ner_predictions(out_path, test_rows, predictions)
                    pred_path = str(out_path)
                runs.append({
                    "model_key": model_key, "fold": f_idx, "size": size, "seed": seed,
                    "n_train": len(train_rows), "n_test": len(test_rows),
                    "micro_f1": metrics["micro"]["f1"],
                    "macro_f1": metrics["macro"]["f1"],
                    "per_label_f1": {lab: metrics["per_label"][lab]["f1"] for lab in SILVER_LABELS},
                    "token_accuracy": metrics["token_accuracy"],
                    "wall_clock_seconds": round(time.time() - t0, 1),
                    "predictions_path": pred_path,
                })
    return {
        "model_key": model_key,
        "runs": runs,
        "skipped": skipped,
        "by_size": aggregate_by_size(runs),
    }


def aggregate_by_size(runs: list[dict]) -> dict:
    """Mean±std of micro/macro/per-label F1 over all (fold x seed) runs at
    each training size."""
    import statistics

    def _ms(vals: list[float]) -> dict:
        vals = [v for v in vals if v is not None]
        if not vals:
            return {"mean": None, "std": None, "n": 0}
        return {
            "mean": round(statistics.mean(vals), 4),
            "std": round(statistics.pstdev(vals), 4) if len(vals) > 1 else 0.0,
            "n": len(vals),
        }

    sizes = sorted({r["size"] for r in runs})
    out: dict[int, dict] = {}
    for size in sizes:
        sized = [r for r in runs if r["size"] == size]
        out[size] = {
            "micro_f1": _ms([r["micro_f1"] for r in sized]),
            "macro_f1": _ms([r["macro_f1"] for r in sized]),
            "per_label_f1": {
                lab: _ms([r["per_label_f1"][lab] for r in sized]) for lab in SILVER_LABELS
            },
            "token_accuracy": _ms([r["token_accuracy"] for r in sized]),
            "n_runs": len(sized),
        }
    return out
