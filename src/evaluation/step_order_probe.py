"""Step-order probe on a frozen encoder (Phase 1 / E5).

Procedural order is something no baseline was trained for, so it is a fair,
label-free place to look for a real difference (research report section 6.1).
The probe: freeze each model's encoder, embed the two steps of a consecutive
recipe step-pair, and train a tiny logistic head to tell whether the pair is
in the CORRECT order or SWAPPED. A better procedural representation gives the
head more to work with, so higher probe accuracy reflects the encoder, not the
head (the head is identical and tiny for every model).

Design:

* Examples come from :func:`src.training.objectives.build_sop_examples` applied
  to TEST-partition recipes' instruction steps — one balanced example per
  consecutive step pair (coin-flip keep/swap), the same construction Week 9
  used, so the probe measures exactly the order signal the project cares about.
* Features: embed step_a and step_b separately with the frozen encoder
  (mean-pooled, L2-normalised; :mod:`src.evaluation.encode`), then form the
  standard sentence-pair feature ``[a, b, a-b, a*b]``. Order information lives
  in ``a-b`` (antisymmetric), so a linear head can read it only if the encoder
  separates the two steps meaningfully.
* Head: scikit-learn ``LogisticRegression`` (already a project dependency),
  trained on a train split of examples, evaluated on a disjoint test split
  (split by RECIPE so a recipe's pairs never straddle the split). Report
  accuracy, with a bootstrap 95% CI over test examples.

Everything except embedding is pure numpy/sklearn; only the embedding step
needs torch (via :mod:`src.evaluation.encode`).
"""

from __future__ import annotations

import gzip
import json
import logging
import random
from pathlib import Path

import numpy as np

from src.evaluation.significance import BootstrapCI

logger = logging.getLogger("phase1.step_order_probe")

RECIPES_CLEAN_PATH = "data/processed/recipes_clean.jsonl.gz"


# ──────────────────────────────────────────────────────────────────────────────
# Example construction from TEST-partition recipes
# ──────────────────────────────────────────────────────────────────────────────

def build_step_order_examples(
    n_recipes: int,
    *,
    sample_seed: int = 42,
    recipes_clean_path: str | Path = RECIPES_CLEAN_PATH,
    max_scan: int | None = None,
) -> list[dict]:
    """Reservoir-sample ``n_recipes`` TEST-partition recipes with ≥2 steps and
    emit consecutive step-pair order examples (via
    :func:`src.training.objectives.build_sop_examples`). Each example dict:
    ``{"recipe_id", "step_a", "step_b", "label"}`` where ``label`` is 1 for
    correct order, 0 for swapped. Deterministic in ``(n_recipes, sample_seed)``.
    """
    from src.training.objectives import build_sop_examples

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
            # Coerce steps to non-empty strings defensively: corpus rows are
            # not guaranteed to hold only strings (a numeric step can arrive as
            # a float), and build_sop_examples tokenizes them downstream.
            steps = [str(s).strip() for s in (row.get("instructions") or [])
                     if s is not None and str(s).strip()]
            if len(steps) < 2:
                continue
            seen += 1
            item = {"id": row.get("id"), "steps": steps}
            if len(reservoir) < n_recipes:
                reservoir.append(item)
            else:
                j = rng.randint(0, seen - 1)
                if j < n_recipes:
                    reservoir[j] = item

    examples: list[dict] = []
    ex_rng = random.Random(sample_seed + 1)
    for rec in reservoir:
        for ex in build_sop_examples(rec["id"], rec["steps"], rng=ex_rng):
            examples.append({
                "recipe_id": ex.recipe_id,
                "step_a": ex.step_a, "step_b": ex.step_b,
                "label": 1 if ex.correct_order else 0,
            })
    logger.info("Built %d step-order examples from %d test recipes.",
                len(examples), len(reservoir))
    return examples


def split_by_recipe(
    examples: list[dict], *, test_frac: float = 0.3, split_seed: int = 42,
) -> tuple[list[dict], list[dict]]:
    """Train/test split by RECIPE id (a recipe's pairs never straddle the
    split, so the head cannot memorise a recipe's style on one side and be
    tested on it on the other). Deterministic in ``split_seed``."""
    recipe_ids = sorted({e["recipe_id"] for e in examples})
    rng = random.Random(split_seed)
    rng.shuffle(recipe_ids)
    n_test = max(1, int(round(len(recipe_ids) * test_frac)))
    test_ids = set(recipe_ids[:n_test])
    train = [e for e in examples if e["recipe_id"] not in test_ids]
    test = [e for e in examples if e["recipe_id"] in test_ids]
    return train, test


# ──────────────────────────────────────────────────────────────────────────────
# Features + head (sklearn)
# ──────────────────────────────────────────────────────────────────────────────

def pair_features(emb_a: np.ndarray, emb_b: np.ndarray) -> np.ndarray:
    """Standard sentence-pair feature ``[a, b, a-b, a*b]`` (shape
    ``(n, 4h)``). The antisymmetric ``a-b`` block is what carries order."""
    if emb_a.shape != emb_b.shape:
        raise ValueError(f"shape mismatch {emb_a.shape} vs {emb_b.shape}")
    return np.concatenate([emb_a, emb_b, emb_a - emb_b, emb_a * emb_b], axis=1)


def accuracy_ci(
    correct: np.ndarray, *, n_resamples: int = 2000, ci: float = 0.95, seed: int = 1,
) -> BootstrapCI:
    """Bootstrap 95% CI on accuracy by resampling test examples. ``correct``
    is a 0/1 array of per-example correctness."""
    correct = correct.astype(float)
    n = len(correct)
    rng = np.random.default_rng(seed)
    samples = np.empty(n_resamples, dtype=float)
    for i in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        samples[i] = correct[idx].mean()
    alpha = 1.0 - ci
    return BootstrapCI(
        point=float(correct.mean()),
        mean=float(samples.mean()),
        std=float(samples.std(ddof=1)) if n_resamples > 1 else 0.0,
        lo=float(np.percentile(samples, 100 * alpha / 2)),
        hi=float(np.percentile(samples, 100 * (1 - alpha / 2))),
        ci=ci, n_resamples=n_resamples, n_units=n,
    )


# ──────────────────────────────────────────────────────────────────────────────
# Full probe runner (loads encoders)
# ──────────────────────────────────────────────────────────────────────────────

def run_step_order_probe(
    model_keys: list[str],
    examples: list[dict],
    *,
    test_frac: float = 0.3,
    split_seed: int = 42,
    head_seed: int = 42,
    n_resamples: int = 2000,
    ci: float = 0.95,
    bootstrap_seed: int = 1,
    batch_size: int = 64,
    max_length: int = 128,
) -> dict:
    """For each model: freeze the encoder, embed all step texts once, train a
    logistic head on the train split, score accuracy (+ bootstrap CI) on the
    recipe-disjoint test split. Needs torch + transformers + sklearn."""
    from sklearn.linear_model import LogisticRegression

    from src.evaluation.encode import embed_texts, load_encoder, pick_device

    train_ex, test_ex = split_by_recipe(examples, test_frac=test_frac, split_seed=split_seed)
    logger.info("Step-order split: %d train / %d test examples (recipe-disjoint).",
                len(train_ex), len(test_ex))
    if not train_ex or not test_ex:
        raise ValueError("empty train or test split; need more recipes/examples.")

    device = pick_device()
    # Dedup step texts so each unique step is embedded once per model.
    def _texts(exs):
        return [e["step_a"] for e in exs], [e["step_b"] for e in exs]

    train_a, train_b = _texts(train_ex)
    test_a, test_b = _texts(test_ex)
    y_train = np.array([e["label"] for e in train_ex])
    y_test = np.array([e["label"] for e in test_ex])

    per_model: dict[str, dict] = {}
    for mk in model_keys:
        logger.info("Step-order probe: embedding steps with %s ...", mk)
        tokenizer, encoder = load_encoder(mk)

        def emb(texts, _enc=encoder, _tok=tokenizer):
            return embed_texts(_tok, _enc, texts, device=device,
                               batch_size=batch_size, max_length=max_length)

        feat_train = pair_features(emb(train_a), emb(train_b))
        feat_test = pair_features(emb(test_a), emb(test_b))
        del encoder

        clf = LogisticRegression(max_iter=1000, random_state=head_seed)
        clf.fit(feat_train, y_train)
        pred = clf.predict(feat_test)
        correct = (pred == y_test).astype(int)
        acc_ci = accuracy_ci(correct, n_resamples=n_resamples, ci=ci, seed=bootstrap_seed)
        per_model[mk] = {
            "accuracy": round(float(correct.mean()), 4),
            "accuracy_ci": acc_ci.as_dict(),
            "n_train": len(train_ex), "n_test": len(test_ex),
            "test_label_balance": round(float(y_test.mean()), 4),
        }
        logger.info("  %s step-order accuracy = %.4f", mk, per_model[mk]["accuracy"])

    return {
        "n_examples": len(examples),
        "n_train": len(train_ex), "n_test": len(test_ex),
        "chance": 0.5,
        "n_resamples": n_resamples, "ci": ci, "bootstrap_seed": bootstrap_seed,
        "per_model": per_model,
    }
