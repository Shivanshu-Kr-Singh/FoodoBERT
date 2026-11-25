"""Significance testing for the FoodoBERT model comparison (Phase 1 / E1).

The Week-10 comparison reported point estimates only, so the four models
looked tied on every NER/cuisine metric. The research report
(``reports/cookbert_recipebert_deep_dive.md`` section 6.1, E1) requires that
every later claim carry a paired 95% interval. This module provides the two
tests it names:

* **Paired bootstrap** — resample the EVALUATION UNITS (NER sentences, or
  cuisine recipes) with replacement, recompute each model's metric and the
  PAIRED difference ``metric(A) - metric(B)`` on every resample, and take
  percentile intervals. The pairing is the whole point: both models are
  scored on the *same* resampled units every time, so the interval on the
  difference cancels the (large) between-unit variance that a naive
  "two independent CIs overlap?" check would leave in. This is exactly the
  procedure Appendix B.4 used for the retrieval MRR differences.

* **McNemar's test** — for a per-example *correct/incorrect* contrast (the
  natural one for cuisine, a single label per recipe), the only information
  about which model is better lives in the DISCORDANT pairs (one right, one
  wrong). McNemar's exact test is the standard paired test for that 2x2
  table and is the one the brief names for cuisine.

Design choices that keep this honest and reproducible:

* The bootstrap recomputes the *same* metric functions the headline uses
  (:func:`src.evaluation.gold_ner.span_prf` for NER,
  :func:`src.evaluation.cuisine_finetune.compute_classification_metrics` for
  cuisine), so a bootstrap mean never silently disagrees with the reported
  point estimate beyond resampling noise.
* Every resample index draw goes through a single seeded
  ``numpy.random.Generator`` (``default_rng(seed)``), so an interval is
  byte-for-byte reproducible from ``(seed, n_resamples, inputs)``.
* NER's unit is the *sentence* (resample whole sentences, never individual
  tokens or spans — spans within a sentence are not independent). Cuisine's
  unit is the *recipe*. Both match how the data was sampled upstream.
* This module imports only ``numpy`` at module load (no torch, no
  transformers, no sklearn-at-import), so it runs in CI and on the Mac and is
  unit-testable without any model. ``scipy``/``sklearn`` are imported lazily
  inside the functions that need them.

Nothing here runs a model: it consumes *saved predictions* (see
``src.evaluation.predictions``) so significance can be recomputed cheaply,
offline, without re-running a single GPU fine-tune.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from src.evaluation.gold_ner import SILVER_LABELS

# Default bootstrap settings. 2,000 resamples match Appendix B.4's paired
# bootstrap; 95% is the two-sided percentile interval the brief asks for.
DEFAULT_N_RESAMPLES = 2000
DEFAULT_CI = 0.95
DEFAULT_SEED = 1  # Appendix B.4 used default_rng(1) for paired differences


# ──────────────────────────────────────────────────────────────────────────────
# Result containers
# ──────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class BootstrapCI:
    """A bootstrap point estimate with a percentile confidence interval.

    ``point`` is the metric on the ORIGINAL (un-resampled) data — the number
    that goes in the headline table. ``mean``/``std`` summarise the bootstrap
    distribution; ``lo``/``hi`` are the percentile bounds at ``ci`` coverage.
    """

    point: float
    mean: float
    std: float
    lo: float
    hi: float
    ci: float
    n_resamples: int
    n_units: int

    def as_dict(self) -> dict:
        return {
            "point": round(self.point, 4),
            "mean": round(self.mean, 4),
            "std": round(self.std, 4),
            "ci_low": round(self.lo, 4),
            "ci_high": round(self.hi, 4),
            "ci": self.ci,
            "n_resamples": self.n_resamples,
            "n_units": self.n_units,
        }


@dataclass(frozen=True)
class PairedBootstrapResult:
    """Paired bootstrap of ``metric(A) - metric(B)``.

    ``significant`` is ``True`` iff the ``ci``-level interval on the
    difference excludes 0 (i.e. the sign of the difference is consistent
    across the interval). ``model_a``/``model_b`` are stored so a report can
    label the direction of the difference unambiguously.
    """

    model_a: str
    model_b: str
    metric: str
    diff_point: float
    diff_mean: float
    diff_std: float
    diff_lo: float
    diff_hi: float
    ci: float
    significant: bool
    n_resamples: int
    n_units: int
    a_ci: BootstrapCI
    b_ci: BootstrapCI

    def as_dict(self) -> dict:
        return {
            "model_a": self.model_a,
            "model_b": self.model_b,
            "metric": self.metric,
            "diff_point": round(self.diff_point, 4),
            "diff_mean": round(self.diff_mean, 4),
            "diff_std": round(self.diff_std, 4),
            "diff_ci_low": round(self.diff_lo, 4),
            "diff_ci_high": round(self.diff_hi, 4),
            "ci": self.ci,
            "significant": self.significant,
            "n_resamples": self.n_resamples,
            "n_units": self.n_units,
            "model_a_ci": self.a_ci.as_dict(),
            "model_b_ci": self.b_ci.as_dict(),
        }


@dataclass(frozen=True)
class McNemarResult:
    """McNemar's exact paired test on per-example correctness.

    ``b`` = A correct & B wrong; ``c`` = A wrong & B correct. ``p_value`` is
    the two-sided exact binomial p on the ``b + c`` discordant pairs against
    p=0.5. ``n_discordant`` is ``b + c``; when it is 0 the test is undefined
    and ``p_value`` is 1.0 (no evidence either way).
    """

    model_a: str
    model_b: str
    n: int
    both_correct: int
    a_only: int   # b: A right, B wrong
    b_only: int   # c: A wrong, B right
    both_wrong: int
    n_discordant: int
    statistic: float
    p_value: float

    def as_dict(self) -> dict:
        return {
            "model_a": self.model_a,
            "model_b": self.model_b,
            "n": self.n,
            "both_correct": self.both_correct,
            "a_only_correct": self.a_only,
            "b_only_correct": self.b_only,
            "both_wrong": self.both_wrong,
            "n_discordant": self.n_discordant,
            "statistic": round(self.statistic, 4),
            "p_value": round(self.p_value, 6),
        }


# ──────────────────────────────────────────────────────────────────────────────
# Generic paired bootstrap over evaluation units
# ──────────────────────────────────────────────────────────────────────────────

def paired_bootstrap(
    metric_a: Callable[[np.ndarray], float],
    metric_b: Callable[[np.ndarray], float],
    n_units: int,
    *,
    model_a: str = "A",
    model_b: str = "B",
    metric_name: str = "metric",
    n_resamples: int = DEFAULT_N_RESAMPLES,
    ci: float = DEFAULT_CI,
    seed: int = DEFAULT_SEED,
) -> PairedBootstrapResult:
    """Paired bootstrap of ``metric_a - metric_b`` over ``n_units`` units.

    ``metric_a`` / ``metric_b`` each take an array of unit indices (into the
    0..n_units-1 range) and return that model's scalar metric computed over
    exactly those units (duplicates included — this is sampling WITH
    replacement). On every resample both models are scored on the SAME index
    array, which is what makes the difference paired.

    Passing the two metrics as closures (rather than this module knowing how
    to score NER vs cuisine) keeps the bootstrap engine task-agnostic and
    guarantees it reuses the caller's exact headline metric.
    """
    if n_units <= 0:
        raise ValueError(f"n_units must be > 0, got {n_units}")
    if n_resamples <= 0:
        raise ValueError(f"n_resamples must be > 0, got {n_resamples}")
    if not (0.0 < ci < 1.0):
        raise ValueError(f"ci must be in (0, 1), got {ci}")

    all_idx = np.arange(n_units)
    point_a = metric_a(all_idx)
    point_b = metric_b(all_idx)
    diff_point = point_a - point_b

    rng = np.random.default_rng(seed)
    a_samples = np.empty(n_resamples, dtype=float)
    b_samples = np.empty(n_resamples, dtype=float)
    for i in range(n_resamples):
        idx = rng.integers(0, n_units, size=n_units)
        a_samples[i] = metric_a(idx)
        b_samples[i] = metric_b(idx)
    diff_samples = a_samples - b_samples

    alpha = 1.0 - ci
    lo_q, hi_q = 100 * (alpha / 2), 100 * (1 - alpha / 2)

    def _ci(point: float, samples: np.ndarray) -> BootstrapCI:
        return BootstrapCI(
            point=float(point),
            mean=float(samples.mean()),
            std=float(samples.std(ddof=1)) if len(samples) > 1 else 0.0,
            lo=float(np.percentile(samples, lo_q)),
            hi=float(np.percentile(samples, hi_q)),
            ci=ci, n_resamples=n_resamples, n_units=n_units,
        )

    diff_lo = float(np.percentile(diff_samples, lo_q))
    diff_hi = float(np.percentile(diff_samples, hi_q))
    return PairedBootstrapResult(
        model_a=model_a, model_b=model_b, metric=metric_name,
        diff_point=float(diff_point),
        diff_mean=float(diff_samples.mean()),
        diff_std=float(diff_samples.std(ddof=1)) if n_resamples > 1 else 0.0,
        diff_lo=diff_lo, diff_hi=diff_hi, ci=ci,
        significant=(diff_lo > 0.0) or (diff_hi < 0.0),
        n_resamples=n_resamples, n_units=n_units,
        a_ci=_ci(point_a, a_samples), b_ci=_ci(point_b, b_samples),
    )


# ──────────────────────────────────────────────────────────────────────────────
# NER: paired bootstrap over sentences, span-level micro/per-label F1
# ──────────────────────────────────────────────────────────────────────────────
#
# Performance note: a naive closure that re-runs ``span_prf`` (and thus
# re-decodes BIO spans for every sentence) on all ``n_resamples`` resamples is
# O(resamples × sentences × decode). With 4 models (6 pairs) × 5 scopes (micro
# + 4 per-label) × 2000 resamples × ~1000 gold sentences that is tens of
# millions of Python-level span decodes — minutes to hours of pure CPU, which
# stalled the real run. Instead we DECODE EACH SENTENCE'S SPANS ONCE, reduce
# each sentence to per-label TP/FP/FN COUNT arrays, and let every resample sum
# those integer counts over the sampled index array with numpy. The result is
# numerically identical to ``span_prf`` (same strict-match TP/FP/FN, same
# micro/macro/per-label F1) but ~100× faster.


def _per_sentence_counts(
    gold: list[list[str]],
    pred: list[list[str]],
    labels: Sequence[str],
) -> dict[str, np.ndarray]:
    """Per-sentence strict-match TP/FP/FN counts per label.

    Returns ``{label: (n, 3) int array}`` where column 0/1/2 are TP/FP/FN for
    that sentence and label — the same quantities ``span_prf`` pools, just
    kept per sentence so a bootstrap can re-pool them over an index set
    without re-decoding. Decodes each sentence's spans exactly once.
    """
    from src.evaluation.gold_ner import bio_to_spans

    wanted = set(labels)
    n = len(gold)
    counts = {lab: np.zeros((n, 3), dtype=np.int64) for lab in labels}
    for i, (g, p) in enumerate(zip(gold, pred)):
        g_spans = {s for s in bio_to_spans(g) if s[0] in wanted}
        p_spans = {s for s in bio_to_spans(p) if s[0] in wanted}
        for lab, *_ in g_spans & p_spans:
            counts[lab][i, 0] += 1
        for lab, *_ in p_spans - g_spans:
            counts[lab][i, 1] += 1
        for lab, *_ in g_spans - p_spans:
            counts[lab][i, 2] += 1
    return counts


def _f1_from_totals(tp: float, fp: float, fn: float) -> float:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return 2 * p * r / (p + r) if p + r else 0.0


def _ner_metric_fn_fast(
    counts: dict[str, np.ndarray],
    labels: Sequence[str],
    *,
    scope: str,
    entity: str | None,
) -> Callable[[np.ndarray], float]:
    """Closure over precomputed per-sentence counts: sum TP/FP/FN over the
    sampled sentence indices, then compute micro/macro/per-label F1 from the
    totals — no span decoding inside the resample loop.

    Macro mirrors ``span_prf``: averaged only over labels with gold support
    (TP+FN > 0) in the resampled set.
    """
    labels = list(labels)

    def fn(idx: np.ndarray) -> float:
        if scope == "per_label":
            c = counts[entity][idx].sum(axis=0)
            return _f1_from_totals(c[0], c[1], c[2])
        if scope == "micro":
            tp = fp = fn_ = 0
            for lab in labels:
                c = counts[lab][idx].sum(axis=0)
                tp += c[0]
                fp += c[1]
                fn_ += c[2]
            return _f1_from_totals(tp, fp, fn_)
        # macro
        f1s = []
        for lab in labels:
            c = counts[lab][idx].sum(axis=0)
            if c[0] + c[2] > 0:  # gold support
                f1s.append(_f1_from_totals(c[0], c[1], c[2]))
        return sum(f1s) / len(f1s) if f1s else 0.0

    return fn


def paired_bootstrap_ner(
    gold_tags: list[list[str]],
    pred_a: list[list[str]],
    pred_b: list[list[str]],
    *,
    model_a: str = "A",
    model_b: str = "B",
    scope: str = "micro",
    entity: str | None = None,
    labels: Sequence[str] = SILVER_LABELS,
    n_resamples: int = DEFAULT_N_RESAMPLES,
    ci: float = DEFAULT_CI,
    seed: int = DEFAULT_SEED,
) -> PairedBootstrapResult:
    """Paired bootstrap of an NER span-F1 metric over SENTENCES.

    ``gold_tags``/``pred_a``/``pred_b`` are aligned lists of BIO2 tag
    sequences (one per sentence, same order and length). The resampling unit
    is the whole sentence. ``scope`` selects micro-F1 (default), macro-F1 or
    a single entity's F1 (``scope="per_label"``, ``entity="PROCESS"`` etc.).
    """
    n = len(gold_tags)
    if not (len(pred_a) == len(pred_b) == n):
        raise ValueError(
            f"gold/pred length mismatch: gold={n}, a={len(pred_a)}, b={len(pred_b)}"
        )
    if scope not in ("micro", "macro", "per_label"):
        raise ValueError(f"scope must be micro|macro|per_label, got {scope!r}")
    if scope == "per_label":
        if entity is None:
            raise ValueError("scope='per_label' requires an entity")
        if entity not in labels:
            raise ValueError(f"entity {entity!r} not in labels {tuple(labels)}")

    metric_name = f"ner_{scope}_f1" if scope != "per_label" else f"ner_f1[{entity}]"
    counts_a = _per_sentence_counts(gold_tags, pred_a, labels)
    counts_b = _per_sentence_counts(gold_tags, pred_b, labels)
    fn_a = _ner_metric_fn_fast(counts_a, labels, scope=scope, entity=entity)
    fn_b = _ner_metric_fn_fast(counts_b, labels, scope=scope, entity=entity)
    return paired_bootstrap(
        fn_a, fn_b, n, model_a=model_a, model_b=model_b, metric_name=metric_name,
        n_resamples=n_resamples, ci=ci, seed=seed,
    )


# ──────────────────────────────────────────────────────────────────────────────
# Cuisine: paired bootstrap over recipes + McNemar on correctness
# ──────────────────────────────────────────────────────────────────────────────

def _cuisine_metric_fn(
    y_true: list[str],
    y_pred: list[str],
    labels: list[str],
    *,
    scope: str,
) -> Callable[[np.ndarray], float]:
    """Closure scoring cuisine predictions over a set of recipe indices.

    ``scope`` is ``"accuracy"``, ``"macro_f1"`` or ``"micro_f1"``; reuses
    :func:`src.evaluation.cuisine_finetune.compute_classification_metrics`.
    """
    from src.evaluation.cuisine_finetune import compute_classification_metrics

    y_true = list(y_true)
    y_pred = list(y_pred)
    key = {"accuracy": "accuracy", "macro_f1": "macro_f1", "micro_f1": "micro_f1"}[scope]

    def fn(idx: np.ndarray) -> float:
        yt = [y_true[i] for i in idx]
        yp = [y_pred[i] for i in idx]
        return compute_classification_metrics(yt, yp, labels)[key]

    return fn


def paired_bootstrap_cuisine(
    y_true: list[str],
    pred_a: list[str],
    pred_b: list[str],
    labels: list[str],
    *,
    model_a: str = "A",
    model_b: str = "B",
    scope: str = "accuracy",
    n_resamples: int = DEFAULT_N_RESAMPLES,
    ci: float = DEFAULT_CI,
    seed: int = DEFAULT_SEED,
) -> PairedBootstrapResult:
    """Paired bootstrap of a cuisine metric over RECIPES.

    ``y_true``/``pred_a``/``pred_b`` are aligned lists of cuisine labels (one
    per eval recipe). ``scope`` is ``accuracy`` (default), ``macro_f1`` or
    ``micro_f1``. The resampling unit is the recipe.
    """
    n = len(y_true)
    if not (len(pred_a) == len(pred_b) == n):
        raise ValueError(
            f"true/pred length mismatch: true={n}, a={len(pred_a)}, b={len(pred_b)}"
        )
    if scope not in ("accuracy", "macro_f1", "micro_f1"):
        raise ValueError(f"scope must be accuracy|macro_f1|micro_f1, got {scope!r}")

    fn_a = _cuisine_metric_fn(y_true, pred_a, labels, scope=scope)
    fn_b = _cuisine_metric_fn(y_true, pred_b, labels, scope=scope)
    return paired_bootstrap(
        fn_a, fn_b, n, model_a=model_a, model_b=model_b, metric_name=f"cuisine_{scope}",
        n_resamples=n_resamples, ci=ci, seed=seed,
    )


def mcnemar_cuisine(
    y_true: Sequence[str],
    pred_a: Sequence[str],
    pred_b: Sequence[str],
    *,
    model_a: str = "A",
    model_b: str = "B",
) -> McNemarResult:
    """McNemar's exact paired test on per-recipe correctness of A vs B.

    Builds the 2x2 table of (A correct?) x (B correct?) over the eval
    recipes, then runs the two-sided exact binomial test on the discordant
    cells (A right/B wrong vs A wrong/B right) against p=0.5. The exact test
    (not the chi-square approximation) is used because the discordant count
    on 1,000 recipes with near-tied models can be small, where the
    chi-square approximation is unreliable.
    """
    n = len(y_true)
    if not (len(pred_a) == len(pred_b) == n):
        raise ValueError(
            f"true/pred length mismatch: true={n}, a={len(pred_a)}, b={len(pred_b)}"
        )
    both_correct = a_only = b_only = both_wrong = 0
    for t, a, b in zip(y_true, pred_a, pred_b):
        ca, cb = (a == t), (b == t)
        if ca and cb:
            both_correct += 1
        elif ca and not cb:
            a_only += 1
        elif cb and not ca:
            b_only += 1
        else:
            both_wrong += 1

    n_disc = a_only + b_only
    if n_disc == 0:
        statistic, p_value = 0.0, 1.0
    else:
        from scipy.stats import binomtest

        k = min(a_only, b_only)
        p_value = float(binomtest(k, n_disc, 0.5, alternative="two-sided").pvalue)
        # Continuity-corrected McNemar statistic, reported for completeness.
        statistic = float((abs(a_only - b_only) - 1) ** 2 / n_disc) if n_disc > 0 else 0.0

    return McNemarResult(
        model_a=model_a, model_b=model_b, n=n,
        both_correct=both_correct, a_only=a_only, b_only=b_only, both_wrong=both_wrong,
        n_discordant=n_disc, statistic=statistic, p_value=p_value,
    )


# ──────────────────────────────────────────────────────────────────────────────
# Pairwise driver over a set of models
# ──────────────────────────────────────────────────────────────────────────────

def all_pairs_ner(
    gold_tags: list[list[str]],
    preds_by_model: dict[str, list[list[str]]],
    *,
    scope: str = "micro",
    entity: str | None = None,
    labels: Sequence[str] = SILVER_LABELS,
    n_resamples: int = DEFAULT_N_RESAMPLES,
    ci: float = DEFAULT_CI,
    seed: int = DEFAULT_SEED,
) -> list[PairedBootstrapResult]:
    """Run :func:`paired_bootstrap_ner` for every ordered model pair.

    ``preds_by_model`` maps a model key to its per-sentence BIO2 predictions.
    Ordered pairs (A,B) with A before B in the dict's key order are returned,
    so each unordered pair appears once with a stable direction.
    """
    if scope == "per_label" and entity is None:
        raise ValueError("scope='per_label' requires an entity")
    keys = list(preds_by_model)
    # Decode each model's per-sentence counts ONCE here, then reuse across all
    # C(k,2) pairs — so calling this 5× (micro + 4 per-label) decodes each
    # model's spans 5× total, not 5 × C(k,2) × 2 times inside the pair loop.
    counts_by_model = {
        k: _per_sentence_counts(gold_tags, preds_by_model[k], labels) for k in keys
    }
    n = len(gold_tags)
    metric_name = f"ner_{scope}_f1" if scope != "per_label" else f"ner_f1[{entity}]"
    out: list[PairedBootstrapResult] = []
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            fn_a = _ner_metric_fn_fast(counts_by_model[a], labels, scope=scope, entity=entity)
            fn_b = _ner_metric_fn_fast(counts_by_model[b], labels, scope=scope, entity=entity)
            out.append(paired_bootstrap(
                fn_a, fn_b, n, model_a=a, model_b=b, metric_name=metric_name,
                n_resamples=n_resamples, ci=ci, seed=seed,
            ))
    return out


def all_pairs_cuisine(
    y_true: list[str],
    preds_by_model: dict[str, list[str]],
    labels: list[str],
    *,
    scope: str = "accuracy",
    n_resamples: int = DEFAULT_N_RESAMPLES,
    ci: float = DEFAULT_CI,
    seed: int = DEFAULT_SEED,
    include_mcnemar: bool = True,
) -> dict:
    """Pairwise paired bootstrap (+ optional McNemar) for cuisine.

    Returns ``{"bootstrap": [PairedBootstrapResult, ...], "mcnemar":
    [McNemarResult, ...]}``, one entry per ordered model pair.
    """
    keys = list(preds_by_model)
    boot: list[PairedBootstrapResult] = []
    mc: list[McNemarResult] = []
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            boot.append(paired_bootstrap_cuisine(
                y_true, preds_by_model[a], preds_by_model[b], labels,
                model_a=a, model_b=b, scope=scope,
                n_resamples=n_resamples, ci=ci, seed=seed,
            ))
            if include_mcnemar:
                mc.append(mcnemar_cuisine(
                    y_true, preds_by_model[a], preds_by_model[b], model_a=a, model_b=b,
                ))
    return {"bootstrap": boot, "mcnemar": mc}
