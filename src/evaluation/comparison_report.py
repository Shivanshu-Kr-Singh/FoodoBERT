"""Phase 2 — the single statistical comparison report ("comparison v1").

Pulls every Phase-1 evaluation output into ONE honest, defensible comparison
of the four models (bert_base, foodobert_v1, recipebert, cookbert) across all
the metrics the brief lists:

* NER micro-F1 + per-entity precision/recall/F1 (gold test set)
* few-shot NER learning curves (100/300/800 gold sentences)
* FoodBase F1 (CookBERT's 5 schemes, its own protocol) vs CookBERT's published
* retrieval R@1/R@10/MRR (cross-view, frozen encoder)
* step-order probe accuracy
* MLM perplexity / top-1 accuracy
* cuisine accuracy / macro-F1 (weak labels — flagged as such)

each with mean±std over seeds (where seeds exist) and 95% paired-bootstrap CIs
(where the significance run produced them).

Design principle — **assemble, never recompute, and degrade gracefully.** This
module reads the JSON artifacts the Phase-1 runners already wrote; it does not
re-run a model or recompute a metric, so it needs no torch and runs in
milliseconds. Any source that is missing (because its GPU run has not happened
yet) renders as an explicit "pending — run N not found" line rather than a
crash or a silent blank, so the report is useful the moment the first run lands
and complete once they all do. This is "comparison v1"; Phase 3 extends it to
"v2" by adding the improved FoodoBERT as another model column.

Source artifacts (all under ``reports/``), and the keys consumed from each:

* ``week10_model_comparison.json`` — ``aggregated[model]`` point estimates for
  NER (micro/macro/per-label/token-acc), cuisine (acc/macro/micro) and the MLM
  eval dict. The honest per-model mean±std over the 3 seeds.
* ``phase1_significance.json`` — paired-bootstrap CIs + McNemar for NER and
  cuisine (the Week-10 point estimates, now with intervals).
* ``phase1_gold_kfold.json`` — few-shot gold-NER learning curves by size.
* ``phase1_cookbert_suite.json`` — FoodBase per-scheme F1 vs CookBERT's
  published numbers.
* ``phase1_probes.json`` — retrieval (R@1/R@10/MRR + paired MRR) and
  step-order accuracy.

Integer-keyed dicts (e.g. learning-curve sizes) are read back tolerantly:
``json.dump(default=str)`` may have stringified them, so lookups try both the
int and the str key.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

from src.evaluation.gold_ner import SILVER_LABELS
from src.evaluation.model_registry import MODEL_SPECS

logger = logging.getLogger("phase2.comparison_report")

DEFAULT_MODEL_ORDER = [s.key for s in MODEL_SPECS]
MODEL_LABELS = {s.key: s.label for s in MODEL_SPECS}

# Source artifact filenames (relative to the reports dir).
SRC_WEEK10 = "week10_model_comparison.json"
SRC_SIGNIFICANCE = "phase1_significance.json"
SRC_GOLD_KFOLD = "phase1_gold_kfold.json"
SRC_COOKBERT = "phase1_cookbert_suite.json"
SRC_PROBES = "phase1_probes.json"


# ──────────────────────────────────────────────────────────────────────────────
# Loading + small helpers
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class Sources:
    """The loaded Phase-1 JSON artifacts; any may be ``None`` (not yet run)."""

    week10: dict | None = None
    significance: dict | None = None
    gold_kfold: dict | None = None
    cookbert: dict | None = None
    probes: dict | None = None
    present: dict[str, bool] = field(default_factory=dict)


def load_sources(reports_dir: str | Path) -> Sources:
    """Load every Phase-1 artifact that exists under ``reports_dir``. A
    missing file is recorded as absent (``present[name] = False``), never an
    error — the report degrades to "pending" for that section."""
    reports_dir = Path(reports_dir)

    def _load(name: str):
        p = reports_dir / name
        if not p.exists():
            return None
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as e:
            logger.warning("could not read %s: %s", p, e)
            return None

    src = Sources(
        week10=_load(SRC_WEEK10),
        significance=_load(SRC_SIGNIFICANCE),
        gold_kfold=_load(SRC_GOLD_KFOLD),
        cookbert=_load(SRC_COOKBERT),
        probes=_load(SRC_PROBES),
    )
    # A source counts as PRESENT only if it actually carries results. The
    # Phase-1 runners also write a JSON in dry-run/plan mode (ran=False, no
    # results), and the significance runner writes one with ner/cuisine=null
    # when there are no saved predictions yet. Treating those as "present"
    # would make the report claim a run happened when only its plan exists, so
    # each source is validated for real content, not mere file existence.
    src.present = {
        SRC_WEEK10: _has_results_week10(src.week10),
        SRC_SIGNIFICANCE: _has_results_significance(src.significance),
        SRC_GOLD_KFOLD: _has_results_generic(src.gold_kfold, "results"),
        SRC_COOKBERT: _has_results_generic(src.cookbert, "results"),
        SRC_PROBES: _has_results_probes(src.probes),
    }
    # Blank out plan-only payloads so section renderers (which key off the
    # loaded dict, not `present`) also see them as absent.
    if not src.present[SRC_WEEK10]:
        src.week10 = None
    if not src.present[SRC_SIGNIFICANCE]:
        src.significance = None
    if not src.present[SRC_GOLD_KFOLD]:
        src.gold_kfold = None
    if not src.present[SRC_COOKBERT]:
        src.cookbert = None
    if not src.present[SRC_PROBES]:
        src.probes = None
    return src


def _has_results_week10(d: dict | None) -> bool:
    """Week-10 is real only if it carries per-model aggregated results."""
    return bool(d) and bool(d.get("aggregated"))


def _has_results_significance(d: dict | None) -> bool:
    """Significance is real only if NER or cuisine results were computed (both
    are ``null`` when no saved predictions existed at analysis time)."""
    return bool(d) and (d.get("ner") is not None or d.get("cuisine") is not None)


def _has_results_probes(d: dict | None) -> bool:
    """Probes are real only if retrieval or step-order results are present
    (a dry-run writes ``ran=False`` with both ``null``)."""
    return bool(d) and (d.get("retrieval") is not None or d.get("step_order") is not None)


def _has_results_generic(d: dict | None, key: str) -> bool:
    """Generic 'ran with results' check: a truthy ``results`` payload."""
    return bool(d) and bool(d.get(key))


def _dget(d: dict | None, *keys, default=None):
    """Nested ``dict.get`` that also tries the str form of an int key (JSON
    may have stringified int keys via ``default=str``)."""
    cur = d
    for k in keys:
        if not isinstance(cur, dict):
            return default
        if k in cur:
            cur = cur[k]
        elif str(k) in cur:
            cur = cur[str(k)]
        else:
            return default
    return cur if cur is not None else default


def _fmt_ms(ms: dict | None, *, pct: bool = False) -> str:
    """mean±std from a ``{mean,std,n}`` dict; '—' if absent."""
    if not ms or ms.get("mean") is None:
        return "—"
    scale = 100.0 if pct else 1.0
    if ms.get("n", 0) <= 1:
        return f"{ms['mean'] * scale:.4f}" + (f" (n={ms.get('n', 0)})" if "n" in ms else "")
    return f"{ms['mean'] * scale:.4f} ± {ms['std'] * scale:.4f}"


def _fmt_pair(d: dict) -> str:
    """A paired-bootstrap difference as 'Δ [lo, hi] *' (star = significant)."""
    star = "*" if d.get("significant") else ""
    return (f"{d['diff_point']:+.4f} [{d['diff_ci_low']:+.4f}, "
            f"{d['diff_ci_high']:+.4f}]{star}")


def _pending(name: str) -> str:
    return f"_pending — `{name}` not found (run not completed yet)._"


# ──────────────────────────────────────────────────────────────────────────────
# Status / provenance
# ──────────────────────────────────────────────────────────────────────────────

def source_status(src: Sources) -> list[str]:
    """One status line per source artifact (present / missing)."""
    lines = []
    for name, present in src.present.items():
        lines.append(f"- `{name}`: {'✅ present' if present else '⏳ missing (not run yet)'}")
    return lines


# ──────────────────────────────────────────────────────────────────────────────
# Section renderers — each returns a list of markdown lines, degrading to
# "pending" when its source is absent.
# ──────────────────────────────────────────────────────────────────────────────

def render_ner(src: Sources, model_order: list[str]) -> list[str]:
    a: list[str] = ["## NER — gold test set (strict span F1)", ""]
    agg = _dget(src.week10, "aggregated")
    if not agg:
        a.append(_pending(SRC_WEEK10))
        a.append("")
        return a

    a.append("Point estimates: mean±std over seeds (`week10`). Paired 95% CIs: "
             "`phase1_significance`.")
    a.append("")
    a.append("| Model | micro F1 | macro F1 | " + " | ".join(SILVER_LABELS) +
             " | token acc |")
    a.append("| --- | --- | --- | " + " | ".join("---" for _ in SILVER_LABELS) + " | --- |")
    for mk in model_order:
        m = agg.get(mk)
        if not m:
            a.append(f"| {MODEL_LABELS.get(mk, mk)} | " +
                     " | ".join("—" for _ in range(len(SILVER_LABELS) + 3)) + " |")
            continue
        per_lab = " | ".join(_fmt_ms(_dget(m, "ner_per_label_f1", lab)) for lab in SILVER_LABELS)
        a.append(f"| {MODEL_LABELS.get(mk, mk)} | {_fmt_ms(m.get('ner_micro_f1'))} | "
                 f"{_fmt_ms(m.get('ner_macro_f1'))} | {per_lab} | "
                 f"{_fmt_ms(m.get('ner_token_accuracy'))} |")
    a.append("")

    # Paired micro-F1 differences from the significance run.
    pairs = _dget(src.significance, "ner", "pairs", "micro")
    a.append("### Paired micro-F1 differences (95% bootstrap CI)")
    a.append("")
    if not pairs:
        a.append(_pending(SRC_SIGNIFICANCE))
    else:
        a.append("| Model A − Model B | Δ micro F1 [95% CI] | significant |")
        a.append("| --- | --- | --- |")
        for d in pairs:
            a.append(f"| {MODEL_LABELS.get(d['model_a'], d['model_a'])} − "
                     f"{MODEL_LABELS.get(d['model_b'], d['model_b'])} | "
                     f"{d['diff_point']:+.4f} [{d['diff_ci_low']:+.4f}, "
                     f"{d['diff_ci_high']:+.4f}] | "
                     f"{'**yes**' if d['significant'] else 'no'} |")
    a.append("")
    return a


def render_few_shot(src: Sources, model_order: list[str]) -> list[str]:
    a: list[str] = ["## Few-shot gold-NER learning curves (micro F1)", ""]
    results = _dget(src.gold_kfold, "results")
    cfg = _dget(src.gold_kfold, "config")
    if not results:
        a.append(_pending(SRC_GOLD_KFOLD))
        a.append("")
        return a
    sizes = (cfg or {}).get("train_sizes") or [100, 300, 800]
    a.append("Mean±std of gold span micro-F1 over (folds × seeds) at each training size "
             "(grouped k-fold by recipe).")
    a.append("")
    a.append("| Model | " + " | ".join(f"size {s}" for s in sizes) + " |")
    a.append("| --- | " + " | ".join("---" for _ in sizes) + " |")
    for mk in model_order:
        by_size = _dget(results, mk, "by_size")
        if not by_size:
            a.append(f"| {MODEL_LABELS.get(mk, mk)} | " + " | ".join("—" for _ in sizes) + " |")
            continue
        cells = [_fmt_ms(_dget(by_size, s, "micro_f1")) for s in sizes]
        a.append(f"| {MODEL_LABELS.get(mk, mk)} | " + " | ".join(cells) + " |")
    a.append("")
    return a


def render_foodbase(src: Sources, model_order: list[str]) -> list[str]:
    a: list[str] = ["## FoodBase NER (CookBERT's exact protocol) — overall F1 %", ""]
    results = _dget(src.cookbert, "results")
    plan = _dget(src.cookbert, "plan")
    cfg = _dget(src.cookbert, "config")
    if not results:
        a.append(_pending(SRC_COOKBERT))
        a.append("")
        return a
    schemes = (cfg or {}).get("schemes") or list(_dget(plan, "per_scheme", default={}).keys())
    present_models = [mk for mk in model_order if results.get(mk)]
    a.append("F1 as a percentage (seqeval overall, mean±std over 10 folds). CookBERT's "
             "published F1 is the target; `bert_base` is the calibration row.")
    a.append("")
    a.append("| Scheme | CookBERT (pub.) | " +
             " | ".join(MODEL_LABELS.get(mk, mk) for mk in present_models) + " |")
    a.append("| --- | --- | " + " | ".join("---" for _ in present_models) + " |")
    for scheme in schemes:
        target = _dget(plan, "per_scheme", scheme, "cookbert_f1")
        cells = []
        for mk in present_models:
            agg = _dget(results, mk, scheme, "agg", "f1")
            cells.append(_fmt_ms(agg, pct=True))
        tgt = f"{target:.2f}" if isinstance(target, (int, float)) else "—"
        a.append(f"| {scheme} | {tgt} | " + " | ".join(cells) + " |")
    a.append("")
    near = _dget(src.cookbert, "near_dup")
    if near:
        a.append(f"**Contamination:** {near.get('n_near_dup')}/{near.get('n_foodbase')} "
                 f"FoodBase recipes have a RecipeNLG near-dup at Jaccard ≥ "
                 f"{near.get('min_jaccard')}.")
        a.append("")
    return a


def render_retrieval(src: Sources, model_order: list[str]) -> list[str]:
    a: list[str] = ["## Cross-view retrieval (zero-shot, frozen encoder)", ""]
    retr = _dget(src.probes, "retrieval")
    if not retr:
        a.append(_pending(SRC_PROBES))
        a.append("")
        return a
    directions = retr.get("directions") or []
    for q_c in directions:
        a.append(f"### {q_c}")
        a.append("")
        a.append("| Model | R@1 | R@10 | MRR [95% CI] |")
        a.append("| --- | --- | --- | --- |")
        for mk in model_order:
            pm = _dget(retr, "per_model", mk, q_c)
            if not pm:
                a.append(f"| {MODEL_LABELS.get(mk, mk)} | — | — | — |")
                continue
            ci = pm.get("mrr_ci") or {}
            mrr = (f"{ci.get('point', pm.get('mrr', 0)):.4f} "
                   f"[{ci.get('ci_low', 0):.4f}, {ci.get('ci_high', 0):.4f}]"
                   if ci else f"{pm.get('mrr', 0):.4f}")
            a.append(f"| {MODEL_LABELS.get(mk, mk)} | {pm.get('r@1', 0):.4f} | "
                     f"{pm.get('r@10', 0):.4f} | {mrr} |")
        a.append("")
        pairs = _dget(retr, "paired_mrr", q_c) or []
        if pairs:
            a.append("Paired MRR differences: " +
                     "; ".join(f"{MODEL_LABELS.get(d['model_a'], d['model_a'])}−"
                               f"{MODEL_LABELS.get(d['model_b'], d['model_b'])} "
                               f"{_fmt_pair(d)}" for d in pairs))
            a.append("")
    a.append("`*` = 95% CI excludes 0.")
    a.append("")
    return a


def render_step_order(src: Sources, model_order: list[str]) -> list[str]:
    a: list[str] = ["## Step-order probe (frozen encoder + logistic head)", ""]
    so = _dget(src.probes, "step_order")
    if not so:
        a.append(_pending(SRC_PROBES))
        a.append("")
        return a
    a.append(f"{so.get('n_examples', '?')} step-pair examples; chance = "
             f"{so.get('chance', 0.5)}.")
    a.append("")
    a.append("| Model | step-order accuracy [95% CI] |")
    a.append("| --- | --- |")
    for mk in model_order:
        pm = _dget(so, "per_model", mk)
        if not pm:
            a.append(f"| {MODEL_LABELS.get(mk, mk)} | — |")
            continue
        ci = pm.get("accuracy_ci") or {}
        cell = (f"{ci.get('point', pm.get('accuracy', 0)):.4f} "
                f"[{ci.get('ci_low', 0):.4f}, {ci.get('ci_high', 0):.4f}]"
                if ci else f"{pm.get('accuracy', 0):.4f}")
        a.append(f"| {MODEL_LABELS.get(mk, mk)} | {cell} |")
    a.append("")
    return a


def render_mlm(src: Sources, model_order: list[str]) -> list[str]:
    a: list[str] = ["## MLM perplexity / accuracy (no fine-tuning)", ""]
    agg = _dget(src.week10, "aggregated")
    if not agg:
        a.append(_pending(SRC_WEEK10))
        a.append("")
        return a
    a.append("Single deterministic pass per model at a common 256-token window (a fair "
             "CROSS-MODEL window, not any one model's own best — FoodoBERT-v1 trained at "
             "512).")
    a.append("")
    a.append("| Model | eval_loss | perplexity | top-1 accuracy |")
    a.append("| --- | --- | --- | --- |")
    for mk in model_order:
        mlm = _dget(agg, mk, "mlm")
        if not mlm:
            a.append(f"| {MODEL_LABELS.get(mk, mk)} | — | — | — |")
            continue
        a.append(f"| {MODEL_LABELS.get(mk, mk)} | {mlm.get('eval_loss', '—')} | "
                 f"{mlm.get('perplexity', '—')} | {mlm.get('top1_accuracy', '—')} |")
    a.append("")
    return a


def render_cuisine(src: Sources, model_order: list[str]) -> list[str]:
    a: list[str] = ["## Cuisine classification (WEAK labels)", ""]
    a.append("> Cuisine labels are keyword-matched, never hand-verified — a significant "
             "difference here is a difference in fitting the weak-label heuristic, not "
             "verified ground truth.")
    a.append("")
    agg = _dget(src.week10, "aggregated")
    if not agg:
        a.append(_pending(SRC_WEEK10))
        a.append("")
        return a
    a.append("| Model | accuracy | macro F1 |")
    a.append("| --- | --- | --- |")
    for mk in model_order:
        m = agg.get(mk)
        if not m:
            a.append(f"| {MODEL_LABELS.get(mk, mk)} | — | — |")
            continue
        a.append(f"| {MODEL_LABELS.get(mk, mk)} | {_fmt_ms(m.get('cuisine_accuracy'))} | "
                 f"{_fmt_ms(m.get('cuisine_macro_f1'))} |")
    a.append("")
    # Paired + McNemar from significance.
    acc_pairs = _dget(src.significance, "cuisine", "accuracy_pairs")
    mcnemar = _dget(src.significance, "cuisine", "mcnemar_pairs")
    if acc_pairs:
        mc_by_pair = {(d["model_a"], d["model_b"]): d for d in (mcnemar or [])}
        a.append("### Paired accuracy differences + McNemar")
        a.append("")
        a.append("| Model A − Model B | Δ accuracy [95% CI] | sig | McNemar p |")
        a.append("| --- | --- | --- | --- |")
        for d in acc_pairs:
            mc = mc_by_pair.get((d["model_a"], d["model_b"]), {})
            p = mc.get("p_value")
            a.append(f"| {MODEL_LABELS.get(d['model_a'], d['model_a'])} − "
                     f"{MODEL_LABELS.get(d['model_b'], d['model_b'])} | "
                     f"{d['diff_point']:+.4f} [{d['diff_ci_low']:+.4f}, "
                     f"{d['diff_ci_high']:+.4f}] | "
                     f"{'**yes**' if d['significant'] else 'no'} | "
                     f"{p:.4g}" + (" |" if p is not None else " — |"))
        a.append("")
    return a


# ──────────────────────────────────────────────────────────────────────────────
# Top-level assembly
# ──────────────────────────────────────────────────────────────────────────────

def build_report(src: Sources, *, model_order: list[str] | None = None) -> str:
    """Assemble the full comparison-v1 markdown from whatever sources exist."""
    model_order = model_order or DEFAULT_MODEL_ORDER
    n_present = sum(src.present.values())
    n_total = len(src.present)

    a: list[str] = []
    a.append("# FoodoBERT model comparison v1 (statistical)")
    a.append("")
    a.append("The single, honest, defensible comparison of the four models across every "
             "Phase-1 metric, each with mean±std over seeds and 95% paired-bootstrap CIs "
             "where available. This is **comparison v1**; Phase 3 extends it to v2 by "
             "adding the improved FoodoBERT.")
    a.append("")
    if n_present < n_total:
        a.append(f"> **PARTIAL — {n_present}/{n_total} source runs present.** Missing "
                 f"sections render as `pending`; regenerate after the remaining GPU runs "
                 f"finish. No numbers here are placeholders — every value is read from a "
                 f"completed run's JSON.")
        a.append("")
    a.append("Models: " + ", ".join(f"`{MODEL_LABELS.get(k, k)}`" for k in model_order))
    a.append("")
    a.append("## Source runs")
    a.append("")
    a.extend(source_status(src))
    a.append("")

    for renderer in (render_ner, render_few_shot, render_foodbase, render_retrieval,
                     render_step_order, render_mlm, render_cuisine):
        a.extend(renderer(src, model_order))

    a.append("## Caveats (carried from the source runs)")
    a.append("")
    a.append("- **Cuisine labels are weak**, never hand-verified.")
    a.append("- **FoodBase/retrieval exposure**: CookBERT and RecipeBERT likely saw much "
             "of this text as unlabelled pretraining data; FoodoBERT saw 0 retrieval test "
             "recipes. Interpret external-model wins/losses with that in mind.")
    a.append("- **MLM eval is at a common 256-token window**, not any model's own best.")
    a.append("- **FoodBase recipes may overlap RecipeNLG** (Allrecipes); see the near-dup "
             "check.")
    a.append("- The **Mereddy similarity benchmark is intentionally excluded** (its test "
             "set leaks 99.9% into training).")
    a.append("")
    return "\n".join(a)
