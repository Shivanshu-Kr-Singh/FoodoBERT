"""Comparison v2 — comparison v1 plus the Phase-3 checkpoints.

Assembles, from artifacts only (no model is run here):

* the v1 sections for the original four models + FoodoBERT-v1 where the Phase-3
  arms were NOT re-run (silver NER, cuisine, FoodBase);
* the sections where the Phase-3 arms WERE evaluated, for all models
  (retrieval + step-order probes, few-shot gold NER, MLM);
* a "key contrasts" section: the matched-control comparisons that carry each
  Phase-3 claim, each with a paired 95% CI —
    P0  hygiene            vs the Week-8-style continuation (same steps/data)
    P1  contrastive        vs its MLM-only control, and vs the CookBERT / bert-base
                           contrastive baselines
    P2  grounding + swap   vs the same MLM-only control (when its results exist)
* the frozen-encoder grounding / swap probe (P2 evidence) when it has been run.

Sources are read tolerantly: any missing artifact renders as ``pending``.
Narrative interpretation is deliberately NOT generated here; it lives in a
hand-written notes file next to the report, because it depends on the numbers.
"""

from __future__ import annotations

import copy
import json
import logging
from pathlib import Path

from src.evaluation import comparison_report as cr
from src.evaluation.model_registry import ALL_MODEL_SPECS

logger = logging.getLogger("phase3.comparison_v2")

V1_MODELS = ["bert_base", "recipebert", "cookbert", "foodobert_v1"]
V2_MODELS = [
    "bert_base", "recipebert", "cookbert", "foodobert_v1",
    "foodobert_p0_control", "foodobert_p0_hygiene",
    "foodobert_p1_mlm_control", "foodobert_p1_contrastive",
    "cookbert_p1_contrastive", "bertbase_p1_contrastive",
    "foodobert_p2_grounding",
]
LABELS = {s.key: s.label for s in ALL_MODEL_SPECS}

# (model A, model B, claim): the report prints A - B.
CONTRASTS = [
    ("foodobert_p1_contrastive", "foodobert_p1_mlm_control", "P1: contrastive vs its MLM-only control"),
    ("foodobert_p1_contrastive", "cookbert_p1_contrastive", "P1: FoodoBERT vs CookBERT (both contrastive)"),
    ("foodobert_p1_contrastive", "bertbase_p1_contrastive", "P1: FoodoBERT vs bert-base (both contrastive)"),
    ("foodobert_p0_hygiene", "foodobert_p0_control", "P0: hygiene vs Week-8-style continuation"),
    ("foodobert_p1_mlm_control", "foodobert_v1", "Reference: +10k plain-text MLM vs v1"),
    ("foodobert_p2_grounding", "foodobert_p1_mlm_control", "P2: grounding+swap vs its MLM-only control"),
]


def _read(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as e:
        logger.warning("could not read %s: %s", path, e)
        return None


def load_sources_v2(reports_dir: str | Path, *, probes_tag: str = "phase3_probes",
                    kfold_tags: tuple[str, ...] = ("phase3_gold_kfold", "phase3_gold_kfold_p2"),
                    mlm_tags: tuple[str, ...] = ("phase3_mlm", "phase3_mlm_p2")) -> cr.Sources:
    """v1 sources, with the Phase-3 probes / gold-NER / MLM results merged in.
    Gold-NER and MLM results may be split over several tagged files (one per
    batch of models); each existing file is merged, later files adding models."""
    reports_dir = Path(reports_dir)
    src = cr.load_sources(reports_dir)

    probes = _read(reports_dir / f"{probes_tag}.json")
    if cr._has_results_probes(probes):
        src.probes, src.present[cr.SRC_PROBES] = probes, True

    for tag in kfold_tags:
        kf3 = _read(reports_dir / f"{tag}.json")
        if cr._has_results_generic(kf3, "results"):
            merged = copy.deepcopy(src.gold_kfold) if src.gold_kfold else {
                "config": kf3.get("config"), "results": {}}
            merged["results"] = {**(merged.get("results") or {}), **kf3["results"]}
            src.gold_kfold, src.present[cr.SRC_GOLD_KFOLD] = merged, True

    for tag in mlm_tags:
        mlm3 = _read(reports_dir / f"{tag}.json")
        if mlm3 and mlm3.get("results") and src.week10:
            agg = src.week10.setdefault("aggregated", {})
            for r in mlm3["results"]:
                agg.setdefault(r["model_key"], {})["mlm"] = r
    return src


def _pair_from_probes(probes: dict, direction: str, a: str, b: str):
    for p in (probes["retrieval"]["paired_mrr"].get(direction) or []):
        if {p["model_a"], p["model_b"]} == {a, b}:
            flip = p["model_a"] != a
            lo, hi = p["diff_ci_low"], p["diff_ci_high"]
            d = p["diff_point"]
            return (-d, -hi, -lo) if flip else (d, lo, hi)
    return None


def _grounding_pair(grounding: dict | None, kind: str, a: str, b: str):
    """(diff, lo, hi) of AUC(a) - AUC(b) from the grounding probe, or None."""
    for p in ((grounding or {}).get("paired_auc", {}).get(kind) or []):
        if {p["model_a"], p["model_b"]} == {a, b}:
            flip = p["model_a"] != a
            d, lo, hi = p["diff_point"], p["diff_ci_low"], p["diff_ci_high"]
            return (-d, -hi, -lo) if flip else (d, lo, hi)
    return None


def render_contrasts(src: cr.Sources, experiments_dir: Path | None, n_resamples: int = 1000,
                     grounding: dict | None = None) -> list[str]:
    a: list[str] = ["## Key contrasts (paired, 95% bootstrap CI)", ""]
    a.append("Each row is A − B on the SAME held-out items; `*` = the CI excludes 0. "
             "Retrieval: Δ MRR over 2,000 test recipes. Few-shot NER: Δ micro-F1 over the "
             "gold sentences both models were scored on at that training size (folds × "
             "seeds pooled).")
    a.append("")
    probes = src.probes
    if not probes:
        a.append(cr._pending(cr.SRC_PROBES))
        a.append("")
        return a
    present = set(probes["retrieval"]["per_model"])
    directions = probes["retrieval"]["directions"]
    for ma, mb, label in CONTRASTS:
        if ma not in present or mb not in present:
            a.append(f"**{label}** — _pending (a checkpoint has not been evaluated yet)._")
            a.append("")
            continue
        a.append(f"**{label}**  (`{ma}` − `{mb}`)")
        a.append("")
        a.append("| metric | Δ [95% CI] |")
        a.append("| --- | --- |")
        for d in directions:
            r = _pair_from_probes(probes, d, ma, mb)
            if r:
                star = "*" if (r[1] > 0 or r[2] < 0) else ""
                a.append(f"| retrieval MRR {d} | {r[0]:+.4f} [{r[1]:+.4f}, {r[2]:+.4f}]{star} |")
        for kind, name in (("ground", "grounding"), ("swap", "swap-detection")):
            r = _grounding_pair(grounding, kind, ma, mb)
            if r:
                star = "*" if (r[1] > 0 or r[2] < 0) else ""
                a.append(f"| frozen-probe {name} AUC | {r[0]:+.4f} [{r[1]:+.4f}, {r[2]:+.4f}]{star} |")
        if experiments_dir is not None:
            from src.evaluation.gold_kfold_pairs import compare_models

            for size in (100, 300, 800):
                try:
                    r = compare_models(ma, mb, size, experiments_dir=experiments_dir,
                                       n_resamples=n_resamples).as_dict()
                except (ValueError, FileNotFoundError):
                    continue
                star = "*" if r["significant"] else ""
                a.append(f"| few-shot NER micro-F1, size {size} | {r['diff_point']:+.4f} "
                         f"[{r['diff_ci_low']:+.4f}, {r['diff_ci_high']:+.4f}]{star} |")
        a.append("")
    return a


def render_grounding(grounding: dict | None, order: list[str]) -> list[str]:
    a: list[str] = ["## Frozen-encoder grounding / replaced-ingredient probe (P2 evidence)", ""]
    if not grounding:
        a.append("_pending — `phase3_grounding_probe.json` not found (not run yet)._")
        a.append("")
        return a
    a.append(f"{grounding['n_ground']} grounding / {grounding['n_swap']} swap examples from "
             "held-out test recipes; a fresh logistic head per model on a recipe-disjoint "
             "split; ROC-AUC with 95% bootstrap CI. Absolute levels are inflated by "
             "ingredient-name priors; the between-model differences on identical rows are "
             "the evidence.")
    a.append("")
    a.append("| Model | grounding AUC [95% CI] | swap-detection AUC [95% CI] |")
    a.append("| --- | --- | --- |")
    for mk in order:
        pm = grounding["per_model"].get(mk)
        if not pm:
            continue
        g, s = pm["ground"], pm["swap"]
        a.append(f"| {LABELS.get(mk, mk)} | {g['point']:.4f} [{g['ci_low']:.4f}, {g['ci_high']:.4f}] | "
                 f"{s['point']:.4f} [{s['ci_low']:.4f}, {s['ci_high']:.4f}] |")
    a.append("")
    return a


def build_report_v2(src: cr.Sources, *, grounding: dict | None = None,
                    experiments_dir: str | Path | None = None, n_resamples: int = 1000) -> str:
    """Assemble the full comparison-v2 markdown."""
    cr.MODEL_LABELS.update(LABELS)           # labels for the Phase-3 keys
    all_models = [m for m in V2_MODELS if m in _all_models(src, grounding)]

    a: list[str] = ["# FoodoBERT model comparison v2 (statistical)", ""]
    a.append("Comparison v1's four models plus the Phase-3 checkpoints (P0 hygiene, P1 "
             "contrastive and its baselines, and P2 when evaluated). Sections where the "
             "Phase-3 arms were not re-run show only the v1 models and say so. The "
             "Mereddy similarity benchmark remains excluded.")
    a.append("")
    a.append("## Source runs")
    a.append("")
    a.extend(cr.source_status(src))
    a.append("")

    a.extend(render_contrasts(src, Path(experiments_dir) if experiments_dir else None,
                              n_resamples, grounding))

    # Retrieval without the (45-pair) inline paired list; contrasts above carry it.
    probes_slim = copy.deepcopy(src.probes)
    if probes_slim:
        probes_slim["retrieval"]["paired_mrr"] = {}
    slim = copy.copy(src)
    slim.probes = probes_slim
    a.extend(cr.render_retrieval(slim, all_models))
    a.extend(cr.render_step_order(slim, all_models))
    a.extend(cr.render_few_shot(src, all_models))
    a.extend(render_grounding(grounding, all_models))
    a.extend(cr.render_mlm(src, all_models))

    a.append("> The sections below were NOT re-run for the Phase-3 arms (silver-NER and "
             "weak-label cuisine fine-tunes, and the 10-fold FoodBase protocol, are hours "
             "per model); they are the v1 results for the original models.")
    a.append("")
    a.extend(cr.render_ner(src, V1_MODELS))
    a.extend(cr.render_foodbase(src, V1_MODELS))
    a.extend(cr.render_cuisine(src, V1_MODELS))

    a.append("## Caveats")
    a.append("")
    a.append("- **MLM here is the Week-10 protocol**: structured text, whole-word 100%-[MASK], "
             "256 tokens. Checkpoints trained on plain text with 80/10/10 masking are "
             "off-distribution for it, so a higher perplexity there is expected and does not "
             "measure their quality on their own format.")
    a.append("- **bert-base + contrastive is not 'contrastive alone'**: that arm also received "
             "the same 10k steps of recipe-text MLM as every other P1 arm, so it is a small "
             "recipe adaptation plus contrastive.")
    a.append("- **Retrieval is zero-shot and scored on plain-text views**; FoodoBERT-v1 was "
             "trained on a structured format, so its own continuation on plain text (the "
             "P1 MLM-only control) already moves it; the matched control, not v1, is the "
             "right reference for the contrastive effect.")
    a.append("- **Few-shot size 800 runs on 3 of 5 folds**, so its pooled set is smaller.")
    a.append("- Cuisine labels are weak (keyword-matched); FoodBase overlaps RecipeNLG "
             "(999/1000 near-duplicates).")
    a.append("")
    return "\n".join(a)


def _all_models(src: cr.Sources, grounding: dict | None) -> set[str]:
    found: set[str] = set()
    if src.probes:
        found |= set(src.probes["retrieval"]["per_model"])
        found |= set((src.probes.get("step_order") or {}).get("per_model", {}))
    if src.gold_kfold:
        found |= set(src.gold_kfold.get("results") or {})
    if grounding:
        found |= set(grounding["per_model"])
    if src.week10:
        found |= set(src.week10.get("aggregated") or {})
    return found
