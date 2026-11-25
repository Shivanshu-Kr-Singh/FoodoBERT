"""
Phase 1 / E1 — Per-example predictions + significance testing.
===============================================================

Fixes the core flaw of the Week-10 comparison: it reported point estimates
only, so four models that differ by <0.5 F1 looked "tied" with no way to tell
whether that gap is real or noise. This runner does two separable jobs, so the
expensive one never has to be repeated to tweak the cheap one:

1. **``--finetune`` (GPU server; needs torch + hours)** — re-run the NER and
   cuisine fine-tunes for every ``(model, seed)``, now SAVING each run's
   per-example predictions to
   ``experiments/{ner,cuisine}/<model>/seed<k>.jsonl``
   (:mod:`src.evaluation.predictions`). This is the only part that needs a GPU.
   It reuses the Week-10 configs unchanged, so the fine-tunes are identical to
   Week 10 except that predictions are now kept.

2. **analysis (default; CPU, seconds)** — read those saved prediction files and
   compute paired-bootstrap 95% CIs (NER span-F1 over sentences; cuisine
   accuracy / macro-F1 over recipes) and McNemar's exact test (cuisine
   per-recipe correctness) for every model pair, at 3-4 decimals
   (:mod:`src.evaluation.significance`). Writes
   ``reports/phase1_significance.md`` + ``.json``. Re-runnable offline as often
   as needed; no GPU.

Seeds are pooled per model by concatenating every seed's predictions before the
paired bootstrap (the resampling unit — a gold sentence or an eval recipe —
then appears once per seed, which both grows the paired sample and folds seed
variance into the interval). The per-seed point estimates are also reported as
mean±std so the pooled interval can be read next to the seed spread.

Run:
    # GPU server: produce the saved predictions (the only GPU step)
    python notebooks/11_significance.py --finetune

    # anywhere (CPU): recompute significance from saved predictions
    python notebooks/11_significance.py

    # Mac CPU end-to-end smoke test (tiny sizes, writes to a scratch dir)
    python notebooks/11_significance.py --finetune --smoke

Outputs:
    experiments/ner/<model>/seed<k>.jsonl       (from --finetune)
    experiments/cuisine/<model>/seed<k>.jsonl   (from --finetune)
    reports/phase1_significance.md
    reports/phase1_significance.json
"""

import argparse
import json
import logging
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.evaluation.gold_ner import SILVER_LABELS
from src.evaluation.model_registry import MODEL_SPECS
from src.evaluation.predictions import (
    align_cuisine_for_significance,
    align_ner_for_significance,
    cuisine_predictions_path,
    ner_predictions_path,
)
from src.evaluation.significance import all_pairs_cuisine, all_pairs_ner
from src.utils.reproducibility import record_environment, set_seed

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("phase1.significance")

REPORTS_DIR = project_root / "reports"
DEFAULT_EXPERIMENTS_DIR = project_root / "experiments"
DEFAULT_NER_CONFIG = project_root / "configs" / "week10_ner_finetune.yaml"
DEFAULT_CUISINE_CONFIG = project_root / "configs" / "week10_cuisine_finetune.yaml"

MODEL_KEYS = [s.key for s in MODEL_SPECS]
MODEL_LABELS = {s.key: s.label for s in MODEL_SPECS}


# ──────────────────────────────────────────────────────────────────────────────
# Step 1: fine-tune + save predictions (GPU)
# ──────────────────────────────────────────────────────────────────────────────

def run_finetunes(
    *,
    model_keys: list[str],
    experiments_dir: Path,
    ner_config_path: Path,
    cuisine_config_path: Path,
    smoke: bool,
) -> dict:
    """Fine-tune each (model, seed) for NER and cuisine, saving per-example
    predictions. Needs torch (lazy import). In ``--smoke`` mode the sizes are
    tiny (CPU-friendly) via the ``max_*`` overrides, exactly like
    ``10b_week10_smoke_test.py``, to prove the save path end-to-end."""
    from src.evaluation.cuisine_finetune import CuisineFinetuneConfig, run_cuisine_finetune
    from src.evaluation.ner_finetune import NerFinetuneConfig, run_ner_finetune

    if smoke:
        ner_cfg = NerFinetuneConfig(
            num_train_epochs=1, per_device_train_batch_size=4, eval_batch_size=8,
            seeds=[42, 43],
        )
        cuisine_cfg = CuisineFinetuneConfig(
            num_train_epochs=1, per_device_train_batch_size=4, eval_batch_size=8,
            seeds=[42, 43],
        )
        ner_over = {"max_train_sentences": 40}
        cuisine_over = {"max_train_recipes": 60, "max_eval_recipes": 40}
    else:
        ner_cfg = NerFinetuneConfig.from_yaml(ner_config_path)
        cuisine_cfg = CuisineFinetuneConfig.from_yaml(cuisine_config_path)
        ner_over = {}
        cuisine_over = {}

    written = {"ner": [], "cuisine": []}
    for model_key in model_keys:
        for seed in ner_cfg.seeds:
            logger.info("=== NER fine-tune (save preds): %s seed=%d ===", model_key, seed)
            r = run_ner_finetune(
                model_key, seed, ner_cfg, experiments_dir=str(experiments_dir), **ner_over,
            )
            written["ner"].append({
                "model_key": model_key, "seed": seed,
                "path": r["predictions_path"],
                "micro_f1": r["metrics"]["micro"]["f1"],
            })
        for seed in cuisine_cfg.seeds:
            logger.info("=== Cuisine fine-tune (save preds): %s seed=%d ===", model_key, seed)
            r = run_cuisine_finetune(
                model_key, seed, cuisine_cfg, experiments_dir=str(experiments_dir),
                **cuisine_over,
            )
            written["cuisine"].append({
                "model_key": model_key, "seed": seed,
                "path": r["predictions_path"],
                "accuracy": r["metrics"]["accuracy"],
            })
    return written


# ──────────────────────────────────────────────────────────────────────────────
# Step 2: significance from saved predictions (CPU)
# ──────────────────────────────────────────────────────────────────────────────

def _discover_seeds(task: str, model_key: str, experiments_dir: Path) -> list[int]:
    """Which seeds have a saved prediction file for this (task, model)."""
    task_dir = experiments_dir / task / model_key
    if not task_dir.exists():
        return []
    seeds = []
    for p in task_dir.glob("seed*.jsonl"):
        try:
            seeds.append(int(p.stem.replace("seed", "")))
        except ValueError:
            continue
    return sorted(seeds)


def _pooled_files(task: str, model_keys: list[str], experiments_dir: Path, path_fn):
    """Return ``({model: [paths over seeds]}, {model: [seeds]})`` for the
    models that have at least one saved file for ``task``."""
    files: dict[str, list[Path]] = {}
    seeds: dict[str, list[int]] = {}
    for mk in model_keys:
        s = _discover_seeds(task, mk, experiments_dir)
        if not s:
            logger.warning("%s/%s: no saved predictions found — skipping.", task, mk)
            continue
        files[mk] = [path_fn(mk, seed, experiments_dir=experiments_dir) for seed in s]
        seeds[mk] = s
    return files, seeds


def _pool_ner(files_by_model: dict[str, list[Path]]) -> tuple[list, dict[str, list]]:
    """Concatenate every seed's NER predictions per model, aligning each seed
    file's gold+preds and stacking them so each gold sentence contributes once
    per seed to the pooled paired sample."""
    gold_pooled: list = []
    preds_pooled: dict[str, list] = defaultdict(list)
    # All models share the same set of seed files length; pool seed-by-seed.
    n_seeds = {mk: len(paths) for mk, paths in files_by_model.items()}
    if len(set(n_seeds.values())) != 1:
        logger.warning("models have differing seed counts %s; pooling the common "
                       "per-seed files positionally.", n_seeds)
    k = min(n_seeds.values())
    for i in range(k):
        per_seed = {mk: files_by_model[mk][i] for mk in files_by_model}
        gold_tags, preds_by_model = align_ner_for_significance(per_seed)
        gold_pooled.extend(gold_tags)
        for mk, tags in preds_by_model.items():
            preds_pooled[mk].extend(tags)
    return gold_pooled, dict(preds_pooled)


def _pool_cuisine(files_by_model: dict[str, list[Path]]) -> tuple[list, dict[str, list]]:
    """Concatenate every seed's cuisine predictions per model."""
    y_pooled: list = []
    preds_pooled: dict[str, list] = defaultdict(list)
    n_seeds = {mk: len(paths) for mk, paths in files_by_model.items()}
    k = min(n_seeds.values())
    for i in range(k):
        per_seed = {mk: files_by_model[mk][i] for mk in files_by_model}
        y_true, preds_by_model = align_cuisine_for_significance(per_seed)
        y_pooled.extend(y_true)
        for mk, labs in preds_by_model.items():
            preds_pooled[mk].extend(labs)
    return y_pooled, dict(preds_pooled)


def _per_seed_point_estimates_ner(
    files_by_model: dict[str, list[Path]], seeds_by_model: dict[str, list[int]],
) -> dict:
    """Per-model mean±std over seeds of micro/macro/per-label F1, recomputed
    from the saved predictions (so it matches the significance point exactly)."""
    from src.evaluation.gold_ner import span_prf

    out: dict[str, dict] = {}
    for mk, paths in files_by_model.items():
        micros, macros = [], []
        per_label = defaultdict(list)
        for path in paths:
            gold_tags, preds = align_ner_for_significance({mk: path})
            res = span_prf(gold_tags, preds[mk], SILVER_LABELS)
            micros.append(res["micro"]["f1"])
            macros.append(res["macro"]["f1"])
            for lab in SILVER_LABELS:
                per_label[lab].append(res["per_label"][lab]["f1"])
        out[mk] = {
            "seeds": seeds_by_model[mk],
            "micro_f1": _mean_std(micros),
            "macro_f1": _mean_std(macros),
            "per_label_f1": {lab: _mean_std(per_label[lab]) for lab in SILVER_LABELS},
        }
    return out


def _per_seed_point_estimates_cuisine(
    files_by_model: dict[str, list[Path]], seeds_by_model: dict[str, list[int]],
    labels: list[str],
) -> dict:
    from src.evaluation.cuisine_finetune import compute_classification_metrics

    out: dict[str, dict] = {}
    for mk, paths in files_by_model.items():
        accs, macros = [], []
        for path in paths:
            y_true, preds = align_cuisine_for_significance({mk: path})
            m = compute_classification_metrics(y_true, preds[mk], labels)
            accs.append(m["accuracy"])
            macros.append(m["macro_f1"])
        out[mk] = {
            "seeds": seeds_by_model[mk],
            "accuracy": _mean_std(accs),
            "macro_f1": _mean_std(macros),
        }
    return out


def _mean_std(values: list[float]) -> dict:
    values = [v for v in values if v is not None]
    if not values:
        return {"mean": None, "std": None, "n": 0}
    mean = statistics.mean(values)
    std = statistics.pstdev(values) if len(values) > 1 else 0.0
    return {"mean": round(mean, 4), "std": round(std, 4), "n": len(values)}


def analyze(
    *,
    model_keys: list[str],
    experiments_dir: Path,
    n_resamples: int,
    ci: float,
    seed: int,
    cuisine_labels: list[str],
) -> dict:
    """Compute all paired-bootstrap + McNemar results from saved predictions."""
    ner_files, ner_seeds = _pooled_files("ner", model_keys, experiments_dir, ner_predictions_path)
    cuisine_files, cuisine_seeds = _pooled_files(
        "cuisine", model_keys, experiments_dir, cuisine_predictions_path
    )

    result: dict = {
        "ci": ci, "n_resamples": n_resamples, "bootstrap_seed": seed,
        "ner": None, "cuisine": None,
    }

    if len(ner_files) >= 2:
        gold_tags, preds_by_model = _pool_ner(ner_files)
        logger.info("NER: pooled %d sentence-instances across %d models.",
                    len(gold_tags), len(preds_by_model))
        ner_pairs = {
            "micro": [r.as_dict() for r in all_pairs_ner(
                gold_tags, preds_by_model, scope="micro",
                n_resamples=n_resamples, ci=ci, seed=seed)],
        }
        for entity in SILVER_LABELS:
            ner_pairs[entity] = [r.as_dict() for r in all_pairs_ner(
                gold_tags, preds_by_model, scope="per_label", entity=entity,
                n_resamples=n_resamples, ci=ci, seed=seed)]
        result["ner"] = {
            "n_pooled_sentences": len(gold_tags),
            "per_seed": _per_seed_point_estimates_ner(ner_files, ner_seeds),
            "pairs": ner_pairs,
        }
    else:
        logger.warning("Fewer than 2 models have NER predictions; skipping NER significance.")

    if len(cuisine_files) >= 2:
        y_true, preds_by_model = _pool_cuisine(cuisine_files)
        logger.info("Cuisine: pooled %d recipe-instances across %d models.",
                    len(y_true), len(preds_by_model))
        labels_present = sorted({*cuisine_labels, *y_true})
        acc = all_pairs_cuisine(
            y_true, preds_by_model, labels_present, scope="accuracy",
            n_resamples=n_resamples, ci=ci, seed=seed, include_mcnemar=True)
        macro = all_pairs_cuisine(
            y_true, preds_by_model, labels_present, scope="macro_f1",
            n_resamples=n_resamples, ci=ci, seed=seed, include_mcnemar=False)
        result["cuisine"] = {
            "n_pooled_recipes": len(y_true),
            "labels": labels_present,
            "per_seed": _per_seed_point_estimates_cuisine(
                cuisine_files, cuisine_seeds, labels_present),
            "accuracy_pairs": [r.as_dict() for r in acc["bootstrap"]],
            "macro_f1_pairs": [r.as_dict() for r in macro["bootstrap"]],
            "mcnemar_pairs": [r.as_dict() for r in acc["mcnemar"]],
        }
    else:
        logger.warning("Fewer than 2 models have cuisine predictions; skipping cuisine significance.")

    return result


# ──────────────────────────────────────────────────────────────────────────────
# Report
# ──────────────────────────────────────────────────────────────────────────────

def _fmt_ms(ms: dict) -> str:
    if ms["mean"] is None:
        return "n/a"
    if ms["n"] <= 1:
        return f"{ms['mean']:.4f}"
    return f"{ms['mean']:.4f} ± {ms['std']:.4f}"


def _fmt_ci(d: dict, key_lo: str, key_hi: str, key_point: str) -> str:
    return f"{d[key_point]:+.4f} [{d[key_lo]:+.4f}, {d[key_hi]:+.4f}]"


def write_report(result: dict, *, path: Path, model_keys: list[str], smoke: bool) -> None:
    lines: list[str] = []
    a = lines.append

    a("# Phase 1 / E1 — Significance of the FoodoBERT model comparison")
    a("")
    if smoke:
        a("> **SMOKE TEST — tiny sizes, numbers are meaningless.** This run only "
          "proves the save-predictions → significance path works end-to-end. The "
          "real run is `--finetune` with the Week-10 configs on the GPU server.")
        a("")
    a(f"Paired bootstrap: {result['n_resamples']} resamples, "
      f"{int(result['ci'] * 100)}% percentile CI, seed {result['bootstrap_seed']}. "
      "A difference is **significant** when its CI excludes 0. NER resampling unit "
      "= gold sentence; cuisine unit = eval recipe; seeds pooled.")
    a("")

    # NER
    a("## NER (gold test set, span-level F1)")
    a("")
    ner = result.get("ner")
    if not ner:
        a("_No NER predictions available (need ≥2 models)._")
        a("")
    else:
        a(f"Pooled sentence-instances: {ner['n_pooled_sentences']}.")
        a("")
        a("### Per-model point estimates (mean±std over seeds)")
        a("")
        header = "| Model | micro F1 | macro F1 | " + " | ".join(SILVER_LABELS) + " |"
        a(header)
        a("| --- | --- | --- | " + " | ".join("---" for _ in SILVER_LABELS) + " |")
        for mk in model_keys:
            ps = ner["per_seed"].get(mk)
            if not ps:
                continue
            per_lab = " | ".join(_fmt_ms(ps["per_label_f1"][lab]) for lab in SILVER_LABELS)
            a(f"| {MODEL_LABELS.get(mk, mk)} | {_fmt_ms(ps['micro_f1'])} | "
              f"{_fmt_ms(ps['macro_f1'])} | {per_lab} |")
        a("")
        a("### Paired-bootstrap differences (micro F1)")
        a("")
        a("| Model A − Model B | Δ micro F1 [95% CI] | significant |")
        a("| --- | --- | --- |")
        for d in ner["pairs"]["micro"]:
            sig = "**yes**" if d["significant"] else "no"
            a(f"| {MODEL_LABELS.get(d['model_a'], d['model_a'])} − "
              f"{MODEL_LABELS.get(d['model_b'], d['model_b'])} | "
              f"{_fmt_ci(d, 'diff_ci_low', 'diff_ci_high', 'diff_point')} | {sig} |")
        a("")
        a("### Paired-bootstrap differences (per-entity F1)")
        a("")
        a("| Model A − Model B | " + " | ".join(SILVER_LABELS) + " |")
        a("| --- | " + " | ".join("---" for _ in SILVER_LABELS) + " |")
        # index pairs consistently across entities
        pair_order = [(d["model_a"], d["model_b"]) for d in ner["pairs"]["micro"]]
        by_entity_pair = {
            ent: {(d["model_a"], d["model_b"]): d for d in ner["pairs"][ent]}
            for ent in SILVER_LABELS
        }
        for (ma, mb) in pair_order:
            cells = []
            for ent in SILVER_LABELS:
                d = by_entity_pair[ent][(ma, mb)]
                mark = "*" if d["significant"] else ""
                cells.append(f"{d['diff_point']:+.4f}{mark}")
            a(f"| {MODEL_LABELS.get(ma, ma)} − {MODEL_LABELS.get(mb, mb)} | "
              + " | ".join(cells) + " |")
        a("")
        a("`*` = CI excludes 0 (significant).")
        a("")

    # Cuisine
    a("## Cuisine (weak-label eval split)")
    a("")
    a("> Cuisine labels are WEAK (keyword-matched, never hand-verified). Every "
      "number below inherits that ceiling; a significant difference here is a "
      "difference in fitting the weak-label heuristic, not verified ground truth.")
    a("")
    cuisine = result.get("cuisine")
    if not cuisine:
        a("_No cuisine predictions available (need ≥2 models)._")
        a("")
    else:
        a(f"Pooled recipe-instances: {cuisine['n_pooled_recipes']}.")
        a("")
        a("### Per-model point estimates (mean±std over seeds)")
        a("")
        a("| Model | accuracy | macro F1 |")
        a("| --- | --- | --- |")
        for mk in model_keys:
            ps = cuisine["per_seed"].get(mk)
            if not ps:
                continue
            a(f"| {MODEL_LABELS.get(mk, mk)} | {_fmt_ms(ps['accuracy'])} | "
              f"{_fmt_ms(ps['macro_f1'])} |")
        a("")
        a("### Paired-bootstrap differences + McNemar")
        a("")
        a("| Model A − Model B | Δ accuracy [95% CI] | sig | Δ macro F1 [95% CI] | sig | "
          "McNemar p | discordant (A-only/B-only) |")
        a("| --- | --- | --- | --- | --- | --- | --- |")
        macro_by_pair = {(d["model_a"], d["model_b"]): d for d in cuisine["macro_f1_pairs"]}
        mc_by_pair = {(d["model_a"], d["model_b"]): d for d in cuisine["mcnemar_pairs"]}
        for d in cuisine["accuracy_pairs"]:
            key = (d["model_a"], d["model_b"])
            md = macro_by_pair[key]
            mc = mc_by_pair[key]
            a(f"| {MODEL_LABELS.get(d['model_a'], d['model_a'])} − "
              f"{MODEL_LABELS.get(d['model_b'], d['model_b'])} | "
              f"{_fmt_ci(d, 'diff_ci_low', 'diff_ci_high', 'diff_point')} | "
              f"{'**yes**' if d['significant'] else 'no'} | "
              f"{_fmt_ci(md, 'diff_ci_low', 'diff_ci_high', 'diff_point')} | "
              f"{'**yes**' if md['significant'] else 'no'} | "
              f"{mc['p_value']:.4g} | {mc['a_only_correct']}/{mc['b_only_correct']} |")
        a("")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Report written to %s", path)


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 1 / E1 — predictions + significance.")
    parser.add_argument("--finetune", action="store_true",
                        help="Re-run fine-tunes and SAVE predictions (GPU; needs torch).")
    parser.add_argument("--smoke", action="store_true",
                        help="Tiny CPU sizes + scratch experiments dir (with --finetune).")
    parser.add_argument("--models", default=",".join(MODEL_KEYS),
                        help="Comma-separated model keys (default: all 4).")
    parser.add_argument("--experiments-dir", default=str(DEFAULT_EXPERIMENTS_DIR))
    parser.add_argument("--ner-config", default=str(DEFAULT_NER_CONFIG))
    parser.add_argument("--cuisine-config", default=str(DEFAULT_CUISINE_CONFIG))
    parser.add_argument("--n-resamples", type=int, default=2000)
    parser.add_argument("--ci", type=float, default=0.95)
    parser.add_argument("--bootstrap-seed", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42, help="Process-level seed (env recording).")
    args = parser.parse_args()

    model_keys = [k.strip() for k in args.models.split(",") if k.strip()]
    unknown = set(model_keys) - set(MODEL_KEYS)
    if unknown:
        parser.error(f"unknown model key(s): {unknown}; choices: {MODEL_KEYS}")

    experiments_dir = Path(args.experiments_dir)
    if args.smoke:
        experiments_dir = experiments_dir / "smoke"

    set_seed(args.seed)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    record_environment(str(REPORTS_DIR / "phase1_significance_environment.json"))

    written = None
    if args.finetune:
        try:
            import torch  # noqa: F401
        except ImportError:
            logger.error("torch not installed — cannot --finetune here.")
            return 1
        t0 = time.time()
        written = run_finetunes(
            model_keys=model_keys, experiments_dir=experiments_dir,
            ner_config_path=Path(args.ner_config),
            cuisine_config_path=Path(args.cuisine_config), smoke=args.smoke,
        )
        logger.info("Fine-tunes + prediction saving done in %.1fs.", time.time() - t0)

    # Default cuisine labels come from the config (so the analysis path needs no torch).
    from src.evaluation.cuisine_finetune import CuisineFinetuneConfig

    cuisine_labels = CuisineFinetuneConfig.from_yaml(args.cuisine_config).label_set

    result = analyze(
        model_keys=model_keys, experiments_dir=experiments_dir,
        n_resamples=args.n_resamples, ci=args.ci, seed=args.bootstrap_seed,
        cuisine_labels=cuisine_labels,
    )
    result["finetune_written"] = written
    result["smoke"] = args.smoke
    result["experiments_dir"] = str(experiments_dir)

    report_name = "phase1_significance_smoke" if args.smoke else "phase1_significance"
    write_report(result, path=REPORTS_DIR / f"{report_name}.md",
                 model_keys=model_keys, smoke=args.smoke)
    (REPORTS_DIR / f"{report_name}.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=1, default=str), encoding="utf-8"
    )
    logger.info("JSON written to %s", REPORTS_DIR / f"{report_name}.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
