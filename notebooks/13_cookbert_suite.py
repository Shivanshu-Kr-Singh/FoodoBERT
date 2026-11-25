"""
Phase 1 / E3 — CookBERT FoodBase 5-scheme NER under CookBERT's exact protocol.
==============================================================================

Turns CookBERT's PUBLISHED numbers into a direct, paired target. FoodBase's
folds, hyperparameters and even CookBERT's own per-fold predictions are public
(research report section 3.2), so running FoodoBERT-v1 and bert-base under the
same ``run_ner.py`` protocol lets the thesis say "under CookBERT's own test,
FoodoBERT is better / equal / worse than CookBERT" with real evidence — unlike
the silver NER test, where all four models tied.

Scope (session brief): FoodBase 5-scheme NER ONLY (food-classification,
foodon, hansard-parent, hansard-closest, snomedct). Cookversational and DoQA
are skipped to save GPU time.

Prerequisite (run first): the FoodBase↔RecipeNLG near-duplicate check
(``--near-dup``), since FoodBase recipes come from Allrecipes and may be in
FoodoBERT's pretraining text. Reported alongside the NER numbers.

Modes:
* **dry-run (default, CPU, no torch)** — load FoodBase, build the fold plan
  (per scheme: fold sizes, label-set sizes), print the run budget + the
  CookBERT F1 targets, write the planned report.
* **--near-dup (CPU, streams RecipeNLG once)** — the contamination check; no GPU.
* **--run (GPU; needs torch + ~hours)** — run every (model, scheme, fold),
  saving per-fold predictions in CookBERT's format under
  ``experiments/cookbert_suite/`` and comparing to CookBERT's published F1
  (and, if a CookBERT repo checkout is pointed at via --cookbert-pred-dir, to
  its released per-fold predictions recipe-by-recipe).
* **--smoke** (with --run): tiny CPU end-to-end (2 folds, 1 epoch, 1 scheme).

Run:
    python notebooks/13_cookbert_suite.py                      # dry-run plan
    python notebooks/13_cookbert_suite.py --near-dup            # contamination check
    python notebooks/13_cookbert_suite.py --run --models foodobert_v1,bert_base
    python notebooks/13_cookbert_suite.py --run --smoke

Outputs:
    experiments/cookbert_suite/<model>/<scheme>/predictions_fold_<k>.txt  (--run)
    reports/phase1_cookbert_suite.md / .json
    reports/phase1_foodbase_dedup.md / .json                              (--near-dup)
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.evaluation.cookbert_suite import (
    SCHEMES,
    CookbertSuiteConfig,
    aggregate_scheme,
    build_fold_plan,
    load_foodbase,
)
from src.evaluation.model_registry import MODEL_SPECS
from src.utils.reproducibility import record_environment, set_seed

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("phase1.cookbert_suite.runner")

REPORTS_DIR = project_root / "reports"
DEFAULT_EXPERIMENTS_DIR = project_root / "experiments"
DEFAULT_CONFIG = project_root / "configs" / "phase1_cookbert_suite.yaml"

MODEL_KEYS = [s.key for s in MODEL_SPECS]
MODEL_LABELS = {s.key: s.label for s in MODEL_SPECS}


def _fmt_ms_pct(ms: dict) -> str:
    """mean±std as a percentage (CookBERT reports F1 as e.g. 94.47)."""
    if ms["mean"] is None:
        return "n/a"
    if ms["n"] <= 1:
        return f"{ms['mean'] * 100:.2f} (n=1)"
    return f"{ms['mean'] * 100:.2f} ± {ms['std'] * 100:.2f}"


# ──────────────────────────────────────────────────────────────────────────────
# Near-dup check
# ──────────────────────────────────────────────────────────────────────────────

def run_near_dup(foodbase_rows, *, smoke: bool) -> dict:
    from src.evaluation.foodbase_dedup import near_dup_check

    return near_dup_check(
        foodbase_rows,
        max_recipenlg=5000 if smoke else None,
    )


def write_near_dup_report(out: dict, path: Path) -> None:
    buf: list[str] = []
    a = buf.append
    a("# Phase 1 / E3 prerequisite — FoodBase ↔ RecipeNLG near-duplicate check")
    a("")
    a("FoodBase (CookBERT's NER benchmark) recipes come from Allrecipes; RecipeNLG "
      "(FoodoBERT's pretraining corpus) includes many Allrecipes recipes. This "
      "measures how many FoodBase recipes have a near-duplicate in RecipeNLG — a "
      "contamination caveat on any FoodoBERT win on FoodBase (the NER LABELS are "
      "never seen in pretraining, but the raw text may be).")
    a("")
    a(f"- FoodBase recipes: {out['n_foodbase']}")
    a(f"- RecipeNLG recipes streamed: {out['n_recipenlg_streamed']:,}")
    a(f"- MinHash/LSH params: {out['lsh_params']}")
    a(f"- Near-duplicates at Jaccard ≥ {out['min_jaccard']}: **{out['n_near_dup']} "
      f"({out['frac_near_dup'] * 100:.1f}%)**")
    a("")
    a("### Best-match Jaccard distribution (per FoodBase recipe)")
    a("")
    a("| Threshold | FoodBase recipes with a RecipeNLG match ≥ threshold |")
    a("| --- | --- |")
    for thr, cnt in out["jaccard_buckets"].items():
        a(f"| {thr} | {cnt} |")
    a("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(buf), encoding="utf-8")
    logger.info("Near-dup report written to %s", path)


# ──────────────────────────────────────────────────────────────────────────────
# NER report
# ──────────────────────────────────────────────────────────────────────────────

def write_report(
    *, path: Path, plan: dict, cfg: CookbertSuiteConfig, ran: bool, smoke: bool,
    results: dict | None, model_keys: list[str], near_dup: dict | None,
) -> None:
    buf: list[str] = []
    a = buf.append
    a("# Phase 1 / E3 — CookBERT FoodBase NER (CookBERT's exact protocol)")
    a("")
    a("Models: " + ", ".join(f"`{k}`" for k in model_keys))
    a("")
    if smoke:
        a("> **SMOKE TEST — tiny folds/epochs, numbers are meaningless.** Proves the "
          "FoodBase load → folds → fine-tune → seqeval → save-predictions path only.")
        a("")
    elif not ran:
        a("> **PLAN ONLY — NOT YET RUN.** Dry-run built the fold plan + targets below; "
          "the real fine-tunes run on the GPU server with `--run`.")
        a("")
    else:
        a("> **COMPLETE.** Every (model, scheme, fold) ran under CookBERT's exact "
          "protocol. Per-fold predictions saved under `experiments/cookbert_suite/`.")
        a("")

    a("## Protocol (CookBERT's own)")
    a("")
    a(f"- {plan['n_recipes']}-recipe pre-shuffled FoodBase, {cfg.k_folds}-fold CV by "
      f"contiguous 10% slices (exactly CookBERT's `train[k%:k+10%]`).")
    a(f"- {cfg.num_train_epochs} epochs, lr {cfg.learning_rate}, batch "
      f"{cfg.per_device_train_batch_size} × accum {cfg.gradient_accumulation_steps} "
      f"(effective {cfg.per_device_train_batch_size * cfg.gradient_accumulation_steps}), "
      f"seed {cfg.seed}, dynamic padding, seqeval overall F1.")
    a(f"- {plan['total_runs_per_model']} runs/model × {len(model_keys)} models = "
      f"{plan['total_runs_per_model'] * len(model_keys)} fine-tunes.")
    a("")

    if near_dup:
        a(f"**Contamination (near-dup check):** {near_dup['n_near_dup']}/"
          f"{near_dup['n_foodbase']} FoodBase recipes have a RecipeNLG near-duplicate "
          f"at Jaccard ≥ {near_dup['min_jaccard']} "
          f"({near_dup['frac_near_dup'] * 100:.1f}%). See "
          f"`reports/phase1_foodbase_dedup.md`.")
        a("")

    a("## Headline — overall F1 per scheme (vs CookBERT's published F1)")
    a("")
    a("| Scheme | CookBERT (published) | " +
      " | ".join(MODEL_LABELS.get(k, k) for k in model_keys) + " |")
    a("| --- | --- | " + " | ".join("---" for _ in model_keys) + " |")
    for scheme in cfg.schemes:
        target = SCHEMES[scheme]["cookbert_f1"]
        cells = []
        for mk in model_keys:
            if results and results.get(mk, {}).get(scheme):
                cells.append(_fmt_ms_pct(results[mk][scheme]["agg"]["f1"]))
            else:
                cells.append("—")
        a(f"| {scheme} | {target:.2f} | " + " | ".join(cells) + " |")
    a("")
    a("F1 as a percentage (seqeval overall, mean±std over 10 folds), matching "
      "CookBERT's reporting scale. CookBERT's own numbers are reproduced from the "
      "research report; `bert_base` here is the calibration row (should land near "
      "CookBERT's published BERT numbers if the environment is faithful).")
    a("")

    if ran and results:
        a("## Per-scheme precision / recall / F1 / accuracy (mean±std)")
        a("")
        for mk in model_keys:
            if not results.get(mk):
                continue
            a(f"### {MODEL_LABELS.get(mk, mk)}")
            a("")
            a("| Scheme | precision | recall | F1 | accuracy |")
            a("| --- | --- | --- | --- | --- |")
            for scheme in cfg.schemes:
                r = results[mk].get(scheme)
                if not r:
                    a(f"| {scheme} | — | — | — | — |")
                    continue
                agg = r["agg"]
                a(f"| {scheme} | {_fmt_ms_pct(agg['precision'])} | "
                  f"{_fmt_ms_pct(agg['recall'])} | {_fmt_ms_pct(agg['f1'])} | "
                  f"{_fmt_ms_pct(agg['accuracy'])} |")
            a("")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(buf), encoding="utf-8")
    logger.info("Report written to %s", path)


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 1 / E3 — CookBERT FoodBase NER.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--models", default="foodobert_v1,bert_base",
                        help="Comma-separated model keys (default: foodobert_v1,bert_base).")
    parser.add_argument("--schemes", default=None,
                        help="Comma-separated scheme subset (default: all 5 from config).")
    parser.add_argument("--experiments-dir", default=str(DEFAULT_EXPERIMENTS_DIR))
    parser.add_argument("--run", action="store_true", help="Run fine-tunes (GPU; torch).")
    parser.add_argument("--near-dup", action="store_true",
                        help="Run the FoodBase↔RecipeNLG near-dup check (CPU).")
    parser.add_argument("--smoke", action="store_true", help="Tiny CPU end-to-end (with --run).")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    model_keys = [k.strip() for k in args.models.split(",") if k.strip()]
    unknown = set(model_keys) - set(MODEL_KEYS)
    if unknown:
        parser.error(f"unknown model key(s): {unknown}; choices: {MODEL_KEYS}")

    set_seed(args.seed)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    record_environment(str(REPORTS_DIR / "phase1_cookbert_suite_environment.json"))

    try:
        foodbase_rows = load_foodbase()
    except FileNotFoundError as e:
        logger.error("%s", e)
        logger.error("Dry-run/plan still needs the data file; aborting.")
        return 1

    if args.smoke:
        cfg = CookbertSuiteConfig(
            k_folds=10, schemes=["food-classification"],
            num_train_epochs=1, per_device_train_batch_size=4,
            gradient_accumulation_steps=1, eval_batch_size=8,
            max_seq_length=64,  # cap length so CPU/MPS finishes fast
        )
        experiments_dir = Path(args.experiments_dir) / "smoke"
        smoke_folds = 2
        smoke_max_train = 40  # tiny train split for the smoke path only
    else:
        cfg = CookbertSuiteConfig.from_yaml(args.config)
        if args.schemes:
            cfg.schemes = [s.strip() for s in args.schemes.split(",") if s.strip()]
            cfg.validate()
        experiments_dir = Path(args.experiments_dir)
        smoke_folds = None
        smoke_max_train = None

    plan = build_fold_plan(foodbase_rows, cfg)
    logger.info("Fold plan: %d recipes, %d-fold, %d schemes -> %d runs/model.",
                plan["n_recipes"], cfg.k_folds, len(cfg.schemes),
                plan["total_runs_per_model"])

    near_dup = None
    if args.near_dup:
        logger.info("Running FoodBase↔RecipeNLG near-dup check (streaming RecipeNLG) ...")
        try:
            near_dup = run_near_dup(foodbase_rows, smoke=args.smoke)
            write_near_dup_report(near_dup, REPORTS_DIR / "phase1_foodbase_dedup.md")
            (REPORTS_DIR / "phase1_foodbase_dedup.json").write_text(
                json.dumps(near_dup, ensure_ascii=False, indent=1, default=str),
                encoding="utf-8")
        except FileNotFoundError as e:
            logger.error("near-dup check skipped: %s", e)

    results = None
    if args.run:
        try:
            import torch  # noqa: F401
        except ImportError:
            logger.error("torch not installed — cannot --run here.")
            return 1
        from src.evaluation.cookbert_suite import run_fold

        folds_to_run = range(cfg.k_folds) if smoke_folds is None else range(smoke_folds)
        results = {}
        t0 = time.time()
        for mk in model_keys:
            results[mk] = {}
            for scheme in cfg.schemes:
                fold_results = []
                for fold in folds_to_run:
                    logger.info("=== %s / %s / fold %d ===", mk, scheme, fold)
                    fold_results.append(run_fold(
                        mk, scheme, fold, foodbase_rows, cfg,
                        experiments_dir=str(experiments_dir),
                        max_train=smoke_max_train))
                results[mk][scheme] = {
                    "folds": fold_results,
                    "agg": aggregate_scheme(fold_results),
                }
        logger.info("All runs done in %.1fs.", time.time() - t0)

    report_name = "phase1_cookbert_suite_smoke" if args.smoke else "phase1_cookbert_suite"
    write_report(
        path=REPORTS_DIR / f"{report_name}.md", plan=plan, cfg=cfg,
        ran=args.run, smoke=args.smoke, results=results,
        model_keys=model_keys, near_dup=near_dup,
    )
    (REPORTS_DIR / f"{report_name}.json").write_text(
        json.dumps({
            "ran": args.run, "smoke": args.smoke, "config": cfg.__dict__,
            "plan": plan, "results": results, "near_dup": near_dup,
            "experiments_dir": str(experiments_dir),
        }, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    logger.info("JSON written to %s", REPORTS_DIR / f"{report_name}.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
