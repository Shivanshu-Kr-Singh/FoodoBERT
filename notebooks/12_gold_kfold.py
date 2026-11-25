"""
Phase 1 / E2 — Few-shot gold-NER learning curves (grouped k-fold by recipe).
=============================================================================

Research question E2: trained on a LITTLE hand-adjudicated gold NER
(100 / 300 / 800 sentences), which encoder learns culinary NER fastest? This
is the regime where pretraining differences survive fine-tuning — unlike the
Week-10 silver-trained test, where every model just reproduced the rule
labeller and the four tied.

Protocol (:mod:`src.evaluation.gold_kfold`): grouped k-fold over the
1,000-sentence gold set, grouped by ``recipe_id`` (no recipe split across a
train/test boundary). For each fold the other k-1 folds are the train pool;
the model is fine-tuned on a seeded subsample of ``size`` sentences and scored
on the held-out fold. Trimmed per the brief: 3 sizes (100/300/800), 2 seeds.
All 4 models run the SAME folds and SAME subsamples — only the model differs.

Note on size 800 at k=5: the 3 two-sentence recipes make a couple of folds a
little larger than 200 sentences, so their train pool dips just under 800;
those folds are SKIPPED for size 800 (recorded, never clamped), so size 800
runs on fewer folds than 100/300. The dry-run plan prints the exact per-size
feasibility before any GPU time is spent.

Two modes:

* **dry-run (default, CPU, no torch)** — load gold, build the fold plan, print
  the feasibility table + run budget, write the planned report.
* **--run (GPU; needs torch + hours)** — run every feasible (model, size,
  fold, seed) fine-tune, saving per-test-sentence predictions under
  ``experiments/gold_kfold/`` for Phase-2 significance, and write the full
  learning-curve report.
* **--smoke** (with --run): tiny CPU end-to-end (k=3, 1 fold, small sizes).

Run:
    python notebooks/12_gold_kfold.py                 # dry-run plan
    python notebooks/12_gold_kfold.py --run            # GPU, hours
    python notebooks/12_gold_kfold.py --run --smoke     # Mac CPU sanity

Outputs:
    experiments/gold_kfold/<model>/size<s>_fold<f>_seed<k>.jsonl  (from --run)
    reports/phase1_gold_kfold.md
    reports/phase1_gold_kfold.json
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.evaluation.gold_kfold import GoldKFoldConfig, build_fold_plan
from src.evaluation.gold_ner import SILVER_LABELS, load_gold_test
from src.evaluation.model_registry import ALL_MODEL_SPECS, MODEL_SPECS
from src.utils.reproducibility import record_environment, set_seed

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("phase1.gold_kfold.runner")

REPORTS_DIR = project_root / "reports"
DEFAULT_EXPERIMENTS_DIR = project_root / "experiments"
DEFAULT_CONFIG = project_root / "configs" / "phase1_gold_kfold.yaml"

MODEL_KEYS = [s.key for s in MODEL_SPECS]            # default: the four-model comparison
ALL_KEYS = [s.key for s in ALL_MODEL_SPECS]          # accepted: + Phase-3 checkpoints
MODEL_LABELS = {s.key: s.label for s in ALL_MODEL_SPECS}


def _fmt_ms(ms: dict) -> str:
    if ms["mean"] is None:
        return "n/a"
    if ms["n"] <= 1:
        return f"{ms['mean']:.4f} (n=1)"
    return f"{ms['mean']:.4f} ± {ms['std']:.4f}"


# ──────────────────────────────────────────────────────────────────────────────
# Report
# ──────────────────────────────────────────────────────────────────────────────

def write_report(
    *, path: Path, plan: dict, cfg: GoldKFoldConfig, ran: bool, smoke: bool,
    results: dict | None, model_keys: list[str],
) -> None:
    lines: list[str] = []
    a = lines.append

    a("# Phase 1 / E2 — Few-shot gold-NER learning curves")
    a("")
    a("Models: " + ", ".join(f"`{k}`" for k in model_keys))
    a("")
    if smoke:
        a("> **SMOKE TEST — tiny sizes/folds, numbers are meaningless.** Proves the "
          "grouped-k-fold → fine-tune-on-gold → score path end-to-end only.")
        a("")
    elif not ran:
        a("> **PLAN ONLY — NOT YET RUN.** Dry-run built the fold plan below; the real "
          "fine-tunes run on the GPU server with `--run`.")
        a("")
    else:
        a("> **COMPLETE.** Every feasible (model, size, fold, seed) ran. "
          "Per-test-sentence predictions saved under `experiments/gold_kfold/` for "
          "Phase-2 significance.")
        a("")

    a("## Protocol")
    a("")
    a(f"- Grouped {cfg.k_folds}-fold CV over the {plan['n_sentences']}-sentence gold "
      f"set ({plan['n_recipes']} recipes), grouped by `recipe_id` (no recipe split "
      f"across folds).")
    a(f"- Training sizes: {cfg.train_sizes}; seeds: {cfg.seeds}; fold_seed "
      f"{cfg.fold_seed}.")
    a(f"- Fine-tune: {cfg.num_train_epochs} epochs, lr {cfg.learning_rate}, batch "
      f"{cfg.per_device_train_batch_size}, max_length {cfg.max_length} (identical "
      f"across all 4 models — only the model/tokenizer differs).")
    a("- Metric: strict span-level F1 on the held-out fold (micro over the 4 silver "
      "labels; CUISINE has 0 gold spans).")
    a("")

    a("## Fold feasibility (per size)")
    a("")
    a("| Training size | Feasible folds | Runs/model (× seeds) |")
    a("| --- | --- | --- |")
    for size in cfg.train_sizes:
        sf = plan["size_feasibility"][size]
        note = "" if sf["n_feasible"] == cfg.k_folds else " ⚠ some folds too small"
        a(f"| {size} | {sf['n_feasible']}/{cfg.k_folds}{note} | {sf['n_runs']} |")
    a("")
    a("Per-fold train-pool sizes: " +
      ", ".join(f"fold {pf['fold']}={pf['n_train_pool']}" for pf in plan["per_fold"]))
    a(" (test sizes: " +
      ", ".join(f"{pf['n_test']}" for pf in plan["per_fold"]) + ").")
    a("")
    a(f"**Total feasible runs per model: {plan['total_runs_per_model']}** "
      f"(× {len(model_keys)} models = {plan['total_runs_per_model'] * len(model_keys)}).")
    a("")

    if ran and results:
        a("## Learning curves — micro F1 (mean±std over folds × seeds)")
        a("")
        sizes = cfg.train_sizes
        a("| Model | " + " | ".join(f"size {s}" for s in sizes) + " |")
        a("| --- | " + " | ".join("---" for _ in sizes) + " |")
        for mk in model_keys:
            res = results.get(mk)
            if not res:
                a(f"| {MODEL_LABELS.get(mk, mk)} | " + " | ".join("n/a" for _ in sizes) + " |")
                continue
            cells = []
            for s in sizes:
                by = res["by_size"].get(s) or res["by_size"].get(str(s))
                cells.append(_fmt_ms(by["micro_f1"]) if by else "skipped")
            a(f"| {MODEL_LABELS.get(mk, mk)} | " + " | ".join(cells) + " |")
        a("")

        for entity in SILVER_LABELS:
            a(f"### {entity} F1 (mean±std)")
            a("")
            a("| Model | " + " | ".join(f"size {s}" for s in sizes) + " |")
            a("| --- | " + " | ".join("---" for _ in sizes) + " |")
            for mk in model_keys:
                res = results.get(mk)
                if not res:
                    continue
                cells = []
                for s in sizes:
                    by = res["by_size"].get(s) or res["by_size"].get(str(s))
                    cells.append(_fmt_ms(by["per_label_f1"][entity]) if by else "skipped")
                a(f"| {MODEL_LABELS.get(mk, mk)} | " + " | ".join(cells) + " |")
            a("")

        a("## Per-run appendix")
        a("")
        a("| Model | size | fold | seed | micro F1 | macro F1 | token acc | wall (s) |")
        a("| --- | --- | --- | --- | --- | --- | --- | --- |")
        for mk in model_keys:
            res = results.get(mk)
            if not res:
                continue
            for r in res["runs"]:
                a(f"| {MODEL_LABELS.get(mk, mk)} | {r['size']} | {r['fold']} | {r['seed']} "
                  f"| {r['micro_f1']:.4f} | {r['macro_f1']:.4f} | {r['token_accuracy']:.4f} "
                  f"| {r['wall_clock_seconds']} |")
        a("")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Report written to %s", path)


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 1 / E2 — few-shot gold-NER curves.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--models", default=",".join(MODEL_KEYS))
    parser.add_argument("--experiments-dir", default=str(DEFAULT_EXPERIMENTS_DIR))
    parser.add_argument("--run", action="store_true",
                        help="Run ACTUAL fine-tunes (GPU; needs torch, hours).")
    parser.add_argument("--smoke", action="store_true",
                        help="Tiny CPU end-to-end (with --run): k=3, 1 fold, small sizes.")
    parser.add_argument("--seed", type=int, default=42, help="Process-level seed (env record).")
    parser.add_argument("--tag", default="phase1_gold_kfold",
                        help="Output basename under reports/ (a different tag for Phase-3 runs keeps phase1_gold_kfold.* intact).")
    args = parser.parse_args()

    model_keys = [k.strip() for k in args.models.split(",") if k.strip()]
    unknown = set(model_keys) - set(ALL_KEYS)
    if unknown:
        parser.error(f"unknown model key(s): {unknown}; choices: {ALL_KEYS}")

    set_seed(args.seed)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    record_environment(str(REPORTS_DIR / "phase1_gold_kfold_environment.json"))

    gold_rows = load_gold_test()

    if args.smoke:
        cfg = GoldKFoldConfig(
            k_folds=3, train_sizes=[20, 60], seeds=[42, 43],
            num_train_epochs=1, per_device_train_batch_size=4, eval_batch_size=8,
        )
        experiments_dir = Path(args.experiments_dir) / "smoke"
        max_folds = 1
    else:
        cfg = GoldKFoldConfig.from_yaml(args.config)
        experiments_dir = Path(args.experiments_dir)
        max_folds = None

    plan = build_fold_plan(gold_rows, cfg)
    logger.info("Fold plan: %d sentences / %d recipes, k=%d. Feasible runs per model: %d",
                plan["n_sentences"], plan["n_recipes"], cfg.k_folds,
                plan["total_runs_per_model"])
    for size in cfg.train_sizes:
        sf = plan["size_feasibility"][size]
        logger.info("  size %d: feasible on %d/%d folds", size, sf["n_feasible"], cfg.k_folds)

    results = None
    if args.run:
        try:
            import torch  # noqa: F401
        except ImportError:
            logger.error("torch not installed — cannot --run here.")
            return 1
        from src.evaluation.gold_kfold import run_gold_kfold

        results = {}
        t0 = time.time()
        for mk in model_keys:
            logger.info("=== gold k-fold: %s ===", mk)
            results[mk] = run_gold_kfold(
                mk, cfg, gold_rows, max_folds=max_folds,
                experiments_dir=str(experiments_dir),
            )
        logger.info("All models done in %.1fs.", time.time() - t0)

    report_name = f"{args.tag}_smoke" if args.smoke else args.tag
    write_report(
        path=REPORTS_DIR / f"{report_name}.md", plan=plan, cfg=cfg,
        ran=args.run, smoke=args.smoke, results=results, model_keys=model_keys,
    )
    payload = {
        "ran": args.run, "smoke": args.smoke, "config": cfg.__dict__,
        "plan": plan, "results": results, "experiments_dir": str(experiments_dir),
    }
    (REPORTS_DIR / f"{report_name}.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=1, default=str), encoding="utf-8"
    )
    logger.info("JSON written to %s", REPORTS_DIR / f"{report_name}.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
