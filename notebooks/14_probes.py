"""
Phase 1 / E5 — Label-free probes: cross-view retrieval + step-order.
=====================================================================

Two cheap, FROZEN-encoder probes (no fine-tuning) that measure abilities the
silver NER test cannot see, and where FoodoBERT-v1 already wins (research
report section 5.1):

1. **Cross-view retrieval** (:mod:`src.evaluation.retrieval_probe`): sample
   test-partition recipes, embed their title / ingredient-list / instructions
   views with each model's frozen encoder (mean-pooled, L2-normalised), and
   for each direction (title→instructions, ingredients→instructions,
   title→ingredients) report R@1 / R@10 / MRR with 95% bootstrap CIs and
   paired MRR differences between models. The report measured FoodoBERT-v1
   title→instructions MRR 0.122 vs CookBERT 0.038 / RecipeBERT 0.064, intervals
   far from zero.

2. **Step-order probe** (:mod:`src.evaluation.step_order_probe`): freeze the
   encoder, embed consecutive recipe step pairs, train a tiny logistic head to
   tell correct order from swapped (recipe-disjoint train/test split), report
   accuracy with a 95% bootstrap CI. Procedural order is something no baseline
   was trained for.

CUT (per the session brief): the Mereddy PDF similarity benchmark is NOT run —
its released test set leaks 99.9% into training and is unfixable without new
labels (research report section 1.4). That finding is cited, not reproduced.

Both probes are inference-only, so `--run` works on the Mac (MPS) as well as
the GPU server; it is cheap (report: ~5 min/model for retrieval).

Run:
    python notebooks/14_probes.py                 # dry-run plan
    python notebooks/14_probes.py --run            # both probes, all 4 models
    python notebooks/14_probes.py --run --smoke     # tiny, fast sanity
    python notebooks/14_probes.py --run --probe retrieval   # just one probe

Outputs:
    reports/phase1_probes.md / .json
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.evaluation.model_registry import ALL_MODEL_SPECS, MODEL_SPECS
from src.evaluation.retrieval_probe import DIRECTIONS
from src.utils.reproducibility import record_environment, set_seed

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("phase1.probes.runner")

REPORTS_DIR = project_root / "reports"
MODEL_KEYS = [s.key for s in MODEL_SPECS]            # default: the four-model comparison
ALL_KEYS = [s.key for s in ALL_MODEL_SPECS]          # accepted: + Phase-3 checkpoints
MODEL_LABELS = {s.key: s.label for s in ALL_MODEL_SPECS}


def _fmt_ci(d: dict, point: str, lo: str, hi: str, *, pct: bool = False) -> str:
    scale = 100.0 if pct else 1.0
    return f"{d[point] * scale:.4f} [{d[lo] * scale:.4f}, {d[hi] * scale:.4f}]"


# ──────────────────────────────────────────────────────────────────────────────
# Report
# ──────────────────────────────────────────────────────────────────────────────

def write_report(
    *, path: Path, ran: bool, smoke: bool, model_keys: list[str],
    retrieval: dict | None, step_order: dict | None,
) -> None:
    buf: list[str] = []
    a = buf.append
    a("# Phase 1 / E5 — Label-free probes (retrieval + step-order)")
    a("")
    a("Models: " + ", ".join(f"`{k}`" for k in model_keys))
    a("")
    if smoke:
        a("> **SMOKE TEST — tiny samples, numbers are meaningless.** Proves the "
          "frozen-encoder probe path only.")
        a("")
    elif not ran:
        a("> **PLAN ONLY — NOT YET RUN.** Run with `--run` (inference-only; works on "
          "the Mac or the GPU server).")
        a("")
    a("> **Note (brief):** the Mereddy PDF similarity benchmark is deliberately NOT "
      "run — its test set leaks 99.9% into training (research report §1.4). Cited, "
      "not reproduced.")
    a("")
    a("> **Exposure caveat:** FoodoBERT saw 0 of these test recipes; CookBERT saw "
      "~95% of RecipeNLG instructions and RecipeBERT up to ~27%. A FoodoBERT win on "
      "title directions despite that points to its structured training format, not "
      "exposure (report §5.1).")
    a("")

    # Retrieval
    a("## Cross-view retrieval (zero-shot, frozen encoder)")
    a("")
    if not retrieval:
        a("_Not run._")
        a("")
    else:
        a(f"Sampled {retrieval['n_recipes']} test-partition recipes; "
          f"{retrieval['n_resamples']} bootstrap resamples, "
          f"{int(retrieval['ci'] * 100)}% CI.")
        a("")
        for q_c in retrieval["directions"]:
            a(f"### {q_c}")
            a("")
            a("| Model | R@1 | R@10 | MRR [95% CI] |")
            a("| --- | --- | --- | --- |")
            for mk in model_keys:
                pm = retrieval["per_model"].get(mk, {}).get(q_c)
                if not pm:
                    a(f"| {MODEL_LABELS.get(mk, mk)} | — | — | — |")
                    continue
                mrr_ci = _fmt_ci(pm["mrr_ci"], "point", "ci_low", "ci_high")
                a(f"| {MODEL_LABELS.get(mk, mk)} | {pm['r@1']:.4f} | {pm['r@10']:.4f} "
                  f"| {mrr_ci} |")
            a("")
            a("Paired MRR differences:")
            a("")
            a("| Model A − Model B | Δ MRR [95% CI] | significant |")
            a("| --- | --- | --- |")
            for d in retrieval["paired_mrr"][q_c]:
                sig = "**yes**" if d["significant"] else "no"
                a(f"| {MODEL_LABELS.get(d['model_a'], d['model_a'])} − "
                  f"{MODEL_LABELS.get(d['model_b'], d['model_b'])} | "
                  f"{d['diff_point']:+.4f} [{d['diff_ci_low']:+.4f}, "
                  f"{d['diff_ci_high']:+.4f}] | {sig} |")
            a("")

    # Step-order
    a("## Step-order probe (frozen encoder + logistic head)")
    a("")
    if not step_order:
        a("_Not run._")
        a("")
    else:
        a(f"{step_order['n_examples']} consecutive step-pair examples "
          f"({step_order['n_train']} train / {step_order['n_test']} test, "
          f"recipe-disjoint). Chance = {step_order['chance']}.")
        a("")
        a("| Model | step-order accuracy [95% CI] |")
        a("| --- | --- |")
        for mk in model_keys:
            pm = step_order["per_model"].get(mk)
            if not pm:
                a(f"| {MODEL_LABELS.get(mk, mk)} | — |")
                continue
            a(f"| {MODEL_LABELS.get(mk, mk)} | "
              f"{_fmt_ci(pm['accuracy_ci'], 'point', 'ci_low', 'ci_high')} |")
        a("")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(buf), encoding="utf-8")
    logger.info("Report written to %s", path)


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 1 / E5 — label-free probes.")
    parser.add_argument("--models", default=",".join(MODEL_KEYS))
    parser.add_argument("--probe", choices=["both", "retrieval", "step-order"], default="both")
    parser.add_argument("--n-recipes", type=int, default=2000,
                        help="Retrieval: test recipes to sample (report used 2000).")
    parser.add_argument("--n-step-recipes", type=int, default=2000,
                        help="Step-order: test recipes to sample step pairs from.")
    parser.add_argument("--run", action="store_true", help="Run the probes (needs torch).")
    parser.add_argument("--smoke", action="store_true", help="Tiny fast sanity run.")
    parser.add_argument("--n-resamples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tag", default="phase1_probes",
                        help="Output basename under reports/ (use a different tag for Phase-3 runs so phase1_probes.* is never overwritten).")
    args = parser.parse_args()

    model_keys = [k.strip() for k in args.models.split(",") if k.strip()]
    unknown = set(model_keys) - set(ALL_KEYS)
    if unknown:
        parser.error(f"unknown model key(s): {unknown}; choices: {ALL_KEYS}")

    set_seed(args.seed)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    record_environment(str(REPORTS_DIR / "phase1_probes_environment.json"))

    n_recipes = 60 if args.smoke else args.n_recipes
    n_step_recipes = 40 if args.smoke else args.n_step_recipes
    n_resamples = 300 if args.smoke else args.n_resamples
    max_scan = 60_000 if args.smoke else None  # smoke: don't scan the whole 2.2M corpus

    retrieval = None
    step_order = None
    if args.run:
        try:
            import torch  # noqa: F401
        except ImportError:
            logger.error("torch not installed — cannot --run here.")
            return 1

        t0 = time.time()
        if args.probe in ("both", "retrieval"):
            from src.evaluation.retrieval_probe import run_retrieval_probe, sample_test_recipes

            recipes = sample_test_recipes(n_recipes, sample_seed=args.seed, max_scan=max_scan)
            retrieval = run_retrieval_probe(
                model_keys, recipes, n_resamples=n_resamples, bootstrap_seed=1)
        if args.probe in ("both", "step-order"):
            from src.evaluation.step_order_probe import (
                build_step_order_examples,
                run_step_order_probe,
            )

            examples = build_step_order_examples(
                n_step_recipes, sample_seed=args.seed, max_scan=max_scan)
            step_order = run_step_order_probe(
                model_keys, examples, n_resamples=n_resamples, bootstrap_seed=1)
        logger.info("Probes done in %.1fs.", time.time() - t0)
    else:
        logger.info("Dry-run: retrieval would sample %d recipes x %d directions; "
                    "step-order would sample %d recipes. Models: %s.",
                    n_recipes, len(DIRECTIONS), n_step_recipes, model_keys)

    report_name = f"{args.tag}_smoke" if args.smoke else args.tag
    write_report(
        path=REPORTS_DIR / f"{report_name}.md", ran=args.run, smoke=args.smoke,
        model_keys=model_keys, retrieval=retrieval, step_order=step_order,
    )
    (REPORTS_DIR / f"{report_name}.json").write_text(
        json.dumps({
            "ran": args.run, "smoke": args.smoke, "models": model_keys,
            "retrieval": retrieval, "step_order": step_order,
        }, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    logger.info("JSON written to %s", REPORTS_DIR / f"{report_name}.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
