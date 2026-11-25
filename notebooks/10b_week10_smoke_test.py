"""
Week 10 — Small-scale end-to-end smoke test (all 4 models x all 3 tasks).
===========================================================================

Confirms the whole Week-10 comparison harness works end-to-end -- NER
fine-tune+eval, cuisine fine-tune+eval, MLM eval -- for every model whose
weights are actually available, BEFORE spending real GPU hours on the full
comparison (``notebooks/10_model_comparison.py --run``).

Mirrors ``notebooks/07b_week7_smoke_test.py``'s pattern: each (model, task)
pair is its own timed stage, so a failure clearly points at exactly which
link in the chain broke (tokenizer/label alignment, vocab resize, device
placement, ...), and the full stage matrix (pass/fail + wall-clock +
whatever numbers came out, even if meaningless at this tiny scale) is
written to disk regardless of outcome -- the point is proving the code
path, not the metric value.

A model whose local weights are missing (e.g. FoodoBERT-v1 before the
one-time ``scp`` pull from the GPU server, or CookBERT before
``scripts/fetch_external_models.sh``) is SKIPPED (documented, not a
failure) rather than crashing the whole run; ``bert_base`` and
``recipebert`` always need only network/cache access.

Run (CPU/MPS, this Mac -- the sizes below finish in well under 30 minutes
total for all 4 models x all 3 tasks):
    python notebooks/10b_week10_smoke_test.py
    python notebooks/10b_week10_smoke_test.py --models bert_base,foodobert_v1

Run (GPU server, slightly larger but still tiny, real sizes -- this is what
``scripts/run_week10_gpu.sh smoke`` calls):
    python notebooks/10b_week10_smoke_test.py --n-silver-sentences 300 \\
        --n-train-recipes 300 --n-eval-recipes 100 --n-mlm-docs 100

Outputs:
    reports/week10_smoke_test.json
    reports/week10_smoke_test.md
"""

import argparse
import json
import logging
import sys
import time
from contextlib import contextmanager
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.evaluation.model_registry import MODEL_SPECS
from src.utils.reproducibility import record_environment, set_seed

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("week10.smoke")

REPORTS_DIR = project_root / "reports"
MODEL_KEYS = [s.key for s in MODEL_SPECS]
MODEL_LABELS = {s.key: s.label for s in MODEL_SPECS}


def _model_weights_available(model_key: str) -> bool:
    """True if ``model_key`` can actually be loaded right now. Local-dir
    models (foodobert_v1, cookbert) need their weights present on disk;
    hub models (bert_base, recipebert) only need network/cache access,
    which `load_model_and_tokenizer` itself will raise clearly about if
    unavailable -- that failure should surface as a real stage failure,
    not a silent skip, so only local-dir presence is pre-checked here."""
    from src.evaluation.model_registry import get_model_spec

    spec = get_model_spec(model_key)
    if not spec.is_local_dir:
        return True
    path = Path(spec.source)
    return path.exists() and any(path.iterdir())


def run_smoke_test(
    *,
    model_keys: list[str],
    n_silver_sentences: int,
    n_train_recipes: int,
    n_eval_recipes: int,
    n_mlm_docs: int,
    seed: int = 42,
) -> dict:
    """Run NER + cuisine fine-tune+eval and MLM eval for every reachable
    model in ``model_keys``, at tiny sizes. Each (model, task) is its own
    timed, independently-caught stage (mirrors
    ``07b_week7_smoke_test.py``'s ``_stage`` pattern)."""
    from src.evaluation.cuisine_finetune import CuisineFinetuneConfig, run_cuisine_finetune
    from src.evaluation.mlm_eval import MlmEvalConfig, run_mlm_eval
    from src.evaluation.ner_finetune import NerFinetuneConfig, run_ner_finetune

    # Tiny-but-real configs: 1 epoch, small batches so CPU/MPS finishes fast.
    # n_train_sentences/n_train_recipes/n_eval_recipes are overridden per-call
    # via the max_* kwargs (not these config fields) so the SAME config
    # objects stay usable for a config-validity check too.
    ner_cfg = NerFinetuneConfig(
        num_train_epochs=1, per_device_train_batch_size=4, eval_batch_size=8, seeds=[seed],
    )
    cuisine_cfg = CuisineFinetuneConfig(
        num_train_epochs=1, per_device_train_batch_size=4, eval_batch_size=8, seeds=[seed],
    )
    mlm_cfg = MlmEvalConfig(eval_batch_size=8)

    stages: dict[str, dict] = {}
    numbers: dict[str, dict] = {}

    @contextmanager
    def _stage(name):
        t0 = time.time()
        logger.info("STAGE: %s ...", name)
        try:
            yield
        except Exception as exc:  # noqa: BLE001 -- report, don't crash the whole matrix
            elapsed = time.time() - t0
            stages[name] = {"passed": False, "seconds": round(elapsed, 2), "error": str(exc)}
            logger.error("  FAILED (%.2fs): %s", elapsed, exc)
        else:
            elapsed = time.time() - t0
            stages[name] = {"passed": True, "seconds": round(elapsed, 2), "error": None}
            logger.info("  OK (%.2fs)", elapsed)

    skipped: list[str] = []
    for model_key in model_keys:
        if not _model_weights_available(model_key):
            logger.warning(
                "%s: local weights not found -- SKIPPING (documented, not a failure; "
                "see reports/week10_harness_progress.md).", model_key,
            )
            skipped.append(model_key)
            continue

        with _stage(f"{model_key}.ner"):
            r = run_ner_finetune(model_key, seed, ner_cfg, max_train_sentences=n_silver_sentences)
            numbers[f"{model_key}.ner"] = {
                "micro_f1": r["metrics"]["micro"]["f1"],
                "macro_f1": r["metrics"]["macro"]["f1"],
                "process_f1": r["metrics"]["per_label"]["PROCESS"]["f1"],
                "n_train_sentences": r["n_train_sentences"],
                "n_gold_eval_sentences": r["metrics"]["n_sentences"],
                "wall_clock_seconds": r["wall_clock_seconds"],
            }

        with _stage(f"{model_key}.cuisine"):
            r = run_cuisine_finetune(
                model_key, seed, cuisine_cfg,
                max_train_recipes=n_train_recipes, max_eval_recipes=n_eval_recipes,
            )
            numbers[f"{model_key}.cuisine"] = {
                "accuracy": r["metrics"]["accuracy"],
                "macro_f1": r["metrics"]["macro_f1"],
                "n_train_recipes": r["n_train_recipes"],
                "n_eval_recipes": r["n_eval_recipes"],
                "wall_clock_seconds": r["wall_clock_seconds"],
            }

        with _stage(f"{model_key}.mlm"):
            r = run_mlm_eval(model_key, mlm_cfg, max_eval_docs=n_mlm_docs)
            numbers[f"{model_key}.mlm"] = {
                "eval_loss": r["eval_loss"],
                "perplexity": r["perplexity"],
                "top1_accuracy": r["top1_accuracy"],
                "n_docs": r["n_docs"],
                "wall_clock_seconds": r["wall_clock_seconds"],
            }

    all_passed = bool(stages) and all(s["passed"] for s in stages.values())
    return {
        "gate": "week10_harness_runs_end_to_end_per_model_per_task",
        "passed": all_passed,
        "models_requested": model_keys,
        "models_tested": [k for k in model_keys if k not in skipped],
        "models_skipped": skipped,
        "sizes": {
            "n_silver_sentences": n_silver_sentences,
            "n_train_recipes": n_train_recipes,
            "n_eval_recipes": n_eval_recipes,
            "n_mlm_docs": n_mlm_docs,
        },
        "stages": stages,
        "numbers": numbers,
    }


def write_markdown_report(result: dict, path: Path) -> None:
    lines: list[str] = []
    a = lines.append

    a("# Week 10 — CPU smoke test (all reachable models x all 3 tasks)")
    a("")
    a(f"**Gate:** `{result['gate']}` — **{'PASSED' if result['passed'] else 'FAILED'}**")
    a("")
    a(f"Sizes used: {result['sizes']}")
    a("")
    if result["models_skipped"]:
        a(f"**Skipped (weights not available locally):** "
          f"{', '.join(result['models_skipped'])} — not a failure; proves the code "
          f"path for the other models identically, see "
          f"`reports/week10_harness_progress.md`.")
        a("")

    a("## Model x task matrix")
    a("")
    a("| Model | Task | Pass/Fail | Wall clock (s) | Numbers (meaningless at this scale) |")
    a("| --- | --- | --- | --- | --- |")
    for model_key in result["models_requested"]:
        label = MODEL_LABELS.get(model_key, model_key)
        if model_key in result["models_skipped"]:
            a(f"| {label} | ner / cuisine / mlm | SKIPPED | — | weights not available locally |")
            continue
        for task in ("ner", "cuisine", "mlm"):
            stage_name = f"{model_key}.{task}"
            stage = result["stages"].get(stage_name)
            nums = result["numbers"].get(stage_name, {})
            if stage is None:
                a(f"| {label} | {task} | NOT RUN | — | — |")
                continue
            status = "PASS" if stage["passed"] else f"FAIL: {stage['error']}"
            nums_str = ", ".join(f"{k}={v}" for k, v in nums.items()) if nums else "—"
            a(f"| {label} | {task} | {status} | {stage['seconds']} | {nums_str} |")
    a("")

    total_seconds = sum(s["seconds"] for s in result["stages"].values())
    a(f"**Total wall-clock across all stages: {round(total_seconds, 1)}s "
      f"({round(total_seconds / 60, 1)} min).**")
    a("")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Markdown report written to %s", path)


def main() -> int:
    parser = argparse.ArgumentParser(description="Week 10 end-to-end smoke test.")
    parser.add_argument("--models", default=",".join(MODEL_KEYS),
                        help="Comma-separated model keys (default: all 4).")
    parser.add_argument("--n-silver-sentences", type=int, default=40)
    parser.add_argument("--n-train-recipes", type=int, default=40)
    parser.add_argument("--n-eval-recipes", type=int, default=20)
    parser.add_argument("--n-mlm-docs", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    model_keys = [k.strip() for k in args.models.split(",") if k.strip()]
    unknown = set(model_keys) - set(MODEL_KEYS)
    if unknown:
        parser.error(f"unknown model key(s): {unknown}; choices: {MODEL_KEYS}")

    set_seed(args.seed)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    record_environment(str(REPORTS_DIR / "week10_smoke_environment.json"))

    logger.info("=== Week 10 smoke test: %d models x 3 tasks ===", len(model_keys))
    try:
        import torch  # noqa: F401
    except ImportError:
        logger.error("torch is not installed in this environment.")
        result = {"gate": "week10_harness_runs_end_to_end_per_model_per_task",
                   "passed": None, "reason": "torch not installed"}
        (REPORTS_DIR / "week10_smoke_test.json").write_text(
            json.dumps(result, indent=1), encoding="utf-8"
        )
        return 1

    result = run_smoke_test(
        model_keys=model_keys,
        n_silver_sentences=args.n_silver_sentences,
        n_train_recipes=args.n_train_recipes,
        n_eval_recipes=args.n_eval_recipes,
        n_mlm_docs=args.n_mlm_docs,
        seed=args.seed,
    )

    (REPORTS_DIR / "week10_smoke_test.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=1, default=str), encoding="utf-8"
    )
    write_markdown_report(result, REPORTS_DIR / "week10_smoke_test.md")

    logger.info("=== Smoke test %s ===", "PASSED" if result["passed"] else "FAILED")
    for name, s in result["stages"].items():
        logger.info("  %-24s %s (%.2fs)", name, "OK" if s["passed"] else "FAIL", s["seconds"])
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
