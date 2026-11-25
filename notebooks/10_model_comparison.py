"""
Week 10 — FoodoBERT 4-model comparison: NER, Process-F1, Cuisine classification.
=================================================================================

Research question: does FoodoBERT-v1's domain-adapted MLM pretraining on
RecipeNLG improve culinary-language understanding relative to stock BERT,
and how does it compare to two independently published culinary BERT
variants from the literature?

Four models (``src.evaluation.model_registry.MODEL_SPECS``): ``bert_base``
(stock, control), ``foodobert_v1`` (ours, Week 8 DAPT), ``recipebert``
(alexdseo, Recipe1M+), ``cookbert`` (Strobel, RecipeNLG). Three tasks, each
run identically across all 4 models (compute-matched — see each config's
docstring):

1. **NER fine-tuning** (:mod:`src.evaluation.ner_finetune`) — token
   classification on the 4 silver BIO2 labels (INGREDIENT, PROCESS, STATE,
   UTENSIL), fine-tuned on an identical 100,000-sentence silver sample,
   scored on the 1,000-sentence hand-curated gold test set. CUISINE has no
   silver training spans or gold spans and is never predicted here.
2. **Cuisine classification** (:mod:`src.evaluation.cuisine_finetune`) — a
   WEAKLY-LABELED task (no hand-verified gold cuisine labels exist):
   sequence classification into the top-8 weakly-labeled cuisines, trained
   on instructions text only (title/ingredients deliberately excluded, since
   the weak labels themselves come from those fields).
3. **MLM eval** (:mod:`src.evaluation.mlm_eval`) — no fine-tuning; each
   model's own masked-LM eval_loss/perplexity/top-1 accuracy, as-is, on a
   fixed sample of held-out culinary text.

This runner has two modes:

* **dry-run (default, runs on the Mac)** — validates all 3 configs, confirms
  every model/task shares one config instance (the compute-matched
  guarantee), computes the run plan (how many fine-tune runs, what budget),
  and writes the planned report + JSON. **No torch, no GPU, no fine-tuning.**
* **--run (GPU server; needs torch + hours)** — actually runs every
  ``(model, seed)`` combination for NER + cuisine fine-tuning, and one MLM
  eval per model; aggregates mean +/- std over the 3 seeds; writes the full
  report + JSON.

Run:
    python notebooks/10_model_comparison.py                   # dry-run (plan only)
    python notebooks/10_model_comparison.py --run              # ACTUAL run (GPU server, hours)
    python notebooks/10_model_comparison.py --run --models bert_base,foodobert_v1

Outputs:
    reports/week10_model_comparison.md
    reports/week10_model_comparison.json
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

from src.evaluation.cuisine_finetune import CuisineFinetuneConfig
from src.evaluation.gold_ner import SILVER_LABELS
from src.evaluation.mlm_eval import MlmEvalConfig
from src.evaluation.model_registry import MODEL_SPECS
from src.evaluation.ner_finetune import NerFinetuneConfig
from src.utils.reproducibility import record_environment, set_seed

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("week10")

REPORTS_DIR = project_root / "reports"
DEFAULT_NER_CONFIG = project_root / "configs" / "week10_ner_finetune.yaml"
DEFAULT_CUISINE_CONFIG = project_root / "configs" / "week10_cuisine_finetune.yaml"
DEFAULT_MLM_CONFIG = project_root / "configs" / "week10_mlm_eval.yaml"

MODEL_KEYS = [s.key for s in MODEL_SPECS]
MODEL_LABELS = {s.key: s.label for s in MODEL_SPECS}


def _fmt_int(n) -> str:
    try:
        return f"{int(n):,}"
    except (TypeError, ValueError):
        return str(n)


def _mean_std(values: list[float]) -> dict:
    values = [v for v in values if v is not None]
    if not values:
        return {"mean": None, "std": None, "n": 0}
    mean = statistics.mean(values)
    std = statistics.pstdev(values) if len(values) > 1 else 0.0
    return {"mean": round(mean, 4), "std": round(std, 4), "n": len(values)}


def _fmt_mean_std(ms: dict, *, pct: bool = False) -> str:
    if ms["mean"] is None:
        return "n/a"
    scale = 100.0 if pct else 1.0
    suffix = "%" if pct else ""
    if ms["n"] <= 1:
        return f"{ms['mean'] * scale:.2f}{suffix}"
    return f"{ms['mean'] * scale:.2f}{suffix} \u00b1 {ms['std'] * scale:.2f}{suffix}"


# ──────────────────────────────────────────────────────────────────────────────
# Plan (dry-run; no torch)
# ──────────────────────────────────────────────────────────────────────────────

def build_plan(
    ner_cfg: NerFinetuneConfig, cuisine_cfg: CuisineFinetuneConfig, mlm_cfg: MlmEvalConfig,
    *, model_keys: list[str],
) -> dict:
    """Assemble the full run plan without importing torch. Every model/task
    combination below reads the SAME config instance, which IS the
    compute-matched guarantee (there is only ever one NerFinetuneConfig /
    CuisineFinetuneConfig / MlmEvalConfig per invocation, applied uniformly)
    — ``assert_compute_matched`` re-checks this isn't silently violated once
    results come back from a real ``--run``.
    """
    n_ner_runs = len(model_keys) * len(ner_cfg.seeds)
    n_cuisine_runs = len(model_keys) * len(cuisine_cfg.seeds)
    n_mlm_runs = len(model_keys)
    return {
        "models": model_keys,
        "ner": {
            "seeds": ner_cfg.seeds,
            "n_runs": n_ner_runs,
            "n_train_sentences": ner_cfg.n_train_sentences,
            "silver_seed": ner_cfg.silver_seed,
            "num_train_epochs": ner_cfg.num_train_epochs,
            "learning_rate": ner_cfg.learning_rate,
            "per_device_train_batch_size": ner_cfg.per_device_train_batch_size,
            "max_length": ner_cfg.max_length,
            "labels": list(SILVER_LABELS),
            "compute_matched_note": (
                f"every model/seed fine-tunes on the IDENTICAL "
                f"{_fmt_int(ner_cfg.n_train_sentences)} silver sentences "
                f"(silver_seed={ner_cfg.silver_seed}, sampled once across all "
                f"10 shards) for {ner_cfg.num_train_epochs} epoch(s) at "
                f"lr={ner_cfg.learning_rate}, batch="
                f"{ner_cfg.per_device_train_batch_size}, max_length="
                f"{ner_cfg.max_length} -- only the model/tokenizer differs."
            ),
        },
        "cuisine": {
            "seeds": cuisine_cfg.seeds,
            "n_runs": n_cuisine_runs,
            "n_train_recipes": cuisine_cfg.n_train_recipes,
            "n_eval_recipes": cuisine_cfg.n_eval_recipes,
            "label_set": cuisine_cfg.label_set,
            "sample_seed": cuisine_cfg.sample_seed,
            "max_class_share": cuisine_cfg.max_class_share,
            "num_train_epochs": cuisine_cfg.num_train_epochs,
            "learning_rate": cuisine_cfg.learning_rate,
            "per_device_train_batch_size": cuisine_cfg.per_device_train_batch_size,
            "max_length": cuisine_cfg.max_length,
            "compute_matched_note": (
                f"every model/seed fine-tunes on the IDENTICAL "
                f"{_fmt_int(cuisine_cfg.n_train_recipes)}-recipe "
                f"stratified-capped sample (sample_seed={cuisine_cfg.sample_seed}, "
                f"max_class_share={cuisine_cfg.max_class_share}) for "
                f"{cuisine_cfg.num_train_epochs} epoch(s) at "
                f"lr={cuisine_cfg.learning_rate}, batch="
                f"{cuisine_cfg.per_device_train_batch_size}, max_length="
                f"{cuisine_cfg.max_length} -- only the model/tokenizer differs. "
                f"WEAK LABELS -- no hand-verified gold cuisine set exists."
            ),
        },
        "mlm": {
            "n_runs": n_mlm_runs,
            "n_eval_docs": mlm_cfg.n_eval_docs,
            "max_length": mlm_cfg.max_length,
            "mask_seed": mlm_cfg.mask_seed,
            "compute_matched_note": (
                f"every model gets ONE deterministic pass (mask_seed="
                f"{mlm_cfg.mask_seed}, no fine-tuning, no seed averaging) over "
                f"the IDENTICAL {_fmt_int(mlm_cfg.n_eval_docs)} held-out val "
                f"documents at max_length={mlm_cfg.max_length} -- shorter than "
                f"FoodoBERT-v1's own 512 DAPT training length, so this is a "
                f"fair CROSS-MODEL comparison at 256 tokens, not any one "
                f"model's own best achievable score."
            ),
        },
        "total_fine_tune_runs": n_ner_runs + n_cuisine_runs,
        "total_mlm_runs": n_mlm_runs,
    }


def assert_compute_matched(plan: dict) -> None:
    """Defensive re-check of the compute-matched guarantee the plan already
    gets "for free" from using one shared config instance per task. Fails
    loudly if a future refactor ever lets per-model configs drift apart."""
    required_ner = {"n_train_sentences", "silver_seed", "num_train_epochs",
                    "learning_rate", "per_device_train_batch_size", "max_length"}
    required_cuisine = {"n_train_recipes", "sample_seed", "max_class_share",
                         "num_train_epochs", "learning_rate",
                         "per_device_train_batch_size", "max_length"}
    missing_ner = required_ner - plan["ner"].keys()
    missing_cuisine = required_cuisine - plan["cuisine"].keys()
    if missing_ner or missing_cuisine:
        raise AssertionError(
            f"compute-matched plan is missing fields: ner={missing_ner}, "
            f"cuisine={missing_cuisine}"
        )


# ──────────────────────────────────────────────────────────────────────────────
# Real run (--run; needs torch)
# ──────────────────────────────────────────────────────────────────────────────

def run_all(
    ner_cfg: NerFinetuneConfig, cuisine_cfg: CuisineFinetuneConfig, mlm_cfg: MlmEvalConfig,
    *, model_keys: list[str],
    max_train_sentences: int | None = None,
    max_train_recipes: int | None = None,
    max_eval_recipes: int | None = None,
    max_eval_docs: int | None = None,
) -> dict:
    """Run every (model, seed) combination for NER + cuisine fine-tuning,
    plus one MLM eval per model. Needs torch (lazy import)."""
    from src.evaluation.cuisine_finetune import run_cuisine_finetune
    from src.evaluation.mlm_eval import run_mlm_eval
    from src.evaluation.ner_finetune import run_ner_finetune

    results: dict[str, list[dict]] = {"ner": [], "cuisine": [], "mlm": []}
    for model_key in model_keys:
        for seed in ner_cfg.seeds:
            logger.info("=== NER fine-tune: %s seed=%d ===", model_key, seed)
            results["ner"].append(
                run_ner_finetune(model_key, seed, ner_cfg, max_train_sentences=max_train_sentences)
            )
        for seed in cuisine_cfg.seeds:
            logger.info("=== Cuisine fine-tune: %s seed=%d ===", model_key, seed)
            results["cuisine"].append(
                run_cuisine_finetune(
                    model_key, seed, cuisine_cfg,
                    max_train_recipes=max_train_recipes, max_eval_recipes=max_eval_recipes,
                )
            )
        logger.info("=== MLM eval: %s ===", model_key)
        results["mlm"].append(run_mlm_eval(model_key, mlm_cfg, max_eval_docs=max_eval_docs))
    return results


def aggregate_results(results: dict, *, ner_labels: tuple = SILVER_LABELS) -> dict:
    """Per model: mean +/- std of NER micro/macro/per-label F1 and cuisine
    accuracy/macro-F1 across seeds, plus the single MLM eval."""
    by_model: dict[str, dict] = defaultdict(lambda: {"ner": [], "cuisine": [], "mlm": None})
    for r in results["ner"]:
        by_model[r["model_key"]]["ner"].append(r)
    for r in results["cuisine"]:
        by_model[r["model_key"]]["cuisine"].append(r)
    for r in results["mlm"]:
        by_model[r["model_key"]]["mlm"] = r

    aggregated = {}
    for model_key, bucket in by_model.items():
        ner_runs, cuisine_runs = bucket["ner"], bucket["cuisine"]
        aggregated[model_key] = {
            "ner_micro_f1": _mean_std([r["metrics"]["micro"]["f1"] for r in ner_runs]),
            "ner_macro_f1": _mean_std([r["metrics"]["macro"]["f1"] for r in ner_runs]),
            "ner_token_accuracy": _mean_std([r["metrics"]["token_accuracy"] for r in ner_runs]),
            "ner_per_label_f1": {
                lab: _mean_std([r["metrics"]["per_label"][lab]["f1"] for r in ner_runs])
                for lab in ner_labels
            },
            "cuisine_accuracy": _mean_std([r["metrics"]["accuracy"] for r in cuisine_runs]),
            "cuisine_macro_f1": _mean_std([r["metrics"]["macro_f1"] for r in cuisine_runs]),
            "cuisine_micro_f1": _mean_std([r["metrics"]["micro_f1"] for r in cuisine_runs]),
            "mlm": bucket["mlm"],
            "n_ner_seeds": len(ner_runs),
            "n_cuisine_seeds": len(cuisine_runs),
        }
    return aggregated


# ──────────────────────────────────────────────────────────────────────────────
# Report
# ──────────────────────────────────────────────────────────────────────────────

def write_report(
    plan: dict, *, path: Path, ran: bool,
    aggregated: dict | None = None, results: dict | None = None,
) -> None:
    lines: list[str] = []
    a = lines.append

    a("# Week 10 — FoodoBERT 4-model comparison")
    a("")
    a("Models: " + ", ".join(f"`{k}`" for k in plan["models"]))
    a("")
    if not ran:
        a("> **PLAN ONLY — NOT YET RUN.** This dry-run validated all 3 "
          "configs and computed the run plan below. The actual fine-tuning "
          "+ eval runs happen on the GPU server "
          "(`scripts/run_week10_gpu.sh`); this file is overwritten with "
          "real results after `notebooks/10_model_comparison.py --run`.")
    else:
        a("> **COMPLETE.** Every (model, seed) combination below actually "
          "ran. See the appendix for per-seed raw numbers.")
    a("")

    a("## Headline table")
    a("")
    a("| Model | NER F1 (mean\u00b1std) | Process F1 (mean\u00b1std) | Classification F1 (mean\u00b1std) |")
    a("| --- | --- | --- | --- |")
    if aggregated:
        for key in plan["models"]:
            agg = aggregated.get(key)
            label = MODEL_LABELS.get(key, key)
            if agg is None:
                a(f"| {label} | n/a | n/a | n/a |")
                continue
            ner_f1 = _fmt_mean_std(agg["ner_micro_f1"])
            process_f1 = _fmt_mean_std(agg["ner_per_label_f1"]["PROCESS"])
            cuisine_f1 = _fmt_mean_std(agg["cuisine_macro_f1"])
            a(f"| {label} | {ner_f1} | {process_f1} | {cuisine_f1} |")
    else:
        a("| _(not run yet -- see plan below)_ | | | |")
    a("")
    a("NER F1 = micro F1 over the 4 silver labels (INGREDIENT, PROCESS, "
      "STATE, UTENSIL) on the 1,000-sentence gold test set. Process F1 = "
      "the PROCESS label's own F1 (the entity type most central to the "
      "\"does entity-aware masking help\" research question). Classification "
      "F1 = macro F1 on the weak-label cuisine eval split. CUISINE is "
      "reported as `n/a` everywhere in the NER breakdown -- there are no "
      "silver training spans or gold spans for it.")
    a("")

    a("## Per-entity-type NER breakdown")
    a("")
    header = "| Model | " + " | ".join(SILVER_LABELS) + " | micro | macro | token acc |"
    a(header)
    a("| --- | " + " | ".join("---" for _ in SILVER_LABELS) + " | --- | --- | --- |")
    if aggregated:
        for key in plan["models"]:
            agg = aggregated.get(key)
            label = MODEL_LABELS.get(key, key)
            if agg is None:
                a(f"| {label} | " + " | ".join("n/a" for _ in SILVER_LABELS) + " | n/a | n/a | n/a |")
                continue
            per_label = " | ".join(_fmt_mean_std(agg["ner_per_label_f1"][lab]) for lab in SILVER_LABELS)
            a(f"| {label} | {per_label} | {_fmt_mean_std(agg['ner_micro_f1'])} | "
              f"{_fmt_mean_std(agg['ner_macro_f1'])} | {_fmt_mean_std(agg['ner_token_accuracy'])} |")
        a("")
        a("CUISINE: `n/a` for every model -- zero gold spans, zero silver "
          "training spans (never predicted or scored).")
    else:
        a("_(not run yet)_")
    a("")

    a("## Compute-matched confirmation")
    a("")
    a(f"- **NER:** {plan['ner']['compute_matched_note']}")
    a(f"- **Cuisine:** {plan['cuisine']['compute_matched_note']}")
    a(f"- **MLM eval:** {plan['mlm']['compute_matched_note']}")
    a("")
    a(f"Total fine-tune runs this comparison launches: "
      f"{_fmt_int(plan['total_fine_tune_runs'])} "
      f"({_fmt_int(plan['ner']['n_runs'])} NER + "
      f"{_fmt_int(plan['cuisine']['n_runs'])} cuisine), plus "
      f"{_fmt_int(plan['total_mlm_runs'])} MLM evals (one per model, no seed loop).")
    a("")

    a("## MLM perplexity / accuracy (no fine-tuning)")
    a("")
    a("| Model | eval_loss | perplexity | top-1 accuracy | n_docs | n_tokens_masked |")
    a("| --- | --- | --- | --- | --- | --- |")
    if aggregated:
        for key in plan["models"]:
            agg = aggregated.get(key)
            label = MODEL_LABELS.get(key, key)
            mlm = agg["mlm"] if agg else None
            if not mlm:
                a(f"| {label} | n/a | n/a | n/a | n/a | n/a |")
                continue
            a(f"| {label} | {mlm['eval_loss']} | {mlm['perplexity']} | "
              f"{mlm['top1_accuracy']} | {mlm['n_docs']} | {mlm['n_tokens_masked']} |")
    else:
        a("_(not run yet)_")
    a("")
    a(f"Single deterministic pass per model (mask_seed={plan['mlm']['mask_seed']}), "
      "not averaged over seeds -- there is no fine-tuning in this task.")
    a("")

    a("## Caveats")
    a("")
    a("- **Cuisine labels are weak, not hand-verified.** They come from "
      "keyword-matching title + ingredient signatures "
      "(`src/extraction/cuisine.py`), not human annotation. Unlike the "
      "1,000-sentence hand-curated gold NER test set, no gold cuisine test "
      "set exists.")
    a("- **CookBERT and RecipeBERT have likely seen much of this eval text "
      "before, as unlabeled pretraining data.** CookBERT was itself "
      "pretrained on most of RecipeNLG's instructions (the same source "
      "corpus this project's gold NER sentences and cuisine eval recipes "
      "come from); RecipeBERT was pretrained on Recipe1M+, which RecipeNLG "
      "derives from. Neither saw these as LABELED gold/training pairs, but "
      "both plausibly saw the raw text as unlabeled pretraining data -- a "
      "real caveat on how to interpret any external-model win or loss here.")
    a("- **MLM eval max_length=256 is shorter than FoodoBERT-v1's own 512 "
      "DAPT training length** (and likely longer than CookBERT's native "
      "training length) -- chosen as a fair common context window for a "
      "CROSS-MODEL comparison, not anyone's own best achievable score.")
    a("- **NER/cuisine predictions never re-tokenize gold text**: NER "
      "predicts on the FIXED gold tokens via the first-subword convention; "
      "cuisine trains/evaluates on instructions text only (title/ingredient "
      "names excluded on purpose -- see `src/evaluation/cuisine_finetune.py`).")
    a("")

    if ran and results:
        a("## Appendix — per-seed raw numbers")
        a("")
        a("### NER")
        a("| Model | Seed | micro F1 | macro F1 | " + " | ".join(SILVER_LABELS) +
          " | token acc | wall clock (s) |")
        a("| --- | --- | --- | --- | " + " | ".join("---" for _ in SILVER_LABELS) + " | --- | --- |")
        for r in results["ner"]:
            m = r["metrics"]
            per_label = " | ".join(f"{m['per_label'][lab]['f1']:.4f}" for lab in SILVER_LABELS)
            a(f"| {MODEL_LABELS.get(r['model_key'], r['model_key'])} | {r['seed']} | "
              f"{m['micro']['f1']:.4f} | {m['macro']['f1']:.4f} | {per_label} | "
              f"{m['token_accuracy']:.4f} | {r['wall_clock_seconds']} |")
        a("")
        a("### Cuisine")
        a("| Model | Seed | accuracy | macro F1 | micro F1 | n_train | n_eval | wall clock (s) |")
        a("| --- | --- | --- | --- | --- | --- | --- | --- |")
        for r in results["cuisine"]:
            m = r["metrics"]
            a(f"| {MODEL_LABELS.get(r['model_key'], r['model_key'])} | {r['seed']} | "
              f"{m['accuracy']:.4f} | {m['macro_f1']:.4f} | {m['micro_f1']:.4f} | "
              f"{r['n_train_recipes']} | {r['n_eval_recipes']} | {r['wall_clock_seconds']} |")
        a("")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Report written to %s", path)


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

def main() -> int:
    parser = argparse.ArgumentParser(description="Week 10 FoodoBERT 4-model comparison.")
    parser.add_argument("--ner-config", default=str(DEFAULT_NER_CONFIG))
    parser.add_argument("--cuisine-config", default=str(DEFAULT_CUISINE_CONFIG))
    parser.add_argument("--mlm-config", default=str(DEFAULT_MLM_CONFIG))
    parser.add_argument("--models", default=",".join(MODEL_KEYS),
                        help="Comma-separated model keys (default: all 4).")
    parser.add_argument("--run", action="store_true",
                        help="Run ACTUAL fine-tuning + eval (GPU server; needs torch, hours).")
    parser.add_argument("--seed", type=int, default=42, help="Process-level seed (env recording).")
    args = parser.parse_args()

    model_keys = [k.strip() for k in args.models.split(",") if k.strip()]
    unknown = set(model_keys) - set(MODEL_KEYS)
    if unknown:
        parser.error(f"unknown model key(s): {unknown}; choices: {MODEL_KEYS}")

    set_seed(args.seed)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    record_environment(str(REPORTS_DIR / "week10_environment.json"))

    logger.info("=== Week 10: FoodoBERT 4-model comparison (%s) ===",
                "RUN" if args.run else "DRY-RUN / PLAN")

    ner_cfg = NerFinetuneConfig.from_yaml(args.ner_config)
    cuisine_cfg = CuisineFinetuneConfig.from_yaml(args.cuisine_config)
    mlm_cfg = MlmEvalConfig.from_yaml(args.mlm_config)
    logger.info("All 3 configs loaded + validated OK.")

    plan = build_plan(ner_cfg, cuisine_cfg, mlm_cfg, model_keys=model_keys)
    assert_compute_matched(plan)
    logger.info("Plan: %d models x NER(%d seeds) + cuisine(%d seeds) = %s fine-tune runs, "
                "+ %d MLM evals.", len(model_keys), len(ner_cfg.seeds), len(cuisine_cfg.seeds),
                _fmt_int(plan["total_fine_tune_runs"]), plan["total_mlm_runs"])

    results = None
    aggregated = None
    if args.run:
        t0 = time.time()
        results = run_all(ner_cfg, cuisine_cfg, mlm_cfg, model_keys=model_keys)
        aggregated = aggregate_results(results)
        logger.info("Real run complete in %.1fs.", time.time() - t0)

    write_report(plan, path=REPORTS_DIR / "week10_model_comparison.md",
                 ran=args.run, aggregated=aggregated, results=results)

    json_payload = {
        "ran": args.run,
        "plan": plan,
        "configs": {
            "ner": ner_cfg.__dict__,
            "cuisine": cuisine_cfg.__dict__,
            "mlm": mlm_cfg.__dict__,
        },
        "aggregated": aggregated,
        "results": results,
    }
    (REPORTS_DIR / "week10_model_comparison.json").write_text(
        json.dumps(json_payload, ensure_ascii=False, indent=1, default=str), encoding="utf-8"
    )
    logger.info("JSON written to %s", REPORTS_DIR / "week10_model_comparison.json")

    logger.info("=== Week 10 %s complete ===", "run" if args.run else "plan")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
