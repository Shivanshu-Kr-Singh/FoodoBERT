"""
Phase 3 / P0 — pretraining hygiene continuation (+ matched plain-MLM control).
==============================================================================

P0 is the first of the three Phase-3 training changes and the prerequisite for
the other two. It continues FoodoBERT-v1 for a short, fixed step budget with the
three hygiene fixes the research report (§3.6, P0) identified, and trains a
MATCHED plain-MLM control for the same budget so any gain is attributable to the
hygiene, not the extra training:

  arm        config                         vs Week-8 defaults
  ---------  -----------------------------  --------------------------------------
  hygiene    configs/phase3_p0_hygiene.yaml dynamic padding + 80/10/10 masking +
                                            continue-from-v1
  control    configs/phase3_p0_control.yaml Week-8-style (pad-to-512, 100% [MASK],
                                            whole-word) + continue-from-v1

Both arms are compute-matched (same 25k steps, data, effective batch, lr,
warmup, seed — only the three hygiene knobs differ), which
``check_compute_matched`` asserts before any GPU time is spent. The control is
ALSO the shared plain-MLM baseline the brief requires for the later P1/P2 arms.

Modes:
  * dry-run (default, Mac, no torch) — validate both configs, assert they are
    compute-matched, print the plan + ETA, write the planned metadata.
  * --run (GPU) — train both arms (or one via --arm), each with a small-subset
    validation (--max-val-docs), writing models/foodobert_p0_{hygiene,control}/.
  * --smoke (with --run) — tiny CPU end-to-end (few steps, few docs) to prove
    both the dynamic-padding/80-10-10 path and the control path run.

Run:
    python notebooks/16_phase3_p0.py                       # dry-run plan (both arms)
    python notebooks/16_phase3_p0.py --run --arm hygiene    # GPU: hygiene arm
    python notebooks/16_phase3_p0.py --run                  # GPU: both arms
    python notebooks/16_phase3_p0.py --run --smoke          # Mac CPU sanity

Outputs:
    models/foodobert_p0_hygiene/  models/foodobert_p0_control/  (from --run)
    reports/phase3_p0.md / .json
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.training.config import DaptConfig
from src.training.pretrain import check_compute_matched, plan_dapt
from src.utils.reproducibility import record_environment, set_seed

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("phase3.p0")

REPORTS_DIR = project_root / "reports"
HYGIENE_CONFIG = project_root / "configs" / "phase3_p0_hygiene.yaml"
CONTROL_CONFIG = project_root / "configs" / "phase3_p0_control.yaml"


def _hygiene_summary(cfg: DaptConfig) -> dict:
    return {
        "init_from": cfg.model.init_from,
        "dynamic_padding": cfg.data.dynamic_padding,
        "whole_word_masking": cfg.mlm.whole_word_masking,
        "mask_replace_prob": cfg.mlm.mask_replace_prob,
        "random_replace_prob": cfg.mlm.random_replace_prob,
        "max_steps": cfg.training.max_steps,
    }


def write_report(*, path: Path, ran: bool, smoke: bool, hygiene: DaptConfig,
                 control: DaptConfig, matched: dict, plans: dict, results: dict | None) -> None:
    a: list[str] = []
    w = a.append
    w("# Phase 3 / P0 — pretraining hygiene continuation (+ matched control)")
    w("")
    if smoke:
        w("> **SMOKE TEST — tiny budget, numbers meaningless.** Proves both the "
          "hygiene (dynamic-pad + 80/10/10) and control training paths run.")
        w("")
    elif not ran:
        w("> **PLAN ONLY — NOT YET TRAINED.** Dry-run validated both configs and "
          "the compute-matched guarantee; train on the GPU with `--run`.")
        w("")
    w("Two compute-matched arms continued from FoodoBERT-v1:")
    w("")
    w("| | hygiene arm | plain-MLM control |")
    w("| --- | --- | --- |")
    hs, cs = _hygiene_summary(hygiene), _hygiene_summary(control)
    for k in ("init_from", "dynamic_padding", "whole_word_masking",
              "mask_replace_prob", "random_replace_prob", "max_steps"):
        w(f"| {k} | {hs[k]} | {cs[k]} |")
    w("")
    w(f"**Compute-matched:** {matched['compute_matched']} "
      f"(same step budget {plans['hygiene']['total_steps']}, effective batch "
      f"{plans['hygiene']['effective_batch_size']}, lr {hygiene.training.learning_rate}, "
      f"warmup {plans['hygiene']['warmup_steps']}, seed {hygiene.seed}).")
    w("")
    w("The three hygiene fixes (vs Week 8): (1) continue from FoodoBERT-v1, not "
      "bert-base; (2) dynamic batch padding instead of pad-to-512 (~3x less "
      "compute); (3) proper 80/10/10 masking instead of 100% [MASK] (Week 8's "
      "whole_word_mask=true forces 100% [MASK] in Transformers 5.x).")
    w("")
    w("## Plan / ETA")
    w("")
    w("| arm | total steps | warmup | total tokens | ETA (shared GPU) |")
    w("| --- | --- | --- | --- | --- |")
    for name in ("hygiene", "control"):
        p = plans[name]
        w(f"| {name} | {p['total_steps']} | {p['warmup_steps']} | "
          f"{p['total_tokens']:,} | {p['eta_hours_gpu_shared']} h |")
    w("")
    if ran and results:
        w("## Results")
        w("")
        w("| arm | final eval_loss | perplexity | MLM accuracy | wall (s) | peak GPU (MB) |")
        w("| --- | --- | --- | --- | --- | --- |")
        for name in ("hygiene", "control"):
            r = results.get(name)
            if not r:
                w(f"| {name} | — | — | — | — | — |")
                continue
            w(f"| {name} | {r.get('final_eval_loss')} | {r.get('final_perplexity')} | "
              f"{r.get('final_mlm_accuracy')} | {r.get('wall_clock_seconds')} | "
              f"{r.get('peak_gpu_memory_allocated_mb')} |")
        w("")
        w("**These eval losses are NOT comparable across the two arms.** Each "
          "arm's in-training eval uses its OWN masking collator: the control is "
          "scored under 100% [MASK] (the scheme v1 was trained on), the hygiene "
          "arm under 80/10/10, where 10% of scored positions are random-replaced "
          "tokens that a 100%-[MASK]-trained model initially tends to copy. A "
          "higher hygiene eval_loss here is expected and is not a regression.")
        w("")
        w("The fair comparison uses a COMMON protocol for every model: the "
          "Phase-1 MLM eval (`src/evaluation/mlm_eval.py`, one fixed collator and "
          "mask seed) plus the downstream suite (NER, few-shot gold NER, FoodBase, "
          "retrieval, step-order, cuisine) in comparison v2. The hygiene arm's own "
          "claim is matched-step quality at ~3x less compute per step.")
        w("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(a), encoding="utf-8")
    logger.info("Report written to %s", path)


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 3 / P0 — hygiene + control.")
    parser.add_argument("--hygiene-config", default=str(HYGIENE_CONFIG))
    parser.add_argument("--control-config", default=str(CONTROL_CONFIG))
    parser.add_argument("--arm", choices=["both", "hygiene", "control"], default="both")
    parser.add_argument("--run", action="store_true", help="Train (GPU; needs torch).")
    parser.add_argument("--smoke", action="store_true", help="Tiny CPU end-to-end (with --run).")
    parser.add_argument("--max-val-docs", type=int, default=2000,
                        help="Validate on a small subset (the brief's requirement).")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    record_environment(str(REPORTS_DIR / "phase3_p0_environment.json"))

    hygiene = DaptConfig.from_yaml(args.hygiene_config)
    control = DaptConfig.from_yaml(args.control_config)
    matched = check_compute_matched(hygiene, control)
    logger.info("Compute-matched: %s", matched["compute_matched"])
    if not matched["compute_matched"]:
        for k, v in matched["fields"].items():
            if not v["match"]:
                logger.error("  MISMATCH %s: hygiene=%s control=%s", k, v["arm_a"], v["arm_b"])
        logger.error("Arms are NOT compute-matched — refusing to proceed.")
        return 1

    plans = {"hygiene": plan_dapt(hygiene), "control": plan_dapt(control)}
    logger.info("Plan: %d steps/arm, ETA ~%.1f h/arm (shared GPU).",
                plans["hygiene"]["total_steps"], plans["hygiene"]["eta_hours_gpu_shared"])

    results = None
    if args.run:
        try:
            import torch  # noqa: F401
        except ImportError:
            logger.error("torch not installed — cannot --run here.")
            return 1
        from src.training.pretrain import run_dapt

        arms = {"hygiene": hygiene, "control": control}
        if args.arm != "both":
            arms = {args.arm: arms[args.arm]}

        if args.smoke:
            # Mac-sized smoke ONLY (the real configs are untouched): the 8 GB
            # Mac swap-thrashed on a full-size BERT MLM step (512 tokens, 4
            # forked dataloader workers, bf16 on MPS). Shrink everything that
            # drives memory; the code paths exercised (continue-from-v1,
            # dynamic padding, 80/10/10 vs WWM collators) are the same.
            for cfg in arms.values():
                cfg.training.max_steps = 4
                cfg.training.save_steps = 4
                cfg.training.eval_steps = 4
                cfg.training.warmup_ratio = 0.0
                cfg.training.per_device_train_batch_size = 2
                cfg.training.per_device_eval_batch_size = 2
                cfg.training.gradient_accumulation_steps = 1
                cfg.training.dataloader_num_workers = 0
                cfg.training.bf16 = False
                cfg.data.max_length = 128
                cfg.training.output_dir = str(
                    Path(cfg.training.output_dir).parent / "smoke" / Path(cfg.training.output_dir).name)

        results = {}
        for name, cfg in arms.items():
            logger.info("=== training P0 %s arm (%s) ===", name, cfg.name)
            t0 = time.time()
            results[name] = run_dapt(
                cfg,
                max_train_docs=200 if args.smoke else None,
                max_val_docs=100 if args.smoke else args.max_val_docs,
            )
            logger.info("%s arm done in %.1fs. eval_loss=%s", name,
                        time.time() - t0, results[name].get("final_eval_loss"))

    report_name = "phase3_p0_smoke" if args.smoke else "phase3_p0"
    write_report(path=REPORTS_DIR / f"{report_name}.md", ran=args.run, smoke=args.smoke,
                 hygiene=hygiene, control=control, matched=matched, plans=plans, results=results)
    (REPORTS_DIR / f"{report_name}.json").write_text(
        json.dumps({
            "ran": args.run, "smoke": args.smoke, "compute_matched": matched,
            "plans": plans, "results": results,
            "hygiene_config": hygiene.to_dict(), "control_config": control.to_dict(),
        }, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    logger.info("JSON written to %s", REPORTS_DIR / f"{report_name}.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
