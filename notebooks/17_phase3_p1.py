"""
Phase 3 / P1 — contrastive multi-view continuation, four matched arms.
======================================================================

  arm                      init            objective
  -----------------------  --------------  -----------------------------
  foodobert_contrastive    FoodoBERT-v1    MLM + InfoNCE   (the method)
  foodobert_mlm_control    FoodoBERT-v1    MLM only        (matched plain-MLM control)
  cookbert_contrastive     CookBERT        MLM + InfoNCE   (contrastive baseline)
  bertbase_contrastive     bert-base       MLM + InfoNCE   (contrastive baseline)

All four share one stage (data, data order, step budget, batches, lr schedule,
view lengths, temperature) — asserted before any GPU time. See
src/training/contrastive_pretrain.py for the design.

Modes:
  dry-run (default)        validate the four configs, assert matched, print plan
  --benchmark N            run N steps of one arm (--arm) to measure steps/s
  --run [--arm NAME]       train all arms sequentially (or one)
  --smoke (with --run)     tiny CPU/MPS end-to-end of every arm

Outputs: models/<arm output_dir>/ ; reports/phase3_p1.md / .json
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.training.contrastive_pretrain import ContrastiveConfig, check_arms_matched, plan_p1
from src.utils.reproducibility import record_environment

logging.basicConfig(level=logging.INFO, datefmt="%H:%M:%S",
                    format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("phase3.p1.runner")

REPORTS_DIR = project_root / "reports"
ARMS = ["foodobert_contrastive", "foodobert_mlm_control",
        "cookbert_contrastive", "bertbase_contrastive"]
# Arms run through the same loop but outside the four-way P1 comparison. The P2
# arm is checked against the P1 MLM-only control (its matched control).
EXTRA_ARMS = {"p2_foodobert_grounding": "phase3_p2_foodobert_grounding.yaml"}


def config_path(arm: str) -> Path:
    if arm in EXTRA_ARMS:
        return project_root / "configs" / EXTRA_ARMS[arm]
    return project_root / "configs" / f"phase3_p1_{arm}.yaml"


def _smoke(cfg: ContrastiveConfig) -> ContrastiveConfig:
    """Tiny, memory-light settings for a Mac end-to-end check (configs untouched)."""
    cfg.mlm_batch_size, cfg.mlm_micro_batch = 4, 2
    cfg.contrastive_batch_size, cfg.contrastive_chunk = 8, 4
    cfg.mlm_max_length = 64
    cfg.view_max_length = {"title": 16, "ingredients": 32, "instructions": 48}
    cfg.eval_every, cfg.log_every = 3, 1
    cfg.n_eval_mlm_docs, cfg.n_eval_retrieval = 16, 16
    cfg.grounding_batch_size, cfg.grounding_micro_batch, cfg.grounding_max_length = 8, 4, 96
    cfg.output_dir = str(Path(cfg.output_dir).parent / "smoke" / Path(cfg.output_dir).name)
    return cfg


def write_report(path: Path, *, configs: dict, matched: dict, results: dict | None,
                 smoke: bool) -> None:
    a: list[str] = []
    w = a.append
    w("# Phase 3 / P1 — contrastive multi-view continuation (four matched arms)")
    w("")
    if smoke:
        w("> **SMOKE TEST — tiny budget, numbers meaningless.**")
        w("")
    elif not results:
        w("> **PLAN ONLY — NOT YET TRAINED.**")
        w("")
    ref = next(iter(configs.values()))
    p = plan_p1(ref)
    w(f"Shared stage: {ref.max_steps} steps, warmup {p['warmup_steps']}, MLM "
      f"{ref.mlm_batch_size} docs/step (plain text, 80/10/10, dynamic padding, "
      f"<= {ref.mlm_max_length} tok), contrastive {ref.contrastive_batch_size} recipes/step "
      f"via GradCache (chunk {ref.contrastive_chunk}; {p['in_batch_negatives_per_pair']} "
      f"in-batch negatives per view pair), temperature {ref.temperature}, lr "
      f"{ref.learning_rate}, seed {ref.seed}. **Arms matched:** {matched['matched']}.")
    w("")
    w("| arm | init | contrastive weight |")
    w("| --- | --- | --- |")
    for arm, c in configs.items():
        w(f"| {arm} | {c.init_from} | {c.contrastive_weight} |")
    w("")
    if results:
        w("## Results (monitoring on the VAL split; the comparison-v2 test-split "
          "probes are the claim)")
        w("")
        w("| arm | val MLM loss (fixed masks) | val title->instr MRR | steps/s | wall (h) | peak GPU (MB) |")
        w("| --- | --- | --- | --- | --- | --- |")
        for arm in configs:
            r = results.get(arm)
            if not r:
                w(f"| {arm} | — | — | — | — | — |")
                continue
            f = r.get("final") or {}
            w(f"| {arm} | {f.get('val_mlm_loss')} | {f.get('val_title_to_instr_mrr')} | "
              f"{r['steps_per_second']} | {round(r['wall_clock_seconds'] / 3600, 2)} | "
              f"{r['peak_gpu_memory_allocated_mb']} |")
        w("")
        w("The val MLM loss uses one fixed collator + mask seed for every arm, so "
          "unlike the in-training losses it IS comparable across arms.")
        w("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(a), encoding="utf-8")
    logger.info("Report written to %s", path)


def main() -> int:
    ap = argparse.ArgumentParser(description="Phase 3 / P1 runner.")
    ap.add_argument("--arm", choices=ARMS + list(EXTRA_ARMS) + ["all"], default="all",
                    help="all = the four P1 arms; a P2 arm is selected by name.")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--benchmark", type=int, default=0,
                    help="Run N steps of --arm to measure throughput (no save of results).")
    args = ap.parse_args()

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    configs = {arm: ContrastiveConfig.from_yaml(config_path(arm)) for arm in ARMS}
    matched = check_arms_matched(list(configs.values()))
    logger.info("Arms matched: %s %s", matched["matched"], matched["mismatches"] or "")
    if not matched["matched"]:
        logger.error("Arms are NOT matched — refusing to proceed.")
        return 1
    for name in EXTRA_ARMS:
        extra = ContrastiveConfig.from_yaml(config_path(name))
        m2 = check_arms_matched([configs["foodobert_mlm_control"], extra])
        logger.info("%s matched with the P1 MLM-only control: %s %s", name,
                    m2["matched"], m2["mismatches"] or "")
        if not m2["matched"]:
            logger.error("%s is NOT matched with its control — refusing to proceed.", name)
            return 1
        configs_extra = {name: extra}
        if args.arm == name:
            configs = configs_extra

    if args.benchmark:
        from src.training.contrastive_pretrain import run_p1

        arm = args.arm if args.arm != "all" else "foodobert_contrastive"
        cfg = configs[arm]
        cfg.output_dir = str(Path(cfg.output_dir).parent / "bench" / Path(cfg.output_dir).name)
        cfg.eval_every = 10 ** 9
        cfg.log_every = max(10, args.benchmark // 5)
        r = run_p1(cfg, max_train_records=200_000, max_steps=args.benchmark)
        logger.info("BENCHMARK %s: %.3f steps/s, peak %s MB -> %d steps ~ %.2f h",
                    arm, r["steps_per_second"], r["peak_gpu_memory_allocated_mb"],
                    cfg.max_steps, cfg.max_steps / r["steps_per_second"] / 3600)
        return 0

    results = None
    if args.run:
        record_environment(str(REPORTS_DIR / "phase3_p1_environment.json"))
        from src.training.contrastive_pretrain import run_p1

        arms = list(configs) if args.arm in ("all",) + tuple(EXTRA_ARMS) else [args.arm]
        results = {}
        for arm in arms:
            cfg = _smoke(configs[arm]) if args.smoke else configs[arm]
            t0 = time.time()
            results[arm] = run_p1(cfg, max_train_records=64 if args.smoke else None,
                                  max_steps=6 if args.smoke else None)
            logger.info("arm %s finished in %.1fs", arm, time.time() - t0)

    name = "phase3_p1_smoke" if args.smoke else "phase3_p1"
    write_report(REPORTS_DIR / f"{name}.md", configs=configs, matched=matched,
                 results=results, smoke=args.smoke)
    (REPORTS_DIR / f"{name}.json").write_text(json.dumps(
        {"matched": matched, "results": results,
         "plan": plan_p1(next(iter(configs.values())))}, indent=1, default=str),
        encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
