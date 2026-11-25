"""
Week 9 — Order-Aware FoodoBERT: four arms trained with contrastive_pretrain.run_p1.
  oa_a1            FoodoBERT-v1 + all four switches + SOP        (the method)
  oa_a2_cookbert   same on CookBERT
  oa_a3_nosalience A1 without salience masking
  oa_a4_salience_mlm  salience MLM + ingredient shuffle only (control: P1 MLM control)
Modes: default = validate + print plan; --dry-run N = N-step run into models/dryrun/;
--run [--arm NAME] = real training.  All arms are asserted matched with the P1 arms.
"""
import argparse
import json
import logging
import sys
import time
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))
from src.training.contrastive_pretrain import ContrastiveConfig, check_arms_matched  # noqa: E402

logging.basicConfig(level=logging.INFO, datefmt="%H:%M:%S",
                    format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("week9.oa")
CFG = project_root / "configs"
ARMS = {
    "a1": "week9_oa_foodobert",
    "a2": "week9_oa_cookbert",
    "a3": "week9_oa_foodobert_nosalience",
    "a4": "week9_salience_mlm",
}
CONTROLS = ["phase3_p1_foodobert_contrastive", "phase3_p1_foodobert_mlm_control",
            "phase3_p1_cookbert_contrastive"]
ORDER = ["a4", "a1", "a2", "a3"]  # cheapest sanity check first


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=list(ARMS) + ["all"], default="all")
    ap.add_argument("--dry-run", type=int, default=0, help="train N steps into models/dryrun/")
    ap.add_argument("--run", action="store_true")
    args = ap.parse_args()

    cfgs = {k: ContrastiveConfig.from_yaml(CFG / f"{v}.yaml") for k, v in ARMS.items()}
    ctrl = [ContrastiveConfig.from_yaml(CFG / f"{c}.yaml") for c in CONTROLS]
    m = check_arms_matched(ctrl + list(cfgs.values()))
    logger.info("Arms matched with P1 controls: %s %s", m["matched"], m["mismatches"] or "")
    if not m["matched"]:
        return 1
    arms = ORDER if args.arm == "all" else [args.arm]
    out = project_root / "reports" / "week9_oa_train.json"
    if not (args.run or args.dry_run):
        for a in arms:
            c = cfgs[a]
            logger.info("%s: init=%s -> %s salience=%s shuffle=%s inv=%s hn=%s sop=%s cw=%s",
                        a, c.init_from, c.output_dir, c.salience_masking, c.ingredient_shuffle,
                        c.ingredient_invariance, c.order_hard_negatives, c.sop_weight,
                        c.contrastive_weight)
        return 0
    from src.training.contrastive_pretrain import run_p1
    results = json.loads(out.read_text()) if (out.exists() and args.run) else {}
    for a in arms:
        c = cfgs[a]
        if args.dry_run:
            c.output_dir = str(Path("models/dryrun") / Path(c.output_dir).name)
            c.eval_every = max(1, args.dry_run // 2)
            c.log_every = max(5, args.dry_run // 20)
        t0 = time.time()
        r = run_p1(c, max_train_records=200_000 if args.dry_run else None,
                   max_steps=args.dry_run or None)
        logger.info("arm %s finished in %.1fs; keys=%s", a, time.time() - t0, sorted(r))
        if args.run:
            results[a] = r
            out.write_text(json.dumps(results, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
