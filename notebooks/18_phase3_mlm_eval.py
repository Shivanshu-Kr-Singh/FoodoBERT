"""
Phase 3 — MLM perplexity / accuracy for the Phase-3 checkpoints.
================================================================

Runs the Week-10 MLM eval (``src.evaluation.mlm_eval``) on the Phase-3
checkpoints with the SAME config the original four models used (same 2,000 val
documents, same 256-token window, same mask seed 42, same collator), so the new
rows are directly comparable to ``week10_model_comparison.json``'s four.

Caveat carried into the report: this protocol scores STRUCTURED text
(``[RECIPE] ... [INGREDIENT] ...``) under whole-word 100%-[MASK] masking — the
scheme FoodoBERT-v1 was trained on. Models trained on plain text with 80/10/10
masking (P0 hygiene, the P1 arms) are off-distribution for it, so a small
degradation here is expected and says nothing about their quality on their own
format. It is reported because it is the one protocol shared with the original
four models.

Run:
    python notebooks/18_phase3_mlm_eval.py                 # all six Phase-3 models
    python notebooks/18_phase3_mlm_eval.py --models a,b

Output: reports/phase3_mlm.json
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.evaluation.mlm_eval import MlmEvalConfig, run_mlm_eval
from src.evaluation.model_registry import PHASE3_MODEL_SPECS

logging.basicConfig(level=logging.INFO, datefmt="%H:%M:%S",
                    format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("phase3.mlm")

REPORTS_DIR = project_root / "reports"
CONFIG = project_root / "configs" / "week10_mlm_eval.yaml"


def main() -> int:
    ap = argparse.ArgumentParser(description="Phase-3 MLM eval.")
    ap.add_argument("--models", default=",".join(s.key for s in PHASE3_MODEL_SPECS))
    ap.add_argument("--max-eval-docs", type=int, default=None)
    ap.add_argument("--tag", default="phase3_mlm")
    args = ap.parse_args()

    cfg = MlmEvalConfig.from_yaml(CONFIG)
    results = []
    for mk in [m.strip() for m in args.models.split(",") if m.strip()]:
        logger.info("=== MLM eval: %s ===", mk)
        t0 = time.time()
        results.append(run_mlm_eval(mk, cfg, max_eval_docs=args.max_eval_docs))
        logger.info("%s: ppl=%s acc=%s (%.0fs)", mk, results[-1]["perplexity"],
                    results[-1]["top1_accuracy"], time.time() - t0)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / f"{args.tag}.json").write_text(
        json.dumps({"config": cfg.__dict__, "results": results}, indent=1, default=str),
        encoding="utf-8")
    logger.info("Wrote %s", REPORTS_DIR / f"{args.tag}.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
