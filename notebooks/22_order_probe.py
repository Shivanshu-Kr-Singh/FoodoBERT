"""Week 9 order probe runner. --run [--models a,b] [--n N]; compares to --baseline.
Writes reports/week9_order_probe/<model>.json and reports/week9_order_probe_compare.json."""
import argparse
import json
import logging
import sys
import time
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))
from src.evaluation.order_probe import compare_models, load_sample, run_order_probe  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                    datefmt="%H:%M:%S")
logger = logging.getLogger("week9.order_probe.runner")
OUT = project_root / "reports" / "week9_order_probe"
SAMPLE = project_root / "reports" / "week9_order_probe_sample.json"
RECIPES = project_root / "data" / "processed" / "recipes_clean.jsonl.gz"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="foodobert_v1")
    ap.add_argument("--n", type=int, default=0, help="use only the first N recipes (smoke)")
    ap.add_argument("--no-mlm", action="store_true")
    ap.add_argument("--baseline", default="foodobert_p1_contrastive",
                    help="compare every other finished model to this one")
    ap.add_argument("--compare-only", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    models = [m for m in args.models.split(",") if m]
    recs = load_sample(SAMPLE, RECIPES)
    if args.n:
        recs = recs[:args.n]
    if not args.compare_only:
        for m in models:
            t0 = time.time()
            r = run_order_probe(m, recs, mlm=not args.no_mlm)
            (OUT / f"{m}.json").write_text(json.dumps(r))
            z = r.get("zeroshot_mlm", {})
            logger.info("%s: ing 1-cos=%.5f step 1-cos=%.5f | norm drift ing/step/adj=%.3f/%.3f/%.3f | "
                        "MLM step acc=%s | %.0fs", m, r["full_ing"]["mean_1_minus_cos"],
                        r["full_step"]["mean_1_minus_cos"], r["full_ing"]["median_norm_drift"],
                        r["full_step"]["median_norm_drift"], r["full_adj"]["median_norm_drift"],
                        z.get("step", {}).get("acc"), time.time() - t0)
    base_path = OUT / f"{args.baseline}.json"
    cmp = {}
    if base_path.exists():
        base = json.loads(base_path.read_text())
        for f in sorted(OUT.glob("*.json")):
            if f.stem == args.baseline:
                continue
            other = json.loads(f.read_text())
            if other["n"] == base["n"]:
                cmp[f.stem] = compare_models(other, base)
    (project_root / "reports" / "week9_order_probe_compare.json").write_text(json.dumps(cmp, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
