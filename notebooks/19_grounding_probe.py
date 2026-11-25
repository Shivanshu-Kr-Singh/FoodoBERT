"""Phase 3 / P2 evidence — frozen-encoder grounding + replaced-ingredient probe.

Same task, same held-out TEST recipes, same fresh logistic head for every model
(src/evaluation/grounding_probe.py). Output: reports/<tag>.json / .md
"""
import argparse
import json
import logging
import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.evaluation.comparison_v2 import CONTRASTS
from src.evaluation.grounding_probe import build_examples, run_grounding_probe, sample_test_records
from src.evaluation.model_registry import ALL_MODEL_SPECS

logging.basicConfig(level=logging.INFO, datefmt="%H:%M:%S",
                    format="%(asctime)s %(levelname)s %(name)s: %(message)s")
LABELS = {s.key: s.label for s in ALL_MODEL_SPECS}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True)
    ap.add_argument("--n-recipes", type=int, default=6000)
    ap.add_argument("--n-resamples", type=int, default=500)
    ap.add_argument("--max-scan", type=int, default=None)
    ap.add_argument("--tag", default="phase3_grounding_probe")
    a = ap.parse_args()
    keys = [m.strip() for m in a.models.split(",") if m.strip()]
    recs = sample_test_records(a.n_recipes, max_scan=a.max_scan)
    ex = build_examples(recs)
    res = run_grounding_probe(keys, ex, n_resamples=a.n_resamples,
                              pairs=[(x, y) for x, y, _ in CONTRASTS])
    out = project_root / "reports"
    (out / f"{a.tag}.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    lines = ["# Phase 3 / P2 — frozen-encoder grounding + replaced-ingredient probe", "",
             f"{res['n_ground']} grounding / {res['n_swap']} swap examples from held-out test "
             "recipes; fresh logistic head per model on a recipe-disjoint split; ROC-AUC with "
             "95% bootstrap CI.", "",
             "| Model | grounding AUC [95% CI] | swap-detection AUC [95% CI] |", "| --- | --- | --- |"]
    for k in keys:
        g, s = res["per_model"][k]["ground"], res["per_model"][k]["swap"]
        lines.append(f"| {LABELS.get(k, k)} | {g['point']:.4f} [{g['ci_low']:.4f}, {g['ci_high']:.4f}] | "
                     f"{s['point']:.4f} [{s['ci_low']:.4f}, {s['ci_high']:.4f}] |")
    (out / f"{a.tag}.md").write_text("\n".join(lines), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
