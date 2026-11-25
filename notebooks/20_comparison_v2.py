"""Phase 3 — assemble comparison v2 from the Phase-1 and Phase-3 artifacts.

Pure aggregation (no model runs). Re-run after each new Phase-3 result lands.
    python notebooks/20_comparison_v2.py
Output: reports/comparison_v2.md
"""
import argparse
import json
import logging
import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.evaluation.comparison_v2 import build_report_v2, load_sources_v2

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reports-dir", default=str(project_root / "reports"))
    ap.add_argument("--experiments-dir", default=str(project_root / "experiments"))
    ap.add_argument("--out", default=str(project_root / "reports" / "comparison_v2.md"))
    ap.add_argument("--n-resamples", type=int, default=1000)
    a = ap.parse_args()
    src = load_sources_v2(a.reports_dir)
    gp = Path(a.reports_dir) / "phase3_grounding_probe.json"
    grounding = json.loads(gp.read_text()) if gp.exists() else None
    md = build_report_v2(src, grounding=grounding, experiments_dir=a.experiments_dir,
                         n_resamples=a.n_resamples)
    Path(a.out).write_text(md, encoding="utf-8")
    logging.info("wrote %s", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
