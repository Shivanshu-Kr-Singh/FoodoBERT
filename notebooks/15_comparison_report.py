"""
Phase 2 — assemble the statistical comparison report ("comparison v1").
========================================================================

Reads the Phase-1 evaluation JSONs under ``reports/`` and assembles ONE
markdown comparison of the four models across NER micro/per-entity F1,
few-shot NER curves, FoodBase F1, retrieval, step-order, MLM, and cuisine —
each with mean±std and 95% paired-bootstrap CIs where available.

Pure aggregation: no torch, no model, no recomputation. Runs in milliseconds
and NEVER crashes on a missing source — a Phase-1 run that has not happened
yet renders as `pending`, so this is useful the moment the first GPU run lands
and complete once they all do. Re-run it after each GPU run to refresh.

Run:
    python notebooks/15_comparison_report.py                      # read reports/, write v1
    python notebooks/15_comparison_report.py --reports-dir /path   # custom source dir
    python notebooks/15_comparison_report.py --out reports/comparison_v1.md

Output:
    reports/comparison_v1.md
"""

import argparse
import logging
import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.evaluation.comparison_report import build_report, load_sources

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("phase2.runner")

REPORTS_DIR = project_root / "reports"


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 2 — comparison v1 report.")
    parser.add_argument("--reports-dir", default=str(REPORTS_DIR),
                        help="Where the Phase-1 JSON artifacts live.")
    parser.add_argument("--out", default=str(REPORTS_DIR / "comparison_v1.md"))
    args = parser.parse_args()

    src = load_sources(args.reports_dir)
    n_present = sum(src.present.values())
    logger.info("Loaded %d/%d Phase-1 source runs from %s.",
                n_present, len(src.present), args.reports_dir)
    for name, present in src.present.items():
        logger.info("  %s %s", "✅" if present else "⏳", name)

    report = build_report(src)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report, encoding="utf-8")
    logger.info("Comparison v1 written to %s (%d source runs present).", out, n_present)
    if n_present < len(src.present):
        logger.info("Report is PARTIAL — re-run after the remaining GPU runs finish.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
