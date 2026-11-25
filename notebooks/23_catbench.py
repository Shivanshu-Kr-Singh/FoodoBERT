"""CaT-Bench step-dependency fine-tune probe. --run --models a,b [--folds 0,1] [--epochs 2]
Writes reports/week9_catbench/<model>.json and reports/week9_catbench_compare.json."""
import argparse
import json
import logging
import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))
from src.evaluation.catbench import compare_catbench, load_catbench, run_catbench  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                    datefmt="%H:%M:%S")
OUT = project_root / "reports" / "week9_catbench"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="foodobert_v1")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--folds", default="", help="comma list of folds (smoke); default all 5")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--max-rows", type=int, default=0)
    ap.add_argument("--baseline", default="foodobert_p1_contrastive")
    ap.add_argument("--data", default=str(project_root / "datasets" / "catbench"))
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = load_catbench(args.data)
    if args.max_rows:
        rows = rows[:args.max_rows]
    print(f"{len(rows)} rows, {len({r['title'] for r in rows})} recipes")
    if args.run:
        folds = [int(x) for x in args.folds.split(",")] if args.folds else None
        for m in args.models.split(","):
            if (OUT / f"{m}.json").exists() and not (folds or args.max_rows):
                print("skip (done)", m)
                continue
            r = run_catbench(m, rows, folds_to_run=folds, epochs=args.epochs)
            tag = "_smoke" if (folds or args.max_rows) else ""
            (OUT / f"{m}{tag}.json").write_text(json.dumps(r))
            print(m, "F1", round(r["macro_f1_before"], 4), "consistency", round(r["consistency"], 4))
    base = OUT / f"{args.baseline}.json"
    cmp = {}
    if base.exists():
        b = json.loads(base.read_text())
        for f in sorted(OUT.glob("*.json")):
            if f != base and not f.stem.endswith("_smoke"):
                try:
                    cmp[f.stem] = compare_catbench(json.loads(f.read_text()), b)
                except ValueError as e:
                    print("skip", f.stem, e)
    (project_root / "reports" / "week9_catbench_compare.json").write_text(json.dumps(cmp, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
