"""
Week 3 — Data Cleaning, Structuring, and Normalization (FULL CORPUS).
=====================================================================

RecipeNLG Preprocessing and Normalization Pipeline.

Runs the memory-bounded Week-3 preprocessing pipeline over the entire
2,231,142-recipe RecipeNLG corpus. The pipeline:

  1. GATE FIRST — reservoir-samples recipes and measures ingredient-parser
     name accuracy against the dataset's own NER gazetteer. If accuracy is
     below the threshold (default 80%) the run aborts BEFORE the expensive
     full pass, so we never ship a bad parser.
  2. FULL PASS — streams the whole corpus in chunks (one chunk resident at a
     time), normalises text (preserving culinary Unicode), parses ingredients,
     structures instructions, cleans NER, assigns the train/val/test partition
     from splits.csv, and writes gzip-compressed JSONL plus incremental
     ingredient and cooking-process vocabularies.
  3. REPORT — writes a human-readable Markdown report and a machine-readable
     stats JSON.

Every reported number therefore covers all 2,231,142 recipes.

Run:
    python notebooks/04_week3_preprocessing.py                    # full corpus
    python notebooks/04_week3_preprocessing.py --nrows 50000      # quick test
    python notebooks/04_week3_preprocessing.py --gate-only        # gate, no full pass
    python notebooks/04_week3_preprocessing.py --skip-gate        # skip the gate
    python notebooks/04_week3_preprocessing.py --plain            # uncompressed JSONL
    python notebooks/04_week3_preprocessing.py --chunksize 50000

Outputs:
    data/processed/recipes_clean.jsonl.gz          (or .jsonl with --plain)
    data/processed/ingredient_vocabulary.json
    data/processed/cooking_process_vocabulary.json
    data/processed/week3_preprocessing_stats.json
    reports/week3_preprocessing_stats.json
    reports/week3_preprocessing_report.md
"""

import argparse
import json
import logging
import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.data.preprocessing import (
    evaluate_parser_against_ner,
    run_preprocessing,
)
from src.utils.reproducibility import record_environment, set_seed

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("week3")

REPORTS_DIR = project_root / "reports"
PROCESSED_DIR = project_root / "data" / "processed"


def _fmt_int(n) -> str:
    try:
        return f"{int(n):,}"
    except (TypeError, ValueError):
        return str(n)


def write_report(stats: dict, gate: dict | None, report_path: Path) -> None:
    """Render the Markdown report from stats + gate results."""
    lines: list[str] = []
    a = lines.append

    a("# RecipeNLG Preprocessing and Normalization Pipeline")
    a("")
    a("**Week 3 — Data Cleaning, Structuring, and Normalization**")
    a("")
    a(f"Recipes processed: **{_fmt_int(stats.get('n_recipes'))}**")
    a("")

    # --- Parser gate ---
    a("## 1. Ingredient parser quality gate (vs NER)")
    a("")
    if gate:
        verdict = "PASSED ✅" if gate.get("passed") else "FAILED ❌"
        a(f"- Verdict: **{verdict}**")
        a(f"- Accuracy: **{gate.get('accuracy', 0) * 100:.2f}%** "
          f"(threshold {gate.get('threshold', 0) * 100:.0f}%)")
        a(f"- Sample size: {_fmt_int(gate.get('sample_size'))} recipes "
          f"({_fmt_int(gate.get('n_ingredient_lines'))} ingredient lines)")
        a(f"- Matched: {_fmt_int(gate.get('n_matched'))} lines")
        a(f"- Recipes scanned for sampling: {_fmt_int(gate.get('n_scanned'))}")
    else:
        a("- Gate skipped.")
    a("")

    # --- Corpus stats ---
    a("## 2. Corpus preprocessing statistics")
    a("")
    a("| Metric | Value |")
    a("| --- | --- |")
    a(f"| Recipes | {_fmt_int(stats.get('n_recipes'))} |")
    a(f"| Ingredient lines | {_fmt_int(stats.get('n_ingredient_lines'))} |")
    a(f"| Ingredient lines with a name | {_fmt_int(stats.get('n_ingredients_named'))} "
      f"({stats.get('pct_ingredients_named')}%) |")
    a(f"| High-confidence parses | {_fmt_int(stats.get('n_ingredients_high_conf'))} "
      f"({stats.get('pct_ingredients_high_conf')}%) |")
    a(f"| Fraction repairs applied | {_fmt_int(stats.get('n_fraction_repairs'))} |")
    a(f"| Instruction steps (total) | {_fmt_int(stats.get('n_steps_total'))} |")
    a(f"| Recipes with a temperature | {_fmt_int(stats.get('n_recipes_with_temperature'))} |")
    a(f"| Recipes with a time | {_fmt_int(stats.get('n_recipes_with_time'))} |")
    a(f"| NER terms (cleaned, total) | {_fmt_int(stats.get('n_ner_terms'))} |")
    a(f"| Ingredient vocabulary (distinct) | {_fmt_int(stats.get('ingredient_vocab_size'))} |")
    a(f"| Ingredient vocabulary (kept, >= min_count) | {_fmt_int(stats.get('ingredient_vocab_kept'))} |")
    a(f"| Cooking-process vocabulary | {_fmt_int(stats.get('process_vocab_size'))} |")
    a(f"| Throughput | {stats.get('recipes_per_second')} recipes/s |")
    a(f"| Wall time | {stats.get('elapsed_seconds')} s |")
    a("")

    # --- Partition distribution ---
    a("## 3. Partition distribution")
    a("")
    a("| Partition | Recipes |")
    a("| --- | --- |")
    for part, count in sorted(
        (stats.get("partition_counts") or {}).items(),
        key=lambda kv: -kv[1],
    ):
        a(f"| {part} | {_fmt_int(count)} |")
    a("")

    # --- Source distribution ---
    a("## 4. Source distribution")
    a("")
    a("| Source | Recipes |")
    a("| --- | --- |")
    for src, count in sorted(
        (stats.get("source_counts") or {}).items(),
        key=lambda kv: -kv[1],
    ):
        a(f"| {src} | {_fmt_int(count)} |")
    a("")

    # --- Outputs ---
    a("## 5. Outputs")
    a("")
    for name, path in (stats.get("outputs") or {}).items():
        a(f"- `{name}`: `{path}`")
    a("")

    a("## 6. Method notes")
    a("")
    a("- Text normalisation applies HTML unescaping, HTML-tag stripping and "
      "NFKC while **preserving** culinary Unicode (degree signs, vulgar "
      "fractions, accented letters). Casing is preserved for BERT pretraining.")
    a("- Corrupted fractions (e.g. \"1 12 cups\") are repaired on ingredient "
      "lines at high confidence only.")
    a("- Ingredients are parsed into quantity / unit (canonicalised) / size / "
      "state / name / notes with a confidence label.")
    a("- Instructions are split into sentences with cooking-abbreviation "
      "guards; temperatures, times and canonical cooking actions are extracted.")
    a("- Parser quality is gated against the NER gazetteer before the full "
      "pass, so a regression aborts the run early.")
    a("- The whole corpus is streamed in chunks; memory is bounded by the "
      "chunk size plus the vocabulary size, never by the corpus size.")
    a("")

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Report written to %s", report_path)


def main() -> int:
    parser = argparse.ArgumentParser(description="Week 3 preprocessing pipeline.")
    parser.add_argument("--nrows", type=int, default=None,
                        help="Cap rows processed (quick test). Default: full corpus.")
    parser.add_argument("--chunksize", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--plain", action="store_true",
                        help="Write uncompressed JSONL instead of gzip.")
    parser.add_argument("--gate-only", action="store_true",
                        help="Run the parser gate only, then exit.")
    parser.add_argument("--skip-gate", action="store_true",
                        help="Skip the parser gate and go straight to the full pass.")
    parser.add_argument("--gate-sample", type=int, default=1000)
    parser.add_argument("--gate-threshold", type=float, default=0.80)
    parser.add_argument("--gate-max-scan", type=int, default=None,
                        help="Cap recipes scanned for gate sampling (faster, less uniform).")
    parser.add_argument("--min-vocab-count", type=int, default=5)
    args = parser.parse_args()

    set_seed(args.seed)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    record_environment(str(REPORTS_DIR / "week3_environment.json"))

    gate: dict | None = None
    if not args.skip_gate:
        logger.info("=== STEP 1: Ingredient parser quality gate ===")
        gate = evaluate_parser_against_ner(
            sample_size=args.gate_sample,
            seed=args.seed,
            threshold=args.gate_threshold,
            max_scan=args.gate_max_scan,
        )
        logger.info(
            "Gate: accuracy=%.4f (threshold=%.2f) over %d lines -> %s",
            gate["accuracy"], gate["threshold"], gate["n_ingredient_lines"],
            "PASS" if gate["passed"] else "FAIL",
        )
        (REPORTS_DIR / "week3_parser_gate.json").write_text(
            json.dumps(gate, ensure_ascii=False, indent=1), encoding="utf-8"
        )
        if not gate["passed"]:
            logger.error(
                "GATE FAILED: parser accuracy %.2f%% < %.0f%%. Aborting before "
                "the full pass. Fix the parser and re-run.",
                gate["accuracy"] * 100, gate["threshold"] * 100,
            )
            return 1

    if args.gate_only:
        logger.info("--gate-only set; exiting after the gate.")
        return 0

    logger.info("=== STEP 2: Full streaming preprocessing pass ===")
    stats = run_preprocessing(
        out_dir=PROCESSED_DIR,
        chunksize=args.chunksize,
        nrows=args.nrows,
        plain=args.plain,
        seed=args.seed,
        min_vocab_count=args.min_vocab_count,
    )

    # Mirror stats into reports/ for consistency with Week 2.
    (REPORTS_DIR / "week3_preprocessing_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8"
    )

    logger.info("=== STEP 3: Report ===")
    write_report(stats, gate, REPORTS_DIR / "week3_preprocessing_report.md")

    logger.info("Week 3 preprocessing complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
