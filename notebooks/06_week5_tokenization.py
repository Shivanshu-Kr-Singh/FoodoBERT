"""
Week 5 — Culinary Vocabulary and Tokenizer Analysis (FULL CORPUS artifacts).
============================================================================

Quantifies how badly ``bert-base-uncased`` fragments culinary language, builds
the categorized RecipeNLG culinary vocabulary (the frozen entity type schema),
and optionally runs the vocabulary-expansion experiment.

Everything is computed over the full-corpus Week-3 vocabularies (87,296
ingredient names + 85 cooking processes, each carrying exact corpus/recipe
frequencies over all 2,231,142 recipes), so the fragmentation numbers are
reported both unweighted (per distinct term) and frequency-weighted (per
corpus occurrence — what the model actually sees).

Steps:
  1. PROBE SET — tokenize the curated culinary terms from the plan.
  2. SCALE — fragmentation over the whole culinary vocabulary + English baseline.
  3. VOCABULARY — assemble + categorize into INGREDIENT/PROCESS/STATE/UTENSIL/
     CUISINE/FOOD_TERM.
  4. EXPANSION (optional) — select high-value terms, write mean-subword-init
     manifest for the Week-14 ablation.
  5. REPORT — reports/week5_tokenization_study.md + machine-readable stats.

Run:
    python notebooks/06_week5_tokenization.py                 # full analysis
    python notebooks/06_week5_tokenization.py --top-n 5000    # scale subset
    python notebooks/06_week5_tokenization.py --expand        # + expansion experiment
    python notebooks/06_week5_tokenization.py --expand --expand-k 3000

Outputs:
    tokenizer/culinary_vocab/culinary_vocabulary.{csv,json}
    tokenizer/culinary_vocab/expanded/added_tokens.json         (with --expand)
    tokenizer/culinary_vocab/expanded/expansion_summary.json    (with --expand)
    data/processed/week5_tokenization_stats.json
    reports/week5_tokenization_stats.json
    reports/week5_tokenization_study.md
    reports/week5_environment.json
"""

import argparse
import json
import logging
import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.tokenization.analysis import run_tokenization_study
from src.utils.reproducibility import record_environment, set_seed

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("week5")

REPORTS_DIR = project_root / "reports"
PROCESSED_DIR = project_root / "data" / "processed"
VOCAB_DIR = project_root / "tokenizer" / "culinary_vocab"


def _fmt_int(n) -> str:
    try:
        return f"{int(n):,}"
    except (TypeError, ValueError):
        return str(n)


def write_report(stats: dict, path: Path) -> None:
    """Render the Week-5 Markdown study report."""
    lines: list[str] = []
    a = lines.append

    probe = stats["probe_set"]
    eng = stats["english_baseline"]
    overall = stats["fragmentation_overall"]
    cat = stats["category_summary"]

    a("# Culinary Vocabulary and Tokenizer Analysis")
    a("")
    a("**Week 5 — FoodoBERT**")
    a("")
    a(f"Tokenizer analyzed: `{stats['tokenizer']}`. All frequencies are exact "
      f"full-corpus counts over 2,231,142 recipes (from the Week-3 "
      f"vocabularies).")
    a("")
    a("> **GATE.** Entity type schema frozen — the six-label NER set "
      "(`INGREDIENT, PROCESS, STATE, UTENSIL, CUISINE, FOOD_TERM`) is fixed "
      "and consumed unchanged by Week 6 annotation and Week 9 masking. See "
      "`ontology/concept_inventory_v0.md`.")
    a("")

    # 1. Headline
    a("## 1. Headline: BERT fragments culinary language")
    a("")
    a("| Term set | Avg pieces/term | Frequency-weighted avg | % single-token |")
    a("| --- | ---: | ---: | ---: |")
    a(f"| Curated culinary probe set | {probe['avg_fragmentation']} | — | "
      f"{probe['pct_in_vocab']}% |")
    a(f"| English baseline | {eng['avg_fragmentation']} | — | "
      f"{eng['pct_in_vocab']}% |")
    wavg = overall.get("weighted_avg_fragmentation")
    a(f"| Full culinary vocabulary | {overall['avg_fragmentation']} | "
      f"{wavg if wavg is not None else '—'} | {overall['pct_in_vocab']}% |")
    a("")
    a("The probe set and the full culinary vocabulary fragment far more than "
      "common English, which is the core motivation for domain-adaptive "
      "pretraining (and for the optional vocabulary expansion).")
    a("")

    # 2. Probe set detail
    a("## 2. Curated probe set")
    a("")
    a("| Term | Pieces | WordPiece split |")
    a("| --- | ---: | --- |")
    for t in stats["probe_terms"]:
        a(f"| {t['term']} | {t['n_pieces']} | `{t['pieces']}` |")
    a("")

    # 3. Fragmentation at scale
    a("## 3. Fragmentation at scale")
    a("")
    a(f"- Terms analyzed: **{_fmt_int(overall['n_terms'])}**")
    a(f"- Unweighted average fragmentation: **{overall['avg_fragmentation']}** "
      f"pieces/term")
    if wavg is not None:
        a(f"- Frequency-weighted average: **{wavg}** pieces per corpus "
          f"occurrence (what the model actually sees)")
    a(f"- Single-token (in-vocabulary) terms: **{overall['pct_in_vocab']}%**")
    a(f"- Badly fragmented (>4 pieces): **{overall['pct_fragmented_gt4']}%**")
    a("")
    a("**Fragmentation histogram (distinct terms):**")
    a("")
    a("| Pieces | # terms |")
    a("| ---: | ---: |")
    for k, v in sorted(overall["histogram"].items(), key=lambda kv: int(kv[0])):
        a(f"| {k} | {_fmt_int(v)} |")
    a("")
    a("**Worst-fragmented terms (top 15):**")
    a("")
    a("| Term | Pieces | Corpus count | Category |")
    a("| --- | ---: | ---: | --- |")
    for r in overall["worst"][:15]:
        a(f"| {r['term']} | {r['n_pieces']} | {_fmt_int(r['corpus_count'])} | "
          f"{r['category']} |")
    a("")

    # 4. Vocabulary + schema
    a("## 4. Categorized culinary vocabulary (entity type schema)")
    a("")
    a("| Category | # terms | Corpus occurrences |")
    a("| --- | ---: | ---: |")
    nbc = cat["n_terms_by_category"]
    obc = cat["corpus_occurrences_by_category"]
    for c in nbc:
        a(f"| {c} | {_fmt_int(nbc[c])} | {_fmt_int(obc.get(c, 0))} |")
    a(f"| **Total** | **{_fmt_int(cat['total_terms'])}** | |")
    a("")

    # Per-category fragmentation
    pcf = stats.get("fragmentation_by_category", {})
    if pcf:
        a("**Average fragmentation by category:**")
        a("")
        a("| Category | Avg pieces | Freq-weighted | % single-token |")
        a("| --- | ---: | ---: | ---: |")
        for c, rep in pcf.items():
            w = rep.get("weighted_avg_fragmentation")
            a(f"| {c} | {rep['avg_fragmentation']} | "
              f"{w if w is not None else '—'} | {rep['pct_in_vocab']}% |")
        a("")

    # 5. Expansion
    if "expansion" in stats:
        exp = stats["expansion"]
        a("## 5. Vocabulary-expansion experiment (optional, Week-14 ablation)")
        a("")
        a("Candidate tokens were ranked by **value score = corpus_count × "
          "(pieces − 1)** — the number of subword tokens eliminated corpus-wide "
          "if the term becomes a single token. Each added token will be "
          "initialized as the **mean of its subword-piece embeddings** "
          "(model-side, at pretraining).")
        a("")
        a(f"- Tokens proposed: **{_fmt_int(exp['n_added_tokens'])}**")
        a(f"- Total subword tokens saved corpus-wide: "
          f"**{_fmt_int(exp['total_tokens_saved'])}**")
        a(f"- Average pieces of added tokens: {exp['avg_pieces_of_added']}")
        a(f"- By category: {exp.get('by_category', {})}")
        a("")
        a("This is an **experiment**, not an assumed improvement; whether it "
          "helps is decided empirically in Week 14.")
        a("")

    # 6. Outputs
    a("## 6. Deliverables")
    a("")
    a("- `tokenizer/culinary_vocab/culinary_vocabulary.{csv,json}` — categorized vocabulary")
    a("- `ontology/concept_inventory_v0.md` — frozen entity type schema + classes/properties")
    a("- `ontology/competency_questions.md` — 37 competency questions")
    a("- `reports/week5_tokenization_study.md` — this report")
    for name, p in stats.get("outputs", {}).items():
        a(f"- `{name}`: `{p}`")
    a("")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Report written to %s", path)


def main() -> int:
    parser = argparse.ArgumentParser(description="Week 5 tokenizer analysis.")
    parser.add_argument("--tokenizer", default="bert-base-uncased")
    parser.add_argument("--top-n", type=int, default=None,
                        help="Analyze only the top-N most frequent terms "
                             "(coverage-weighted). Default: all.")
    parser.add_argument("--expand", action="store_true",
                        help="Run the optional vocabulary-expansion experiment.")
    parser.add_argument("--expand-k", type=int, default=2000)
    parser.add_argument("--expand-min-pieces", type=int, default=2)
    parser.add_argument("--expand-min-count", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    record_environment(str(REPORTS_DIR / "week5_environment.json"))

    logger.info("=== Week 5: Culinary Vocabulary and Tokenizer Analysis ===")
    stats = run_tokenization_study(
        processed_dir=PROCESSED_DIR,
        vocab_dir=VOCAB_DIR,
        tokenizer_name=args.tokenizer,
        analyze_top_n=args.top_n,
        expand=args.expand,
        expand_k=args.expand_k,
        expand_min_pieces=args.expand_min_pieces,
        expand_min_count=args.expand_min_count,
    )

    # Dual stats JSON (data/processed + reports), mirroring Week 4.
    (PROCESSED_DIR / "week5_tokenization_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    (REPORTS_DIR / "week5_tokenization_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8"
    )

    write_report(stats, REPORTS_DIR / "week5_tokenization_study.md")

    logger.info("=== Week 5 complete ===")
    logger.info("Probe set avg fragmentation: %s | English baseline: %s",
                stats["probe_set"]["avg_fragmentation"],
                stats["english_baseline"]["avg_fragmentation"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
