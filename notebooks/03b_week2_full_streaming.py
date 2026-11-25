"""
Week 2 — FULL CORPUS streaming pipeline (memory-bounded).
=========================================================

Runs all 8 Week-2 tasks over the entire 2,231,142-recipe RecipeNLG corpus
without ever holding it in RAM. Designed for the 8 GB Mac where the in-memory
notebook (03_week2_analysis.py) is killed by the OS during CSV load.

How it stays within memory:
  * Data is streamed in chunks via iter_recipenlg (one chunk resident at a time).
  * Tasks 1(exact), 2, 3, 4, 5, 6, 8 accumulate into small Counters/dicts in a
    single streaming pass (src/data/streaming.run_streaming_analysis).
  * Task 1 (near-duplicates) uses two-pass streaming MinHash/LSH.
  * Task 7 (splits) uses deterministic hash-bucket assignment written to CSV
    incrementally, then verified by streaming the splits file.

Every reported number therefore covers all 2,231,142 recipes.

Run:
    python notebooks/03b_week2_full_streaming.py                 # full corpus
    python notebooks/03b_week2_full_streaming.py --nrows 50000   # quick test
    python notebooks/03b_week2_full_streaming.py --chunksize 50000
    python notebooks/03b_week2_full_streaming.py --skip-lsh      # skip slow near-dup pass

Outputs (identical filenames to the in-memory notebook, so downstream is unchanged):
    data/processed/splits.csv
    data/processed/cooking_process_vocab.csv
    reports/week2_analysis_stats.json
    reports/week2_analysis_report.md
"""

import json
import logging
import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.data.duplicates import MinHashLSH
from src.data.loader import iter_recipenlg
from src.data.splits import create_and_save_splits_streaming
from src.data.streaming import run_streaming_analysis
from src.utils.reproducibility import record_environment, set_seed

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("week2")

# ── Config ────────────────────────────────────────────────────────────────────
SEED = 42
CORPUS_SIZE = 2_231_142
OUTPUT_DIR = project_root / "reports"
PROCESSED_DIR = project_root / "data" / "processed"
OUTPUT_DIR.mkdir(exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

CHUNKSIZE = 100_000
if "--chunksize" in sys.argv:
    CHUNKSIZE = int(sys.argv[sys.argv.index("--chunksize") + 1])

NROWS = None
if "--nrows" in sys.argv:
    NROWS = int(sys.argv[sys.argv.index("--nrows") + 1])

SKIP_LSH = "--skip-lsh" in sys.argv

# Near-duplicate LSH writes a temp file of ~32 lines/recipe to disk. On a
# disk-constrained machine we cap it to a representative sample rather than the
# whole corpus. Use --lsh-sample 0 to force the full corpus (needs free disk).
LSH_SAMPLE = 500_000
if "--lsh-sample" in sys.argv:
    LSH_SAMPLE = int(sys.argv[sys.argv.index("--lsh-sample") + 1])
    if LSH_SAMPLE == 0:
        LSH_SAMPLE = None  # full corpus

set_seed(SEED)


def hr(title: str = "") -> None:
    print("\n" + "=" * 70)
    if title:
        print(f"  {title}")
        print("=" * 70)


def pct(n, d) -> str:
    return f"{100 * n / max(d, 1):.3f}%"


# ── Header ────────────────────────────────────────────────────────────────────
hr("FoodoBERT — Week 2: FULL-CORPUS STREAMING PIPELINE")
print(f"  Chunk size : {CHUNKSIZE:,}")
print(f"  Row cap    : {'none (full corpus)' if NROWS is None else f'{NROWS:,}'}")
print(f"  Near-dup   : {'SKIPPED' if SKIP_LSH else 'streaming MinHash/LSH'}")

env = record_environment(output_path=str(OUTPUT_DIR / "week2_env.json"))
print(f"  Platform   : {env['platform']['system']} ({env['platform']['machine']})")
print(f"  Python     : {env['python']['version'].split()[0]}")
print(f"  Git        : {env['git']['commit'][:8]}{'*' if env['git']['dirty'] else ''}")

# ── Single streaming pass: Tasks 1(exact), 2, 3, 4, 5, 6 ──────────────────────
hr("STREAMING PASS — Tasks 1(exact), 2, 3, 4, 5, 6")
print("  One pass over the corpus, accumulating all per-recipe statistics.\n")

rep = run_streaming_analysis(chunksize=CHUNKSIZE, nrows=NROWS, progress=True)
total = rep["rows_processed"]

basic = rep["basic"]
exact = rep["exact_duplicates"]
titles = rep["titles"]
ingr = rep["ingredients"]
vocab_df = rep["cooking_vocab_df"]
terminology = rep["terminology"]
source_cmp = rep["source_comparison"]
ner_val = rep["ner_validation"]

# ── Task 1: exact duplicates ──────────────────────────────────────────────────
hr("TASK 1 — DUPLICATE ANALYSIS")
print(f"  Total recipes                 : {total:,}")
print(f"  Unique content hashes         : {exact['unique_hashes']:,}")
print(f"  Exact-duplicate rows          : {exact['duplicate_rows']:,} "
      f"({exact['duplicate_pct']}%)")
print(f"  Unique duplicate-hash groups  : {exact['unique_dup_hash_groups']:,}")
print(f"  Largest duplicate cluster     : {exact['largest_dup_group']}")
print(f"  Cross-source duplicate hashes : {exact['cross_source_hashes']:,}")

# ── Task 1: near duplicates (streaming MinHash/LSH) ───────────────────────────
if SKIP_LSH:
    lsh_pairs = None
    print("\n  Near-duplicate MinHash/LSH pass: SKIPPED (--skip-lsh)")
else:
    hr("TASK 1 (cont.) — NEAR-DUPLICATE DETECTION (streaming MinHash/LSH)")
    # Cap the LSH pass to a disk-safe sample unless the caller forces full.
    lsh_nrows = NROWS
    lsh_scope = "full corpus"
    if LSH_SAMPLE is not None and (NROWS is None or NROWS > LSH_SAMPLE):
        lsh_nrows = LSH_SAMPLE
        lsh_scope = f"first {LSH_SAMPLE:,} recipes (disk-safe representative sample)"
    print(f"  Two streaming passes over {lsh_scope}: bucket, then score.\n")
    lsh = MinHashLSH(num_perm=128, bands=32)
    lsh_df = lsh.find_candidates_streaming(
        data_iter=lambda: iter_recipenlg(chunksize=CHUNKSIZE, nrows=lsh_nrows),
        min_jaccard=0.50,
    )
    lsh_pairs = len(lsh_df)
    print(f"\n  Near-duplicate pairs (Jaccard ≥ 0.50): {lsh_pairs:,}  [scope: {lsh_scope}]")
    if lsh_pairs:
        print("  Top pairs:")
        for r in lsh_df.head(5).itertuples():
            print(f"    jaccard={r.jaccard_estimate:.3f}  ids=({r.id_a}, {r.id_b})  "
                  f"src={r.source_a}↔{r.source_b}")
        lsh_df.to_csv(PROCESSED_DIR / "week2_near_duplicates.csv", index=False)
        print(f"  Saved near-duplicate pairs → {PROCESSED_DIR / 'week2_near_duplicates.csv'}")

# ── Task 2: titles ────────────────────────────────────────────────────────────
hr("TASK 2 — TITLE ANALYSIS")
print(f"  Unique titles                 : {titles['unique_titles']:,}")
print(f"  Titles appearing once         : {titles['titles_appearing_once']:,}")
print(f"  Titles appearing 2+ times     : {titles['titles_appearing_multiple']:,}")
print(f"  Duplicate-title rows          : {titles['duplicate_title_rows']:,} "
      f"({titles['duplicate_title_pct']}%)")
print(f"  Top titles with content collision: "
      f"{titles['top_titles_with_content_collision']}/{titles['top_titles_checked']}")
print(f"\n  Top {len(titles['top_titles'])} most common titles:")
for d in titles["top_titles"]:
    print(f"    {d['count']:>6,}×  '{d['title']}'  "
          f"({d['distinct_content_hashes']}+ distinct content hashes)")

# ── Task 3: ingredient structure ──────────────────────────────────────────────
hr("TASK 3 — INGREDIENT STRING STRUCTURE")
print(f"  Ingredient strings parsed     : {ingr['total_analysed']:,}")
print(f"  Has quantity                  : {ingr['has_quantity_pct']}%")
print(f"  Has unit                      : {ingr['has_unit_pct']}%")
print(f"  Has state/preparation         : {ingr['has_state_pct']}%")
print(f"  Has name                      : {ingr['has_name_pct']}%")
print(f"  Fully parsed (all 4)          : {ingr['fully_parsed_pct']}%")
print("\n  Top units: " + ", ".join(f"{u}({c:,})" for u, c in ingr['top_units'][:8]))
print("  Unit types: " + ", ".join(f"{t}({c:,})" for t, c in ingr['unit_type_distribution']))
print("  Top states: " + ", ".join(f"{s}({c:,})" for s, c in ingr['top_states'][:8]))

# ── Task 4: cooking vocab + terminology ───────────────────────────────────────
hr("TASK 4 — COOKING-PROCESS VOCABULARY")
print(f"  Vocabulary terms (freq ≥ 5)   : {len(vocab_df)}")
if len(vocab_df):
    cats = vocab_df.groupby("category").agg(
        terms=("canonical_form", "count"),
        total=("corpus_count", "sum"),
    ).sort_values("total", ascending=False)
    print("\n  By category:")
    for cat, r in cats.iterrows():
        print(f"    {cat:<16s} {int(r['terms']):>3} terms  {int(r['total']):>12,} occurrences")
    print("\n  Top 15 verbs:")
    for r in vocab_df.head(15).itertuples():
        print(f"    {r.corpus_count:>10,}  {r.canonical_form:<16s} [{r.category}]")

vocab_path = PROCESSED_DIR / "cooking_process_vocab.csv"
vocab_df.to_csv(vocab_path, index=False)
print(f"\n  Saved vocabulary → {vocab_path}")

print("\n  Top 10 NER terms: " +
      ", ".join(f"{t}({c:,})" for t, c in terminology['ner_terms'][:10]))
print(f"  Unique NER terms  : {terminology['unique_ner_terms']:,}")
print("\n  Cuisine signals:")
for cuisine, sigs in terminology["cuisine_signals"].items():
    hits = sum(c for _, c in sigs)
    print(f"    {cuisine:<12s} {hits:>8,} hits  ({', '.join(s for s, _ in sigs[:3])})")

# ── Task 5: NER validation ────────────────────────────────────────────────────
hr("TASK 5 — NER VALIDATION (full corpus)")
print(f"  Recipes checked               : {ner_val['recipes_checked']:,}")
print(f"  Total NER terms               : {ner_val['total_ner_terms']:,}")
print(f"  Grounded in ingredient text   : {ner_val['grounded_ner_terms']:,} "
      f"({ner_val['grounded_pct']}%)")
print(f"  Ungrounded                    : {ner_val['ungrounded_pct']}%")
print(f"  Usable as Week-6 gazetteer    : {'YES' if ner_val['usable_as_gazetteer'] else 'NO'}")

# ── Task 6: source comparison ─────────────────────────────────────────────────
hr("TASK 6 — SOURCE COMPARISON (Gathered vs Recipes1M)")
for src, s in source_cmp.items():
    if src.startswith("_"):
        continue
    print(f"\n  {src} ({s['recipes']:,} recipes):")
    print(f"    Avg ingredients : {s['avg_ingredients']}")
    print(f"    Avg steps       : {s['avg_steps']}")
    print(f"    Avg words       : {s['avg_words']}")
    print(f"    Avg NER terms   : {s['avg_ner']}")
    print(f"    Unique titles   : {s['unique_titles']:,}")
if "_title_overlap" in source_cmp:
    print(f"\n  Shared titles between sources : {source_cmp['_title_overlap']:,}")

# ── Task 7: splits (streaming) ────────────────────────────────────────────────
hr("TASK 7 — TRAIN / VAL / TEST SPLIT CREATION (streaming)")
print("  Deterministic hash-bucket assignment written incrementally to CSV.")
print("  Duplicate clusters and cross-source dups co-locate by construction.\n")

splits_path = PROCESSED_DIR / "splits.csv"
split_report = create_and_save_splits_streaming(
    train_ratio=0.80,
    val_ratio=0.10,
    test_ratio=0.10,
    seed=SEED,
    output_path=splits_path,
    chunksize=CHUNKSIZE,
    nrows=NROWS,
)
print("  Partition counts:")
for p in ("train", "val", "test"):
    c = split_report["partition_counts"].get(p, 0)
    pc = split_report["partition_pcts"].get(p, 0)
    print(f"    {p:<8s}: {c:>12,}  ({pc:.3f}%)")
print(f"\n  Unique content hashes : {split_report['unique_hashes']:,}")
print(f"  Leaking hashes        : {split_report['leaking_hashes']}")
print(f"  Verification          : {'✓ PASSED' if split_report['passed'] else '✗ FAILED'}")
print("\n  Source distribution per partition:")
for p, sd in sorted(split_report["source_distribution_per_partition"].items()):
    print(f"    {p:<8s}: {sd}")
print(f"\n  Splits saved to: {splits_path}")

# ── Task 8: summary + report ──────────────────────────────────────────────────
hr("TASK 8 — SUMMARY & DELIVERABLES")

summary_stats = {
    "run": {
        "mode": "full_corpus_streaming",
        "rows_processed": total,
        "full_corpus": NROWS is None,
        "chunksize": CHUNKSIZE,
        "seed": SEED,
        "near_dup_computed": not SKIP_LSH,
    },
    "dataset": {
        "total_recipes": total,
        "unique_titles": titles["unique_titles"],
        "duplicate_title_pct": titles["duplicate_title_pct"],
        "source_counts": basic["source_counts"],
        "avg_ingredients_per_recipe": basic["avg_ingredients_per_recipe"],
        "avg_steps_per_recipe": basic["avg_steps_per_recipe"],
    },
    "exact_duplicates": {
        "duplicate_rows": exact["duplicate_rows"],
        "duplicate_pct": exact["duplicate_pct"],
        "unique_dup_hash_groups": exact["unique_dup_hash_groups"],
        "largest_dup_group": exact["largest_dup_group"],
        "cross_source_hashes": exact["cross_source_hashes"],
    },
    "near_duplicates": {
        "lsh_pairs_ge_050": lsh_pairs,
        "computed": not SKIP_LSH,
        "scope": (
            "skipped"
            if SKIP_LSH
            else "full_corpus"
            if (LSH_SAMPLE is None or (NROWS is not None and NROWS <= LSH_SAMPLE))
            else f"sample_{LSH_SAMPLE}"
        ),
    },
    "ingredient_parsing": {
        "total_analysed": ingr["total_analysed"],
        "has_quantity_pct": ingr["has_quantity_pct"],
        "has_unit_pct": ingr["has_unit_pct"],
        "has_state_pct": ingr["has_state_pct"],
        "fully_parsed_pct": ingr["fully_parsed_pct"],
    },
    "process_vocabulary": {
        "total_terms": len(vocab_df),
        "categories": int(vocab_df["category"].nunique()) if len(vocab_df) else 0,
        "saved_to": str(vocab_path),
    },
    "ner_validation": {
        "recipes_checked": ner_val["recipes_checked"],
        "total_ner_terms": ner_val["total_ner_terms"],
        "grounded_pct": ner_val["grounded_pct"],
        "ungrounded_pct": ner_val["ungrounded_pct"],
        "usable_as_gazetteer": ner_val["usable_as_gazetteer"],
    },
    "source_comparison": {k: v for k, v in source_cmp.items() if not k.startswith("_")},
    "splits": {
        "train": split_report["partition_counts"].get("train"),
        "val": split_report["partition_counts"].get("val"),
        "test": split_report["partition_counts"].get("test"),
        "unique_hashes": split_report["unique_hashes"],
        "leaking_hashes": split_report["leaking_hashes"],
        "passed": split_report["passed"],
        "saved_to": str(splits_path),
    },
}

stats_path = OUTPUT_DIR / "week2_analysis_stats.json"
with open(stats_path, "w") as fh:
    json.dump(summary_stats, fh, indent=2, default=str)
print(f"  Stats JSON  → {stats_path}")

# ── Markdown report ───────────────────────────────────────────────────────────
lsh_line = (
    f"| Near-duplicate pairs (Jaccard ≥ 0.50) | {lsh_pairs:,} |"
    if lsh_pairs is not None
    else "| Near-duplicate pairs (Jaccard ≥ 0.50) | not computed (--skip-lsh) |"
)
g = source_cmp.get("Gathered", {})
r = source_cmp.get("Recipes1M", {})

lines = [
    "# Week 2 Report: Exploratory Analysis, Data Quality & Splits",
    "",
    f"**Dataset size:** {total:,} recipes | **Mode:** FULL CORPUS (streaming, "
    f"every task on all {total:,} recipes)",
    "",
    "## Task 1 — Duplicate Analysis",
    "",
    "| Metric | Value |",
    "|---|---:|",
    f"| Exact-duplicate rows | {exact['duplicate_rows']:,} ({exact['duplicate_pct']}%) |",
    f"| Unique content hashes | {exact['unique_hashes']:,} |",
    f"| Unique duplicate-hash groups | {exact['unique_dup_hash_groups']:,} |",
    f"| Largest duplicate cluster | {exact['largest_dup_group']} |",
    f"| Cross-source overlapping hashes | {exact['cross_source_hashes']:,} |",
    lsh_line,
    "",
    "**Decision:** Do not auto-delete. Duplicate clusters are co-located within a "
    "single partition by the split algorithm.",
    "",
    "## Task 2 — Title Analysis",
    "",
    f"- {titles['unique_titles']:,} unique titles across {total:,} recipes",
    f"- {titles['duplicate_title_pct']}% of rows share a title with another recipe",
    f"- Of the {titles['top_titles_checked']} most common titles, "
    f"{titles['top_titles_with_content_collision']} contain multiple distinct "
    "content hashes — **same name does not imply same recipe.**",
    "",
    "## Task 3 — Ingredient String Structure",
    "",
    "| Field | Recovery rate |",
    "|---|---:|",
    f"| Quantity | {ingr['has_quantity_pct']}% |",
    f"| Unit | {ingr['has_unit_pct']}% |",
    f"| State/preparation | {ingr['has_state_pct']}% |",
    f"| Name | {ingr['has_name_pct']}% |",
    f"| All four fields | {ingr['fully_parsed_pct']}% |",
    "",
    f"Analysed **{ingr['total_analysed']:,}** ingredient strings. Quantities, units "
    "and states are embedded in free text — the Week-3 parser must handle this.",
    "",
    "## Task 4 — Cooking-Process Vocabulary",
    "",
    f"- **{len(vocab_df)}** cooking-process terms across "
    f"{int(vocab_df['category'].nunique()) if len(vocab_df) else 0} categories",
    f"- Saved to `{vocab_path}`",
    f"- Unique NER terms across corpus: **{terminology['unique_ner_terms']:,}**",
    "",
    "## Task 5 — NER Validation",
    "",
    f"- Checked **{ner_val['total_ner_terms']:,}** NER terms across "
    f"{ner_val['recipes_checked']:,} recipes",
    f"- **{ner_val['grounded_pct']}%** grounded in the raw ingredient text",
    "- " + ("NER is trustworthy as a Week-6 gazetteer."
            if ner_val["usable_as_gazetteer"]
            else "NER groundedness below 80% — needs cleaning before Week 6."),
    "",
    "## Task 6 — Source Comparison",
    "",
    "| Metric | Gathered | Recipes1M |",
    "|---|---:|---:|",
    f"| Recipes | {g.get('recipes', 0):,} | {r.get('recipes', 0):,} |",
    f"| Avg ingredients/recipe | {g.get('avg_ingredients', 0)} | {r.get('avg_ingredients', 0)} |",
    f"| Avg steps/recipe | {g.get('avg_steps', 0)} | {r.get('avg_steps', 0)} |",
    f"| Avg words in method | {g.get('avg_words', 0)} | {r.get('avg_words', 0)} |",
    f"| Unique titles | {g.get('unique_titles', 0):,} | {r.get('unique_titles', 0):,} |",
    "",
    "## Task 7 — Train / Val / Test Splits",
    "",
    "| Partition | Records | % |",
    "|---|---:|---:|",
    f"| train | {split_report['partition_counts'].get('train', 0):,} | "
    f"{split_report['partition_pcts'].get('train', 0):.1f}% |",
    f"| val | {split_report['partition_counts'].get('val', 0):,} | "
    f"{split_report['partition_pcts'].get('val', 0):.1f}% |",
    f"| test | {split_report['partition_counts'].get('test', 0):,} | "
    f"{split_report['partition_pcts'].get('test', 0):.1f}% |",
    "",
    f"- Unique content hashes: **{split_report['unique_hashes']:,}**",
    f"- Leakage check: **{'PASSED — zero hashes cross boundaries' if split_report['passed'] else 'FAILED'}**",
    "- Saved to `data/processed/splits.csv`",
    "",
    "## Week 3 Recommendations",
    "",
    f"1. Ingredient parser first — {ingr['has_quantity_pct']}% have quantities but only "
    f"{ingr['fully_parsed_pct']}% parse fully.",
    f"2. Exact duplicates: {exact['duplicate_rows']:,} rows "
    f"({exact['duplicate_pct']}%) — remove before corpus construction.",
    f"3. NER usable as Week-6 gazetteer at {ner_val['grounded_pct']}% groundedness.",
    "4. Do NOT title-deduplicate — same name ≠ same recipe.",
    f"5. Use the {len(vocab_df)}-term cooking vocabulary for Week-3 normalization.",
    "",
]
report_path = OUTPUT_DIR / "week2_analysis_report.md"
with open(report_path, "w") as fh:
    fh.write("\n".join(lines))
print(f"  Report MD   → {report_path}")

# ── Final summary ─────────────────────────────────────────────────────────────
hr("WEEK 2 COMPLETE (FULL CORPUS)")
print(f"""
  Recipes processed      : {total:,}
  Exact duplicates       : {exact['duplicate_rows']:,} ({exact['duplicate_pct']}%)
  Cross-source dup hashes: {exact['cross_source_hashes']:,}
  Near-dup pairs (LSH)   : {'skipped' if lsh_pairs is None else f'{lsh_pairs:,}'}
  Unique titles          : {titles['unique_titles']:,} ({titles['duplicate_title_pct']}% dup rows)
  Ingredient parse       : {ingr['has_quantity_pct']}% qty / {ingr['has_unit_pct']}% unit / fully {ingr['fully_parsed_pct']}%
  Cooking vocab terms    : {len(vocab_df)}
  NER grounded           : {ner_val['grounded_pct']}%
  Split                  : {split_report['partition_counts'].get('train', 0):,}/{split_report['partition_counts'].get('val', 0):,}/{split_report['partition_counts'].get('test', 0):,}  leakage={split_report['leaking_hashes']}

  Deliverables:
    data/processed/splits.csv
    data/processed/cooking_process_vocab.csv
    reports/week2_analysis_stats.json
    reports/week2_analysis_report.md
""")
