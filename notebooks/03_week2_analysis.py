"""
Week 2: RecipeNLG Exploratory Analysis, Data Quality & Split Creation
=======================================================================

Covers all 8 tasks from the Week 2 project plan:

    Task 1 — Duplicate analysis (exact, near, cross-source)
    Task 2 — Title analysis (the 41% non-unique-title investigation)
    Task 3 — Ingredient string structure analysis
    Task 4 — Instruction quality & cooking-process vocabulary
    Task 5 — NER column validation against raw ingredient strings
    Task 6 — Source comparison (Gathered vs Recipes1M)
    Task 7 — Leakage-free 80/10/10 train/val/test split creation
    Task 8 — Data quality summary and Week 3 recommendations

Outputs written to:
    data/processed/splits.csv
    data/processed/cooking_process_vocab.csv
    reports/week2_analysis_report.md
    reports/week2_analysis_stats.json

Run the full corpus:
    python notebooks/03_week2_analysis.py

Random-sample mode (faster, representative):
    python notebooks/03_week2_analysis.py --sample 100000

Quick mode (first 10K rows, biased):
    python notebooks/03_week2_analysis.py --quick
"""

# %% ── Imports ────────────────────────────────────────────────────────────────
import json
import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

import pandas as pd

from src.data.duplicates import (
    MinHashLSH,
    compute_exact_hash,
    find_cross_source_duplicates,
    find_exact_duplicates,
    find_near_duplicates_tfidf,
)
from src.data.loader import load_recipenlg
from src.data.splits import create_and_save_splits
from src.data.vocabulary import (
    analyse_ingredient_strings,
    build_process_vocabulary,
    build_terminology_table,
    validate_ner_against_ingredients,
)
from src.utils.reproducibility import record_environment, set_seed

# %% ── Configuration ──────────────────────────────────────────────────────────
SEED = 42
OUTPUT_DIR = project_root / "reports"
PROCESSED_DIR = project_root / "data" / "processed"
OUTPUT_DIR.mkdir(exist_ok=True)
PROCESSED_DIR.mkdir(exist_ok=True)

QUICK_MODE = "--quick" in sys.argv
NROWS = 10_000 if QUICK_MODE else None
SAMPLE_SIZE = None
if "--sample" in sys.argv:
    idx = sys.argv.index("--sample")
    SAMPLE_SIZE = int(sys.argv[idx + 1])
    NROWS = None
if "--nrows" in sys.argv:
    idx = sys.argv.index("--nrows")
    NROWS = int(sys.argv[idx + 1])
    SAMPLE_SIZE = None

# --full forces EVERY task to run on the entire corpus with no sampling caps.
# This can take a long time (TF-IDF and MinHash/LSH are the slow parts) but
# guarantees every reported number covers all 2,231,142 recipes.
FULL_MODE = "--full" in sys.argv

# Analysis sample sizes (separate from loading)
# These cap computationally expensive operations (TF-IDF pairwise, MinHash,
# single-pass ingredient parsing). With --full they are set to None (no cap).
# Tasks 1 (exact hashing), 2 (title analysis), 6 (source comparison), and 7
# (splits) always run on the FULL corpus regardless of these limits.
if FULL_MODE:
    DUP_SAMPLE = None        # no cap — TF-IDF and MinHash/LSH over all recipes
    INGR_SAMPLE = None       # parse every ingredient string
    VOCAB_SAMPLE = None      # terminology table over all recipes
    NER_SAMPLE = None        # validate NER on every recipe
else:
    DUP_SAMPLE = 200_000     # records for TF-IDF and MinHash/LSH (near-dup detection)
    INGR_SAMPLE = 200_000    # ingredient strings to parse
    VOCAB_SAMPLE = 200_000   # records for terminology table and process vocab
    NER_SAMPLE = 1_000       # recipes for NER validation (design limit per plan)

# When running on a slice (--nrows / --quick), skip the full-corpus split
# creation since we need ALL 2.2M records for a valid production split file.
SKIP_SPLITS = (NROWS is not None) and ("--force-splits" not in sys.argv)

set_seed(SEED)


def hr(title: str = "") -> None:
    """Print a section header."""
    print("\n" + "=" * 70)
    if title:
        print(f"  {title}")
        print("=" * 70)


def sub(title: str) -> None:
    print(f"\n  ── {title} ──")


def pct(n: int, total: int) -> str:
    return f"{100 * n / max(total, 1):.3f}%"


# %% ── Header ─────────────────────────────────────────────────────────────────
hr("FoodoBERT — Week 2: Exploratory Analysis, Quality & Splits")
if QUICK_MODE:
    print("  [QUICK MODE — first 10K rows, corpus-ordered, biased]")
elif SAMPLE_SIZE:
    print(f"  [RANDOM SAMPLE — {SAMPLE_SIZE:,} records]")
else:
    print("  [FULL CORPUS MODE]")

env = record_environment(output_path=str(OUTPUT_DIR / "week2_env.json"))
print(f"\n  Platform : {env['platform']['system']} ({env['platform']['machine']})")
print(f"  Python   : {env['python']['version'].split()[0]}")
print(f"  Git      : {env['git']['commit'][:8]}{'*' if env['git']['dirty'] else ''}")

# %% ── Load dataset ───────────────────────────────────────────────────────────
hr("LOADING DATASET")
try:
    df = load_recipenlg(nrows=NROWS)
except FileNotFoundError as exc:
    print(f"\n{exc}")
    sys.exit(1)

if SAMPLE_SIZE and SAMPLE_SIZE < len(df):
    df = df.sample(n=SAMPLE_SIZE, random_state=SEED).reset_index(drop=True)
    print(f"  Random sample drawn: {len(df):,} records")

total = len(df)
print(f"\n  Loaded {total:,} recipes")
print(f"  Sources: {df['source'].value_counts().to_dict()}")

# Working subset for analyses that don't need the full corpus.
# Tasks 1 (exact dup), 2 (title), 6 (source), 7 (splits) use the FULL df.
# Tasks 3, 4, 5 use analysis_df. With --full, analysis_df IS the full df.
analysis_df = df
if (
    not FULL_MODE
    and SAMPLE_SIZE is None
    and not QUICK_MODE
    and VOCAB_SAMPLE is not None
    and total > VOCAB_SAMPLE
):
    analysis_df = df.sample(n=VOCAB_SAMPLE, random_state=SEED).reset_index(drop=True)
    print(f"  Analysis subset: {len(analysis_df):,} recipes (for computationally expensive tasks)")
else:
    print(f"  Analysis subset: full {len(analysis_df):,} recipes (no cap)")

# =============================================================================
# TASK 1 — DUPLICATE ANALYSIS
# =============================================================================
hr("TASK 1 — DUPLICATE ANALYSIS")

sub("Computing content hashes")
df["content_hash"] = df.apply(compute_exact_hash, axis=1)
print(f"  Hashes computed for {total:,} recipes")

sub("Exact duplicates")
is_dup, dup_groups = find_exact_duplicates(df, hash_col="content_hash")

n_dup_rows = int(is_dup.sum())
n_dup_hashes = len(dup_groups)
if not dup_groups.empty:
    max_cluster = int(dup_groups["count"].max())
    mean_cluster = round(float(dup_groups["count"].mean()), 2)
else:
    max_cluster = mean_cluster = 0

print(f"  Rows sharing a hash with ≥1 other  : {n_dup_rows:,} ({pct(n_dup_rows, total)})")
print(f"  Unique duplicate-hash groups        : {n_dup_hashes:,}")
print(f"  Largest cluster (same content)      : {max_cluster}")
print(f"  Mean cluster size                   : {mean_cluster}")

if not dup_groups.empty and len(dup_groups) > 0:
    print("\n  Top 5 duplicate clusters:")
    for _, row in dup_groups.head(5).iterrows():
        srcs = list(set(row.get("sources", [])))
        ids_preview = row["ids"][:4]
        print(f"    count={row['count']}  sources={srcs}  ids={ids_preview}…")

sub("Cross-source exact duplicates (Gathered ∩ Recipes1M)")
cross = find_cross_source_duplicates(df, hash_col="content_hash")
cross_hashes = len(cross)
cross_rows = int(cross["overlap_count"].sum()) if not cross.empty else 0
print(f"  Hashes appearing in both sources    : {cross_hashes:,}")
print(f"  Total affected rows                 : {cross_rows:,}")
if not cross.empty:
    print("\n  Example cross-source overlaps:")
    for _, row in cross.head(3).iterrows():
        print(f"    hash …{row['content_hash'][-8:]}  "
              f"Gathered={row['gathered_ids'][:2]}  Recipes1M={row['recipes1m_ids'][:2]}")

sub("Near duplicates — TF-IDF within same-title groups")
tfidf_sample = None if DUP_SAMPLE is None else min(DUP_SAMPLE, len(df))
near_dup_df = find_near_duplicates_tfidf(
    df, threshold=0.90, sample_size=tfidf_sample, seed=SEED
)
_tfidf_scope = f"{tfidf_sample:,}" if tfidf_sample else f"all {len(df):,}"
print(f"  Same-title pairs with cosine ≥ 0.90 : {len(near_dup_df):,}  "
      f"(scope={_tfidf_scope})")
if not near_dup_df.empty:
    print("\n  Examples:")
    for _, row in near_dup_df.head(5).iterrows():
        print(f"    sim={row['similarity']:.3f}  title='{row['title']}'  "
              f"src={row['source_a']}↔{row['source_b']}")

sub("Near duplicates — MinHash/LSH corpus-wide")
lsh_sample = None if DUP_SAMPLE is None else min(DUP_SAMPLE, len(df))
lsh = MinHashLSH(num_perm=128, bands=32)
lsh_df = lsh.find_candidates(
    df, min_jaccard=0.50, sample_size=lsh_sample, seed=SEED
)
_lsh_scope = f"{lsh_sample:,}" if lsh_sample else f"all {len(df):,}"
print(f"  LSH candidate pairs (Jaccard ≥ 0.50): {len(lsh_df):,}  "
      f"(scope={_lsh_scope})")
if not lsh_df.empty:
    print("\n  High-similarity LSH pairs (top 5):")
    for _, row in lsh_df.head(5).iterrows():
        print(f"    jaccard={row['jaccard_estimate']:.3f}  "
              f"ids=({row['id_a']}, {row['id_b']})  "
              f"src={row['source_a']}↔{row['source_b']}")

# =============================================================================
# TASK 2 — TITLE ANALYSIS
# =============================================================================
hr("TASK 2 — TITLE ANALYSIS  (the 41% non-unique-title investigation)")

title_counts = df["title"].value_counts()
n_unique_titles = title_counts.nunique()
n_multi = (title_counts > 1).sum()
n_single = (title_counts == 1).sum()

print(f"  Total recipes             : {total:,}")
print(f"  Unique titles             : {df['title'].nunique():,}")
print(f"  Titles appearing ≥2 times : {n_multi:,}")
print(f"  Titles appearing exactly 1 time : {n_single:,}")
print(f"  Duplicate-title rows      : {total - n_single:,} ({pct(total - n_single, total)})")

# Are same-title recipes the same content?
titles_with_dups = title_counts[title_counts > 1].index[:20]
same_content_count = 0
different_content_count = 0
for title in titles_with_dups:
    group = df[df["title"] == title]["content_hash"]
    if group.nunique() == 1:
        same_content_count += 1
    else:
        different_content_count += 1

print("\n  Of top-20 multi-title groups:")
print(f"    All same content (true duplicate)  : {same_content_count}")
print(f"    Different content (title collision) : {different_content_count}")
print("\n  Conclusion: same name ≠ same recipe.")
print("  A title like 'Chicken Curry' may cover hundreds of distinct recipes.")

print("\n  Top 15 most common titles:")
for title, count in title_counts.head(15).items():
    unique_h = df[df["title"] == title]["content_hash"].nunique()
    print(f"    {count:>6,}×  '{title}'  ({unique_h} distinct content hashes)")

# =============================================================================
# TASK 3 — INGREDIENT STRING STRUCTURE ANALYSIS
# =============================================================================
hr("TASK 3 — INGREDIENT STRING STRUCTURE ANALYSIS")

sub("Structure recovery (qty / unit / state / name)")
ingr_stats = analyse_ingredient_strings(analysis_df, sample_size=INGR_SAMPLE, seed=SEED)

print(f"  Ingredient strings analysed : {ingr_stats['total_analysed']:,}")
print(f"  Has quantity                : {ingr_stats['has_quantity_pct']}%")
print(f"  Has unit                    : {ingr_stats['has_unit_pct']}%")
print(f"  Has state/preparation       : {ingr_stats['has_state_pct']}%")
print(f"  Has extracted name          : {ingr_stats['has_name_pct']}%")
print(f"  Fully parsed (all 4 fields) : {ingr_stats['fully_parsed_pct']}%")

print("\n  Top 15 units:")
for unit, count in ingr_stats["top_20_units"][:15]:
    print(f"    {count:>9,}  {unit}")

print("\n  Top 10 state/preparation adjectives:")
for state, count in ingr_stats["top_20_states"][:10]:
    print(f"    {count:>9,}  {state}")

print("\n  Unit type distribution:")
for unit_type, count in ingr_stats["unit_type_distribution"]:
    print(f"    {count:>9,}  {unit_type}")

print("\n  Example hard cases (no qty and no unit):")
for ex in ingr_stats["example_failures"][:8]:
    print(f"    {ex!r}")

# =============================================================================
# TASK 4 — INSTRUCTION QUALITY & COOKING-PROCESS VOCABULARY
# =============================================================================
hr("TASK 4 — INSTRUCTION QUALITY & COOKING-PROCESS VOCABULARY")

sub("Instruction length statistics")
step_counts = analysis_df["instructions"].apply(
    lambda x: len(x) if isinstance(x, list) else 0
)
word_counts = analysis_df["instructions"].apply(
    lambda x: sum(len(str(s).split()) for s in x) if isinstance(x, list) else 0
)
print(f"  Avg steps per recipe        : {step_counts.mean():.2f}")
print(f"  Min steps                   : {int(step_counts.min())}")
print(f"  Max steps                   : {int(step_counts.max())}")
print(f"  Recipes with ≤1 step        : {int((step_counts <= 1).sum()):,} "
      f"({pct(int((step_counts <= 1).sum()), len(analysis_df))})")
print(f"  Avg total words in method   : {word_counts.mean():.1f}")

sub("Building cooking-process vocabulary")
vocab_df = build_process_vocabulary(analysis_df, min_count=5, top_n=300)
print(f"  Vocabulary terms (freq ≥ 5) : {len(vocab_df)}")

# Show by category
print("\n  By category:")
cat_summary = vocab_df.groupby("category").agg(
    terms=("canonical_form", "count"),
    total_corpus=("corpus_count", "sum"),
).sort_values("total_corpus", ascending=False)

for cat, row in cat_summary.iterrows():
    print(f"    {cat:<20s}  {int(row['terms']):>4} terms  "
          f"{int(row['total_corpus']):>12,} total occurrences")

print("\n  Top 20 most frequent cooking verbs:")
for _, row in vocab_df.head(20).iterrows():
    print(f"    {int(row['corpus_count']):>10,}  {row['canonical_form']:<20s}  "
          f"[{row['category']}]  surfaces: {row['surface_forms']}")

sub("Saving cooking-process vocabulary")
vocab_path = PROCESSED_DIR / "cooking_process_vocab.csv"
vocab_df.to_csv(vocab_path, index=False)
print(f"  Saved: {vocab_path}")

sub("Terminology frequency table (sample)")
term_table = build_terminology_table(analysis_df, sample_size=VOCAB_SAMPLE, seed=SEED)

print("\n  Top 10 NER terms:")
for term, count in term_table["ner_terms"][:10]:
    print(f"    {count:>9,}  {term}")

print("\n  Cuisine signal detections:")
for cuisine, signals in term_table["cuisine_signals"].items():
    if signals:
        total_sig = sum(c for _, c in signals)
        print(f"    {cuisine:<12s}  {total_sig:>7,} hits  "
              f"({', '.join(s for s, _ in signals[:3])}…)")

# =============================================================================
# TASK 5 — NER VALIDATION AGAINST INGREDIENT STRINGS
# =============================================================================
hr("TASK 5 — NER VALIDATION AGAINST RAW INGREDIENT STRINGS")

ner_val = validate_ner_against_ingredients(
    analysis_df, sample_size=NER_SAMPLE, seed=SEED
)

print(f"  Recipes sampled             : {ner_val['recipes_sampled']:,}")
print(f"  Total NER terms             : {ner_val['total_ner_terms']:,}")
print(f"  Grounded in ingredient text : {ner_val['grounded_ner_terms']:,} "
      f"({ner_val['grounded_pct']}%)")
print(f"  Ungrounded (possible errors): {ner_val['ungrounded_pct']}%")

if ner_val["grounded_pct"] >= 80:
    print("\n  ✓ NER is sufficiently grounded (≥80%) to use as a")
    print("    weak-supervision gazetteer in Week 6.")
else:
    print("\n  ⚠ NER groundedness is below 80% — cross-check before")
    print("    using as a Week 6 gazetteer.")

print("\n  Examples of ungrounded NER terms (possible extraction errors):")
for ex in ner_val["ungrounded_examples"][:8]:
    print(f"    title='{ex['title'][:40]}'  ner_term='{ex['ner_term']}'")
    print(f"    ingredients sample: {ex['ingredients_sample']}")

# =============================================================================
# TASK 6 — SOURCE COMPARISON (Gathered vs Recipes1M)
# =============================================================================
hr("TASK 6 — SOURCE COMPARISON  (Gathered vs Recipes1M)")

for source, group in df.groupby("source"):
    n = len(group)
    ingr_len = group["ingredients"].apply(
        lambda x: len(x) if isinstance(x, list) else 0
    )
    step_len = group["instructions"].apply(
        lambda x: len(x) if isinstance(x, list) else 0
    )
    word_len = group["instructions"].apply(
        lambda x: sum(len(str(s).split()) for s in x) if isinstance(x, list) else 0
    )
    ner_len = group["ner"].apply(
        lambda x: len(x) if isinstance(x, list) else 0
    )
    n_dup = int(group["content_hash"].duplicated(keep=False).sum())

    print(f"\n  {source} ({n:,} recipes, {pct(n, total)}):")
    print(f"    Avg ingredients/recipe  : {ingr_len.mean():.2f}")
    print(f"    Avg steps/recipe        : {step_len.mean():.2f}")
    print(f"    Avg words in method     : {word_len.mean():.1f}")
    print(f"    Avg NER terms/recipe    : {ner_len.mean():.2f}")
    print(f"    Exact-duplicate rows    : {n_dup:,} ({pct(n_dup, n)})")
    print(f"    Unique titles           : {group['title'].nunique():,} ({pct(group['title'].nunique(), n)})")

# Vocabulary overlap
gathered_titles = set(
    df[df["source"] == "Gathered"]["title"].str.lower().dropna()
)
r1m_titles = set(
    df[df["source"] == "Recipes1M"]["title"].str.lower().dropna()
)
title_overlap = gathered_titles & r1m_titles
print("\n  Title overlap between sources:")
print(f"    Gathered unique titles   : {len(gathered_titles):,}")
print(f"    Recipes1M unique titles  : {len(r1m_titles):,}")
print(f"    Shared titles            : {len(title_overlap):,} ({pct(len(title_overlap), len(gathered_titles | r1m_titles))})")

# =============================================================================
# TASK 7 — TRAIN / VAL / TEST SPLIT CREATION
# =============================================================================
hr("TASK 7 — TRAIN / VAL / TEST SPLIT CREATION")

print("  Strategy:")
print("    1. Cluster exact-duplicate hashes → same cluster → same partition")
print("    2. Stratified 80/10/10 on unique-hash representatives, by source")
print("    3. Verify: zero content-hash leakage across boundaries")
print("    4. Save data/processed/splits.csv")
print()

splits_path = PROCESSED_DIR / "splits.csv"

if SKIP_SPLITS:
    print("  [SKIPPED — running on a row-limited slice. Splits require the full corpus.]")
    print("  To create production splits, run:")
    print("    python notebooks/03_week2_analysis.py --force-splits")
    print("  or use the standalone helper:")
    print("    python -c \"from src.data.loader import load_recipenlg; from src.data.splits import create_and_save_splits; create_and_save_splits(load_recipenlg())\"")
    # Use placeholder stats for the report
    split_report = {
        "partition_counts": {"train": "N/A", "val": "N/A", "test": "N/A"},
        "partition_pcts": {"train": 0, "val": 0, "test": 0},
        "unique_hashes": 0,
        "leaking_hashes": 0,
        "passed": None,
        "source_distribution_per_partition": {},
    }
    splits = pd.DataFrame()
else:
    splits, split_report = create_and_save_splits(
        df,
        train_ratio=0.80,
        val_ratio=0.10,
        test_ratio=0.10,
        seed=SEED,
        output_path=splits_path,
    )

if not SKIP_SPLITS:
    print("  Partition counts:")
    for partition, count in sorted(split_report["partition_counts"].items()):
        pct_val = split_report["partition_pcts"].get(partition, 0)
        count_str = f"{count:,}" if isinstance(count, int) else str(count)
        print(f"    {partition:<8s}: {count_str:>12s}  ({pct_val:.3f}%)")

    print(f"\n  Unique content hashes : {split_report['unique_hashes']:,}")
    print(f"  Leaking hashes        : {split_report['leaking_hashes']}")
    print(f"  Verification          : {'✓ PASSED' if split_report['passed'] else '✗ FAILED'}")

    print("\n  Source distribution per partition:")
    for partition, src_dist in sorted(
        split_report["source_distribution_per_partition"].items()
    ):
        print(f"    {partition:<8s}: {src_dist}")

    print(f"\n  Splits saved to: {splits_path}")

# =============================================================================
# TASK 8 — SUMMARY & WEEK 3 RECOMMENDATIONS
# =============================================================================
hr("TASK 8 — SUMMARY & WEEK 3 RECOMMENDATIONS")

summary_stats = {
    "dataset": {
        "total_recipes": total,
        "unique_titles": int(df["title"].nunique()),
        "duplicate_title_pct": round((total - int((title_counts == 1).sum())) / total * 100, 3),
    },
    "exact_duplicates": {
        "duplicate_rows": n_dup_rows,
        "duplicate_pct": round(100 * n_dup_rows / total, 3),
        "unique_dup_hash_groups": n_dup_hashes,
        "cross_source_hashes": cross_hashes,
        "cross_source_rows": cross_rows,
    },
    "near_duplicates": {
        "tfidf_pairs_ge_090": len(near_dup_df),
        "lsh_pairs_ge_050": len(lsh_df),
    },
    "ingredient_parsing": {
        "has_quantity_pct": ingr_stats["has_quantity_pct"],
        "has_unit_pct": ingr_stats["has_unit_pct"],
        "has_state_pct": ingr_stats["has_state_pct"],
        "fully_parsed_pct": ingr_stats["fully_parsed_pct"],
    },
    "process_vocabulary": {
        "total_terms": len(vocab_df),
        "categories": int(vocab_df["category"].nunique()),
        "saved_to": str(vocab_path),
    },
    "ner_validation": {
        "grounded_pct": ner_val["grounded_pct"],
        "ungrounded_pct": ner_val["ungrounded_pct"],
        "usable_as_gazetteer": ner_val["grounded_pct"] >= 80,
    },
    "splits": {
        "train": split_report["partition_counts"].get("train", "N/A"),
        "val": split_report["partition_counts"].get("val", "N/A"),
        "test": split_report["partition_counts"].get("test", "N/A"),
        "leaking_hashes": split_report["leaking_hashes"],
        "passed": split_report["passed"],
        "saved_to": str(splits_path) if not SKIP_SPLITS else "NOT RUN (slice mode)",
    },
}

stats_path = OUTPUT_DIR / "week2_analysis_stats.json"
with open(stats_path, "w") as fh:
    json.dump(summary_stats, fh, indent=2, default=str)
print(f"  Stats JSON  → {stats_path}")

# ── Markdown report ───────────────────────────────────────────────────────────
lines = [
    "# Week 2 Report: Exploratory Analysis, Data Quality & Splits",
    "",
    f"**Dataset size:** {total:,} recipes | "
    f"**Mode:** {'FULL CORPUS — every task on all recipes, no caps' if FULL_MODE else 'full corpus' if not NROWS and not SAMPLE_SIZE else f'sample={SAMPLE_SIZE or NROWS:,}'}",
    "",
    "## Task 1 — Duplicate Analysis",
    "",
    "| Metric | Value |",
    "|---|---:|",
    f"| Exact-duplicate rows | {n_dup_rows:,} ({pct(n_dup_rows, total)}) |",
    f"| Unique duplicate-hash groups | {n_dup_hashes:,} |",
    f"| Largest duplicate cluster | {max_cluster} |",
    f"| Cross-source overlapping hashes | {cross_hashes:,} |",
    f"| TF-IDF near-dup pairs (sim ≥ 0.90) | {len(near_dup_df):,} |",
    f"| LSH candidate pairs (Jaccard ≥ 0.50) | {len(lsh_df):,} |",
    "",
    "**Decision:** Do not auto-delete. Duplicate clusters are handled in splits.py "
    "by assigning all cluster members to the same partition.",
    "",
    "## Task 2 — Title Analysis",
    "",
    f"- {df['title'].nunique():,} unique titles across {total:,} recipes",
    f"- {pct(total - int((title_counts == 1).sum()), total)} of rows share a title with "
    "at least one other recipe",
    "- Same name does **not** imply same content — title collisions are the norm, "
    "not an error.",
    "",
    "## Task 3 — Ingredient String Structure",
    "",
    "| Field | Recovery rate |",
    "|---|---:|",
    f"| Quantity | {ingr_stats['has_quantity_pct']}% |",
    f"| Unit | {ingr_stats['has_unit_pct']}% |",
    f"| State/preparation | {ingr_stats['has_state_pct']}% |",
    f"| Name | {ingr_stats['has_name_pct']}% |",
    f"| All four fields | {ingr_stats['fully_parsed_pct']}% |",
    "",
    "Quantities, units, and states are **embedded in free-text strings**, not "
    "structured fields. The Week 3 parser must handle this.",
    "",
    "## Task 4 — Instruction Quality & Cooking-Process Vocabulary",
    "",
    f"- Average {step_counts.mean():.1f} steps/recipe, average "
    f"{word_counts.mean():.0f} words in the method section",
    f"- Cooking-process vocabulary: **{len(vocab_df)} terms** across "
    f"{int(vocab_df['category'].nunique())} categories",
    f"- Saved to `{vocab_path}`",
    "",
    "### Vocabulary by category",
    "",
    "| Category | Terms | Total occurrences |",
    "|---|---:|---:|",
]
for cat, row in cat_summary.iterrows():
    lines.append(f"| {cat} | {int(row['terms'])} | {int(row['total_corpus']):,} |")

lines += [
    "",
    "## Task 5 — NER Validation",
    "",
    f"- {ner_val['recipes_sampled']:,} recipes sampled",
    f"- **{ner_val['grounded_pct']}%** of NER terms grounded in raw ingredient text",
    f"- **{ner_val['ungrounded_pct']}%** ungrounded (extraction errors or data issues)",
    "- " + ("NER is trustworthy as a Week 6 gazetteer."
             if ner_val["grounded_pct"] >= 80
             else "NER groundedness below 80% — additional cleaning required before Week 6."),
    "",
    "## Task 6 — Source Comparison",
    "",
    "| Metric | Gathered | Recipes1M |",
    "|---|---:|---:|",
]

for source_name in ["Gathered", "Recipes1M"]:
    g = df[df["source"] == source_name]
    if source_name == "Gathered":
        g_ingr = g["ingredients"].apply(lambda x: len(x) if isinstance(x, list) else 0).mean()
        g_step = g["instructions"].apply(lambda x: len(x) if isinstance(x, list) else 0).mean()
        r1m_ingr = df[df["source"] == "Recipes1M"]["ingredients"].apply(
            lambda x: len(x) if isinstance(x, list) else 0).mean()
        r1m_step = df[df["source"] == "Recipes1M"]["instructions"].apply(
            lambda x: len(x) if isinstance(x, list) else 0).mean()
        lines += [
            f"| Avg ingredients/recipe | {g_ingr:.2f} | {r1m_ingr:.2f} |",
            f"| Avg steps/recipe | {g_step:.2f} | {r1m_step:.2f} |",
            f"| Unique titles | "
            f"{g['title'].nunique():,} ({pct(g['title'].nunique(), len(g))}) | "
            f"{df[df['source']=='Recipes1M']['title'].nunique():,} "
            f"({pct(df[df['source']=='Recipes1M']['title'].nunique(), len(df[df['source']=='Recipes1M']))}) |",
        ]
        break

lines += [
    "",
    f"Title overlap between sources: **{len(title_overlap):,}** shared titles",
    "",
    "## Task 7 — Train / Val / Test Splits",
    "",
    "| Partition | Records | % |",
    "|---|---:|---:|",
    f"| train | {split_report['partition_counts'].get('train', 'N/A')} | "
    f"{split_report['partition_pcts'].get('train', 0):.1f}% |",
    f"| val | {split_report['partition_counts'].get('val', 'N/A')} | "
    f"{split_report['partition_pcts'].get('val', 0):.1f}% |",
    f"| test | {split_report['partition_counts'].get('test', 'N/A')} | "
    f"{split_report['partition_pcts'].get('test', 0):.1f}% |",
    "",
    f"- Unique content hashes: **{split_report['unique_hashes']:,}**",
    f"- Leakage check: **{'✓ PASSED — zero hashes cross boundaries' if split_report['passed'] else '✗ FAILED'}**",
    "- Saved to `data/processed/splits.csv`",
    "",
    "## Week 3 Recommendations",
    "",
    "1. **Ingredient parser first.** "
    f"{ingr_stats['has_quantity_pct']}% of strings have extractable quantities "
    "but only " + str(ingr_stats['fully_parsed_pct']) + "% parse fully — "
    "the Week 3 CRF/rule parser needs to handle messy formats.",
    "",
    "2. **Remove exact-duplicate rows before building the pretraining corpus.** "
    f"{n_dup_rows:,} rows ({pct(n_dup_rows, total)}) are content-identical. "
    "They add zero information and inflate counts.",
    "",
    "3. **NER can be used as a Week 6 gazetteer "
    f"({'confirmed' if ner_val['grounded_pct'] >= 80 else 'with extra cleaning'}).** "
    f"{ner_val['grounded_pct']}% of NER terms are grounded in raw ingredient text.",
    "",
    "4. **Title deduplication is NOT needed.** Same title ≠ same recipe. "
    "Only exact-hash duplicates should be considered for removal.",
    "",
    "5. **Use the cooking-process vocabulary in the Week 3 normalization pipeline.** "
    f"The {len(vocab_df)}-term vocabulary with surface-form variants enables "
    "canonical process labelling without a separate annotation step.",
    "",
    "6. **Fraction repair before corpus construction.** "
    "The Week 1/2 quality analysis showed ~8.7% of records have corrupted fractions. "
    "Apply `src/data/repair.repair_fractions` before building the Week 4 corpus.",
    "",
]

report_path = OUTPUT_DIR / "week2_analysis_report.md"
with open(report_path, "w") as fh:
    fh.write("\n".join(lines))
print(f"  Report MD   → {report_path}")

# =============================================================================
# FINAL SUMMARY
# =============================================================================
hr("WEEK 2 COMPLETE")
print(f"""
  Deliverables produced:
    data/processed/splits.csv               ← leakage-free 80/10/10 partition map
    data/processed/cooking_process_vocab.csv ← {len(vocab_df)} cooking-verb terms
    reports/week2_analysis_stats.json
    reports/week2_analysis_report.md

  Key numbers:
    Exact duplicates       : {n_dup_rows:,} rows ({pct(n_dup_rows, total)})
    Cross-source overlaps  : {cross_hashes:,} hashes
    Near-dup pairs (TF-IDF): {len(near_dup_df):,}  (cosine ≥ 0.90)
    Ingredient parse rate  : {ingr_stats['has_quantity_pct']}% qty / {ingr_stats['has_unit_pct']}% unit / fully {ingr_stats['fully_parsed_pct']}%
    NER grounded           : {ner_val['grounded_pct']}%
    Split leakage          : {'NONE ✓' if split_report['passed'] is True else 'SKIPPED (slice mode)' if split_report['passed'] is None else 'DETECTED ✗'}

  Next: Week 3 — Data Cleaning, Structuring and Normalization
""")
