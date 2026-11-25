"""
Week 1: RecipeNLG Initial Exploration
======================================

This script produces all Week 1 deliverables:
- Dataset schema discovery
- Source distribution (Gathered vs Recipes1M)
- Basic statistics (recipes, ingredients, instructions)
- NER (extracted ingredient names) analysis
- Missing data confirmation
- Issue detection
- Random sample for manual inspection
- Summary JSON for reports

Run after placing full_dataset.csv in dataset/:
    python notebooks/01_recipe1m_exploration.py

For a quick preview (first 10K rows only):
    python notebooks/01_recipe1m_exploration.py --quick

Or interactively in Jupyter:
    jupyter lab
"""

# %% Imports
import json
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))


from src.data.loader import get_recipe_sample, get_recipe_text, load_recipenlg
from src.data.statistics import (
    INFORMATIONAL_ISSUE_KEYS,
    compute_all_stats,
    compute_basic_stats,
    compute_ingredient_stats,
    compute_instruction_stats,
    compute_missing_stats,
    compute_ner_stats,
    compute_source_stats,
    identify_potential_issues,
)
from src.utils.reproducibility import record_environment, set_seed

# %% Configuration
SEED = 42
SAMPLE_SIZE = 100  # Recipes to sample for manual inspection
OUTPUT_DIR = project_root / "reports"
OUTPUT_DIR.mkdir(exist_ok=True)

# Quick mode: only load 10K rows for fast iteration on M3
QUICK_MODE = "--quick" in sys.argv
NROWS = 10_000 if QUICK_MODE else None

set_seed(SEED)

# %% Record environment
print("=" * 60)
print("FoodoBERT — Week 1: RecipeNLG Exploration")
print("=" * 60)
if QUICK_MODE:
    print("  [QUICK MODE: loading first 10,000 rows only]")
print()

env = record_environment(output_path=str(OUTPUT_DIR / "week1_environment.json"))
print(f"Platform: {env['platform']['system']} ({env['platform']['machine']})")
print(f"Python:   {env['python']['version'].split()[0]}")
print(f"Git:      {env['git']['commit'][:8]}{'*' if env['git']['dirty'] else ''}")
print()

# %% Load dataset
print("-" * 60)
print("LOADING DATASET")
print("-" * 60)

try:
    df = load_recipenlg(nrows=NROWS)
    print(f"\nSuccessfully loaded {len(df):,} recipes")
except FileNotFoundError as e:
    print(f"\n{e}")
    print("\n" + "=" * 60)
    print("ACTION REQUIRED: Download RecipeNLG from Kaggle first!")
    print("See: docs/recipenlg_acquisition_guide.md")
    print("=" * 60)
    sys.exit(1)

# %% Schema discovery
print("\n" + "-" * 60)
print("SCHEMA DISCOVERY")
print("-" * 60)

print(f"\nColumns ({len(df.columns)}):")
for col in df.columns:
    dtype = df[col].dtype
    non_null = df[col].notna().sum()
    sample_val = df[col].iloc[0]
    type_desc = type(sample_val).__name__
    print(f"  {col:15s} | {str(dtype):10s} | {type_desc:6s} | {non_null:,}/{len(df):,} non-null")

print("\nFirst record:")
first = df.iloc[0]
print(f"  id:           {first['id']}")
print(f"  title:        {first['title']}")
print(f"  source:       {first['source']}")
print(f"  ingredients:  {first['ingredients'][:3]}... ({len(first['ingredients'])} total)")
print(f"  instructions: {first['instructions'][:1]}... ({len(first['instructions'])} total)")
print(f"  ner:          {first['ner']}")
print(f"  link:         {first['link'][:50]}...")

# %% Source distribution
print("\n" + "-" * 60)
print("SOURCE DISTRIBUTION")
print("-" * 60)

source_stats = compute_source_stats(df)
if "error" not in source_stats:
    print()
    for source, count in source_stats["source_counts"].items():
        pct = source_stats["source_percentages"][source]
        print(f"  {source:12s}: {count:>12,} ({pct:.1f}%)")
    print(f"  {'Total':12s}: {source_stats['total']:>12,}")

# %% Basic statistics
print("\n" + "-" * 60)
print("BASIC STATISTICS")
print("-" * 60)

basic = compute_basic_stats(df)
print(f"\n  Total recipes:       {basic['total_recipes']:,}")
print(f"  Unique titles:       {basic.get('unique_titles', 'N/A'):,}")
print(f"  Duplicate title %:   {basic.get('duplicate_title_pct', 'N/A')}%")

# %% Ingredient statistics
print("\n" + "-" * 60)
print("INGREDIENT STATISTICS")
print("-" * 60)

ingr_stats = compute_ingredient_stats(df)
if "error" not in ingr_stats:
    print(f"\n  Total ingredient records:     {ingr_stats['total_ingredient_records']:,}")
    print(f"  Unique ingredient strings:    {ingr_stats['unique_ingredient_strings']:,}")
    print(f"  Avg per recipe:               {ingr_stats['avg_ingredients_per_recipe']}")
    print(f"  Min per recipe:               {ingr_stats['min_ingredients_per_recipe']}")
    print(f"  Max per recipe:               {ingr_stats['max_ingredients_per_recipe']}")
    print(f"  Median per recipe:            {ingr_stats['median_ingredients_per_recipe']}")
    print(f"  Recipes with 0 ingredients:   {ingr_stats['recipes_with_zero_ingredients']}")
    print("\n  Top 15 raw ingredient strings:")
    for ingr, count in ingr_stats["top_30_ingredients"][:15]:
        print(f"    {count:>10,}  {ingr}")

# %% Instruction statistics
print("\n" + "-" * 60)
print("INSTRUCTION STATISTICS")
print("-" * 60)

instr_stats = compute_instruction_stats(df)
if "error" not in instr_stats:
    print(f"\n  Total instruction steps:      {instr_stats['total_instruction_steps']:,}")
    print(f"  Avg steps per recipe:         {instr_stats['avg_steps_per_recipe']}")
    print(f"  Min steps per recipe:         {instr_stats['min_steps_per_recipe']}")
    print(f"  Max steps per recipe:         {instr_stats['max_steps_per_recipe']}")
    print(f"  Median steps per recipe:      {instr_stats['median_steps_per_recipe']}")
    print(f"  Recipes with 0 steps:         {instr_stats['recipes_with_zero_steps']}")
    print(f"  Avg words per step:           {instr_stats['avg_words_per_step']}")
    print(f"  Max words per step:           {instr_stats['max_words_per_step']}")
    print(f"  Avg instruction length (chr): {instr_stats['avg_recipe_instruction_length_chars']}")

# %% NER statistics
print("\n" + "-" * 60)
print("NER (EXTRACTED INGREDIENT NAMES) STATISTICS")
print("-" * 60)

ner_stats = compute_ner_stats(df)
if "error" not in ner_stats:
    print(f"\n  Total NER records:            {ner_stats['total_ner_records']:,}")
    print(f"  Unique NER terms:             {ner_stats['unique_ner_terms']:,}")
    print(f"  Avg NER per recipe:           {ner_stats['avg_ner_per_recipe']}")
    print(f"  Min NER per recipe:           {ner_stats['min_ner_per_recipe']}")
    print(f"  Max NER per recipe:           {ner_stats['max_ner_per_recipe']}")
    print(f"  Recipes with 0 NER:           {ner_stats['recipes_with_zero_ner']}")
    print("\n  Top 20 extracted ingredients (gazetteer):")
    for term, count in ner_stats["top_30_ner_terms"][:20]:
        print(f"    {count:>10,}  {term}")

# %% Missing data confirmation
print("\n" + "-" * 60)
print("MISSING DATA ANALYSIS")
print("-" * 60)

missing = compute_missing_stats(df)
print(f"\n  {'Field':<15s} | {'Missing':>10s} | {'Percentage':>10s}")
print(f"  {'-'*15}-+-{'-'*10}-+-{'-'*10}")
for field, info in missing.items():
    pct_str = f"{info['missing_pct']:.2f}%"
    print(f"  {field:<15s} | {info['missing_count']:>10,} | {pct_str:>10s}")

# %% Issue detection
print("\n" + "-" * 60)
print("POTENTIAL ISSUES")
print("-" * 60)

issues = identify_potential_issues(df)
print()
for issue, count in issues.items():
    if issue in INFORMATIONAL_ISSUE_KEYS:
        severity = "INFO"
    elif count > len(df) * 0.01:
        severity = "HIGH"
    elif count > 0:
        severity = "LOW"
    else:
        severity = "NONE"
    print(f"  [{severity:4s}] {issue:<35s}: {count:,}")

print(
    "\n  INFO rows are informational, not defects. 'expected_unicode' counts"
    "\n  legitimate culinary characters (degree symbols, accents, vulgar"
    "\n  fractions). Genuine encoding damage is counted under 'mojibake'."
)

# %% Random sample for manual inspection
print("\n" + "-" * 60)
print(f"MANUAL INSPECTION SAMPLE ({SAMPLE_SIZE} recipes)")
print("-" * 60)

sample = get_recipe_sample(df, n=SAMPLE_SIZE, seed=SEED)

# Save full sample as JSON for team to read
sample_output_path = OUTPUT_DIR / "manual_inspection_sample.json"
sample_records = []
for _, row in sample.iterrows():
    record = row.to_dict()
    # Ensure lists are serializable (they already are since they're parsed)
    sample_records.append(record)

with open(sample_output_path, "w") as f:
    json.dump(sample_records, f, indent=2, default=str)
print(f"\n  Saved {SAMPLE_SIZE} recipes to: {sample_output_path}")

# Print first 3 for quick preview
print(f"\n  Preview (first 3 of {SAMPLE_SIZE}):\n")
for _, recipe in sample.head(3).iterrows():
    text = get_recipe_text(recipe)
    print(text)
    print()

# %% NER vs ingredients comparison (unique to RecipeNLG)
print("-" * 60)
print("NER vs RAW INGREDIENTS COMPARISON")
print("-" * 60)
print("\n  The NER column provides cleaned ingredient names (no quantities/units).")
print("  This is our free gazetteer for Week 6 weak supervision.\n")

# Show a comparison for first recipe
first = df.iloc[0]
print(f"  Example recipe: {first['title']}")
print("  Raw ingredients:")
for ingr in first["ingredients"][:5]:
    print(f"    '{ingr}'")
print("  NER (extracted):")
for term in first["ner"][:5]:
    print(f"    '{term}'")
print("\n  Observation: NER strips quantities, units, and preparation states.")
print("  This confirms: quantities/units ARE embedded in ingredient strings,")
print("  and the NER column extracts just the ingredient names.")

# %% Save all statistics
print("\n" + "-" * 60)
print("SAVING RESULTS")
print("-" * 60)

all_stats = compute_all_stats(df)

stats_path = OUTPUT_DIR / "week1_statistics.json"
with open(stats_path, "w") as f:
    json.dump(all_stats, f, indent=2, default=str)
print(f"\n  Statistics saved to: {stats_path}")
print(f"  Environment saved to: {OUTPUT_DIR / 'week1_environment.json'}")
print(f"  Sample saved to: {sample_output_path}")

# %% Summary
print("\n" + "=" * 60)
print("WEEK 1 EXPLORATION COMPLETE")
print("=" * 60)
mode_note = " (quick mode — rerun without --quick for full dataset)" if QUICK_MODE else ""
print(f"""
Dataset: RecipeNLG ({len(df):,} recipes loaded){mode_note}
Sources: {source_stats.get('source_counts', {})}

Key findings:
  - {basic.get('unique_titles', '?'):,} unique titles ({basic.get('duplicate_title_pct', '?')}% duplicate)
  - {ingr_stats.get('avg_ingredients_per_recipe', '?')} avg ingredients per recipe
  - {instr_stats.get('avg_steps_per_recipe', '?')} avg steps per recipe
  - {ner_stats.get('unique_ner_terms', '?'):,} unique extracted ingredient terms (NER)
  - Quantities/units are embedded in ingredient strings (NER strips them)

Next steps:
  1. Read the {SAMPLE_SIZE} sampled recipes in {sample_output_path}
     Look for: malformed instructions, duplicates, unusual formatting,
     ingredient ambiguity, spelling variations, non-food words.

  2. Fill in reports/week1_dataset_report.md with the statistics above.

  3. Fill in docs/recipe1m_data_dictionary.md with actual values.

  4. Begin Week 2: duplicate analysis, quality assessment, split creation.
""")
