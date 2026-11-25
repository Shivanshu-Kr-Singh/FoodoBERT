"""
Week 2: RecipeNLG Data Quality Prevalence Analysis
===================================================

The Week 1 manual inspection read 100 recipes in full and found a set of
defect classes, including one critical silent corruption (fraction slashes
deleted from the ingredients field). This script measures how common each
class actually is across the corpus, so the Week 3 cleaning pipeline can be
scoped from evidence rather than from a 100-recipe sample.

Produces:
- Overall prevalence table for every defect class
- Per-domain breakdown, since corruption appeared domain-specific
- Per-source cross-tab (Gathered vs Recipes1M)
- Corpus loss estimates under three filtering strategies
- Sample offending records for verification

Run:
    python notebooks/02_quality_analysis.py                 # full corpus
    python notebooks/02_quality_analysis.py --sample 50000  # unbiased estimate
    python notebooks/02_quality_analysis.py --quick         # first 10K rows
    python notebooks/02_quality_analysis.py --nrows 500000

IMPORTANT: the corpus is ordered by source and domain, so the first N rows are
not representative. Prefer --sample, which loads everything and then draws a
random subset, when you want prevalence estimates without paying for the full
detector pass.

Outputs written to reports/:
    week2_quality_prevalence.json
    week2_quality_samples.json
    week2_quality_report.md
    week2_environment.json
"""

# %% Imports
import json
import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from collections import Counter

from src.data.loader import load_recipenlg
from src.data.quality import (
    assess_dataframe,
    detect_corrupted_fractions,
    detect_ner_garbage,
    extract_domain,
    summarize_assessment,
)
from src.utils.reproducibility import record_environment, set_seed

# %% Configuration
SEED = 42
OUTPUT_DIR = project_root / "reports"
OUTPUT_DIR.mkdir(exist_ok=True)

MIN_DOMAIN_RECORDS = 100  # avoid small-sample noise in per-domain rates
TOP_DOMAINS = 25
MAX_SAMPLES_PER_CLASS = 20

CORPUS_SIZE = 2_231_142

QUICK_MODE = "--quick" in sys.argv
NROWS = 10_000 if QUICK_MODE else None
if "--nrows" in sys.argv:
    NROWS = int(sys.argv[sys.argv.index("--nrows") + 1])

# Unbiased mode: load everything, then draw a random subset. The corpus is
# ordered by source and domain, so head-based slicing is not representative.
SAMPLE_SIZE = None
if "--sample" in sys.argv:
    SAMPLE_SIZE = int(sys.argv[sys.argv.index("--sample") + 1])
    NROWS = None

set_seed(SEED)


def fmt_pct(value: float) -> str:
    return f"{value:.3f}%"


def scaled(count: int, total: int) -> str:
    """Project a count onto the full corpus.

    Only meaningful for a random sample. Head-based slices are biased because
    the corpus is ordered by source and domain, so the projection is suppressed
    in that case.
    """
    if total >= CORPUS_SIZE:
        return ""
    if SAMPLE_SIZE is None:
        return "  (biased slice; do not extrapolate)"
    projected = round(CORPUS_SIZE * count / max(total, 1))
    return f"  (~{projected:,} corpus-wide)"


# %% Header
print("=" * 74)
print("FoodoBERT — Week 2: Data Quality Prevalence Analysis")
print("=" * 74)
if SAMPLE_SIZE:
    print(f"  [RANDOM SAMPLE: {SAMPLE_SIZE:,} records drawn from the full corpus]")
elif NROWS:
    print(f"  [HEAD SLICE: first {NROWS:,} rows]")
    print("  WARNING: the corpus is ordered by source and domain, so this slice")
    print("  is not representative. Use --sample N for unbiased estimates.")
print()

env = record_environment(output_path=str(OUTPUT_DIR / "week2_environment.json"))
print(f"Platform: {env['platform']['system']} ({env['platform']['machine']})")
print(f"Python:   {env['python']['version'].split()[0]}")
print(f"Git:      {env['git']['commit'][:8]}{'*' if env['git']['dirty'] else ''}")
print()

# %% Load
print("-" * 74)
print("LOADING DATASET")
print("-" * 74)

try:
    df = load_recipenlg(nrows=NROWS)
except FileNotFoundError as exc:
    print(f"\n{exc}")
    sys.exit(1)

loaded = len(df)
print(f"\nLoaded {loaded:,} recipes")

if SAMPLE_SIZE and SAMPLE_SIZE < loaded:
    df = df.sample(n=SAMPLE_SIZE, random_state=SEED).reset_index(drop=True)
    print(f"Drew a random sample of {len(df):,} records (seed {SEED})")

total = len(df)

# %% Assess
print("\n" + "-" * 74)
print("RUNNING DETECTORS")
print("-" * 74)
print("  Row-wise Python evaluation; expect several minutes on the full corpus.\n")

flags = assess_dataframe(df, show_progress=True)
summary = summarize_assessment(
    flags, top_domains=TOP_DOMAINS, min_domain_records=MIN_DOMAIN_RECORDS
)

# %% 1. Overall prevalence
print("\n" + "=" * 74)
print("1. OVERALL PREVALENCE")
print("=" * 74)
print(f"\n  {'Defect class':<32s} {'Records':>10s} {'% corpus':>10s}  {'Occurrences':>12s}")
print(f"  {'-' * 32} {'-' * 10} {'-' * 10}  {'-' * 12}")

for name, entry in summary["prevalence"].items():
    if name in ("has_expected_unicode", "any_critical_issue"):
        continue
    occurrences = entry.get("total_occurrences", "")
    occ_str = f"{occurrences:,}" if isinstance(occurrences, int) else ""
    print(
        f"  {name:<32s} {entry['records_affected']:>10,} "
        f"{fmt_pct(entry['pct_of_corpus']):>10s}  {occ_str:>12s}"
    )

# %% 2. Critical summary
print("\n" + "=" * 74)
print("2. CRITICAL ISSUE SUMMARY")
print("=" * 74)
print(
    f"\n  Records with at least one critical issue: "
    f"{summary['critical_records']:,} ({fmt_pct(summary['critical_pct'])})"
    f"{scaled(summary['critical_records'], total)}"
)
print("\n  Critical classes: corrupted fractions, NER punctuation/structural")
print("  garbage, paywall stubs, field contamination, multi-recipe records,")
print("  genuine mojibake.")

# %% 3. Corrupted fractions
print("\n" + "=" * 74)
print("3. CORRUPTED FRACTIONS  (the silent data-integrity defect)")
print("=" * 74)

frac_records = int((flags["n_corrupted_fractions"] > 0).sum())
frac_confirmed = int(flags["corrupted_fraction_confirmed"].sum())
frac_total = int(flags["n_corrupted_fractions"].sum())

print(f"\n  Records affected:            {frac_records:,} ({fmt_pct(100 * frac_records / max(total, 1))})")
print(f"  Total corrupted quantities:  {frac_total:,}")
print(f"  Cross-validated as certain:  {frac_confirmed:,}", end="")
if frac_records:
    print(f"  ({fmt_pct(100 * frac_confirmed / frac_records)} of affected)")
else:
    print()
print(f"{scaled(frac_records, total)}")

frac_domains = (
    flags.assign(has_frac=flags["n_corrupted_fractions"] > 0)
    .groupby("domain")
    .agg(records=("has_frac", "size"), affected=("has_frac", "sum"))
)
frac_domains = frac_domains[frac_domains["records"] >= MIN_DOMAIN_RECORDS].copy()
frac_domains["rate"] = 100 * frac_domains["affected"] / frac_domains["records"]
frac_domains = frac_domains.sort_values("rate", ascending=False).head(15)

if not frac_domains.empty:
    print(f"\n  Top domains by corruption rate (min {MIN_DOMAIN_RECORDS} records):")
    print(f"    {'Domain':<28s} {'Records':>9s} {'Affected':>9s} {'Rate':>9s}")
    print(f"    {'-' * 28} {'-' * 9} {'-' * 9} {'-' * 9}")
    for domain, row in frac_domains.iterrows():
        print(
            f"    {str(domain):<28s} {int(row['records']):>9,} "
            f"{int(row['affected']):>9,} {fmt_pct(row['rate']):>9s}"
        )

# %% 4. NER garbage
print("\n" + "=" * 74)
print("4. NER GAZETTEER GARBAGE  (blocks Week 6 weak supervision)")
print("=" * 74)

ner_categories = [
    ("ner_punctuation_only", "punctuation / too short"),
    ("ner_unit_only", "bare unit as ingredient"),
    ("ner_unit_prefixed", "unit prefix on real food"),
    ("ner_structural", "section header as food"),
    ("ner_unbalanced_parens", "unterminated parenthesis"),
    ("n_ner_duplicates", "duplicate terms in record"),
]

print(f"\n  {'Category':<32s} {'Records':>10s} {'% corpus':>10s}")
print(f"  {'-' * 32} {'-' * 10} {'-' * 10}")
for column, label in ner_categories:
    affected = int((flags[column] > 0).sum())
    print(f"  {label:<32s} {affected:>10,} {fmt_pct(100 * affected / max(total, 1)):>10s}")

garbage_counter: Counter[str] = Counter()
for terms in df["ner"]:
    found = detect_ner_garbage(terms)
    for key in ("punctuation_only", "single_char", "unit_only", "structural"):
        for term in found[key]:
            garbage_counter[term] += 1

if garbage_counter:
    print("\n  Most frequent garbage terms across the corpus:")
    for term, count in garbage_counter.most_common(30):
        print(f"    {count:>9,}  {term!r}")

# %% 5. Stub recipes
print("\n" + "=" * 74)
print("5. PAYWALL / REFERRAL STUBS")
print("=" * 74)

stub_records = int(flags["is_stub"].sum())
print(f"\n  Records with no usable method: {stub_records:,} "
      f"({fmt_pct(100 * stub_records / max(total, 1))}){scaled(stub_records, total)}")

stub_domains = (
    flags.groupby("domain")
    .agg(records=("is_stub", "size"), affected=("is_stub", "sum"))
)
stub_domains = stub_domains[stub_domains["affected"] > 0].copy()
stub_domains["rate"] = 100 * stub_domains["affected"] / stub_domains["records"]
stub_domains = stub_domains.sort_values("affected", ascending=False).head(15)

if not stub_domains.empty:
    print("\n  Domains contributing stubs:")
    print(f"    {'Domain':<28s} {'Records':>9s} {'Stubs':>9s} {'Rate':>9s}")
    print(f"    {'-' * 28} {'-' * 9} {'-' * 9} {'-' * 9}")
    for domain, row in stub_domains.iterrows():
        print(
            f"    {str(domain):<28s} {int(row['records']):>9,} "
            f"{int(row['affected']):>9,} {fmt_pct(row['rate']):>9s}"
        )

# %% 6. Field contamination
print("\n" + "=" * 74)
print("6. FIELD CONTAMINATION")
print("=" * 74)

instr_in_ingr = int((flags["instruction_in_ingredients"] > 0).sum())
ingr_in_instr = int((flags["ingredient_in_instructions"] > 0).sum())
multi = int(flags["is_multi_recipe"].sum())
headers = int((flags["n_header_steps"] > 0).sum())

print(f"\n  Instruction text inside ingredients: {instr_in_ingr:,} "
      f"({fmt_pct(100 * instr_in_ingr / max(total, 1))})")
print(f"  Ingredient lines inside instructions: {ingr_in_instr:,} "
      f"({fmt_pct(100 * ingr_in_instr / max(total, 1))})")
print(f"  Headers/attributions as steps:        {headers:,} "
      f"({fmt_pct(100 * headers / max(total, 1))})")
print(f"  Several recipes in one record:        {multi:,} "
      f"({fmt_pct(100 * multi / max(total, 1))})")

# %% 7. Encoding
print("\n" + "=" * 74)
print("7. ENCODING  (correcting the Week 1 false alarm)")
print("=" * 74)

expected_unicode = int(flags["has_expected_unicode"].sum())
mojibake = int(flags["has_mojibake"].sum())

print(f"\n  Legitimate culinary Unicode: {expected_unicode:,} "
      f"({fmt_pct(100 * expected_unicode / max(total, 1))})  <- NOT a defect")
print(f"  Genuine mojibake:            {mojibake:,} "
      f"({fmt_pct(100 * mojibake / max(total, 1))})  <- real damage")
print("\n  Week 1 reported 549,576 records (24.6%) as 'non_ascii_chars' at HIGH")
print("  severity. Those were degree symbols, accented terms such as 'saute'")
print("  and vulgar fractions, all valid text. Only the mojibake figure above")
print("  represents actual corruption.")

# %% 8. By source
print("\n" + "=" * 74)
print("8. BY SOURCE  (Gathered vs Recipes1M)")
print("=" * 74)

critical_flags = [
    ("n_corrupted_fractions", "corrupted fractions"),
    ("ner_punctuation_only", "NER punctuation garbage"),
    ("ner_structural", "NER structural garbage"),
    ("is_stub", "stubs"),
    ("instruction_in_ingredients", "instr in ingredients"),
    ("ingredient_in_instructions", "ingr in instructions"),
    ("is_multi_recipe", "multi-recipe"),
    ("has_mojibake", "mojibake"),
]

sources = sorted(summary["by_source"].keys())
if sources:
    header = f"\n  {'Defect class':<26s}"
    for source in sources:
        header += f" {source:>20s}"
    print(header)
    print(f"  {'-' * 26}" + "".join(f" {'-' * 20}" for _ in sources))

    for column, label in critical_flags:
        line = f"  {label:<26s}"
        for source in sources:
            entry = summary["by_source"][source].get(column, {})
            affected = entry.get("records_affected", 0)
            pct = entry.get("pct", 0.0)
            line += f" {affected:>11,} {pct:>7.3f}%"
        print(line)

    print("\n  Record counts: " + ", ".join(
        f"{s} {summary['by_source'][s]['records']:,}" for s in sources
    ))

# %% 9. By domain
print("\n" + "=" * 74)
print(f"9. BY DOMAIN  (top {TOP_DOMAINS} by record count, min {MIN_DOMAIN_RECORDS})")
print("=" * 74)

if summary["by_domain"]:
    print(f"\n  {'Domain':<26s} {'Records':>9s} {'Fract':>8s} {'Stub':>8s} "
          f"{'NER':>8s} {'OCR':>8s} {'Critical':>9s}")
    print(f"  {'-' * 26} {'-' * 9} {'-' * 8} {'-' * 8} {'-' * 8} {'-' * 8} {'-' * 9}")
    ordered = sorted(
        summary["by_domain"].items(), key=lambda kv: kv[1]["records"], reverse=True
    )
    for domain, stats in ordered:
        print(
            f"  {domain:<26s} {stats['records']:>9,} "
            f"{stats['corrupted_fraction_pct']:>7.2f}% "
            f"{stats['stub_pct']:>7.2f}% "
            f"{stats['ner_garbage_pct']:>7.2f}% "
            f"{stats['ocr_artifact_pct']:>7.2f}% "
            f"{stats['critical_pct']:>8.2f}%"
        )

# %% 10. Corpus loss estimates
print("\n" + "=" * 74)
print("10. CORPUS LOSS UNDER FILTERING STRATEGIES")
print("=" * 74)

strategy_a = flags["is_stub"]
strategy_b = (
    strategy_a
    | flags["is_multi_recipe"]
    | (flags["instruction_in_ingredients"] > 0)
    | (flags["ingredient_in_instructions"] > 0)
)
# Unrepairable = corrupted fractions present but none cross-validated,
# so the repair would rest on the heuristic alone.
unrepairable = (flags["n_corrupted_fractions"] > 0) & (
    ~flags["corrupted_fraction_confirmed"]
)
strategy_c = strategy_b | unrepairable

for label, mask, description in [
    ("A", strategy_a, "drop stubs only"),
    ("B", strategy_b, "drop stubs + multi-recipe + field contamination"),
    ("C", strategy_c, "strategy B + unconfirmed corrupted fractions"),
]:
    dropped = int(mask.sum())
    retained = total - dropped
    print(
        f"\n  Strategy {label}: {description}"
        f"\n    dropped  {dropped:>10,} ({fmt_pct(100 * dropped / max(total, 1))})"
        f"\n    retained {retained:>10,} ({fmt_pct(100 * retained / max(total, 1))})"
        f"{scaled(retained, total)}"
    )

print("\n  Note: corrupted fractions are repairable in place, so strategy C is a")
print("  conservative upper bound rather than a recommendation.")

# %% Sample offenders for verification
print("\n" + "=" * 74)
print("WRITING OUTPUTS")
print("=" * 74)

sample_masks = {
    "corrupted_fractions": flags["n_corrupted_fractions"] > 0,
    "corrupted_fractions_confirmed": flags["corrupted_fraction_confirmed"],
    "ner_punctuation_garbage": flags["ner_punctuation_only"] > 0,
    "ner_structural_garbage": flags["ner_structural"] > 0,
    "stub_recipes": flags["is_stub"],
    "instruction_in_ingredients": flags["instruction_in_ingredients"] > 0,
    "ingredient_in_instructions": flags["ingredient_in_instructions"] > 0,
    "multi_recipe": flags["is_multi_recipe"],
    "header_steps": flags["n_header_steps"] > 0,
    "mojibake": flags["has_mojibake"],
    "tab_chars": flags["has_tab_chars"],
    "ocr_artifacts": flags["n_ocr_artifacts"] > 0,
    "truncated_strings": flags["n_truncated_strings"] > 0,
    "ghost_ingredients": flags["n_ghost_ingredients"] > 0,
}

samples: dict[str, list] = {}
for label, mask in sample_masks.items():
    matching = df[mask.to_numpy()].head(MAX_SAMPLES_PER_CLASS)
    records = []
    for _, row in matching.iterrows():
        record = {
            "id": int(row["id"]),
            "title": row["title"],
            "link": row["link"],
            "domain": extract_domain(row["link"]),
            "source": row["source"],
            "ingredients": row["ingredients"],
            "instructions": row["instructions"],
            "ner": row["ner"],
        }
        if label.startswith("corrupted_fractions"):
            record["fraction_findings"] = [
                {
                    "ingredient": ingredient,
                    "matched": f["matched"],
                    "suggested": f["suggested"],
                    "confidence": f["confidence"],
                }
                for ingredient in row["ingredients"]
                for f in detect_corrupted_fractions(ingredient)
            ]
        records.append(record)
    samples[label] = records

samples_path = OUTPUT_DIR / "week2_quality_samples.json"
with open(samples_path, "w") as fh:
    json.dump(samples, fh, indent=2, default=str)
print(f"\n  Sample offenders  -> {samples_path}")

# %% Prevalence JSON
prevalence_payload = {
    "run": {
        "records_analysed": total,
        "mode": (
            "random_sample"
            if SAMPLE_SIZE
            else "head_slice"
            if NROWS
            else "full_corpus"
        ),
        "representative": SAMPLE_SIZE is not None or NROWS is None,
        "sample_size": SAMPLE_SIZE,
        "nrows_requested": NROWS,
        "full_corpus_size": CORPUS_SIZE,
        "seed": SEED,
        "min_domain_records": MIN_DOMAIN_RECORDS,
    },
    "summary": summary,
    "corrupted_fractions": {
        "records_affected": frac_records,
        "total_quantities": frac_total,
        "cross_validated": frac_confirmed,
        "top_domains": [
            {
                "domain": str(domain),
                "records": int(row["records"]),
                "affected": int(row["affected"]),
                "rate_pct": round(float(row["rate"]), 3),
            }
            for domain, row in frac_domains.iterrows()
        ],
    },
    "ner_garbage_top_terms": garbage_counter.most_common(50),
    "encoding": {
        "expected_unicode_records": expected_unicode,
        "mojibake_records": mojibake,
        "week1_false_alarm_count": 549_576,
    },
    "filtering_strategies": {
        "a_stubs_only": int(strategy_a.sum()),
        "b_stubs_multirecipe_contamination": int(strategy_b.sum()),
        "c_b_plus_unconfirmed_fractions": int(strategy_c.sum()),
    },
}

prevalence_path = OUTPUT_DIR / "week2_quality_prevalence.json"
with open(prevalence_path, "w") as fh:
    json.dump(prevalence_payload, fh, indent=2, default=str)
print(f"  Prevalence JSON   -> {prevalence_path}")

# %% Markdown report
lines: list[str] = [
    "# Week 2 Report: RecipeNLG Data Quality Prevalence",
    "",
    f"**Records analysed:** {total:,} of {CORPUS_SIZE:,}",
    "**Sampling:** "
    + (
        f"random sample, seed {SEED} — representative"
        if SAMPLE_SIZE
        else "head slice — NOT representative, the corpus is ordered by domain"
        if NROWS
        else "full corpus"
    ),
    "",
    "Measured with `src/data/quality.py`. Defect classes were identified by",
    "reading 100 sampled recipes in full during Week 1; this report establishes",
    "how common each one is so the Week 3 pipeline can be scoped from evidence.",
    "",
    "## Overall prevalence",
    "",
    "| Defect class | Records | % of corpus | Occurrences |",
    "|---|---:|---:|---:|",
]

for name, entry in summary["prevalence"].items():
    if name in ("has_expected_unicode", "any_critical_issue"):
        continue
    occurrences = entry.get("total_occurrences", "")
    occ = f"{occurrences:,}" if isinstance(occurrences, int) else "—"
    lines.append(
        f"| {name} | {entry['records_affected']:,} | "
        f"{entry['pct_of_corpus']:.3f}% | {occ} |"
    )

lines += [
    "",
    f"**Records with at least one critical issue:** {summary['critical_records']:,} "
    f"({summary['critical_pct']:.3f}%)",
    "",
    "## Corrupted fractions",
    "",
    "Fraction slashes were deleted from the ingredients field, so `12 cup` means",
    "half a cup. A naive parser reads it as twelve cups, a 24x error.",
    "",
    f"- Records affected: **{frac_records:,}** "
    f"({100 * frac_records / max(total, 1):.3f}%)",
    f"- Total corrupted quantities: **{frac_total:,}**",
    f"- Cross-validated against instruction text: **{frac_confirmed:,}**",
    "",
]

if not frac_domains.empty:
    lines += [
        f"### Top domains by corruption rate (min {MIN_DOMAIN_RECORDS} records)",
        "",
        "| Domain | Records | Affected | Rate |",
        "|---|---:|---:|---:|",
    ]
    for domain, row in frac_domains.iterrows():
        lines.append(
            f"| {domain} | {int(row['records']):,} | "
            f"{int(row['affected']):,} | {row['rate']:.3f}% |"
        )
    lines.append("")

lines += [
    "## NER gazetteer garbage",
    "",
    "The NER column is the planned Week 6 weak-supervision label source, so",
    "these defects would propagate directly into training labels.",
    "",
    "| Category | Records | % of corpus |",
    "|---|---:|---:|",
]
for column, label in ner_categories:
    affected = int((flags[column] > 0).sum())
    lines.append(
        f"| {label} | {affected:,} | {100 * affected / max(total, 1):.3f}% |"
    )

if garbage_counter:
    lines += [
        "",
        "### Most frequent garbage terms",
        "",
        "| Term | Occurrences |",
        "|---|---:|",
    ]
    for term, count in garbage_counter.most_common(30):
        safe = str(term).replace("|", "\\|").replace("`", "")
        lines.append(f"| `{safe}` | {count:,} |")

lines += [
    "",
    "## Encoding: correcting the Week 1 false alarm",
    "",
    f"- Legitimate culinary Unicode: **{expected_unicode:,}** "
    f"({100 * expected_unicode / max(total, 1):.3f}%) — not a defect",
    f"- Genuine mojibake: **{mojibake:,}** "
    f"({100 * mojibake / max(total, 1):.3f}%) — real damage",
    "",
    "Week 1 flagged 549,576 records (24.6%) as `non_ascii_chars` at HIGH",
    "severity. Those were degree symbols, accented culinary terms and vulgar",
    "fractions. The counter has been split so the two are no longer conflated.",
    "",
    "## By source",
    "",
]

if sources:
    lines.append("| Defect class | " + " | ".join(sources) + " |")
    lines.append("|---" + "|---:" * len(sources) + "|")
    for column, label in critical_flags:
        row_cells = []
        for source in sources:
            entry = summary["by_source"][source].get(column, {})
            row_cells.append(
                f"{entry.get('records_affected', 0):,} ({entry.get('pct', 0.0):.3f}%)"
            )
        lines.append(f"| {label} | " + " | ".join(row_cells) + " |")
    lines.append("")

if summary["by_domain"]:
    lines += [
        f"## By domain (top {TOP_DOMAINS}, min {MIN_DOMAIN_RECORDS} records)",
        "",
        "| Domain | Records | Fractions | Stubs | NER garbage | OCR | Critical |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    ordered = sorted(
        summary["by_domain"].items(), key=lambda kv: kv[1]["records"], reverse=True
    )
    for domain, stats in ordered:
        lines.append(
            f"| {domain} | {stats['records']:,} | "
            f"{stats['corrupted_fraction_pct']:.2f}% | {stats['stub_pct']:.2f}% | "
            f"{stats['ner_garbage_pct']:.2f}% | {stats['ocr_artifact_pct']:.2f}% | "
            f"{stats['critical_pct']:.2f}% |"
        )
    lines.append("")

lines += [
    "## Corpus loss under filtering strategies",
    "",
    "| Strategy | Description | Dropped | Retained |",
    "|---|---|---:|---:|",
]
for label, mask, description in [
    ("A", strategy_a, "drop stubs only"),
    ("B", strategy_b, "drop stubs + multi-recipe + field contamination"),
    ("C", strategy_c, "B + unconfirmed corrupted fractions"),
]:
    dropped = int(mask.sum())
    lines.append(
        f"| {label} | {description} | {dropped:,} "
        f"({100 * dropped / max(total, 1):.3f}%) | {total - dropped:,} |"
    )

lines += [
    "",
    "Corrupted fractions are repairable in place via `src/data/repair.py`, so",
    "strategy C is a conservative upper bound rather than a recommendation.",
    "",
    "## Recommended Week 3 actions",
    "",
]

recommendations: list[str] = []
if frac_records:
    recommendations.append(
        f"**Repair fractions before any quantity parsing.** {frac_records:,} records "
        f"({100 * frac_records / max(total, 1):.3f}%) carry at least one corrupted "
        f"quantity. Apply `repair_fractions` at high confidence and keep the "
        f"originals for the Week 14 ablation."
    )
if int((flags["n_ner_garbage"] > 0).sum()):
    ner_affected = int((flags["n_ner_garbage"] > 0).sum())
    recommendations.append(
        f"**Clean the NER gazetteer before Week 6.** {ner_affected:,} records "
        f"({100 * ner_affected / max(total, 1):.3f}%) contain at least one "
        f"defective term. Run `clean_ner_list` and keep the dropped-term log."
    )
if stub_records:
    recommendations.append(
        f"**Filter stubs from the pretraining corpus.** {stub_records:,} records "
        f"have no usable method and contribute no culinary language."
    )
if multi:
    recommendations.append(
        f"**Quarantine multi-recipe records.** {multi:,} records hold several "
        f"recipes at once and would produce nonsense nodes in the Week 12 KG."
    )
if mojibake:
    recommendations.append(
        f"**Fix {mojibake:,} genuinely mojibake records**, and leave the "
        f"{expected_unicode:,} records with legitimate culinary Unicode alone."
    )
else:
    recommendations.append(
        "**No mojibake found.** Preserve culinary Unicode as-is; the Week 1 "
        "non-ASCII alarm was a false positive."
    )
recommendations.append(
    "**Treat ghost ingredients as signal, not just noise.** They are exactly the "
    "inconsistency the Week 13 neuro-symbolic validation loop is designed to catch."
)

for index, recommendation in enumerate(recommendations, start=1):
    lines.append(f"{index}. {recommendation}")

lines.append("")

report_path = OUTPUT_DIR / "week2_quality_report.md"
with open(report_path, "w") as fh:
    fh.write("\n".join(lines))
print(f"  Markdown report   -> {report_path}")

# %% Closing recommendations
print("\n" + "=" * 74)
print("RECOMMENDED WEEK 3 ACTIONS")
print("=" * 74)
print()
for index, recommendation in enumerate(recommendations, start=1):
    plain = recommendation.replace("**", "")
    print(f"  {index}. {plain}")
print()
print("=" * 74)
print("WEEK 2 QUALITY ANALYSIS COMPLETE")
print("=" * 74)
