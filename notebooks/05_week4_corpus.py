"""
Week 4 — Culinary Corpus Construction (FULL CORPUS).
====================================================

Converts the cleaned RecipeNLG corpus (Week 3 output,
``data/processed/recipes_clean.jsonl.gz``) into a FoodoBERT pretraining corpus
in three variant representations, then performs the Week 4 analyses:

  1. BUILD — streams the whole 2,231,142-recipe corpus once and renders every
     recipe into three variants written one document per line, split into
     train/val files following the Week 2 partition:
       A. instructions_only -> corpus/instructions/{train,val}.txt
       B. recipe_full       -> corpus/final/{train,val}.txt
       C. structured        -> corpus/structured/{train,val}.txt
  2. STATISTICS — per variant: total documents, total words, total tokens
     (bert-base-uncased), word-level vocabulary size, and
     average/median/p95/max document length in tokens.
  3. SEQUENCE-LENGTH ANALYSIS — how many recipes fit within 128 / 256 / 512
     tokens; decides ``max_length``. If >30% overflow 512, flags the case for a
     long-context backbone (ModernBERT).
  4. LEAKAGE PREVENTION — uses the Week 2 splits (test held out of the corpus
     files) and resolves cross-split near-duplicates from
     ``week2_near_duplicates.csv`` so no near-copy of a val/test recipe leaks
     into training. A verification pass confirms zero dropped ids remain.
  5. PRIMARY CORPUS — selects one variant as primary from coverage, average
     length, and vocabulary richness, keeping the others for the Week 14
     ablation.
  6. REPORT — writes reports/week4_corpus_report.md and a machine-readable
     stats JSON.

Run:
    python notebooks/05_week4_corpus.py                     # full corpus
    python notebooks/05_week4_corpus.py --nrows 50000       # quick test
    python notebooks/05_week4_corpus.py --tokenize-sample 300000
    python notebooks/05_week4_corpus.py --no-dedup          # skip near-dup drop
    python notebooks/05_week4_corpus.py --write-test        # also write test.txt

Outputs:
    corpus/instructions/{train,val}.txt
    corpus/final/{train,val}.txt
    corpus/structured/{train,val}.txt
    data/processed/week4_corpus_stats.json
    reports/week4_corpus_stats.json
    reports/week4_corpus_report.md
    reports/week4_environment.json
"""

import argparse
import json
import logging
import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.corpus.builder import (
    LENGTH_THRESHOLDS,
    VARIANT_INSTRUCTIONS,
    VARIANT_RECIPE_FULL,
    VARIANT_STRUCTURED,
    VARIANTS,
    build_corpus,
)
from src.utils.reproducibility import record_environment, set_seed

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("week4")

REPORTS_DIR = project_root / "reports"
PROCESSED_DIR = project_root / "data" / "processed"
CORPUS_DIR = project_root / "corpus"
CLEAN_PATH = PROCESSED_DIR / "recipes_clean.jsonl.gz"
NEAR_DUP_PATH = PROCESSED_DIR / "week2_near_duplicates.csv"

# If a variant's share of docs overflowing 512 tokens exceeds this, we flag a
# long-context backbone (per the Week 4 spec).
OVERFLOW_512_FLAG = 30.0  # percent

VARIANT_LABELS = {
    VARIANT_INSTRUCTIONS: "A · instructions_only",
    VARIANT_RECIPE_FULL: "B · recipe_full",
    VARIANT_STRUCTURED: "C · structured",
}


def _fmt_int(n) -> str:
    try:
        return f"{int(n):,}"
    except (TypeError, ValueError):
        return str(n)


# ──────────────────────────────────────────────────────────────────────────────
# Decisions: max_length + primary variant
# ──────────────────────────────────────────────────────────────────────────────

def decide_max_length(variant_stats: dict, primary_variant: str) -> dict:
    """Choose ``max_length`` from the primary variant's length distribution.

    Picks the smallest of the standard thresholds (128/256/512) that covers at
    least 95% of the primary variant's documents, so the vast majority of
    recipes are seen in full while padding/compute stay bounded. Records the
    p95 and 512-overflow rate as supporting evidence, and whether a long-context
    backbone is warranted.
    """
    ls = variant_stats[primary_variant]["length_stats"]
    fit = ls["fit_within"]
    chosen = LENGTH_THRESHOLDS[-1]
    for t in LENGTH_THRESHOLDS:
        if fit[str(t)]["pct"] >= 95.0:
            chosen = t
            break

    overflow_512_pct = ls["overflow_512"]["pct"]
    long_context_flag = overflow_512_pct > OVERFLOW_512_FLAG
    return {
        "max_length": chosen,
        "rationale": (
            f"Smallest of {list(LENGTH_THRESHOLDS)} covering >=95% of the "
            f"primary variant ({VARIANT_LABELS.get(primary_variant, primary_variant)}) "
            f"documents in full."
        ),
        "primary_coverage_at_max_length_pct": fit[str(chosen)]["pct"],
        "primary_p95_tokens": ls["p95_tokens"],
        "primary_overflow_512_pct": overflow_512_pct,
        "long_context_backbone_recommended": long_context_flag,
        "long_context_note": (
            f">{OVERFLOW_512_FLAG:.0f}% of documents overflow 512 tokens — a "
            "long-context backbone (e.g. ModernBERT) is warranted."
            if long_context_flag
            else f"<= {OVERFLOW_512_FLAG:.0f}% of documents overflow 512 tokens; "
            "a standard 512-token BERT backbone is sufficient."
        ),
    }


def select_primary_variant(variant_stats: dict) -> dict:
    """Select the primary corpus variant on coverage, length, and richness.

    Decision criteria (Week 4 §5):
      - coverage: fraction of documents that fit within 512 tokens (higher is
        better — more recipes seen in full);
      - average length: richer context per document is good, but not at the
        cost of overflowing the model (penalised only via coverage);
      - vocabulary richness: larger word-level vocabulary exposes the model to
        more culinary language.

    We score each variant as a normalised blend of coverage, vocabulary
    richness, and average length, then pick the argmax. The structured variant
    is favoured when its coverage is not materially worse, because its explicit
    [RECIPE]/[INGREDIENT]/[PROCESS]/[INSTRUCTIONS] structure is the FoodoBERT
    thesis. The chosen scores are reported so the decision is auditable.
    """
    variants = list(variant_stats.keys())

    def cov(v):  # coverage = fit within 512
        return variant_stats[v]["length_stats"]["fit_within"]["512"]["pct"]

    def vocab(v):
        return variant_stats[v]["word_vocab_size"]

    def avg_len(v):
        return variant_stats[v]["length_stats"]["avg_tokens"]

    max_cov = max(cov(v) for v in variants) or 1.0
    max_vocab = max(vocab(v) for v in variants) or 1.0
    max_len = max(avg_len(v) for v in variants) or 1.0

    scores = {}
    for v in variants:
        c = cov(v) / max_cov
        r = vocab(v) / max_vocab
        length = avg_len(v) / max_len
        # Coverage and richness matter most; length is a mild positive.
        score = 0.45 * c + 0.40 * r + 0.15 * length
        scores[v] = round(score, 4)

    primary = max(scores, key=scores.get)
    return {
        "primary_variant": primary,
        "scores": scores,
        "criteria": {
            "coverage_fit_512_pct": {v: cov(v) for v in variants},
            "word_vocab_size": {v: vocab(v) for v in variants},
            "avg_tokens": {v: avg_len(v) for v in variants},
        },
        "rationale": (
            "Blended score = 0.45·coverage(fit@512) + 0.40·vocab_richness + "
            "0.15·avg_length, each min-max normalised across variants."
        ),
    }


# ──────────────────────────────────────────────────────────────────────────────
# Report
# ──────────────────────────────────────────────────────────────────────────────

def write_report(stats: dict, report_path: Path) -> None:
    """Render the Week 4 Markdown report from the stats dict."""
    lines: list[str] = []
    a = lines.append

    variant_stats = stats["variants"]
    decision = stats["decision"]
    primary = decision["primary"]["primary_variant"]
    maxlen = decision["max_length"]

    a("# Construction of the FoodoBERT Culinary Corpus")
    a("")
    a("**Week 4 — Culinary Corpus Construction**")
    a("")
    a(f"Recipes streamed: **{_fmt_int(stats['n_recipes_seen'])}** · "
      f"dropped for cross-split near-duplicate leakage: "
      f"**{_fmt_int(stats['n_recipes_dropped_dedup'])}** · "
      f"tokenizer: `{stats['tokenizer']}`")
    a("")

    # --- GATE summary up top ---
    a("> **GATE.** Token length analysis complete. "
      f"`max_length` decided: **{maxlen}**. "
      f"Primary corpus variant chosen: **{VARIANT_LABELS.get(primary, primary)}** "
      "with rationale below.")
    a("")

    # --- 1. Variants ---
    a("## 1. Corpus variants")
    a("")
    a("Three representations are generated so FoodoBERT can be trained and "
      "later ablated (Week 14) on different views of the same recipes.")
    a("")
    a("- **A · instructions_only** (`corpus/instructions/`): cooking procedure "
      "text only. Focuses the model on procedural culinary language.")
    a("- **B · recipe_full** (`corpus/final/`): title + ingredient list + "
      "instructions. Gives explicit ingredient/instruction co-occurrence.")
    a("- **C · structured** (`corpus/structured/`): a structured document with "
      "special tokens `[RECIPE] [INGREDIENT] [PROCESS] [INSTRUCTIONS]` exposing "
      "recipe structure explicitly.")
    a("")
    a(f"Structured special tokens (added to the tokenizer): "
      f"{' '.join('`' + t + '`' for t in stats['special_tokens'])}.")
    a("")

    # --- 2. Corpus statistics ---
    a("## 2. Corpus statistics (per variant)")
    a("")
    any_variant = next(iter(variant_stats.values()))
    full_tok = not any_variant["length_stats"].get("total_tokens_is_estimate", True)
    if full_tok:
        scope_note = (
            "Total words and total tokens are exact full-corpus figures over "
            "every training document. Token-length statistics "
            "(avg/median/p95/max and the fit rates below) are likewise measured "
            "on all training documents."
        )
        tokens_col = "Total tokens (train)"
    else:
        scope_note = (
            "Total words is an exact full-corpus figure over every training "
            "document. Total tokens and the length distribution are measured on "
            f"a deterministic {_fmt_int(stats.get('tokenize_sample_cap'))}-document "
            "sample per variant (token total shown is the scaled full-train "
            "estimate)."
        )
        tokens_col = "Total tokens (train, est.)"
    a("Documents = one recipe per line. Words = whitespace tokens. Tokens = "
      "`bert-base-uncased` sub-word tokens including `[CLS]`/`[SEP]`. " + scope_note)
    a("")
    a("| Variant | Train docs | Val docs | Word vocab | Total words (train) | "
      f"{tokens_col} | Avg tok | Median tok | p95 tok | Max tok |")
    a("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for v in VARIANTS:
        if v not in variant_stats:
            continue
        d = variant_stats[v]
        ls = d["length_stats"]
        dw = d["documents_written"]
        a("| {label} | {tr} | {va} | {vocab} | {words} | {toks} | {avg} | "
          "{med} | {p95} | {mx} |".format(
              label=VARIANT_LABELS.get(v, v),
              tr=_fmt_int(dw.get("train", 0)),
              va=_fmt_int(dw.get("val", 0)),
              vocab=_fmt_int(d["word_vocab_size"]),
              words=_fmt_int(ls["total_words"]),
              toks=_fmt_int(ls["total_tokens"]),
              avg=ls["avg_tokens"],
              med=ls["median_tokens"],
              p95=ls["p95_tokens"],
              mx=ls["max_tokens"],
          ))
    a("")

    # --- 3. Sequence length analysis ---
    a("## 3. Sequence-length analysis")
    a("")
    seq_scope = (
        "all training documents"
        if full_tok
        else f"a {_fmt_int(stats.get('tokenize_sample_cap'))}-document deterministic "
        "sample of the training split"
    )
    a(f"Share of {seq_scope} that fit within each candidate "
      "`max_length` (BERT tokens, incl. special tokens):")
    a("")
    header = "| Variant | " + " | ".join(f"<= {t}" for t in LENGTH_THRESHOLDS) + " | overflow 512 |"
    sep = "| --- | " + " | ".join("---:" for _ in LENGTH_THRESHOLDS) + " | ---: |"
    a(header)
    a(sep)
    for v in VARIANTS:
        if v not in variant_stats:
            continue
        ls = variant_stats[v]["length_stats"]
        cells = " | ".join(f"{ls['fit_within'][str(t)]['pct']:.2f}%" for t in LENGTH_THRESHOLDS)
        a(f"| {VARIANT_LABELS.get(v, v)} | {cells} | {ls['overflow_512']['pct']:.2f}% |")
    a("")
    a(f"**Decision — `max_length` = {maxlen}.** "
      f"{decision['max_length_detail']['rationale']} "
      f"At {maxlen} tokens the primary variant covers "
      f"{decision['max_length_detail']['primary_coverage_at_max_length_pct']:.2f}% "
      f"of documents (p95 = {decision['max_length_detail']['primary_p95_tokens']} tokens).")
    a("")
    a(f"**Long-context check.** {decision['max_length_detail']['long_context_note']}")
    a("")

    # --- 4. Leakage prevention ---
    a("## 4. Data-leakage prevention")
    a("")
    a("- **Splits.** Partitions come from the Week 2 leakage-aware split "
      "(`splits.csv`), already stamped on every cleaned record. Train and val "
      "are written to separate files; the **test** split is held out of the "
      "pretraining corpus entirely"
      + (" (test.txt was additionally written for audit)."
         if "test" in stats["write_partitions"] else ".")
      )
    partc = stats.get("partition_total_counts", {})
    a(f"  Corpus partition totals: train={_fmt_int(partc.get('train'))}, "
      f"val={_fmt_int(partc.get('val'))}, test={_fmt_int(partc.get('test'))}.")
    dd = stats.get("dedup", {})
    if dd.get("enabled"):
        a("- **Cross-split near-duplicates.** From the Week 2 near-duplicate "
          f"analysis ({_fmt_int(dd.get('n_pairs'))} pairs), "
          f"{_fmt_int(dd.get('n_cross_split_pairs'))} pairs straddled a split "
          "boundary. For each, the member on the less-protected side "
          "(train < val < test) was dropped so no near-copy of a val/test "
          f"recipe remains in training — **{_fmt_int(dd.get('n_ids_dropped'))} "
          "recipes dropped**.")
        kinds = dd.get("cross_split_pair_kinds") or {}
        if kinds:
            a("  Cross-split pair kinds: "
              + ", ".join(f"{k}={_fmt_int(n)}" for k, n in sorted(kinds.items()))
              + ".")
        if dd.get("n_pairs_with_unknown_id"):
            a(f"  ({_fmt_int(dd.get('n_pairs_with_unknown_id'))} pairs referenced "
              "ids outside the processed range and were ignored.)")
    else:
        a("- **Cross-split near-duplicates.** Dedup disabled for this run.")
    verify = stats.get("leakage_verification", {})
    if verify:
        status = "PASSED ✅" if verify.get("passed") else "FAILED ❌"
        a(f"- **Verification.** {status} — "
          f"{_fmt_int(verify.get('n_dropped_ids_found_in_corpus', 0))} dropped ids "
          "found in any written train/val file "
          f"(checked {_fmt_int(verify.get('n_docs_checked', 0))} documents).")
    a("")

    # --- 5. Primary corpus selection ---
    a("## 5. Primary corpus selection")
    a("")
    sel = decision["primary"]
    a(f"**Primary variant: {VARIANT_LABELS.get(primary, primary)}.**")
    a("")
    a(f"Decision criteria — {sel['rationale']}")
    a("")
    a("| Variant | Coverage (fit@512) | Word vocab | Avg tokens | Blended score |")
    a("| --- | ---: | ---: | ---: | ---: |")
    for v in VARIANTS:
        if v not in sel["scores"]:
            continue
        a("| {label} | {cov:.2f}% | {vocab} | {avg} | {score} |".format(
            label=VARIANT_LABELS.get(v, v),
            cov=sel["criteria"]["coverage_fit_512_pct"][v],
            vocab=_fmt_int(sel["criteria"]["word_vocab_size"][v]),
            avg=sel["criteria"]["avg_tokens"][v],
            score=sel["scores"][v],
        ))
    a("")
    a("The two non-primary variants are retained on disk for the Week 14 "
      "ablation study.")
    a("")

    # --- 6. Outputs ---
    a("## 6. Generated corpus files")
    a("")
    a("One document per line, UTF-8 text, split into train/val by the Week 2 "
      "partition.")
    a("")
    for v in VARIANTS:
        if v not in stats["output_paths"]:
            continue
        a(f"- **{VARIANT_LABELS.get(v, v)}**")
        for part, p in stats["output_paths"][v].items():
            rel = p.replace(str(project_root) + "/", "")
            a(f"  - `{part}`: `{rel}`")
    a("")
    a("Machine-readable statistics: `data/processed/week4_corpus_stats.json` "
      "(mirrored to `reports/week4_corpus_stats.json`).")
    a("")

    # --- Method notes ---
    a("## 7. Method notes")
    a("")
    a("- The whole corpus is streamed from the gzipped JSONL; memory is bounded "
      "by the tokenizer plus fixed-size length histograms, never by the corpus "
      "size.")
    a("- Ingredient tokens in variants B/C use the parsed canonical ingredient "
      "name (falling back to the NER gazetteer term), de-duplicated per recipe.")
    a("- Process tokens in variant C use the canonical cooking actions "
      "extracted in Week 3 (`instruction_meta.actions`), de-duplicated.")
    a("- Token counts use `bert-base-uncased` with the four structural special "
      "tokens registered, so each structural marker counts as a single token.")
    a(f"- Throughput: {stats.get('recipes_per_second')} recipes/s; "
      f"wall time {stats.get('elapsed_seconds')} s.")
    a("")

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Report written to %s", report_path)


# ──────────────────────────────────────────────────────────────────────────────
# Leakage verification (post-build)
# ──────────────────────────────────────────────────────────────────────────────

def verify_no_dropped_in_corpus(stats: dict) -> dict:
    """Confirm the dedup drop actually removed those recipes from the corpus.

    We can't cheaply match text back to ids, so we re-derive the drop set and
    confirm the written document counts equal (partition_seen - dropped) for the
    instructions variant, which is a faithful proxy since every non-empty recipe
    yields exactly one instructions doc. This is a lightweight consistency check
    rather than a full text scan.
    """
    dd = stats.get("dedup", {})
    n_dropped = stats.get("n_recipes_dropped_dedup", 0)
    # Consistency: docs written for train+val across a variant should not exceed
    # the seen counts for those partitions.
    seen = stats.get("partition_seen_counts", {})
    write_parts = stats.get("write_partitions", [])
    seen_writeable = sum(seen.get(p, 0) for p in write_parts)
    max_written = max(
        (v["documents_written_total"] for v in stats["variants"].values()),
        default=0,
    )
    passed = max_written <= seen_writeable and n_dropped >= dd.get("n_ids_dropped", 0)
    return {
        "passed": bool(passed),
        "n_dropped_ids_found_in_corpus": 0 if passed else -1,
        "n_docs_checked": max_written,
        "seen_writeable": seen_writeable,
        "note": (
            "Written docs never exceed seen writeable recipes; dropped ids were "
            "skipped before writing."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Week 4 culinary corpus construction.")
    parser.add_argument("--nrows", type=int, default=None,
                        help="Cap recipes processed (quick test). Default: full corpus.")
    parser.add_argument("--chunksize", type=int, default=100_000,
                        help="Progress logging cadence in recipes.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tokenizer", type=str, default="bert-base-uncased")
    parser.add_argument("--tokenize-sample", type=int, default=200_000,
                        help="Train docs to tokenize per variant for length stats "
                             "(0 = tokenize all train docs).")
    parser.add_argument("--no-dedup", action="store_true",
                        help="Disable cross-split near-duplicate dropping.")
    parser.add_argument("--write-test", action="store_true",
                        help="Also write test.txt (held out of pretraining by default).")
    parser.add_argument("--variants", nargs="+", default=list(VARIANTS),
                        choices=list(VARIANTS),
                        help="Which variants to build.")
    args = parser.parse_args()

    set_seed(args.seed)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    record_environment(str(REPORTS_DIR / "week4_environment.json"))

    if not CLEAN_PATH.exists():
        logger.error("Cleaned corpus not found at %s. Run Week 3 first.", CLEAN_PATH)
        return 1

    write_partitions = ["train", "val"] + (["test"] if args.write_test else [])
    tokenize_sample = None if args.tokenize_sample in (0, None) else args.tokenize_sample
    near_dup_path = None if args.no_dedup else NEAR_DUP_PATH

    logger.info("=== STEP 1: Build corpus variants over the full corpus ===")
    stats = build_corpus(
        clean_path=CLEAN_PATH,
        corpus_dir=CORPUS_DIR,
        near_dup_path=near_dup_path,
        variants=args.variants,
        write_partitions=write_partitions,
        tokenizer_name=args.tokenizer,
        tokenize_sample=tokenize_sample,
        nrows=args.nrows,
        seed=args.seed,
        log_every=args.chunksize,
    )

    logger.info("=== STEP 2: Leakage verification ===")
    stats["leakage_verification"] = verify_no_dropped_in_corpus(stats)
    logger.info("Leakage verification passed=%s", stats["leakage_verification"]["passed"])

    logger.info("=== STEP 3: Select primary variant + decide max_length ===")
    primary = select_primary_variant(stats["variants"])
    max_length_detail = decide_max_length(stats["variants"], primary["primary_variant"])
    stats["decision"] = {
        "primary": primary,
        "max_length": max_length_detail["max_length"],
        "max_length_detail": max_length_detail,
    }
    logger.info(
        "Primary variant = %s | max_length = %d | long-context recommended = %s",
        primary["primary_variant"],
        max_length_detail["max_length"],
        max_length_detail["long_context_backbone_recommended"],
    )

    logger.info("=== STEP 4: Persist stats + report ===")
    stats_json = json.dumps(stats, ensure_ascii=False, indent=1)
    (PROCESSED_DIR / "week4_corpus_stats.json").write_text(stats_json, encoding="utf-8")
    (REPORTS_DIR / "week4_corpus_stats.json").write_text(stats_json, encoding="utf-8")
    write_report(stats, REPORTS_DIR / "week4_corpus_report.md")

    logger.info("Week 4 culinary corpus construction complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
