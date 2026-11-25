"""Week-5 tokenizer-analysis orchestrator.

Ties together the three analysis modules into one reproducible pipeline:

  1. probe-set fragmentation (the hand-picked culinary terms),
  2. corpus-scale fragmentation over the categorized culinary vocabulary
     (unweighted + frequency-weighted), with an English baseline,
  3. optional vocabulary-expansion candidate selection + manifest.

It returns a single stats dict and writes the ``tokenizer/culinary_vocab/``
artifacts. The CLI runner (``notebooks/06_week5_tokenization.py``) is a thin
wrapper over :func:`run_tokenization_study`.
"""

from __future__ import annotations

import csv
import json
import logging
import os
from pathlib import Path

# The bert-base-uncased tokenizer is cached locally; stay offline for
# reproducibility (and so this runs on an air-gapped GPU server). Set before
# importing anything that pulls in huggingface_hub.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from src.corpus.builder import load_bert_tokenizer
from src.tokenization.culinary_vocab import (
    ENTITY_CATEGORIES,
    build_culinary_vocabulary,
    category_summary,
)
from src.tokenization.expansion import (
    save_expansion,
    select_expansion_candidates,
)
from src.tokenization.fragmentation import (
    ENGLISH_BASELINE_TERMS,
    analyze_probe_set,
    analyze_terms,
    summarize,
)

logger = logging.getLogger("week5")

DEFAULT_VOCAB_DIR = "tokenizer/culinary_vocab"


def _write_vocab_csv(entries, path: Path) -> None:
    """Write the categorized culinary vocabulary to CSV (one term per row)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["term", "category", "corpus_count", "recipe_count",
                    "n_pieces", "source"])
        for e in entries:
            w.writerow([e.term, e.category, e.corpus_count, e.recipe_count,
                        e.n_pieces if e.n_pieces is not None else "", e.source])


def run_tokenization_study(
    *,
    processed_dir: str | Path = "data/processed",
    vocab_dir: str | Path = DEFAULT_VOCAB_DIR,
    tokenizer_name: str = "bert-base-uncased",
    analyze_top_n: int | None = None,
    expand: bool = False,
    expand_k: int = 2000,
    expand_min_pieces: int = 2,
    expand_min_count: int = 50,
    embedding_matrix=None,
) -> dict:
    """Run the full Week-5 tokenizer-fragmentation + vocabulary study.

    Args:
        processed_dir: dir holding the Week-3 vocabulary JSONs.
        vocab_dir: output dir for the categorized vocabulary + expansion.
        tokenizer_name: HF tokenizer to analyze.
        analyze_top_n: if set, only analyze the top-N vocabulary terms by
            corpus frequency (coverage-weighted); None = all terms.
        expand: run the optional vocabulary-expansion experiment.
        expand_k / expand_min_pieces / expand_min_count: expansion knobs.
        embedding_matrix: optional base embedding matrix for mean-subword init.

    Returns:
        A stats dict (also suitable for JSON serialization).
    """
    processed_dir = Path(processed_dir)
    vocab_dir = Path(vocab_dir)
    vocab_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Loading tokenizer %s ...", tokenizer_name)
    tokenizer = load_bert_tokenizer(tokenizer_name)

    # 1. Probe set (plan task 1).
    logger.info("Analyzing curated probe set ...")
    probe = analyze_probe_set(tokenizer)

    # English baseline for comparison.
    english = summarize(
        "english_baseline", analyze_terms(tokenizer, ENGLISH_BASELINE_TERMS)
    )

    # 2. Build + categorize the culinary vocabulary (plan task 4).
    logger.info("Building categorized culinary vocabulary ...")
    entries = build_culinary_vocabulary(processed_dir)
    cat_summary = category_summary(entries)
    logger.info("  %d terms across %d categories",
                cat_summary["total_terms"], len(ENTITY_CATEGORIES))

    # Optionally restrict the scaled fragmentation analysis to the top-N most
    # frequent terms (coverage-weighted) — the long tail is Zipfian.
    analysis_entries = entries
    if analyze_top_n is not None:
        # entries are already freq-sorted within category; re-sort globally.
        analysis_entries = sorted(
            entries, key=lambda e: -e.corpus_count
        )[:analyze_top_n]

    # 3. Fragmentation at scale (plan tasks 2 & 3).
    logger.info("Computing fragmentation over %d terms ...", len(analysis_entries))
    counts = {e.term: e.corpus_count for e in analysis_entries}
    categories = {e.term: e.category for e in analysis_entries}
    records = analyze_terms(
        tokenizer, [e.term for e in analysis_entries],
        counts=counts, categories=categories,
    )
    # Fill n_pieces back onto the vocabulary entries (full set).
    frag_by_term = {r.term: r.n_pieces for r in records}
    for e in entries:
        e.n_pieces = frag_by_term.get(e.term, e.n_pieces)

    overall = summarize("culinary_vocabulary", records, worst_n=50)

    # Per-category fragmentation.
    per_category = {}
    for cat in ENTITY_CATEGORIES:
        cat_records = [r for r in records if r.category == cat]
        if cat_records:
            per_category[cat] = summarize(cat, cat_records, worst_n=15).to_dict()

    # Write the categorized vocabulary (CSV + JSON).
    _write_vocab_csv(entries, vocab_dir / "culinary_vocabulary.csv")
    with open(vocab_dir / "culinary_vocabulary.json", "w", encoding="utf-8") as fh:
        json.dump(
            {
                "n_terms": len(entries),
                "categories": ENTITY_CATEGORIES,
                "category_summary": cat_summary,
                "terms": [e.to_row() for e in entries],
            },
            fh, ensure_ascii=False, indent=1,
        )

    stats = {
        "tokenizer": tokenizer_name,
        "probe_set": probe["report"],
        "probe_terms": probe["terms"],
        "english_baseline": english.to_dict(),
        "category_summary": cat_summary,
        "fragmentation_overall": overall.to_dict(),
        "fragmentation_by_category": per_category,
        "analyze_top_n": analyze_top_n,
        "outputs": {
            "culinary_vocabulary_csv": str(vocab_dir / "culinary_vocabulary.csv"),
            "culinary_vocabulary_json": str(vocab_dir / "culinary_vocabulary.json"),
        },
    }

    # 4. Optional expansion experiment (plan task 5).
    if expand:
        logger.info("Selecting vocabulary-expansion candidates (top %d) ...", expand_k)
        candidates = select_expansion_candidates(
            tokenizer, entries,
            top_k=expand_k, min_pieces=expand_min_pieces,
            min_corpus_count=expand_min_count,
        )
        result = save_expansion(
            candidates,
            out_dir=vocab_dir / "expanded",
            embedding_matrix=embedding_matrix,
            base_model=tokenizer_name,
        )
        stats["expansion"] = result["summary"]
        stats["outputs"].update(result["outputs"])
        logger.info("  %d tokens proposed, %s subword tokens saved corpus-wide",
                    result["summary"]["n_added_tokens"],
                    f"{result['summary']['total_tokens_saved']:,}")

    return stats
