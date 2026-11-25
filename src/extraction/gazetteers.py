"""External + internal gazetteers for culinary NER (Week 6).

The strongest ingredient gazetteer we have is **internal**: the Week-3
``ingredient_vocabulary.json`` holds 87,296 canonical ingredient names with
exact corpus frequencies, derived from RecipeNLG's own NER column. That is the
default and needs no download.

The plan also mentions two **external** gazetteers to boost recall:

* **FoodOn** — a food ontology (food terms + categories), CC-BY.
* **USDA FoodData Central** — US-government ingredient names, public domain.

Both are large external resources. This module loads them from a local cache
if present and **skips gracefully** (with a warning) when absent, so the Week-6
pipeline never blocks on a multi-GB download or a network call. Download
instructions live in ``annotations/culinary_ner/guidelines.md``.

All gazetteer terms are normalized with :func:`normalize_ner_term` so they
combine cleanly with the internal set.
"""

from __future__ import annotations

import csv
import json
import logging
from pathlib import Path

from src.data.repair import normalize_ner_term

logger = logging.getLogger("week6.gazetteers")

DEFAULT_INGREDIENT_VOCAB = "data/processed/ingredient_vocabulary.json"
DEFAULT_EXTERNAL_DIR = "annotations/external"

# Minimum normalized length to keep a gazetteer term (drop 1-2 char noise).
_MIN_TERM_LEN = 3


def _norm_keep(term: str) -> str | None:
    """Normalize a term and return it only if it is a usable gazetteer entry."""
    norm = normalize_ner_term(term)
    if len(norm) >= _MIN_TERM_LEN and any(c.isalpha() for c in norm):
        return norm
    return None


def load_internal_ingredient_gazetteer(
    path: str | Path = DEFAULT_INGREDIENT_VOCAB,
    *,
    min_corpus_count: int = 1,
    top_n: int | None = None,
) -> set[str]:
    """Load the NER-derived ingredient gazetteer from the Week-3 vocabulary.

    Args:
        path: ``ingredient_vocabulary.json``.
        min_corpus_count: drop terms rarer than this (noise control).
        top_n: keep only the ``top_n`` most frequent terms (vocab is Zipfian).

    Returns:
        A set of normalized ingredient names.
    """
    path = Path(path)
    if not path.exists():
        logger.warning("Internal ingredient vocab not found at %s", path)
        return set()
    with open(path, encoding="utf-8") as fh:
        terms = json.load(fh).get("terms", [])
    # terms are freq-sorted already; apply top_n before normalization.
    if top_n is not None:
        terms = terms[:top_n]
    gaz: set[str] = set()
    for row in terms:
        if row.get("corpus_count", 0) < min_corpus_count:
            continue
        name = row.get("canonical_term") or ""
        if name == "UNKNOWN":
            continue
        norm = _norm_keep(name)
        if norm:
            gaz.add(norm)
    logger.info("Internal ingredient gazetteer: %d terms", len(gaz))
    return gaz


def load_foodon_gazetteer(external_dir: str | Path = DEFAULT_EXTERNAL_DIR) -> set[str]:
    """Load FoodOn food labels if a local export is present, else skip.

    Expected file (any one): ``foodon_labels.txt`` (one label per line) or
    ``foodon.csv`` (a ``label`` column). Absent -> empty set + warning.
    """
    external_dir = Path(external_dir)
    txt = external_dir / "foodon_labels.txt"
    csv_path = external_dir / "foodon.csv"
    gaz: set[str] = set()
    if txt.exists():
        for line in txt.read_text(encoding="utf-8").splitlines():
            norm = _norm_keep(line)
            if norm:
                gaz.add(norm)
    elif csv_path.exists():
        with open(csv_path, encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                norm = _norm_keep(row.get("label", ""))
                if norm:
                    gaz.add(norm)
    else:
        logger.warning(
            "FoodOn gazetteer not found in %s (skipping). See guidelines.md "
            "for download instructions.", external_dir,
        )
        return set()
    logger.info("FoodOn gazetteer: %d terms", len(gaz))
    return gaz


def load_usda_gazetteer(external_dir: str | Path = DEFAULT_EXTERNAL_DIR) -> set[str]:
    """Load USDA FoodData Central ingredient descriptions if present, else skip.

    Expected file: ``usda_food.csv`` with a ``description`` column (the format
    of FoodData Central's ``food.csv``). Absent -> empty set + warning.
    """
    external_dir = Path(external_dir)
    csv_path = external_dir / "usda_food.csv"
    if not csv_path.exists():
        logger.warning(
            "USDA gazetteer not found at %s (skipping). See guidelines.md.",
            csv_path,
        )
        return set()
    gaz: set[str] = set()
    with open(csv_path, encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            desc = row.get("description") or row.get("Description") or ""
            # USDA descriptions are often "Butter, salted" — take the head noun.
            head = desc.split(",")[0]
            norm = _norm_keep(head)
            if norm:
                gaz.add(norm)
    logger.info("USDA gazetteer: %d terms", len(gaz))
    return gaz


def build_combined_ingredient_gazetteer(
    *,
    ingredient_vocab: str | Path = DEFAULT_INGREDIENT_VOCAB,
    external_dir: str | Path = DEFAULT_EXTERNAL_DIR,
    use_external: bool = True,
    min_corpus_count: int = 1,
    top_n: int | None = None,
) -> dict:
    """Combine the internal NER-derived gazetteer with external ones (if any).

    Returns a dict with the combined term set and per-source counts, so the
    report can state exactly what contributed. External sources are optional
    and skipped silently (with a log warning) when their files are absent.
    """
    internal = load_internal_ingredient_gazetteer(
        ingredient_vocab, min_corpus_count=min_corpus_count, top_n=top_n
    )
    foodon: set[str] = set()
    usda: set[str] = set()
    if use_external:
        foodon = load_foodon_gazetteer(external_dir)
        usda = load_usda_gazetteer(external_dir)

    combined = internal | foodon | usda
    return {
        "terms": combined,
        "counts": {
            "internal_ner_derived": len(internal),
            "foodon": len(foodon),
            "usda": len(usda),
            "combined": len(combined),
            "external_added": len(combined) - len(internal),
        },
    }
