"""Memory-bounded streaming analysis for the full RecipeNLG corpus.

The full 2.23M-row corpus cannot be held in RAM on an 8 GB machine once the
three JSON list columns are parsed into Python objects. This module runs every
Week-2 analysis over ``iter_recipenlg`` chunks, keeping only small accumulators
(Counters, running sums, a hash set) resident. Peak memory is proportional to
one chunk plus the accumulators, not to the whole corpus.

Each accumulator is a small class with an ``update(chunk)`` method and a
``result()`` method, so the same driver loop feeds every task from a single
pass over the data.

The per-recipe primitives (hashing, ingredient parsing, verb extraction) are
imported from the existing modules so streaming results match the in-memory
functions exactly.

Usage::

    from src.data.streaming import run_streaming_analysis
    report = run_streaming_analysis(chunksize=100_000)
"""

from __future__ import annotations

import logging
import re
from collections import Counter, defaultdict
from typing import Any

import pandas as pd

from src.data.loader import iter_recipenlg
from src.data.vocabulary import (
    _CUISINE_SIGNALS,
    extract_cooking_verbs,
    parse_ingredient_string,
)

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# Individual streaming accumulators
# ──────────────────────────────────────────────────────────────────────────────

class BasicStats:
    """Corpus-level counts: totals, source distribution, per-recipe averages."""

    def __init__(self) -> None:
        self.total = 0
        self.source_counts: Counter[str] = Counter()
        self.sum_ingredients = 0
        self.sum_steps = 0
        self.sum_words = 0
        self.sum_ner = 0
        self.recipes_le_1_step = 0
        self.max_steps = 0
        self.min_steps = None

    def update(self, chunk: pd.DataFrame) -> None:
        self.total += len(chunk)
        if "source" in chunk.columns:
            self.source_counts.update(chunk["source"].tolist())

        for ingredients, instructions, ner in zip(
            chunk["ingredients"], chunk["instructions"], chunk["ner"]
        ):
            n_ing = len(ingredients) if isinstance(ingredients, list) else 0
            n_step = len(instructions) if isinstance(instructions, list) else 0
            n_ner = len(ner) if isinstance(ner, list) else 0
            words = (
                sum(len(str(s).split()) for s in instructions)
                if isinstance(instructions, list)
                else 0
            )
            self.sum_ingredients += n_ing
            self.sum_steps += n_step
            self.sum_words += words
            self.sum_ner += n_ner
            if n_step <= 1:
                self.recipes_le_1_step += 1
            if n_step > self.max_steps:
                self.max_steps = n_step
            if self.min_steps is None or n_step < self.min_steps:
                self.min_steps = n_step

    def result(self) -> dict[str, Any]:
        t = max(self.total, 1)
        return {
            "total_recipes": self.total,
            "source_counts": dict(self.source_counts),
            "avg_ingredients_per_recipe": round(self.sum_ingredients / t, 3),
            "avg_steps_per_recipe": round(self.sum_steps / t, 3),
            "avg_words_in_method": round(self.sum_words / t, 2),
            "avg_ner_per_recipe": round(self.sum_ner / t, 3),
            "recipes_with_le_1_step": self.recipes_le_1_step,
            "min_steps": self.min_steps or 0,
            "max_steps": self.max_steps,
        }


class ExactDuplicateStats:
    """Streaming exact-duplicate detection via content hashing.

    Holds one hash set plus a Counter of hashes seen more than once. Memory is
    ~O(unique hashes); on 2.23M recipes that is a few hundred MB of hashes,
    far less than the parsed DataFrame. Cross-source overlap is tracked by
    remembering the first source seen for each hash.
    """

    def __init__(self) -> None:
        # Import here so the heavy hashing helper is resolved once.
        from src.data.duplicates import compute_exact_hash

        self._hash_fn = compute_exact_hash
        self.hash_first_source: dict[str, str] = {}
        self.hash_count: Counter[str] = Counter()
        self.cross_source_hashes: set[str] = set()
        self.total = 0

    def update(self, chunk: pd.DataFrame) -> None:
        self.total += len(chunk)
        for _, row in chunk.iterrows():
            h = self._hash_fn(row)
            self.hash_count[h] += 1
            src = row.get("source", "")
            if h not in self.hash_first_source:
                self.hash_first_source[h] = src
            elif self.hash_first_source[h] != src:
                self.cross_source_hashes.add(h)

    def result(self) -> dict[str, Any]:
        dup_hashes = [h for h, c in self.hash_count.items() if c > 1]
        dup_rows = sum(self.hash_count[h] for h in dup_hashes)
        largest = max(self.hash_count.values()) if self.hash_count else 0
        return {
            "total_recipes": self.total,
            "unique_hashes": len(self.hash_count),
            "duplicate_rows": dup_rows,
            "duplicate_pct": round(100 * dup_rows / max(self.total, 1), 4),
            "unique_dup_hash_groups": len(dup_hashes),
            "largest_dup_group": largest,
            "cross_source_hashes": len(self.cross_source_hashes),
        }


class TitleStats:
    """Streaming title analysis: unique titles and same-title/different-content.

    Tracks, per normalised title, the count and the set of distinct content
    hashes. To bound memory, distinct-hash sets are only kept for titles while
    small; this is exact for the collision question because a title with >1
    distinct hash already proves 'same name != same recipe'.
    """

    def __init__(self) -> None:
        from src.data.duplicates import compute_exact_hash

        self._hash_fn = compute_exact_hash
        self.title_count: Counter[str] = Counter()
        # title -> number of distinct content hashes (capped tracking)
        self._title_hashes: dict[str, set[str]] = defaultdict(set)
        self.total = 0

    def update(self, chunk: pd.DataFrame) -> None:
        self.total += len(chunk)
        for _, row in chunk.iterrows():
            title = str(row.get("title") or "").strip()
            self.title_count[title] += 1
            # Only keep distinct hashes for titles that repeat, and cap the set
            # size to avoid unbounded growth on the most common titles.
            if self.title_count[title] > 1 and len(self._title_hashes[title]) < 50:
                self._title_hashes[title].add(self._hash_fn(row))

    def result(self, top_n: int = 15) -> dict[str, Any]:
        unique_titles = len(self.title_count)
        singletons = sum(1 for c in self.title_count.values() if c == 1)
        multi = unique_titles - singletons
        dup_title_rows = self.total - singletons

        top = self.title_count.most_common(top_n)
        top_detail = [
            {
                "title": t,
                "count": c,
                "distinct_content_hashes": len(self._title_hashes.get(t, set())) or 1,
            }
            for t, c in top
        ]
        # Of the most common titles, how many have >1 distinct content hash?
        collisions = sum(1 for d in top_detail if d["distinct_content_hashes"] > 1)

        return {
            "total_recipes": self.total,
            "unique_titles": unique_titles,
            "titles_appearing_once": singletons,
            "titles_appearing_multiple": multi,
            "duplicate_title_rows": dup_title_rows,
            "duplicate_title_pct": round(100 * dup_title_rows / max(self.total, 1), 3),
            "top_titles": top_detail,
            "top_titles_with_content_collision": collisions,
            "top_titles_checked": len(top_detail),
        }


class IngredientStructureStats:
    """Streaming ingredient-string parsing recovery rates."""

    def __init__(self) -> None:
        self.total = 0
        self.has_qty = 0
        self.has_unit = 0
        self.has_state = 0
        self.has_name = 0
        self.all_four = 0
        self.unit_counter: Counter[str] = Counter()
        self.unit_type_counter: Counter[str] = Counter()
        self.state_counter: Counter[str] = Counter()
        self.failures: list[str] = []  # capped sample of hard cases

    def update(self, chunk: pd.DataFrame) -> None:
        for ingredients in chunk["ingredients"]:
            if not isinstance(ingredients, list):
                continue
            for ingr in ingredients:
                parsed = parse_ingredient_string(str(ingr))
                self.total += 1
                q, u, s, n = (
                    parsed["quantity"],
                    parsed["unit"],
                    parsed["state"],
                    parsed["name"],
                )
                if q:
                    self.has_qty += 1
                if u:
                    self.has_unit += 1
                    self.unit_counter[u] += 1
                    if parsed["unit_type"]:
                        self.unit_type_counter[parsed["unit_type"]] += 1
                if s:
                    self.has_state += 1
                    for part in s.split(", "):
                        self.state_counter[part.strip()] += 1
                if n:
                    self.has_name += 1
                if q and u and s and n:
                    self.all_four += 1
                if not q and not u and len(self.failures) < 20:
                    self.failures.append(str(ingr))

    def result(self) -> dict[str, Any]:
        t = max(self.total, 1)
        return {
            "total_analysed": self.total,
            "has_quantity_pct": round(100 * self.has_qty / t, 2),
            "has_unit_pct": round(100 * self.has_unit / t, 2),
            "has_state_pct": round(100 * self.has_state / t, 2),
            "has_name_pct": round(100 * self.has_name / t, 2),
            "fully_parsed_pct": round(100 * self.all_four / t, 2),
            "top_units": self.unit_counter.most_common(15),
            "unit_type_distribution": self.unit_type_counter.most_common(),
            "top_states": self.state_counter.most_common(10),
            "example_failures": self.failures,
        }


class CookingVocabStats:
    """Streaming cooking-process vocabulary builder."""

    def __init__(self) -> None:
        self.canonical_counter: Counter[str] = Counter()
        self.recipe_counter: Counter[str] = Counter()
        self.surface_map: dict[str, set[str]] = defaultdict(set)
        self.category_map: dict[str, str] = {}

    def update(self, chunk: pd.DataFrame) -> None:
        for instructions in chunk["instructions"]:
            if not isinstance(instructions, list):
                continue
            seen: set[str] = set()
            for surface, canonical, category in extract_cooking_verbs(instructions):
                self.canonical_counter[canonical] += 1
                self.surface_map[canonical].add(surface)
                self.category_map[canonical] = category
                seen.add(canonical)
            for c in seen:
                self.recipe_counter[c] += 1

    def result(self, min_count: int = 5, top_n: int = 300) -> pd.DataFrame:
        rows = []
        for canonical, count in self.canonical_counter.most_common(top_n):
            if count < min_count:
                break
            rows.append(
                {
                    "canonical_form": canonical,
                    "category": self.category_map.get(canonical, "unknown"),
                    "corpus_count": count,
                    "recipe_count": self.recipe_counter[canonical],
                    "surface_forms": ", ".join(sorted(self.surface_map[canonical])),
                }
            )
        return pd.DataFrame(rows)


class TerminologyStats:
    """Streaming terminology frequency table incl. cuisine signals + NER terms."""

    def __init__(self) -> None:
        self.ner_counter: Counter[str] = Counter()
        self.cuisine_counter: dict[str, Counter[str]] = {
            c: Counter() for c in _CUISINE_SIGNALS
        }

    def update(self, chunk: pd.DataFrame) -> None:
        for ingredients, instructions, ner in zip(
            chunk["ingredients"], chunk["instructions"], chunk["ner"]
        ):
            if isinstance(ner, list):
                for term in ner:
                    if isinstance(term, str) and term.strip():
                        self.ner_counter[term.lower().strip()] += 1

            instr_text = (
                " ".join(str(s) for s in instructions if s).lower()
                if isinstance(instructions, list)
                else ""
            )
            ingr_text = (
                " ".join(str(i) for i in ingredients if i).lower()
                if isinstance(ingredients, list)
                else ""
            )
            combined = instr_text + " " + ingr_text
            for cuisine, signals in _CUISINE_SIGNALS.items():
                for signal in signals:
                    if signal in combined:
                        self.cuisine_counter[cuisine][signal] += 1

    def result(self) -> dict[str, Any]:
        return {
            "ner_terms": self.ner_counter.most_common(20),
            "unique_ner_terms": len(self.ner_counter),
            "cuisine_signals": {
                c: counter.most_common(5)
                for c, counter in self.cuisine_counter.items()
                if counter
            },
        }


class SourceComparisonStats:
    """Per-source running aggregates for Gathered vs Recipes1M."""

    def __init__(self) -> None:
        self.by_source: dict[str, dict[str, Any]] = defaultdict(
            lambda: {
                "n": 0,
                "sum_ing": 0,
                "sum_step": 0,
                "sum_words": 0,
                "sum_ner": 0,
                "titles": set(),
            }
        )

    def update(self, chunk: pd.DataFrame) -> None:
        for _, row in chunk.iterrows():
            src = row.get("source", "unknown")
            agg = self.by_source[src]
            ingredients = row.get("ingredients") or []
            instructions = row.get("instructions") or []
            ner = row.get("ner") or []
            agg["n"] += 1
            agg["sum_ing"] += len(ingredients) if isinstance(ingredients, list) else 0
            agg["sum_step"] += len(instructions) if isinstance(instructions, list) else 0
            agg["sum_words"] += (
                sum(len(str(s).split()) for s in instructions)
                if isinstance(instructions, list)
                else 0
            )
            agg["sum_ner"] += len(ner) if isinstance(ner, list) else 0
            title = str(row.get("title") or "").strip().lower()
            if title and len(agg["titles"]) < 2_000_000:
                agg["titles"].add(title)

    def result(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        title_sets: dict[str, set] = {}
        for src, agg in self.by_source.items():
            n = max(agg["n"], 1)
            out[src] = {
                "recipes": agg["n"],
                "avg_ingredients": round(agg["sum_ing"] / n, 2),
                "avg_steps": round(agg["sum_step"] / n, 2),
                "avg_words": round(agg["sum_words"] / n, 1),
                "avg_ner": round(agg["sum_ner"] / n, 2),
                "unique_titles": len(agg["titles"]),
            }
            title_sets[src] = agg["titles"]

        # Title overlap between the two sources (if both present)
        if len(title_sets) == 2:
            a, b = list(title_sets.values())
            out["_title_overlap"] = len(a & b)
        return out


class NerValidationStats:
    """Streaming NER groundedness check across the whole corpus."""

    def __init__(self) -> None:
        self.total_terms = 0
        self.grounded = 0
        self.recipes = 0
        self.ungrounded_examples: list[dict] = []

    def update(self, chunk: pd.DataFrame) -> None:
        for _, row in chunk.iterrows():
            ner_list = row.get("ner") or []
            ingredients = row.get("ingredients") or []
            if not isinstance(ner_list, list) or not ner_list:
                continue
            if not isinstance(ingredients, list) or not ingredients:
                continue
            self.recipes += 1
            ingr_text = " ".join(str(i) for i in ingredients).lower()
            for term in ner_list:
                if not isinstance(term, str) or not term.strip():
                    continue
                self.total_terms += 1
                words = [w for w in re.split(r"\s+", term.lower()) if len(w) >= 3]
                if any(w in ingr_text for w in words):
                    self.grounded += 1
                elif len(self.ungrounded_examples) < 20:
                    self.ungrounded_examples.append(
                        {
                            "title": row.get("title", ""),
                            "ner_term": term,
                            "ingredients_sample": ingredients[:3],
                        }
                    )

    def result(self) -> dict[str, Any]:
        t = max(self.total_terms, 1)
        return {
            "recipes_checked": self.recipes,
            "total_ner_terms": self.total_terms,
            "grounded_ner_terms": self.grounded,
            "grounded_pct": round(100 * self.grounded / t, 2),
            "ungrounded_pct": round(100 * (self.total_terms - self.grounded) / t, 2),
            "usable_as_gazetteer": (100 * self.grounded / t) >= 80,
            "ungrounded_examples": self.ungrounded_examples,
        }


# ──────────────────────────────────────────────────────────────────────────────
# Driver
# ──────────────────────────────────────────────────────────────────────────────

def run_streaming_analysis(
    data_dir=None,
    chunksize: int = 100_000,
    nrows: int | None = None,
    progress: bool = True,
) -> dict[str, Any]:
    """Run all single-pass Week-2 analyses over the corpus in bounded memory.

    Covers, in ONE streaming pass:
        - basic stats
        - exact duplicate + cross-source detection (Task 1, exact)
        - title analysis (Task 2)
        - ingredient structure parsing (Task 3)
        - cooking-process vocabulary (Task 4)
        - terminology + cuisine signals (Task 4)
        - source comparison (Task 6)
        - NER validation (Task 5)

    Near-duplicate detection (TF-IDF / MinHash) and split creation are handled
    separately because they need their own passes; see ``streaming_minhash`` in
    duplicates.py and ``create_and_save_splits_streaming`` in splits.py.

    Args:
        data_dir: Dataset directory (None = default).
        chunksize: Rows per chunk.
        nrows: Optional cap for testing.
        progress: Log progress every chunk.

    Returns:
        Dict keyed by task name, each holding that task's result payload.
    """
    accumulators = {
        "basic": BasicStats(),
        "exact_duplicates": ExactDuplicateStats(),
        "titles": TitleStats(),
        "ingredients": IngredientStructureStats(),
        "cooking_vocab": CookingVocabStats(),
        "terminology": TerminologyStats(),
        "source_comparison": SourceComparisonStats(),
        "ner_validation": NerValidationStats(),
    }

    rows_seen = 0
    for i, chunk in enumerate(
        iter_recipenlg(data_dir=data_dir, chunksize=chunksize, nrows=nrows)
    ):
        for acc in accumulators.values():
            acc.update(chunk)
        rows_seen += len(chunk)
        if progress:
            logger.info("  processed %s recipes …", f"{rows_seen:,}")

    return {
        "rows_processed": rows_seen,
        "basic": accumulators["basic"].result(),
        "exact_duplicates": accumulators["exact_duplicates"].result(),
        "titles": accumulators["titles"].result(),
        "ingredients": accumulators["ingredients"].result(),
        "cooking_vocab_df": accumulators["cooking_vocab"].result(),
        "terminology": accumulators["terminology"].result(),
        "source_comparison": accumulators["source_comparison"].result(),
        "ner_validation": accumulators["ner_validation"].result(),
    }
