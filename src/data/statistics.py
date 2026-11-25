"""Dataset statistics computation for RecipeNLG.

Provides reusable functions for computing basic, ingredient, instruction,
NER, source, missing-data, and issue-detection statistics on the recipe DataFrame.

Assumes the DataFrame has been loaded with load_recipenlg(parse_lists=True),
so ingredients, instructions, and ner columns are Python lists (not JSON strings).

Usage:
    from src.data.statistics import compute_all_stats

    stats = compute_all_stats(df)
"""

import re
from collections import Counter

import pandas as pd

from src.data.quality import (
    detect_corrupted_fractions,
    detect_encoding_issues,
    detect_field_contamination,
    detect_header_as_step,
    detect_malformed_array,
    detect_multi_recipe,
    detect_ner_garbage,
    detect_ocr_artifacts,
    detect_stub_recipe,
)

# Issue keys that are informational rather than defects. Degree symbols and
# accented culinary terms are legitimate text, not damage.
INFORMATIONAL_ISSUE_KEYS: frozenset[str] = frozenset({"expected_unicode"})


def _safe_int(value) -> int:
    """Coerce a pandas aggregate to int.

    Summing an empty string-dtype Series returns ``''`` under pandas 3.x
    rather than 0, which would otherwise raise on ``int()``.
    """
    if isinstance(value, str):
        return 0
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _is_missing_list(value) -> bool:
    """True when a list-valued cell is absent or empty."""
    if value is None:
        return True
    if isinstance(value, list):
        return len(value) == 0
    if isinstance(value, str):
        return value.strip() in ("", "[]")
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _is_missing_scalar(value) -> bool:
    """True when a scalar cell is absent or an empty/whitespace string."""
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip() == ""
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def compute_basic_stats(df: pd.DataFrame) -> dict:
    """Compute basic dataset-level statistics.

    Args:
        df: Recipe DataFrame from load_recipenlg().

    Returns:
        Dict with total_recipes, columns, source_counts.
    """
    stats = {
        "total_recipes": len(df),
        "columns": df.columns.tolist(),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
    }

    if "source" in df.columns:
        stats["source_counts"] = df["source"].value_counts().to_dict()

    if "title" in df.columns:
        stats["unique_titles"] = df["title"].nunique()
        stats["duplicate_title_pct"] = round(
            100 * (1 - df["title"].nunique() / max(len(df), 1)), 2
        )

    return stats


def compute_source_stats(df: pd.DataFrame) -> dict:
    """Compute source distribution statistics.

    Args:
        df: Recipe DataFrame with 'source' column.

    Returns:
        Dict with source counts and percentages.
    """
    if "source" not in df.columns:
        return {"error": "No 'source' column found"}

    counts = df["source"].value_counts().to_dict()
    total = len(df)
    percentages = {k: round(100 * v / max(total, 1), 2) for k, v in counts.items()}

    return {
        "source_counts": counts,
        "source_percentages": percentages,
        "total": total,
    }


def compute_ingredient_stats(df: pd.DataFrame) -> dict:
    """Compute ingredient-level statistics.

    Expects 'ingredients' column to be lists of strings (parsed).

    Args:
        df: Recipe DataFrame with 'ingredients' column (lists of strings).

    Returns:
        Dict with counts, averages, and top ingredients.
    """
    if "ingredients" not in df.columns:
        return {"error": "No 'ingredients' column found"}

    counts = df["ingredients"].apply(
        lambda x: len(x) if isinstance(x, list) else 0
    )

    # Flatten all ingredient strings
    all_ingredients = []
    for ingr_list in df["ingredients"]:
        if isinstance(ingr_list, list):
            all_ingredients.extend(ingr_list)

    # Unique strings (lowercased for rough dedup)
    unique_lower = set(ingr.lower().strip() for ingr in all_ingredients if ingr.strip())

    # Most common ingredients (raw strings, lowercased)
    counter = Counter(ingr.lower().strip() for ingr in all_ingredients if ingr.strip())
    top_30 = counter.most_common(30)

    return {
        "total_ingredient_records": len(all_ingredients),
        "unique_ingredient_strings": len(unique_lower),
        "avg_ingredients_per_recipe": round(counts.mean(), 2) if len(counts) > 0 else 0,
        "min_ingredients_per_recipe": int(counts.min()) if len(counts) > 0 else 0,
        "max_ingredients_per_recipe": int(counts.max()) if len(counts) > 0 else 0,
        "median_ingredients_per_recipe": int(counts.median()) if len(counts) > 0 else 0,
        "recipes_with_zero_ingredients": int((counts == 0).sum()),
        "top_30_ingredients": top_30,
    }


def compute_instruction_stats(df: pd.DataFrame) -> dict:
    """Compute instruction-level statistics.

    Expects 'instructions' column to be lists of strings (parsed).

    Args:
        df: Recipe DataFrame with 'instructions' column (lists of strings).

    Returns:
        Dict with step counts, lengths, and word statistics.
    """
    if "instructions" not in df.columns:
        return {"error": "No 'instructions' column found"}

    step_counts = df["instructions"].apply(
        lambda x: len(x) if isinstance(x, list) else 0
    )

    # All steps flattened
    all_steps = []
    for step_list in df["instructions"]:
        if isinstance(step_list, list):
            all_steps.extend(step_list)

    # Word counts per step
    word_counts = [len(step.split()) for step in all_steps if step.strip()]

    # Character counts per full recipe instructions
    recipe_char_lengths = df["instructions"].apply(
        lambda x: sum(len(step) for step in x) if isinstance(x, list) else 0
    )

    return {
        "total_instruction_steps": len(all_steps),
        "avg_steps_per_recipe": round(step_counts.mean(), 2) if len(step_counts) > 0 else 0,
        "min_steps_per_recipe": int(step_counts.min()) if len(step_counts) > 0 else 0,
        "max_steps_per_recipe": int(step_counts.max()) if len(step_counts) > 0 else 0,
        "median_steps_per_recipe": int(step_counts.median()) if len(step_counts) > 0 else 0,
        "recipes_with_zero_steps": int((step_counts == 0).sum()),
        "avg_words_per_step": round(
            sum(word_counts) / max(len(word_counts), 1), 2
        ),
        "min_words_per_step": min(word_counts) if word_counts else 0,
        "max_words_per_step": max(word_counts) if word_counts else 0,
        "avg_recipe_instruction_length_chars": round(recipe_char_lengths.mean(), 1)
        if len(recipe_char_lengths) > 0
        else 0,
        "max_recipe_instruction_length_chars": int(recipe_char_lengths.max())
        if len(recipe_char_lengths) > 0
        else 0,
    }


def compute_ner_stats(df: pd.DataFrame) -> dict:
    """Compute NER (extracted ingredient names) statistics.

    The NER column contains cleaned ingredient names without quantities/units.
    This is our free gazetteer for weak supervision.

    Args:
        df: Recipe DataFrame with 'ner' column (lists of strings).

    Returns:
        Dict with unique term counts, most common, and coverage stats.
    """
    if "ner" not in df.columns:
        return {"error": "No 'ner' column found"}

    ner_counts = df["ner"].apply(
        lambda x: len(x) if isinstance(x, list) else 0
    )

    # Flatten all NER terms
    all_ner = []
    for ner_list in df["ner"]:
        if isinstance(ner_list, list):
            all_ner.extend(ner_list)

    # Unique terms (lowercased)
    unique_lower = set(term.lower().strip() for term in all_ner if term.strip())

    # Most common NER terms
    counter = Counter(term.lower().strip() for term in all_ner if term.strip())
    top_30 = counter.most_common(30)

    return {
        "total_ner_records": len(all_ner),
        "unique_ner_terms": len(unique_lower),
        "avg_ner_per_recipe": round(ner_counts.mean(), 2) if len(ner_counts) > 0 else 0,
        "min_ner_per_recipe": int(ner_counts.min()) if len(ner_counts) > 0 else 0,
        "max_ner_per_recipe": int(ner_counts.max()) if len(ner_counts) > 0 else 0,
        "recipes_with_zero_ner": int((ner_counts == 0).sum()),
        "top_30_ner_terms": top_30,
    }


def compute_missing_stats(df: pd.DataFrame) -> dict:
    """Compute missing/empty field statistics.

    RecipeNLG has zero missing values, but this confirms it and catches
    edge cases like empty strings or empty lists.

    Args:
        df: Recipe DataFrame.

    Returns:
        Dict mapping field names to {missing_count, missing_pct}.
    """
    total = len(df)
    results = {}

    # Dispatch on column role rather than dtype: under pandas 3.x a string
    # column reports dtype "str", not "object", so a dtype check would silently
    # skip the empty-string case and under-report missingness.
    for col in df.columns:
        if col in ("ingredients", "instructions", "ner"):
            mask = df[col].apply(_is_missing_list)
        else:
            mask = df[col].apply(_is_missing_scalar)

        missing = _safe_int(mask.sum())
        results[col] = {
            "missing_count": missing,
            "missing_pct": round(100 * missing / max(total, 1), 2),
        }

    return results


def identify_potential_issues(df: pd.DataFrame, deep: bool = True) -> dict:
    """Count records affected by each known data quality issue.

    Every value is a record count, never an occurrence count, so the numbers
    are directly comparable and can be read as a share of the corpus.

    Note on ``expected_unicode``: the Week 1 run reported 549,576 records
    (24.6%) as "non_ascii_chars" at HIGH severity. That was a false alarm.
    Degree symbols in ``"Bake at 350\u00b0"`` and accents in ``"saut\u00e9"`` are
    legitimate culinary text. That counter is now split into
    ``expected_unicode`` (informational, listed in
    ``INFORMATIONAL_ISSUE_KEYS``) and ``mojibake`` (genuine encoding damage).

    Args:
        df: Recipe DataFrame with parsed list columns.
        deep: Run the structural detectors from ``src.data.quality``. Set
            False for a fast pass that only counts the cheap regex classes.

    Returns:
        Dict mapping issue name to the number of affected records.
    """
    issues = {
        # Shape and completeness
        "very_short_recipes": 0,
        "very_long_recipes": 0,
        "empty_titles": 0,
        "empty_instructions": 0,
        "extremely_long_ingredients": 0,
        "single_word_instructions": 0,
        "html_artifacts": 0,
        # Encoding, replacing the old non_ascii_chars counter
        "expected_unicode": 0,
        "mojibake": 0,
        # Structural defects found during the Week 1 manual inspection
        "corrupted_fractions": 0,
        "ner_garbage_records": 0,
        "stub_recipes": 0,
        "field_contamination": 0,
        "header_steps": 0,
        "multi_recipe": 0,
        "ocr_artifacts": 0,
        "tab_chars": 0,
        "empty_array_elements": 0,
    }

    if len(df) == 0:
        return issues

    html_pattern = re.compile(r"<[^>]+>|&[a-z]+;|&#\d+;")

    if "title" in df.columns:
        issues["empty_titles"] = _safe_int(
            df["title"].apply(_is_missing_scalar).sum()
        )

    if "ingredients" in df.columns:
        ingredient_counts = df["ingredients"].apply(
            lambda x: len(x) if isinstance(x, list) else 0
        )
        issues["very_short_recipes"] = _safe_int((ingredient_counts < 2).sum())

    if "instructions" in df.columns:
        step_counts = df["instructions"].apply(
            lambda x: len(x) if isinstance(x, list) else 0
        )
        issues["very_long_recipes"] = _safe_int((step_counts > 30).sum())
        issues["empty_instructions"] = _safe_int((step_counts == 0).sum())

    # Single pass over records so each detector runs once per recipe.
    for record in df.to_dict(orient="records"):
        ingredients = [i for i in (record.get("ingredients") or []) if isinstance(i, str)]
        instructions = [s for s in (record.get("instructions") or []) if isinstance(s, str)]
        ner = [t for t in (record.get("ner") or []) if isinstance(t, str)]

        if any(len(i) > 200 for i in ingredients):
            issues["extremely_long_ingredients"] += 1

        if any(html_pattern.search(s) for s in instructions):
            issues["html_artifacts"] += 1

        if any(s.strip() and len(s.split()) == 1 for s in instructions):
            issues["single_word_instructions"] += 1

        combined = " ".join([str(record.get("title") or "")] + ingredients + instructions)

        encoding = detect_encoding_issues(combined)
        if encoding["mojibake"]:
            issues["mojibake"] += 1
        if encoding["has_expected_unicode"]:
            issues["expected_unicode"] += 1

        if not deep:
            continue

        if any(
            f["confidence"] == "high"
            for i in ingredients
            for f in detect_corrupted_fractions(i)
        ):
            issues["corrupted_fractions"] += 1

        garbage = detect_ner_garbage(ner)
        if any(
            garbage[key]
            for key in (
                "punctuation_only",
                "single_char",
                "unit_only",
                "structural",
                "unbalanced_parens",
            )
        ):
            issues["ner_garbage_records"] += 1

        if detect_stub_recipe(instructions)["is_stub"]:
            issues["stub_recipes"] += 1

        contamination = detect_field_contamination(ingredients, instructions)
        if (
            contamination["instruction_in_ingredients"]
            or contamination["ingredient_in_instructions"]
        ):
            issues["field_contamination"] += 1

        if detect_header_as_step(instructions):
            issues["header_steps"] += 1

        if detect_multi_recipe(ner)["is_multi_recipe"]:
            issues["multi_recipe"] += 1

        if detect_ocr_artifacts(combined):
            issues["ocr_artifacts"] += 1

        malformed_instructions = detect_malformed_array(instructions)
        malformed_ingredients = detect_malformed_array(ingredients)

        if malformed_instructions["tab_chars"] or malformed_ingredients["tab_chars"]:
            issues["tab_chars"] += 1

        if (
            malformed_instructions["empty_elements"]
            or malformed_instructions["whitespace_only"]
            or malformed_ingredients["empty_elements"]
            or malformed_ingredients["whitespace_only"]
        ):
            issues["empty_array_elements"] += 1

    return issues


def compute_all_stats(df: pd.DataFrame) -> dict:
    """Compute all statistics in one call.

    Args:
        df: Recipe DataFrame from load_recipenlg(parse_lists=True).

    Returns:
        Dict with keys: basic, source, ingredients, instructions, ner, missing, issues.
    """
    return {
        "basic": compute_basic_stats(df),
        "source": compute_source_stats(df),
        "ingredients": compute_ingredient_stats(df),
        "instructions": compute_instruction_stats(df),
        "ner": compute_ner_stats(df),
        "missing": compute_missing_stats(df),
        "issues": identify_potential_issues(df),
    }
