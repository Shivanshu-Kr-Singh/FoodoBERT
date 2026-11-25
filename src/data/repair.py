"""Non-destructive data repair for RecipeNLG.

Every function here returns new values plus an audit trail. Nothing is
modified in place, and ``repair_dataframe`` only ever *adds* columns.

This follows the project rule established in the Week 3 plan: preserve raw
data, create a normalised copy, never overwrite original values, and keep
every transformation reproducible. It also enables a with/without-repair
ablation in Week 14.

Detection lives in ``src.data.quality``. This module only *repairs*.

Usage:
    from src.data.repair import repair_dataframe

    repaired = repair_dataframe(df)
    repaired[["ingredients", "ingredients_repaired"]].head()
"""

import logging
import re

import pandas as pd

from src.data.quality import (
    STRUCTURAL_NER_TERMS,
    UNIT_ONLY_NER_TERMS,
    UNIT_PREFIX_WORDS,
    detect_corrupted_fractions,
)

logger = logging.getLogger(__name__)

# Confidence ranking used when filtering which repairs to apply.
CONFIDENCE_ORDER: dict[str, int] = {"none": 0, "medium": 1, "high": 2}

# Characters to remove outright: tabs, zero-width, byte-order mark.
RE_CONTROL_CHARS = re.compile(r"[\t\v\f\r\u200b\u200c\u200d\u2060\ufeff]")

# Non-breaking and other exotic spaces become an ordinary space.
RE_EXOTIC_SPACE = re.compile(r"[\u00a0\u2002\u2003\u2007\u2008\u2009\u202f\u3000]")

RE_WHITESPACE_RUN = re.compile(r"[ ]{2,}")

# Insert a space after a comma or semicolon glued to the next word.
# Guarded so decimals and thousands separators such as "1,000" are untouched.
RE_GLUED_PUNCTUATION = re.compile(r"(?<=[^\d\s])([,;])(?=[A-Za-z])")

RE_ORPHAN_PUNCT = re.compile(r"^[\s\W_]+$")
RE_LEADING_ARTICLE = re.compile(r"^(the|a|an)\s+")
RE_POSSESSIVE_S = re.compile(r"[\u2019']s\b")
RE_TRAILING_APOSTROPHE = re.compile(r"(\w)[\u2019'](?=\s|$)")


# ---------------------------------------------------------------------------
# 1. Fraction repair
# ---------------------------------------------------------------------------

def repair_fractions(
    text: str, min_confidence: str = "high"
) -> tuple[str, str, list[dict]]:
    """Restore fractions whose slash or space was deleted.

    ``"1 12 cups all-purpose flour"`` becomes ``"1 1/2 cups all-purpose flour"``.

    Only findings at or above ``min_confidence`` are applied, so the default
    leaves genuinely ambiguous cases such as ``"12 cups water"`` alone.
    Strings with no qualifying findings are returned unchanged.

    Args:
        text: An ingredient or instruction string.
        min_confidence: Lowest confidence to apply, "high" or "medium".

    Returns:
        Tuple of (repaired_text, confidence, changes). ``confidence`` is the
        lowest confidence among applied changes, or "none" if nothing changed.
        Each change is a dict with keys: before, after, rule.
    """
    if not isinstance(text, str) or not text.strip():
        return text, "none", []

    threshold = CONFIDENCE_ORDER.get(min_confidence, CONFIDENCE_ORDER["high"])
    findings = [
        f
        for f in detect_corrupted_fractions(text)
        if CONFIDENCE_ORDER.get(f["confidence"], 0) >= threshold
    ]

    if not findings:
        return text, "none", []

    # Apply right to left so earlier spans stay valid, skipping overlaps.
    repaired = text
    changes: list[dict] = []
    consumed_start = len(text)

    for finding in sorted(findings, key=lambda f: f["span"], reverse=True):
        start, end = finding["span"]
        if end > consumed_start:
            continue
        repaired = repaired[:start] + finding["suggested"] + repaired[end:]
        changes.append(
            {
                "before": finding["matched"],
                "after": finding["suggested"],
                "rule": finding["pattern"],
            }
        )
        consumed_start = start

    if not changes:
        return text, "none", []

    applied = [f["confidence"] for f in findings][: len(changes)]
    confidence = min(applied, key=lambda c: CONFIDENCE_ORDER.get(c, 0))

    return repaired, confidence, list(reversed(changes))


# ---------------------------------------------------------------------------
# 2. NER list cleaning
# ---------------------------------------------------------------------------

def normalize_ner_term(term: str) -> str:
    """Reduce an NER term to a canonical comparison form.

    Lowercases, collapses whitespace, strips possessives, surrounding
    punctuation and a leading article. Callers keep the original casing.

    Args:
        term: A raw NER term.

    Returns:
        Canonical form, or an empty string if nothing survives.
    """
    if not isinstance(term, str):
        return ""

    cleaned = term.strip().lower()
    cleaned = RE_POSSESSIVE_S.sub("", cleaned)
    cleaned = RE_TRAILING_APOSTROPHE.sub(r"\1", cleaned)
    cleaned = re.sub(r"^[\W_]+|[\W_]+$", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned)
    cleaned = RE_LEADING_ARTICLE.sub("", cleaned)
    return cleaned.strip()


def _strip_unit_prefix(term: str) -> str | None:
    """Remove a leading unit word, e.g. "stalks celery" -> "celery"."""
    lowered = term.strip().lower()
    for prefix in UNIT_PREFIX_WORDS:
        if lowered.startswith(prefix + " "):
            remainder = term.strip()[len(prefix) :].strip()
            if remainder and re.search(r"[A-Za-z]", remainder):
                return remainder
    return None


def _repair_parens(term: str) -> str:
    """Truncate a term at a dangling open parenthesis.

    ``"cream of mushroom soup (Campbell"`` becomes
    ``"cream of mushroom soup"``.
    """
    stripped = term.strip()
    if stripped.count("(") > stripped.count(")"):
        return stripped[: stripped.rindex("(")].strip()
    if stripped.count(")") > stripped.count("("):
        return stripped.replace(")", "").strip()
    return stripped


def clean_ner_list(
    ner_list: list[str],
    drop_unit_only: bool = True,
    drop_structural: bool = True,
    dedupe: bool = True,
) -> tuple[list[str], list[dict]]:
    """Clean the NER gazetteer for one recipe.

    The NER column is the planned Week 6 weak-supervision label source, so
    garbage entries such as ``"\u00bc"``, ``"\u2019s"``, ``"+"``, ``"bottles"`` and
    ``"Ingredients"`` must not reach it.

    Terms are either kept (possibly repaired in place) or dropped with a
    reason, so ``len(cleaned) + len(dropped) == len(ner_list)`` always holds.

    Repairs applied silently to kept terms:
        - dangling parenthesis truncated
        - leading unit word stripped ("stalks celery" -> "celery")

    Args:
        ner_list: Raw NER terms for one recipe.
        drop_unit_only: Drop bare units such as "roll" or "bottles".
        drop_structural: Drop section headers such as "Ingredients".
        dedupe: Remove case-insensitive duplicates, keeping the first.

    Returns:
        Tuple of (cleaned, dropped). Each dropped entry has keys term, reason.
    """
    terms = [t for t in (ner_list or []) if isinstance(t, str)]
    cleaned: list[str] = []
    dropped: list[dict] = []
    seen: set[str] = set()

    for term in terms:
        stripped = term.strip()
        normalized = normalize_ner_term(term)

        # Nothing alphabetic survives: "\u00bc", "+", "-".
        if not re.search(r"[A-Za-z]", stripped):
            dropped.append({"term": term, "reason": "punctuation_only"})
            continue

        # Possessive fragment left by a curly apostrophe: "\u2019s".
        if re.fullmatch(r"[\u2018\u2019']s", stripped):
            dropped.append({"term": term, "reason": "possessive_fragment"})
            continue

        if not normalized:
            dropped.append({"term": term, "reason": "empty_after_normalization"})
            continue

        if len(normalized) <= 2:
            dropped.append({"term": term, "reason": "too_short"})
            continue

        if drop_structural and normalized in STRUCTURAL_NER_TERMS:
            dropped.append({"term": term, "reason": "structural_header"})
            continue

        if drop_unit_only and normalized in UNIT_ONLY_NER_TERMS:
            dropped.append({"term": term, "reason": "unit_only"})
            continue

        # Repairs: keep the term but fix it.
        candidate = _repair_parens(stripped)
        prefix_stripped = _strip_unit_prefix(candidate)
        if prefix_stripped:
            candidate = prefix_stripped

        candidate_norm = normalize_ner_term(candidate)
        if not candidate_norm or len(candidate_norm) <= 2:
            dropped.append({"term": term, "reason": "empty_after_repair"})
            continue

        if dedupe:
            if candidate_norm in seen:
                dropped.append({"term": term, "reason": "duplicate"})
                continue
            seen.add(candidate_norm)

        cleaned.append(candidate)

    return cleaned, dropped


# ---------------------------------------------------------------------------
# 3. Text normalisation
# ---------------------------------------------------------------------------

def strip_control_chars(text: str) -> str:
    """Remove control and zero-width characters, normalise exotic spaces.

    Deliberately preserves legitimate culinary Unicode: degree symbols
    (``350\u00b0``), accented letters (``saut\u00e9``), vulgar fractions (``\u00bc``)
    and curly quotes.

    Args:
        text: Any recipe text.

    Returns:
        Cleaned text with runs of spaces collapsed.
    """
    if not isinstance(text, str) or not text:
        return text

    cleaned = RE_CONTROL_CHARS.sub(" ", text)
    cleaned = RE_EXOTIC_SPACE.sub(" ", cleaned)
    cleaned = RE_WHITESPACE_RUN.sub(" ", cleaned)
    return cleaned.strip()


def fix_spacing_artifacts(text: str) -> str:
    """Insert a missing space after a comma or semicolon glued to a word.

    Fixes ``"green,cut into 1 inch pieces"`` and ``"slices,put in lemon juice"``.
    Leaves ``"1,000 calories"`` alone, and never touches full stops because
    abbreviations such as ``tsp.`` and decimals would break.

    Args:
        text: Any recipe text.

    Returns:
        Text with glued punctuation separated.
    """
    if not isinstance(text, str) or not text:
        return text
    return RE_GLUED_PUNCTUATION.sub(r"\1 ", text)


def remove_empty_elements(items: list[str]) -> list[str]:
    """Drop empty, whitespace-only and orphan-punctuation list elements.

    Recipes 1334975, 1276424 and 1274133 have empty strings interleaved
    between real steps; recipe 2187257 has a step that is only ``")."``.

    Args:
        items: Elements of an ingredients or instructions list.

    Returns:
        The surviving elements, order preserved.
    """
    survivors: list[str] = []
    for item in items or []:
        if not isinstance(item, str):
            continue
        if not item.strip():
            continue
        if RE_ORPHAN_PUNCT.match(item):
            continue
        survivors.append(item)
    return survivors


# ---------------------------------------------------------------------------
# 4. DataFrame level repair
# ---------------------------------------------------------------------------

def _repair_string_list(
    items: list[str],
    apply_fractions: bool,
    apply_control_chars: bool,
    apply_spacing: bool,
    min_fraction_confidence: str,
) -> tuple[list[str], str, int]:
    """Repair every string in a list column. Returns (repaired, confidence, n)."""
    repaired_items: list[str] = []
    confidences: list[str] = []
    n_changes = 0

    for item in items or []:
        if not isinstance(item, str):
            continue

        value = item
        if apply_control_chars:
            value = strip_control_chars(value)
        if apply_spacing:
            value = fix_spacing_artifacts(value)
        if apply_fractions:
            value, confidence, changes = repair_fractions(
                value, min_confidence=min_fraction_confidence
            )
            if changes:
                confidences.append(confidence)
                n_changes += len(changes)

        repaired_items.append(value)

    if confidences:
        overall = min(confidences, key=lambda c: CONFIDENCE_ORDER.get(c, 0))
    else:
        overall = "none"

    return repaired_items, overall, n_changes


def repair_dataframe(
    df: pd.DataFrame,
    apply_fractions: bool = True,
    apply_ner_cleaning: bool = True,
    apply_control_chars: bool = True,
    apply_spacing: bool = False,
    min_fraction_confidence: str = "high",
) -> pd.DataFrame:
    """Add repaired columns to a recipe DataFrame without touching originals.

    New columns:
        ingredients_repaired, ingredients_repair_confidence,
        ingredients_n_changes, instructions_repaired, instructions_n_changes,
        ner_cleaned, ner_n_dropped, ner_dropped_terms

    Args:
        df: Recipe DataFrame from ``load_recipenlg(parse_lists=True)``.
        apply_fractions: Repair corrupted fractions.
        apply_ner_cleaning: Clean the NER gazetteer.
        apply_control_chars: Strip tabs and zero-width characters.
        apply_spacing: Insert missing spaces after commas. Off by default
            because it is cosmetic and slightly riskier than the others.
        min_fraction_confidence: Lowest fraction confidence to apply.

    Returns:
        A copy of the DataFrame with repair columns added.
    """
    result = df.copy()

    if "ingredients" in result.columns:
        outputs = [
            _repair_string_list(
                items,
                apply_fractions,
                apply_control_chars,
                apply_spacing,
                min_fraction_confidence,
            )
            for items in result["ingredients"]
        ]
        result["ingredients_repaired"] = [o[0] for o in outputs]
        result["ingredients_repair_confidence"] = [o[1] for o in outputs]
        result["ingredients_n_changes"] = [o[2] for o in outputs]

    if "instructions" in result.columns:
        outputs = [
            _repair_string_list(
                items,
                apply_fractions,
                apply_control_chars,
                apply_spacing,
                min_fraction_confidence,
            )
            for items in result["instructions"]
        ]
        result["instructions_repaired"] = [o[0] for o in outputs]
        result["instructions_n_changes"] = [o[2] for o in outputs]

    if apply_ner_cleaning and "ner" in result.columns:
        outputs = [clean_ner_list(terms) for terms in result["ner"]]
        result["ner_cleaned"] = [o[0] for o in outputs]
        result["ner_n_dropped"] = [len(o[1]) for o in outputs]
        result["ner_dropped_terms"] = [
            [d["term"] for d in o[1]] for o in outputs
        ]

    total_ingredient_changes = int(result.get("ingredients_n_changes", pd.Series(dtype=int)).sum())
    total_instruction_changes = int(
        result.get("instructions_n_changes", pd.Series(dtype=int)).sum()
    )
    total_ner_dropped = int(result.get("ner_n_dropped", pd.Series(dtype=int)).sum())

    logger.info(
        "Repairs applied: %d ingredient fraction fixes, %d instruction fraction fixes, "
        "%d NER terms dropped. Original columns untouched.",
        total_ingredient_changes,
        total_instruction_changes,
        total_ner_dropped,
    )

    return result
