"""Week 3 preprocessing pipeline for RecipeNLG.

This module turns raw RecipeNLG rows into clean, structured records:

    * :func:`normalize_text`          — Unicode/HTML/whitespace normalisation
                                        that PRESERVES culinary Unicode.
    * :func:`normalize_recipe_fields` — apply normalisation + fraction repair
                                        across a whole recipe's fields.
    * :func:`structure_instructions`  — split instruction text into steps and
                                        extract actions / temperatures / times.
    * vocabulary builders             — memory-bounded canonical vocabularies
                                        for ingredients and cooking processes.
    * :func:`run_preprocessing`       — streaming orchestrator over the full
                                        corpus producing gzip JSONL + stats.
    * :func:`evaluate_parser_against_ner` — parser accuracy gate vs NER.

Design principles (from the Week-3 plan):
    * Never load the full 2.29 GB CSV; always stream in chunks.
    * Preserve raw data; emit normalised copies alongside.
    * Reproducible and deterministic (fixed seed, stable ordering).
    * Bounded memory: incremental Counters, no unbounded per-recipe lists.
"""

from __future__ import annotations

import html
import re
import unicodedata

from src.data.ingredient_parser import (
    _UNIT_ALT,
    _UNIT_CANON,
    parse_ingredient,
)
from src.data.repair import (
    clean_ner_list,
    fix_spacing_artifacts,
    normalize_ner_term,
    repair_fractions,
    strip_control_chars,
)

# ──────────────────────────────────────────────────────────────────────────────
# Part A — text normalisation
# ──────────────────────────────────────────────────────────────────────────────

# Culinary Unicode we must NOT let NFKC or stripping destroy.
#   ° degree, ¼½¾ etc. fractions, é/ü/ñ accents, curly quotes.
# NFKC would turn "½" into "1⁄2" and "①" into "1"; it also splits ligatures.
# We want the fraction/degree preservation, so we normalise then restore the
# vulgar fractions and degree sign that NFKC rewrites.
_VULGAR_FRACTIONS = "½⅓⅔¼¾⅕⅖⅗⅘⅙⅚⅛⅜⅝⅞⅐⅑⅒"
_FRACTION_PLACEHOLDERS = {
    ch: f"\ue000{i}\ue001" for i, ch in enumerate(_VULGAR_FRACTIONS)
}
_FRACTION_RESTORE = {v: k for k, v in _FRACTION_PLACEHOLDERS.items()}
_DEGREE_PLACEHOLDER = "\ue010"

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_MULTISPACE_RE = re.compile(r"[ ]{2,}")


def normalize_text(text: str, *, lowercase: bool = False) -> str:
    """Normalise a single recipe string while preserving culinary Unicode.

    Pipeline:
        1. HTML-unescape entities (``&amp;`` -> ``&``, ``&#39;`` -> ``'``).
        2. Strip any residual HTML tags.
        3. Protect vulgar fractions (½ ¼ …) and the degree sign (°) from NFKC.
        4. Apply NFKC normalisation (compatibility + canonical composition)
           so look-alike code points collapse to a canonical form.
        5. Restore the protected fractions and degree sign.
        6. Remove control / zero-width chars and normalise exotic spaces
           (delegates to :func:`strip_control_chars`).
        7. Insert missing spaces after glued commas/semicolons
           (delegates to :func:`fix_spacing_artifacts`).
        8. Collapse whitespace runs and trim.

    Casing is preserved by default: BERT domain-adaptive pretraining benefits
    from natural case (proper nouns, acronyms like "BBQ"). Pass
    ``lowercase=True`` only for case-insensitive comparison keys.

    Args:
        text: Any recipe text (title, ingredient line, instruction step).
        lowercase: If True, lowercase the final result.

    Returns:
        The normalised string. Non-strings / empties are returned unchanged.
    """
    if not isinstance(text, str) or not text.strip():
        return text

    # 1-2. HTML.
    result = html.unescape(text)
    result = _HTML_TAG_RE.sub(" ", result)

    # 3. Protect culinary glyphs from NFKC rewriting.
    for ch, placeholder in _FRACTION_PLACEHOLDERS.items():
        result = result.replace(ch, placeholder)
    result = result.replace("°", _DEGREE_PLACEHOLDER)

    # 4. NFKC.
    result = unicodedata.normalize("NFKC", result)

    # 5. Restore.
    for placeholder, ch in _FRACTION_RESTORE.items():
        result = result.replace(placeholder, ch)
    result = result.replace(_DEGREE_PLACEHOLDER, "°")

    # 6-7. Control chars, exotic spaces, glued punctuation.
    result = strip_control_chars(result)
    result = fix_spacing_artifacts(result)

    # 8. Whitespace.
    result = _MULTISPACE_RE.sub(" ", result).strip()

    if lowercase:
        result = result.lower()
    return result


def normalize_recipe_fields(
    recipe: dict,
    *,
    min_fraction_confidence: str = "high",
) -> dict:
    """Normalise all text fields of one recipe, preserving the originals.

    Expects a dict with keys (any subset of): ``title``, ``ingredients``
    (list[str]), ``instructions`` (list[str]), ``ner`` (list[str]). Returns a
    new dict that keeps the raw fields and adds normalised counterparts:

        title_normalized                 : str
        ingredients_normalized           : list[str]   (fraction-repaired)
        ingredients_fraction_repairs     : int
        instructions_normalized          : list[str]
        ner_cleaned                      : list[str]
        ner_dropped                      : int

    Fraction repair is applied to ingredient lines only (instructions rarely
    contain corrupted fractions and the risk/benefit is worse there).

    Args:
        recipe: A recipe dict from the loader.
        min_fraction_confidence: Passed to :func:`repair_fractions`.

    Returns:
        A new dict with normalised fields added.
    """
    out = dict(recipe)

    title = recipe.get("title")
    if isinstance(title, str):
        out["title_normalized"] = normalize_text(title)

    fraction_repairs = 0
    ingredients = recipe.get("ingredients") or []
    if ingredients:
        norm_ingredients: list[str] = []
        for line in ingredients:
            if not isinstance(line, str):
                continue
            normalized = normalize_text(line)
            repaired, _conf, changes = repair_fractions(
                normalized, min_confidence=min_fraction_confidence
            )
            if changes:
                fraction_repairs += len(changes)
            norm_ingredients.append(repaired)
        out["ingredients_normalized"] = norm_ingredients
    out["ingredients_fraction_repairs"] = fraction_repairs

    instructions = recipe.get("instructions") or []
    if instructions:
        out["instructions_normalized"] = [
            normalize_text(step)
            for step in instructions
            if isinstance(step, str)
        ]

    ner = recipe.get("ner") or []
    if ner:
        cleaned, dropped = clean_ner_list(ner)
        out["ner_cleaned"] = cleaned
        out["ner_dropped"] = len(dropped)

    return out


# ──────────────────────────────────────────────────────────────────────────────
# Part B — instruction structuring
# ──────────────────────────────────────────────────────────────────────────────

from src.data.vocabulary import extract_cooking_verbs

# Abbreviations whose trailing period must NOT trigger a sentence split.
_ABBREVIATIONS = {
    "approx", "approximately", "c", "deg", "doz", "e.g", "etc", "fl", "g",
    "gal", "hr", "hrs", "i.e", "in", "kg", "l", "lb", "lbs", "min", "mins",
    "ml", "mr", "mrs", "ms", "no", "oz", "pkg", "pt", "qt", "sec", "st",
    "t", "tbl", "tbs", "tbsp", "tsp", "vs", "wt",
}

# Temperatures: "350°F", "350 degrees F", "180°C", "180 C", "gas mark 4".
_TEMP_RE = re.compile(
    r"(\d{2,3})\s*(?:°|degrees?\b|deg\b)?\s*(?:°\s*)?([fc])\b"
    r"|(\d{2,3})\s*°"
    r"|gas\s*mark\s*(\d)",
    re.IGNORECASE,
)

# Times: "10 minutes", "1 hour", "1-2 hrs", "30 sec", "overnight".
_TIME_RE = re.compile(
    r"(\d+(?:\s*(?:-|–|to)\s*\d+)?)\s*"
    r"(hours?|hrs?|hr|minutes?|mins?|min|seconds?|secs?|sec|days?)\b"
    r"|(overnight)",
    re.IGNORECASE,
)

# Sentence terminator followed by whitespace + a capital / digit start.
_SENT_SPLIT_RE = re.compile(r"([.!?])\s+(?=[A-Z0-9])")


def _split_sentences(text: str) -> list[str]:
    """Split text into sentences, guarding common cooking abbreviations."""
    if not text:
        return []
    # Protect abbreviation periods by masking them, split, then restore.
    masked = text
    # Mask "tsp." style: word char(s) that match a known abbreviation + period.
    def _mask(m: re.Match) -> str:
        word = m.group(1)
        if word.lower().rstrip(".") in _ABBREVIATIONS:
            return word + "\ue020"  # placeholder for the period
        return m.group(0)

    masked = re.sub(r"\b([A-Za-z]+)\.", _mask, masked)
    # A temperature unit period IS a real sentence end ("180°C. Fry ..."):
    # un-mask a masked period when it directly follows a degree temperature.
    masked = re.sub(r"(°\s*[CF])\ue020", r"\1.", masked)
    # Also protect decimal points: "1.5" -> keep.
    masked = re.sub(r"(?<=\d)\.(?=\d)", "\ue021", masked)

    pieces = _SENT_SPLIT_RE.split(masked)
    # re.split with a capturing group interleaves the delimiters; re-join.
    sentences: list[str] = []
    buf = ""
    for i, part in enumerate(pieces):
        if part in (".", "!", "?"):
            buf += part
            sentences.append(buf.strip())
            buf = ""
        else:
            buf += part
    if buf.strip():
        sentences.append(buf.strip())

    # Restore masked characters.
    restored = []
    for s in sentences:
        s = s.replace("\ue020", ".").replace("\ue021", ".")
        s = s.strip()
        if s:
            restored.append(s)
    return restored


def _extract_temperatures(text: str) -> list[dict]:
    """Extract cooking temperatures as {value, unit} dicts."""
    temps: list[dict] = []
    for m in _TEMP_RE.finditer(text):
        if m.group(1) and m.group(2):
            temps.append({"value": int(m.group(1)), "unit": m.group(2).upper()})
        elif m.group(3):
            temps.append({"value": int(m.group(3)), "unit": None})
        elif m.group(4):
            temps.append({"value": int(m.group(4)), "unit": "gas_mark"})
    return temps


def _extract_times(text: str) -> list[dict]:
    """Extract durations as {value, unit} dicts (value kept as raw string)."""
    times: list[dict] = []
    for m in _TIME_RE.finditer(text):
        if m.group(3):  # overnight
            times.append({"value": None, "unit": "overnight"})
        else:
            value = re.sub(r"\s+", "", m.group(1))
            unit = m.group(2).lower()
            # Canonicalise the unit family.
            if unit.startswith("h"):
                unit_canon = "hour"
            elif unit.startswith("m"):
                unit_canon = "minute"
            elif unit.startswith("s"):
                unit_canon = "second"
            elif unit.startswith("d"):
                unit_canon = "day"
            else:
                unit_canon = unit
            times.append({"value": value, "unit": unit_canon})
    return times


# Quantities inside instruction text: "2 cups", "1/2 teaspoon", "1 1/2 c.",
# "3 tbsp". Reuses the ingredient parser's unit vocabulary for the unit token
# so canonicalisation is consistent across the pipeline.
_INSTR_QTY_RE = re.compile(
    r"\b(\d+\s+\d+/\d+|\d+/\d+|\d+\.\d+|\d+)\s+"
    rf"({_UNIT_ALT})(?=[\s.,;)]|$)",
    re.IGNORECASE,
)


def _extract_quantities(text: str) -> list[dict]:
    """Extract measurement quantities embedded in an instruction step.

    Returns a list of {value, unit, unit_canonical} dicts. Times and
    temperatures are handled separately; this captures ingredient-style
    amounts that appear in directions (e.g. "add 2 cups of flour").
    """
    out: list[dict] = []
    for m in _INSTR_QTY_RE.finditer(text):
        value = re.sub(r"\s+", " ", m.group(1).strip())
        unit_surface = m.group(2)
        canonical, _type = _UNIT_CANON.get(
            unit_surface.lower(), (unit_surface.lower(), None)
        )
        out.append(
            {"value": value, "unit": unit_surface.lower(), "unit_canonical": canonical}
        )
    return out


def structure_instructions(steps) -> dict:
    """Structure a recipe's instructions into steps with extracted metadata.

    Accepts either a list of instruction strings (RecipeNLG's native form) or
    a single instruction blob string. Each list element is treated as a step,
    but multi-sentence steps are further split into sentences so downstream
    step counts are meaningful.

    For every step we extract (PDF item 4 — action verbs, temperatures,
    times, quantities within instructions):
        * ``actions``      — canonical cooking verbs (via extract_cooking_verbs)
        * ``temperatures`` — [{value, unit}] e.g. {"value":350,"unit":"F"}
        * ``times``        — [{value, unit}] e.g. {"value":"10","unit":"minute"}
        * ``quantities``   — [{value, unit, unit_canonical}] e.g.
                             {"value":"2","unit":"cups","unit_canonical":"cup"}

    Args:
        steps: list[str] of instruction steps, or a single string.

    Returns:
        Dict with keys:
            steps            : list[str]   (cleaned, sentence-split)
            n_steps          : int
            actions          : list[str]   (unique canonical verbs, ordered)
            temperatures     : list[dict]
            times            : list[dict]
            quantities       : list[dict]
            has_temperature  : bool
            has_time         : bool
            has_quantity     : bool
    """
    if isinstance(steps, str):
        raw_steps = [steps]
    elif isinstance(steps, list):
        raw_steps = [s for s in steps if isinstance(s, str)]
    else:
        raw_steps = []

    clean_steps: list[str] = []
    for step in raw_steps:
        norm = normalize_text(step)
        if not norm:
            continue
        for sentence in _split_sentences(norm):
            if sentence:
                clean_steps.append(sentence)

    all_temps: list[dict] = []
    all_times: list[dict] = []
    all_quantities: list[dict] = []
    action_order: list[str] = []
    seen_actions: set[str] = set()

    for step in clean_steps:
        all_temps.extend(_extract_temperatures(step))
        all_times.extend(_extract_times(step))
        all_quantities.extend(_extract_quantities(step))

    # Actions across the whole recipe (dedupe canonical forms, keep order).
    for _surface, canonical, _cat in extract_cooking_verbs(clean_steps):
        if canonical not in seen_actions:
            seen_actions.add(canonical)
            action_order.append(canonical)

    return {
        "steps": clean_steps,
        "n_steps": len(clean_steps),
        "actions": action_order,
        "temperatures": all_temps,
        "times": all_times,
        "quantities": all_quantities,
        "has_temperature": bool(all_temps),
        "has_time": bool(all_times),
        "has_quantity": bool(all_quantities),
    }


# ──────────────────────────────────────────────────────────────────────────────
# Part C — canonical vocabulary builders (memory-bounded, incremental)
# ──────────────────────────────────────────────────────────────────────────────

from collections import Counter, defaultdict


class IngredientVocabulary:
    """Incremental, memory-bounded canonical ingredient vocabulary.

    Fed one recipe's parsed ingredients at a time via :meth:`update`, it
    accumulates:
        * corpus frequency of each canonical ingredient name,
        * how many distinct recipes each name appears in,
        * the surface forms (raw names) mapped to each canonical form.

    Memory is bounded by the number of *distinct* ingredient names, not by the
    corpus size, so it is safe to stream all 2.23M recipes through it. To keep
    the surface-form sets from growing without limit on pathological inputs,
    at most ``max_surfaces_per_term`` surfaces are retained per canonical form.

    The canonical form is the parser's ``name`` field (already lowercased and
    stripped of quantity/unit/state). ``normalization_method`` records how the
    canonical form was derived so the vocabulary is auditable.
    """

    def __init__(self, max_surfaces_per_term: int = 25) -> None:
        self.corpus_count: Counter[str] = Counter()
        self.recipe_count: Counter[str] = Counter()
        self._surfaces: dict[str, set[str]] = defaultdict(set)
        self._method: dict[str, str] = {}
        self._confidence: dict[str, Counter] = defaultdict(Counter)
        # NER cross-reference: which NER gazetteer terms co-occur as the head
        # for each canonical ingredient name (PDF item 5 — ingredient synonyms).
        self._ner_synonyms: dict[str, set[str]] = defaultdict(set)
        self.max_ner_synonyms = 15
        self.max_surfaces_per_term = max_surfaces_per_term
        self.n_recipes = 0
        self.n_ingredient_lines = 0

    def update(
        self,
        parsed_ingredients: list[dict],
        ner_terms: list[str] | None = None,
    ) -> None:
        """Fold one recipe's parsed ingredients into the vocabulary.

        Args:
            parsed_ingredients: The recipe's parsed ingredient dicts.
            ner_terms: The recipe's cleaned NER gazetteer terms, used to build
                the ingredient-synonym cross-reference. Each parsed name is
                linked to any NER term it substring-matches.
        """
        self.n_recipes += 1
        ner_norm = [
            normalize_ner_term(t) for t in (ner_terms or []) if isinstance(t, str)
        ]
        ner_norm = [t for t in ner_norm if t]
        seen_this_recipe: set[str] = set()
        for parsed in parsed_ingredients:
            self.n_ingredient_lines += 1
            name = parsed.get("name")
            if not name or name == "UNKNOWN":
                continue
            canonical = name  # already normalised by the parser
            self.corpus_count[canonical] += 1
            if len(self._surfaces[canonical]) < self.max_surfaces_per_term:
                raw = parsed.get("raw")
                if isinstance(raw, str):
                    self._surfaces[canonical].add(raw.strip().lower())
            # Cross-reference NER synonyms: NER terms that align with this name.
            if len(self._ner_synonyms[canonical]) < self.max_ner_synonyms:
                for term in ner_norm:
                    if term != canonical and (term in canonical or canonical in term):
                        self._ner_synonyms[canonical].add(term)
            self._confidence[canonical][parsed.get("confidence") or "none"] += 1
            self._method.setdefault(canonical, "parser_name_field")
            seen_this_recipe.add(canonical)
        for canonical in seen_this_recipe:
            self.recipe_count[canonical] += 1

    def _dominant_confidence(self, canonical: str) -> str:
        counts = self._confidence.get(canonical)
        if not counts:
            return "none"
        return counts.most_common(1)[0][0]

    def to_rows(self, min_count: int = 1, top_n: int | None = None) -> list[dict]:
        """Materialise the vocabulary as a list of row dicts.

        Args:
            min_count: Minimum corpus frequency to include a term.
            top_n: If set, keep only the ``top_n`` most frequent terms.

        Returns:
            List of dicts with keys: canonical_term, raw_term (representative
            surface), surface_forms, corpus_count, recipe_count,
            normalization_method, confidence.
        """
        items = self.corpus_count.most_common(top_n)
        rows: list[dict] = []
        for canonical, count in items:
            if count < min_count:
                continue
            surfaces = sorted(self._surfaces.get(canonical, {canonical}))
            ner_syn = sorted(self._ner_synonyms.get(canonical, set()))
            rows.append(
                {
                    "canonical_term": canonical,
                    "raw_term": surfaces[0] if surfaces else canonical,
                    "surface_forms": ", ".join(surfaces),
                    "ner_synonyms": ", ".join(ner_syn),
                    "corpus_count": count,
                    "recipe_count": self.recipe_count.get(canonical, 0),
                    "normalization_method": self._method.get(
                        canonical, "parser_name_field"
                    ),
                    "confidence": self._dominant_confidence(canonical),
                }
            )
        return rows

    def size(self) -> int:
        return len(self.corpus_count)


class ProcessVocabulary:
    """Incremental, memory-bounded cooking-process vocabulary.

    Fed one recipe's structured-instruction output (or raw instruction list)
    at a time. Accumulates canonical cooking verbs with corpus/recipe counts,
    the category assigned by the shared verb map, and the surface forms seen.
    Memory is bounded by the number of distinct cooking verbs (a few hundred).
    """

    def __init__(self) -> None:
        self.corpus_count: Counter[str] = Counter()
        self.recipe_count: Counter[str] = Counter()
        self._surfaces: dict[str, set[str]] = defaultdict(set)
        self._category: dict[str, str] = {}
        self.n_recipes = 0

    def update_from_instructions(self, instructions: list[str]) -> None:
        """Fold one recipe's instruction steps into the vocabulary."""
        self.n_recipes += 1
        seen: set[str] = set()
        for surface, canonical, category in extract_cooking_verbs(instructions):
            self.corpus_count[canonical] += 1
            self._surfaces[canonical].add(surface)
            self._category[canonical] = category
            seen.add(canonical)
        for canonical in seen:
            self.recipe_count[canonical] += 1

    def to_rows(self, min_count: int = 1, top_n: int | None = None) -> list[dict]:
        """Materialise the vocabulary as a list of row dicts.

        Returns rows with keys: canonical_term, raw_term, surface_forms,
        category, corpus_count, recipe_count, normalization_method, confidence.
        """
        items = self.corpus_count.most_common(top_n)
        rows: list[dict] = []
        for canonical, count in items:
            if count < min_count:
                continue
            surfaces = sorted(self._surfaces.get(canonical, {canonical}))
            rows.append(
                {
                    "canonical_term": canonical,
                    "raw_term": surfaces[0] if surfaces else canonical,
                    "surface_forms": ", ".join(surfaces),
                    "category": self._category.get(canonical, "unknown"),
                    "corpus_count": count,
                    "recipe_count": self.recipe_count.get(canonical, 0),
                    "normalization_method": "verb_lemma_map",
                    "confidence": "high",
                }
            )
        return rows

    def size(self) -> int:
        return len(self.corpus_count)


def build_unit_vocabulary() -> list[dict]:
    """Build the canonical UNIT-mapping table (PDF item 5).

    Produces one row per raw unit surface form mapping it to its canonical
    unit, e.g. ``tsp -> teaspoon``, ``t. -> teaspoon``, ``teaspoon ->
    teaspoon``. Each row carries the audit columns the plan asks for:
    ``raw_term, canonical_term, normalization_method, confidence`` (plus the
    unit type). This is a deterministic, corpus-independent lookup derived
    from the ingredient parser's unit vocabulary, so equivalence is only ever
    asserted where it is clearly justified.

    Returns:
        List of dicts with keys: raw_term, canonical_term, unit_type,
        normalization_method, confidence.
    """
    rows: list[dict] = []
    for surface in sorted(_UNIT_CANON.keys()):
        canonical, unit_type = _UNIT_CANON[surface]
        rows.append(
            {
                "raw_term": surface,
                "canonical_term": canonical,
                "unit_type": unit_type,
                "normalization_method": "unit_lookup_table",
                "confidence": "high",
            }
        )
    return rows


# ──────────────────────────────────────────────────────────────────────────────
# Part D — streaming orchestrator
# ──────────────────────────────────────────────────────────────────────────────

import gzip
import io
import json
import logging
import time
from pathlib import Path

from src.data.loader import iter_recipenlg
from src.data.splits import load_splits

logger = logging.getLogger(__name__)

_DEFAULT_OUT_DIR = "data/processed"


def process_recipe(row: dict) -> dict:
    """Turn one raw RecipeNLG row into a clean, structured record.

    Args:
        row: Dict with keys id, title, ingredients (list), instructions
            (list), link, source, ner (list), and optionally partition.

    Returns:
        A clean record dict (see :func:`run_preprocessing` for the schema).
    """
    normalized = normalize_recipe_fields(row)

    ingredients_raw = row.get("ingredients") or []
    parsed_ingredients = [
        parse_ingredient(line)
        for line in normalized.get("ingredients_normalized", ingredients_raw)
        if isinstance(line, str)
    ]

    instruction_meta = structure_instructions(
        normalized.get("instructions_normalized")
        or row.get("instructions")
        or []
    )

    return {
        "id": row.get("id"),
        "title": normalized.get("title_normalized", row.get("title")),
        "source": row.get("source"),
        "partition": row.get("partition"),
        "ingredients_raw": ingredients_raw,
        "ingredients_parsed": parsed_ingredients,
        "instructions": instruction_meta["steps"],
        "instruction_meta": {
            "n_steps": instruction_meta["n_steps"],
            "actions": instruction_meta["actions"],
            "temperatures": instruction_meta["temperatures"],
            "times": instruction_meta["times"],
            "quantities": instruction_meta["quantities"],
            "has_temperature": instruction_meta["has_temperature"],
            "has_time": instruction_meta["has_time"],
            "has_quantity": instruction_meta["has_quantity"],
        },
        "ner": normalized.get("ner_cleaned", row.get("ner") or []),
        "fraction_repairs": normalized.get("ingredients_fraction_repairs", 0),
    }


def _load_partition_map(splits_path: str | Path | None) -> dict:
    """Load id -> partition as a plain dict (bounded, ~one entry per recipe)."""
    try:
        splits = load_splits(splits_path)
    except FileNotFoundError:
        logger.warning("splits.csv not found; partition will be None for all.")
        return {}
    id_col = "id" if "id" in splits.columns else splits.columns[0]
    return dict(zip(splits[id_col].tolist(), splits["partition"].tolist()))


def run_preprocessing(
    *,
    out_dir: str | Path = _DEFAULT_OUT_DIR,
    chunksize: int = 100_000,
    nrows: int | None = None,
    splits_path: str | Path | None = None,
    plain: bool = False,
    seed: int = 42,
    data_dir: str | Path | None = None,
    filename: str | None = None,
    min_vocab_count: int = 5,
    log_every: int = 100_000,
) -> dict:
    """Stream the full corpus, emit clean JSONL, and build vocabularies.

    Memory stays bounded: at most one chunk of recipes plus the two vocabulary
    accumulators (sized by distinct terms) and the id->partition map are held
    in RAM at once. Output is gzip-compressed JSONL by default because only a
    few GB of disk is free and the uncompressed corpus would be ~1.5-2 GB.

    Args:
        out_dir: Directory for outputs (created if missing).
        chunksize: Rows per streaming chunk.
        nrows: Optional cap on rows processed (for smoke tests).
        splits_path: Path to splits.csv (id -> partition). Default project path.
        plain: If True, write uncompressed ``recipes_clean.jsonl`` instead of
            ``recipes_clean.jsonl.gz``.
        seed: Reserved for reproducibility of any sampling (currently none).
        data_dir, filename: Passed through to :func:`iter_recipenlg`.
        min_vocab_count: Minimum corpus frequency for a vocab term to be kept.
        log_every: Emit a progress log every this many recipes.

    Returns:
        A stats dict (also written to ``week3_preprocessing_stats.json``).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    jsonl_name = "recipes_clean.jsonl" if plain else "recipes_clean.jsonl.gz"
    jsonl_path = out_dir / jsonl_name
    ingredient_vocab_path = out_dir / "ingredient_vocabulary.json"
    process_vocab_path = out_dir / "cooking_process_vocabulary.json"
    unit_vocab_path = out_dir / "unit_vocabulary.json"
    stats_path = out_dir / "week3_preprocessing_stats.json"

    partition_map = _load_partition_map(splits_path)

    ingredient_vocab = IngredientVocabulary()
    process_vocab = ProcessVocabulary()

    stats = {
        "n_recipes": 0,
        "n_ingredient_lines": 0,
        "n_ingredients_named": 0,
        "n_ingredients_high_conf": 0,
        "n_fraction_repairs": 0,
        "n_steps_total": 0,
        "n_recipes_with_temperature": 0,
        "n_recipes_with_time": 0,
        "n_recipes_with_quantity": 0,
        "n_instruction_quantities": 0,
        "n_ner_terms": 0,
        "partition_counts": {},
        "source_counts": {},
        "config": {
            "chunksize": chunksize,
            "nrows": nrows,
            "plain": plain,
            "seed": seed,
            "min_vocab_count": min_vocab_count,
        },
    }

    filenames_kwargs = {}
    if data_dir is not None:
        filenames_kwargs["data_dir"] = data_dir
    if filename is not None:
        filenames_kwargs["filename"] = filename

    open_fn = (
        (lambda p: open(p, "w", encoding="utf-8"))
        if plain
        else (lambda p: io.TextIOWrapper(gzip.open(p, "wb"), encoding="utf-8"))
    )

    start = time.time()
    logger.info("Preprocessing -> %s (chunksize=%d, nrows=%s)",
                jsonl_path, chunksize, nrows)

    with open_fn(jsonl_path) as out_fh:
        for chunk in iter_recipenlg(
            chunksize=chunksize, nrows=nrows, parse_lists=True, **filenames_kwargs
        ):
            records = chunk.to_dict("records")
            for row in records:
                rid = row.get("id")
                row["partition"] = partition_map.get(rid)

                record = process_recipe(row)

                out_fh.write(json.dumps(record, ensure_ascii=False))
                out_fh.write("\n")

                # Vocabularies.
                ingredient_vocab.update(
                    record["ingredients_parsed"], ner_terms=record["ner"]
                )
                process_vocab.update_from_instructions(record["instructions"])

                # Stats.
                stats["n_recipes"] += 1
                parsed = record["ingredients_parsed"]
                stats["n_ingredient_lines"] += len(parsed)
                stats["n_ingredients_named"] += sum(1 for p in parsed if p["name"])
                stats["n_ingredients_high_conf"] += sum(
                    1 for p in parsed if p["confidence"] == "high"
                )
                stats["n_fraction_repairs"] += record["fraction_repairs"]
                meta = record["instruction_meta"]
                stats["n_steps_total"] += meta["n_steps"]
                if meta["has_temperature"]:
                    stats["n_recipes_with_temperature"] += 1
                if meta["has_time"]:
                    stats["n_recipes_with_time"] += 1
                if meta.get("has_quantity"):
                    stats["n_recipes_with_quantity"] += 1
                stats["n_instruction_quantities"] += len(meta.get("quantities", []))
                stats["n_ner_terms"] += len(record["ner"])
                part = record["partition"]
                stats["partition_counts"][part] = (
                    stats["partition_counts"].get(part, 0) + 1
                )
                src = record["source"]
                stats["source_counts"][src] = (
                    stats["source_counts"].get(src, 0) + 1
                )

                if stats["n_recipes"] % log_every == 0:
                    elapsed = time.time() - start
                    rate = stats["n_recipes"] / max(elapsed, 1e-9)
                    logger.info(
                        "  %d recipes | %.0f rec/s | ingredient vocab=%d | "
                        "process vocab=%d",
                        stats["n_recipes"], rate,
                        ingredient_vocab.size(), process_vocab.size(),
                    )

    # Finalise vocabularies.
    ingredient_rows = ingredient_vocab.to_rows(min_count=min_vocab_count)
    process_rows = process_vocab.to_rows(min_count=1)

    with open(ingredient_vocab_path, "w", encoding="utf-8") as fh:
        json.dump(
            {
                "n_terms": len(ingredient_rows),
                "min_count": min_vocab_count,
                "terms": ingredient_rows,
            },
            fh, ensure_ascii=False, indent=1,
        )
    with open(process_vocab_path, "w", encoding="utf-8") as fh:
        json.dump(
            {"n_terms": len(process_rows), "terms": process_rows},
            fh, ensure_ascii=False, indent=1,
        )
    unit_rows = build_unit_vocabulary()
    with open(unit_vocab_path, "w", encoding="utf-8") as fh:
        json.dump(
            {"n_terms": len(unit_rows), "terms": unit_rows},
            fh, ensure_ascii=False, indent=1,
        )

    elapsed = time.time() - start
    stats["elapsed_seconds"] = round(elapsed, 1)
    stats["recipes_per_second"] = round(stats["n_recipes"] / max(elapsed, 1e-9), 1)
    stats["ingredient_vocab_size"] = ingredient_vocab.size()
    stats["ingredient_vocab_kept"] = len(ingredient_rows)
    stats["process_vocab_size"] = process_vocab.size()
    stats["outputs"] = {
        "recipes_jsonl": str(jsonl_path),
        "ingredient_vocabulary": str(ingredient_vocab_path),
        "cooking_process_vocabulary": str(process_vocab_path),
        "unit_vocabulary": str(unit_vocab_path),
        "stats": str(stats_path),
    }
    # Derived rates.
    lines = max(stats["n_ingredient_lines"], 1)
    stats["pct_ingredients_named"] = round(
        100 * stats["n_ingredients_named"] / lines, 2
    )
    stats["pct_ingredients_high_conf"] = round(
        100 * stats["n_ingredients_high_conf"] / lines, 2
    )

    with open(stats_path, "w", encoding="utf-8") as fh:
        json.dump(stats, fh, ensure_ascii=False, indent=1)

    logger.info(
        "Done: %d recipes in %.1fs (%.0f rec/s). ingredient vocab=%d kept=%d, "
        "process vocab=%d. -> %s",
        stats["n_recipes"], elapsed, stats["recipes_per_second"],
        ingredient_vocab.size(), len(ingredient_rows), process_vocab.size(),
        jsonl_path,
    )
    return stats


# ──────────────────────────────────────────────────────────────────────────────
# Part E — parser accuracy gate vs NER
# ──────────────────────────────────────────────────────────────────────────────

import random


def _name_matches_ner(parsed_name: str, ner_norm: list[str]) -> bool:
    """True if a parsed ingredient name aligns with any NER term.

    Match is order-insensitive substring in either direction on the
    normalised forms: "brown sugar" matches NER "sugar", and "flour" matches
    NER "all-purpose flour". This mirrors how the NER gazetteer generalises
    ingredient heads.
    """
    if not parsed_name:
        return False
    pn = normalize_ner_term(parsed_name)
    if not pn:
        return False
    for term in ner_norm:
        if not term:
            continue
        if pn == term or pn in term or term in pn:
            return True
        # Token overlap: any shared content word (length > 2).
        pn_tokens = {t for t in pn.split() if len(t) > 2}
        term_tokens = {t for t in term.split() if len(t) > 2}
        if pn_tokens & term_tokens:
            return True
    return False


def evaluate_parser_against_ner(
    *,
    sample_size: int = 1000,
    seed: int = 42,
    threshold: float = 0.80,
    chunksize: int = 50_000,
    max_scan: int | None = None,
    data_dir: str | Path | None = None,
    filename: str | None = None,
) -> dict:
    """Reservoir-sample recipes and score parser names against NER.

    For each sampled recipe, every ingredient line is parsed and its ``name``
    is checked against that recipe's NER terms. Accuracy is the fraction of
    ingredient lines whose parsed name matches an NER term. The NER column is
    the Week-6 weak-supervision label source, so a high match rate means the
    parser's ingredient heads agree with the dataset's own gazetteer.

    Reservoir sampling gives a uniform random sample over the whole corpus in a
    single streaming pass with bounded memory (holds at most ``sample_size``
    recipes).

    Args:
        sample_size: Number of recipes to sample.
        seed: RNG seed for reproducible sampling.
        threshold: Minimum accuracy required to pass the gate.
        chunksize: Streaming chunk size.
        max_scan: Optional cap on recipes scanned (for fast tests). None =
            scan the whole corpus so the sample is uniform.
        data_dir, filename: Passed through to :func:`iter_recipenlg`.

    Returns:
        Dict with keys: sample_size, n_ingredient_lines, n_matched,
        accuracy, threshold, passed, n_scanned, examples_failed.
    """
    rng = random.Random(seed)
    reservoir: list[dict] = []
    n_scanned = 0

    filenames_kwargs = {}
    if data_dir is not None:
        filenames_kwargs["data_dir"] = data_dir
    if filename is not None:
        filenames_kwargs["filename"] = filename

    for chunk in iter_recipenlg(
        chunksize=chunksize, parse_lists=True,
        nrows=max_scan, **filenames_kwargs
    ):
        for row in chunk.to_dict("records"):
            n_scanned += 1
            if len(reservoir) < sample_size:
                reservoir.append(row)
            else:
                j = rng.randint(0, n_scanned - 1)
                if j < sample_size:
                    reservoir[j] = row

    n_lines = 0
    n_matched = 0
    examples_failed: list[dict] = []

    for row in reservoir:
        ner_terms = row.get("ner") or []
        ner_norm = [normalize_ner_term(t) for t in ner_terms if isinstance(t, str)]
        for line in row.get("ingredients") or []:
            if not isinstance(line, str) or not line.strip():
                continue
            parsed = parse_ingredient(line)
            name = parsed.get("name")
            if name is None:
                continue
            n_lines += 1
            if _name_matches_ner(name, ner_norm):
                n_matched += 1
            elif len(examples_failed) < 30:
                examples_failed.append(
                    {"raw": line, "parsed_name": name, "ner": ner_terms}
                )

    accuracy = n_matched / max(n_lines, 1)
    return {
        "sample_size": len(reservoir),
        "n_scanned": n_scanned,
        "n_ingredient_lines": n_lines,
        "n_matched": n_matched,
        "accuracy": round(accuracy, 4),
        "threshold": threshold,
        "passed": accuracy >= threshold,
        "examples_failed": examples_failed,
    }
