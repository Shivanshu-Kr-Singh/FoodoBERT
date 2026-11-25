"""Assemble and categorize the RecipeNLG culinary vocabulary (Week 5).

Builds the project's domain vocabulary by combining the Week-3 artifacts
(ingredient / cooking-process / unit vocabularies, each already carrying exact
corpus and recipe frequencies over all 2,231,142 recipes) with the curated
maps in :mod:`src.data.vocabulary` and the NER term-sets in
:mod:`src.data.quality`.

Every term is assigned one of six entity categories — the entity type schema
that Week 6 annotation and Week 9 masking consume:

* ``INGREDIENT`` — a food item (from the ingredient vocabulary / NER column)
* ``PROCESS``    — a cooking action verb (from the cooking-process vocabulary)
* ``STATE``      — an ingredient preparation / modifier (chopped, melted, …)
* ``UTENSIL``    — equipment (pan, pot, oven, whisk, …)
* ``CUISINE``    — a cuisine label (Italian, Indian, …)
* ``FOOD_TERM``  — a general culinary term that is none of the above

Scale note (2.23M recipes)
--------------------------
We do not re-scan the raw corpus: the Week-3 vocabularies already hold exact
``corpus_count`` / ``recipe_count`` for every distinct term, so this module is
pure assembly + categorization and runs in seconds with bounded memory. Terms
are ranked by corpus frequency so the downstream consumer can take a
coverage-weighted top-K rather than an arbitrary flat cut.

This module imports the ``src.data`` *submodules directly* (not the package)
to avoid the sklearn dependency pulled in by ``src.data.duplicates``.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

from src.data.quality import (
    STRUCTURAL_NER_TERMS,
    UNIT_ONLY_NER_TERMS,
)
from src.data.repair import normalize_ner_term
from src.data.vocabulary import (
    _CANONICAL,
    _CUISINE_SIGNALS,
    _STATES,
    _VERB_TO_CATEGORY,
)

# Entity categories — THE entity type schema (frozen in Week 5).
INGREDIENT = "INGREDIENT"
PROCESS = "PROCESS"
STATE = "STATE"
UTENSIL = "UTENSIL"
CUISINE = "CUISINE"
FOOD_TERM = "FOOD_TERM"

ENTITY_CATEGORIES = [INGREDIENT, PROCESS, STATE, UTENSIL, CUISINE, FOOD_TERM]

DEFAULT_PROCESSED_DIR = "data/processed"

# A curated utensil gazetteer. RecipeNLG's NER column is ingredient-only and
# the Week-3 vocabularies have no utensil list, so we seed one here. These are
# matched against instruction text in Week 6, not invented per-recipe.
UTENSIL_GAZETTEER: set[str] = {
    "pan", "frying pan", "saucepan", "skillet", "pot", "stockpot", "dutch oven",
    "wok", "griddle", "roasting pan", "baking pan", "baking sheet", "sheet pan",
    "cookie sheet", "baking dish", "casserole dish", "casserole", "cake pan",
    "loaf pan", "muffin pan", "muffin tin", "pie plate", "pie pan", "ramekin",
    "bowl", "mixing bowl", "oven", "broiler", "grill", "microwave", "stove",
    "stovetop", "burner", "double boiler", "steamer", "colander", "strainer",
    "sieve", "whisk", "spatula", "wooden spoon", "slotted spoon", "ladle",
    "tongs", "knife", "chef's knife", "paring knife", "cutting board",
    "grater", "box grater", "peeler", "zester", "rolling pin", "mortar",
    "pestle", "blender", "food processor", "mixer", "stand mixer",
    "hand mixer", "immersion blender", "slow cooker", "crock pot", "crockpot",
    "pressure cooker", "instant pot", "deep fryer", "thermometer",
    "measuring cup", "measuring spoon", "parchment paper", "aluminum foil",
    "plastic wrap", "cheesecloth", "skewer", "skewers", "toothpick",
}


@dataclass
class VocabEntry:
    """A single categorized culinary vocabulary term."""

    term: str
    category: str
    corpus_count: int
    recipe_count: int
    n_pieces: int | None          # BERT fragmentation, filled by the runner
    source: str                   # which artifact/map it came from

    def to_row(self) -> dict:
        return asdict(self)


def _load_json_terms(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)["terms"]


def canonical_process(term: str) -> str:
    """Base cooking-verb form for a surface verb (sauteed -> sauté)."""
    t = term.strip().lower()
    return _CANONICAL.get(t, t)


def categorize_term(term: str) -> str:
    """Assign an entity category to a term using the curated maps.

    Precedence: PROCESS > STATE > UTENSIL > CUISINE > INGREDIENT fallback.
    Ingredient membership is decided by the caller (it owns the ingredient
    vocabulary); this helper classifies a bare term against the known maps and
    returns ``FOOD_TERM`` when nothing matches.
    """
    t = normalize_ner_term(term)
    if not t:
        return FOOD_TERM
    # STATE first: preparation adjectives like "chopped"/"minced" are listed in
    # _STATES AND inflect to a PROCESS verb (chop); as a surface token they are
    # the ingredient's state, so STATE wins over PROCESS here.
    if t in {s.lower() for s in _STATES}:
        return STATE
    if t in _VERB_TO_CATEGORY:
        return PROCESS
    if t in UTENSIL_GAZETTEER:
        return UTENSIL
    if t in {c.lower() for c in _CUISINE_SIGNALS}:
        return CUISINE
    return FOOD_TERM


def build_culinary_vocabulary(
    processed_dir: str | Path = DEFAULT_PROCESSED_DIR,
    *,
    min_ingredient_count: int = 1,
) -> list[VocabEntry]:
    """Assemble the full categorized culinary vocabulary from Week-3 artifacts.

    Returns a list of :class:`VocabEntry`, ranked by corpus frequency within
    each category then overall. ``n_pieces`` is left ``None`` here and filled
    in by the runner (which owns the tokenizer).

    Categories and sources:
        INGREDIENT  <- ingredient_vocabulary.json  (canonical_term)
        PROCESS     <- cooking_process_vocabulary.json (canonical_term)
        STATE       <- vocabulary._STATES
        UTENSIL     <- UTENSIL_GAZETTEER
        CUISINE     <- vocabulary._CUISINE_SIGNALS keys
        FOOD_TERM   <- (reserved; populated opportunistically from NER tail)
    """
    processed_dir = Path(processed_dir)
    entries: list[VocabEntry] = []
    seen: set[tuple[str, str]] = set()

    def _add(term, category, corpus_count, recipe_count, source):
        key = (term, category)
        if not term or key in seen:
            return
        seen.add(key)
        entries.append(
            VocabEntry(
                term=term,
                category=category,
                corpus_count=int(corpus_count),
                recipe_count=int(recipe_count),
                n_pieces=None,
                source=source,
            )
        )

    # INGREDIENT — from the Week-3 ingredient vocabulary (exact full-corpus freq)
    ing_terms = _load_json_terms(processed_dir / "ingredient_vocabulary.json")
    for row in ing_terms:
        name = (row.get("canonical_term") or "").strip()
        if not name or name == "UNKNOWN":
            continue
        if row.get("corpus_count", 0) < min_ingredient_count:
            continue
        # Guard: drop structural/unit-only artifacts that slipped through.
        norm = normalize_ner_term(name)
        if norm in STRUCTURAL_NER_TERMS or norm in UNIT_ONLY_NER_TERMS:
            continue
        _add(name, INGREDIENT, row.get("corpus_count", 0),
             row.get("recipe_count", 0), "ingredient_vocabulary")

    # PROCESS — from the Week-3 cooking-process vocabulary
    proc_terms = _load_json_terms(processed_dir / "cooking_process_vocabulary.json")
    for row in proc_terms:
        name = (row.get("canonical_term") or "").strip()
        _add(name, PROCESS, row.get("corpus_count", 0),
             row.get("recipe_count", 0), "cooking_process_vocabulary")

    # STATE — curated preparation adjectives (no per-corpus freq available)
    for s in _STATES:
        _add(s.lower(), STATE, 0, 0, "vocabulary._STATES")

    # UTENSIL — curated gazetteer
    for u in sorted(UTENSIL_GAZETTEER):
        _add(u, UTENSIL, 0, 0, "utensil_gazetteer")

    # CUISINE — curated cuisine labels
    for c in _CUISINE_SIGNALS:
        _add(c.lower(), CUISINE, 0, 0, "vocabulary._CUISINE_SIGNALS")

    # Rank: by category order, then by corpus frequency desc, then term.
    cat_order = {c: i for i, c in enumerate(ENTITY_CATEGORIES)}
    entries.sort(key=lambda e: (cat_order[e.category], -e.corpus_count, e.term))
    return entries


def category_summary(entries: Iterable[VocabEntry]) -> dict:
    """Count terms and total corpus occurrences per category."""
    n_by_cat: Counter[str] = Counter()
    occ_by_cat: Counter[str] = Counter()
    for e in entries:
        n_by_cat[e.category] += 1
        occ_by_cat[e.category] += e.corpus_count
    return {
        "n_terms_by_category": {c: n_by_cat.get(c, 0) for c in ENTITY_CATEGORIES},
        "corpus_occurrences_by_category": {
            c: occ_by_cat.get(c, 0) for c in ENTITY_CATEGORIES
        },
        "total_terms": sum(n_by_cat.values()),
    }
