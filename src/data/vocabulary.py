"""Culinary vocabulary extraction for RecipeNLG.

Builds three artefacts from the instruction and ingredient text:

1. **Cooking-process vocabulary** — verbs that describe culinary actions
   (chop, sauté, simmer, …), categorised by heat level, technique type,
   and equipment.  This feeds Week 3 normalization and Week 6 labelling.

2. **Ingredient-structure patterns** — regular-expression patterns that
   parse raw ingredient strings into (quantity, unit, state, name) tuples.
   Used to measure how much structure is recoverable before building the
   Week 3 parser.

3. **Culinary terminology frequency table** — term-frequency counts for
   ingredients, cooking verbs, measurement units, ingredient states, and
   cuisine signals.  Used as a diagnostic and as the basis for the Week 5
   tokenizer-fragmentation study.

Usage::

    from src.data.vocabulary import (
        extract_cooking_verbs,
        build_process_vocabulary,
        parse_ingredient_string,
        build_terminology_table,
    )
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from typing import Any

import pandas as pd

# ──────────────────────────────────────────────────────────────────────────────
# 1.  Seed vocabulary lists
# ──────────────────────────────────────────────────────────────────────────────

# Organised by culinary category so we can assign semantic labels.
_PROCESS_SEED: dict[str, list[str]] = {
    "dry_heat": [
        "bake", "baked", "baking",
        "roast", "roasted", "roasting",
        "broil", "broiled", "broiling",
        "grill", "grilled", "grilling",
        "sear", "seared", "searing",
        "toast", "toasted", "toasting",
        "brown", "browned", "browning",
    ],
    "moist_heat": [
        "boil", "boiled", "boiling",
        "simmer", "simmered", "simmering",
        "poach", "poached", "poaching",
        "steam", "steamed", "steaming",
        "blanch", "blanched", "blanching",
        "braise", "braised", "braising",
        "stew", "stewed", "stewing",
        "parboil", "parboiled", "parboiling",
    ],
    "fat_cooking": [
        "fry", "fried", "frying",
        "deep-fry", "deep-fried",
        "pan-fry", "pan-fried",
        "sauté", "saute", "sautéed", "sauteed", "sautéing",
        "stir-fry", "stir-fried", "stir fry",
        "shallow-fry",
    ],
    "cutting": [
        "chop", "chopped", "chopping",
        "dice", "diced", "dicing",
        "mince", "minced", "mincing",
        "slice", "sliced", "slicing",
        "julienne", "julienned",
        "grate", "grated", "grating",
        "shred", "shredded", "shredding",
        "halve", "halved",
        "quarter", "quartered",
        "cube", "cubed",
        "trim", "trimmed", "trimming",
        "peel", "peeled", "peeling",
        "core", "cored",
        "score",
    ],
    "mixing": [
        "mix", "mixed", "mixing",
        "stir", "stirred", "stirring",
        "whisk", "whisked", "whisking",
        "beat", "beaten", "beating",
        "blend", "blended", "blending",
        "fold", "folded", "folding",
        "combine", "combined", "combining",
        "toss", "tossed", "tossing",
        "knead", "kneaded", "kneading",
        "cream",
        "whip", "whipped", "whipping",
        "stir in", "mix in",
    ],
    "preparation": [
        "preheat", "preheated",
        "drain", "drained", "draining",
        "rinse", "rinsed", "rinsing",
        "soak", "soaked", "soaking",
        "marinate", "marinated", "marinating",
        "season", "seasoned", "seasoning",
        "sprinkle", "sprinkled",
        "coat", "coated", "coating",
        "dust",
        "grease", "greased",
        "flour",
        "line", "lined",
        "debone", "debone",
        "stuff", "stuffed",
        "stuff",
    ],
    "heat_control": [
        "reduce", "reduced", "reducing",
        "thicken", "thickened", "thickening",
        "caramelise", "caramelize", "caramelised", "caramelized",
        "deglaze", "deglazing",
        "flambé", "flambe",
    ],
    "finishing": [
        "serve", "served", "serving",
        "garnish", "garnished", "garnishing",
        "plate", "plated",
        "rest", "rested", "resting",
        "cool", "cooled", "cooling",
        "chill", "chilled", "chilling",
        "refrigerate", "refrigerated", "refrigerating",
        "freeze", "frozen", "freezing",
    ],
    "texture": [
        "puree", "purée", "puréed",
        "mash", "mashed", "mashing",
        "crumble", "crumbled",
        "crush", "crushed", "crushing",
        "grind", "ground", "grinding",
        "sift", "sifted", "sifting",
        "strain", "strained", "straining",
        "press", "pressed",
    ],
}

# Flat lookup: base_form → category
_VERB_TO_CATEGORY: dict[str, str] = {}
for _cat, _verbs in _PROCESS_SEED.items():
    for _v in _verbs:
        _VERB_TO_CATEGORY[_v.lower()] = _cat

# Canonical base forms (inflected → base)
_CANONICAL: dict[str, str] = {
    "baked": "bake", "baking": "bake",
    "roasted": "roast", "roasting": "roast",
    "broiled": "broil", "broiling": "broil",
    "grilled": "grill", "grilling": "grill",
    "seared": "sear", "searing": "sear",
    "toasted": "toast", "toasting": "toast",
    "browned": "brown", "browning": "brown",
    "boiled": "boil", "boiling": "boil",
    "simmered": "simmer", "simmering": "simmer",
    "poached": "poach", "poaching": "poach",
    "steamed": "steam", "steaming": "steam",
    "blanched": "blanch", "blanching": "blanch",
    "braised": "braise", "braising": "braise",
    "stewed": "stew", "stewing": "stew",
    "fried": "fry", "frying": "fry",
    "deep-fried": "deep-fry",
    "pan-fried": "pan-fry",
    "sautéed": "sauté", "sauteed": "sauté", "saute": "sauté", "sautéing": "sauté",
    "stir-fried": "stir-fry", "stir fry": "stir-fry",
    "chopped": "chop", "chopping": "chop",
    "diced": "dice", "dicing": "dice",
    "minced": "mince", "mincing": "mince",
    "sliced": "slice", "slicing": "slice",
    "julienned": "julienne",
    "grated": "grate", "grating": "grate",
    "shredded": "shred", "shredding": "shred",
    "halved": "halve",
    "quartered": "quarter",
    "cubed": "cube",
    "trimmed": "trim", "trimming": "trim",
    "peeled": "peel", "peeling": "peel",
    "cored": "core",
    "mixed": "mix", "mixing": "mix",
    "stirred": "stir", "stirring": "stir",
    "whisked": "whisk", "whisking": "whisk",
    "beaten": "beat", "beating": "beat",
    "blended": "blend", "blending": "blend",
    "folded": "fold", "folding": "fold",
    "combined": "combine", "combining": "combine",
    "tossed": "toss", "tossing": "toss",
    "kneaded": "knead", "kneading": "knead",
    "whipped": "whip", "whipping": "whip",
    "preheated": "preheat",
    "drained": "drain", "draining": "drain",
    "rinsed": "rinse", "rinsing": "rinse",
    "soaked": "soak", "soaking": "soak",
    "marinated": "marinate", "marinating": "marinate",
    "seasoned": "season", "seasoning": "season",
    "sprinkled": "sprinkle",
    "coated": "coat", "coating": "coat",
    "greased": "grease",
    "lined": "line",
    "stuffed": "stuff",
    "reduced": "reduce", "reducing": "reduce",
    "thickened": "thicken", "thickening": "thicken",
    "caramelised": "caramelise", "caramelized": "caramelize",
    "served": "serve", "serving": "serve",
    "garnished": "garnish", "garnishing": "garnish",
    "plated": "plate",
    "rested": "rest", "resting": "rest",
    "cooled": "cool", "cooling": "cool",
    "chilled": "chill", "chilling": "chill",
    "refrigerated": "refrigerate", "refrigerating": "refrigerate",
    "frozen": "freeze", "freezing": "freeze",
    "puréed": "purée", "puree": "purée",
    "mashed": "mash", "mashing": "mash",
    "crumbled": "crumble",
    "crushed": "crush", "crushing": "crush",
    "ground": "grind", "grinding": "grind",
    "sifted": "sift", "sifting": "sift",
    "strained": "strain", "straining": "strain",
    "pressed": "press",
}

# Measurement units (for ingredient structure analysis)
_UNITS: dict[str, str] = {
    # Volume — imperial
    "cup": "volume", "cups": "volume", "c": "volume", "c.": "volume",
    "tablespoon": "volume", "tablespoons": "volume", "tbsp": "volume",
    "tbsp.": "volume", "tbs": "volume",
    "teaspoon": "volume", "teaspoons": "volume", "tsp": "volume",
    "tsp.": "volume", "t": "volume",
    "pint": "volume", "pints": "volume", "pt": "volume",
    "quart": "volume", "quarts": "volume", "qt": "volume",
    "gallon": "volume", "gallons": "volume", "gal": "volume",
    "fluid ounce": "volume", "fluid ounces": "volume", "fl oz": "volume",
    # Volume — metric
    "milliliter": "volume", "milliliters": "volume", "ml": "volume",
    "liter": "volume", "liters": "volume", "l": "volume",
    # Weight — imperial
    "ounce": "weight", "ounces": "weight", "oz": "weight", "oz.": "weight",
    "pound": "weight", "pounds": "weight", "lb": "weight",
    "lb.": "weight", "lbs": "weight",
    # Weight — metric
    "gram": "weight", "grams": "weight", "g": "weight",
    "kilogram": "weight", "kilograms": "weight", "kg": "weight",
    "milligram": "weight", "milligrams": "weight", "mg": "weight",
    # Count / container
    "can": "container", "cans": "container",
    "package": "container", "packages": "container", "pkg": "container",
    "box": "container", "boxes": "container",
    "jar": "container", "jars": "container",
    "bottle": "container", "bottles": "container",
    "bag": "container", "bags": "container",
    "envelope": "container", "envelopes": "container",
    # Other
    "pinch": "small_measure", "dash": "small_measure",
    "handful": "approximate", "bunch": "approximate",
    "slice": "piece", "slices": "piece",
    "clove": "piece", "cloves": "piece",
    "stalk": "piece", "stalks": "piece",
    "head": "piece",
    "sprig": "piece", "sprigs": "piece",
    "piece": "piece", "pieces": "piece",
}

# Ingredient state/preparation adjectives
_STATES: list[str] = [
    "chopped", "diced", "minced", "sliced", "grated", "shredded", "julienned",
    "peeled", "cored", "trimmed", "pitted", "deveined", "deboned",
    "cooked", "uncooked", "raw", "pre-cooked",
    "frozen", "thawed", "chilled", "room temperature",
    "softened", "melted",
    "crushed", "ground", "mashed", "pureed", "puréed",
    "sifted", "packed", "levelled",
    "toasted", "roasted",
    "dried", "fresh", "canned", "smoked",
    "whole", "halved", "quartered",
    "thinly", "finely", "coarsely", "roughly",
    "lightly", "heavily",
]

# Cuisine signal words
_CUISINE_SIGNALS: dict[str, list[str]] = {
    "Italian": ["pasta", "parmesan", "mozzarella", "basil", "oregano", "prosciutto",
                "ricotta", "pesto", "arancini", "risotto", "gnocchi"],
    "Indian": ["garam masala", "turmeric", "cumin", "coriander", "cardamom",
               "fenugreek", "tandoori", "paneer", "ghee", "dal", "curry"],
    "Mexican": ["jalapeño", "chipotle", "cilantro", "cumin", "avocado", "queso",
                "tortilla", "tomatillo", "epazote", "chile"],
    "Chinese": ["soy sauce", "sesame oil", "ginger", "scallion", "wok",
                "five spice", "hoisin", "oyster sauce", "bok choy"],
    "French": ["beurre blanc", "béchamel", "roux", "tarragon", "dijon",
               "crème fraîche", "gruyère", "herbes de provence", "confit"],
    "Japanese": ["miso", "dashi", "sake", "mirin", "wasabi", "nori",
                 "tempura", "sashimi", "panko", "edamame"],
    "Thai": ["lemongrass", "fish sauce", "thai basil", "kaffir", "galangal",
             "nam pla", "coconut milk", "pad thai"],
    "Greek": ["feta", "kalamata", "tzatziki", "pita", "hummus",
              "oregano", "lemon", "phyllo", "spanakopita"],
    "American": ["ketchup", "mustard", "bbq", "ranch", "maple syrup",
                 "cornbread", "biscuits", "gravy"],
}

# ──────────────────────────────────────────────────────────────────────────────
# 2.  Ingredient string parser
# ──────────────────────────────────────────────────────────────────────────────

_FRACTION_UNICODE = {"½": "1/2", "⅓": "1/3", "¼": "1/4", "¾": "3/4",
                     "⅔": "2/3", "⅛": "1/8", "⅜": "3/8", "⅝": "5/8", "⅞": "7/8"}

def _normalise_fractions(text: str) -> str:
    for unicode_frac, ascii_frac in _FRACTION_UNICODE.items():
        text = text.replace(unicode_frac, ascii_frac)
    return text


# Quantity: "2", "1/2", "1 1/2", "2.5", "1-1/2"
_QTY_RE = re.compile(
    r"^(\d+\s+\d+/\d+|\d+/\d+|\d+\.\d+|\d+[-–]\d+/\d+|\d+)"
)

# Unit: any known unit token
_UNIT_PATTERN = "|".join(
    re.escape(u) for u in sorted(_UNITS.keys(), key=len, reverse=True)
)
_UNIT_RE = re.compile(rf"\b({_UNIT_PATTERN})\b", re.IGNORECASE)

# State adjectives
_STATE_PATTERN = "|".join(
    re.escape(s) for s in sorted(_STATES, key=len, reverse=True)
)
_STATE_RE = re.compile(rf"\b({_STATE_PATTERN})\b", re.IGNORECASE)


def parse_ingredient_string(raw: str) -> dict[str, str | None]:
    """Parse a raw ingredient string into structured fields.

    Attempts to extract quantity, unit, preparation state, and ingredient
    name from a free-text ingredient string such as
    ``"2 tbsp finely chopped fresh onion"``.

    Args:
        raw: A single raw ingredient string.

    Returns:
        Dict with keys: raw, quantity, unit, unit_type, state, name.
        All values are strings or None when not found.
    """
    if not isinstance(raw, str) or not raw.strip():
        return {"raw": raw, "quantity": None, "unit": None,
                "unit_type": None, "state": None, "name": None}

    text = _normalise_fractions(raw.strip())

    # Remove parenthetical notes  "(about 6 oz.)" → track separately
    text_clean = re.sub(r"\([^)]*\)", "", text).strip()
    text_clean = re.sub(r"\s+", " ", text_clean)

    # Quantity
    qty_match = _QTY_RE.match(text_clean)
    quantity = qty_match.group(1).strip() if qty_match else None
    remainder = text_clean[qty_match.end():].strip() if qty_match else text_clean

    # Unit
    unit_match = _UNIT_RE.match(remainder)
    unit = unit_match.group(1).lower() if unit_match else None
    unit_type = _UNITS.get(unit) if unit else None
    remainder = remainder[unit_match.end():].strip() if unit_match else remainder

    # State / preparation (may appear anywhere in remainder)
    state_matches = _STATE_RE.findall(remainder)
    state = ", ".join(s.lower() for s in state_matches) if state_matches else None

    # Name = what's left after removing state words
    name = _STATE_RE.sub("", remainder).strip(",;. ").strip()
    name = re.sub(r"\s+", " ", name) or None

    return {
        "raw": raw,
        "quantity": quantity,
        "unit": unit,
        "unit_type": unit_type,
        "state": state,
        "name": name,
    }


def analyse_ingredient_strings(
    df: pd.DataFrame,
    sample_size: int | None = 50_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Measure how much structure is recoverable from ingredient strings.

    Args:
        df: Recipe DataFrame with 'ingredients' column (parsed lists).
        sample_size: Max ingredients to parse (random sample if larger).
        seed: Random seed.

    Returns:
        Dict with recovery rates, most common units, most common states,
        and example failures.
    """
    all_ingredients: list[str] = []
    for ingr_list in df["ingredients"]:
        if isinstance(ingr_list, list):
            all_ingredients.extend(str(i) for i in ingr_list if i)

    if sample_size and len(all_ingredients) > sample_size:
        import random
        rng = random.Random(seed)
        all_ingredients = rng.sample(all_ingredients, sample_size)

    parsed = [parse_ingredient_string(i) for i in all_ingredients]
    total = len(parsed)

    qty_found = sum(1 for p in parsed if p["quantity"])
    unit_found = sum(1 for p in parsed if p["unit"])
    state_found = sum(1 for p in parsed if p["state"])
    name_found = sum(1 for p in parsed if p["name"])
    all_found = sum(1 for p in parsed if all([p["quantity"], p["unit"], p["state"], p["name"]]))

    unit_counter: Counter[str] = Counter(p["unit"] for p in parsed if p["unit"])
    unit_type_counter: Counter[str] = Counter(p["unit_type"] for p in parsed if p["unit_type"])
    state_counter: Counter[str] = Counter()
    for p in parsed:
        if p["state"]:
            for s in p["state"].split(", "):
                state_counter[s.strip()] += 1

    # Identify hard cases (no quantity AND no unit)
    failures = [p["raw"] for p in parsed if not p["quantity"] and not p["unit"]][:20]

    return {
        "total_analysed": total,
        "has_quantity_pct": round(100 * qty_found / max(total, 1), 2),
        "has_unit_pct": round(100 * unit_found / max(total, 1), 2),
        "has_state_pct": round(100 * state_found / max(total, 1), 2),
        "has_name_pct": round(100 * name_found / max(total, 1), 2),
        "fully_parsed_pct": round(100 * all_found / max(total, 1), 2),
        "top_20_units": unit_counter.most_common(20),
        "unit_type_distribution": unit_type_counter.most_common(),
        "top_20_states": state_counter.most_common(20),
        "example_failures": failures,
    }


# ──────────────────────────────────────────────────────────────────────────────
# 3.  Cooking-process vocabulary extractor
# ──────────────────────────────────────────────────────────────────────────────

def extract_cooking_verbs(
    instructions: list[str],
) -> list[tuple[str, str, str]]:
    """Extract all cooking verbs from a list of instruction steps.

    Args:
        instructions: List of instruction strings for one recipe.

    Returns:
        List of (surface_form, canonical_form, category) tuples.
    """
    found: list[tuple[str, str, str]] = []
    text = " ".join(str(s) for s in (instructions or []))
    words = re.findall(r"[a-záéíóúàèìòùâêîôûäëïöüæœñç-]+", text.lower())
    for word in words:
        cat = _VERB_TO_CATEGORY.get(word)
        if cat:
            canonical = _CANONICAL.get(word, word)
            found.append((word, canonical, cat))
    return found


def build_process_vocabulary(
    df: pd.DataFrame,
    min_count: int = 10,
    top_n: int = 200,
) -> pd.DataFrame:
    """Build a cooking-process vocabulary from the full instruction corpus.

    Args:
        df: Recipe DataFrame with 'instructions' column (parsed lists).
        min_count: Minimum corpus frequency to include a term.
        top_n: Maximum vocabulary size.

    Returns:
        DataFrame with columns: canonical_form, category, corpus_count,
        recipe_count, surface_forms (comma-separated variants seen).
    """
    canonical_counter: Counter[str] = Counter()
    recipe_counter: Counter[str] = Counter()
    surface_map: dict[str, set[str]] = defaultdict(set)
    category_map: dict[str, str] = {}

    for instructions in df["instructions"]:
        seen_in_recipe: set[str] = set()
        hits = extract_cooking_verbs(instructions if isinstance(instructions, list) else [])
        for surface, canonical, category in hits:
            canonical_counter[canonical] += 1
            surface_map[canonical].add(surface)
            category_map[canonical] = category
            seen_in_recipe.add(canonical)
        for c in seen_in_recipe:
            recipe_counter[c] += 1

    rows = []
    for canonical, count in canonical_counter.most_common(top_n):
        if count < min_count:
            break
        rows.append(
            {
                "canonical_form": canonical,
                "category": category_map.get(canonical, "unknown"),
                "corpus_count": count,
                "recipe_count": recipe_counter[canonical],
                "surface_forms": ", ".join(sorted(surface_map[canonical])),
            }
        )

    return pd.DataFrame(rows)


# ──────────────────────────────────────────────────────────────────────────────
# 4.  Full terminology frequency table
# ──────────────────────────────────────────────────────────────────────────────

def build_terminology_table(
    df: pd.DataFrame,
    sample_size: int | None = 100_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute frequency tables for all culinary terminology classes.

    Args:
        df: Recipe DataFrame with instructions, ingredients, and ner columns.
        sample_size: Cap on records analysed.
        seed: Random seed for sampling.

    Returns:
        Dict with keys: cooking_verbs, units, states, ner_terms,
        cuisine_signals, top_instruction_words, top_ingredient_words.
    """
    work = df
    if sample_size and len(df) > sample_size:
        work = df.sample(n=sample_size, random_state=seed)

    verb_counter: Counter[str] = Counter()
    unit_counter: Counter[str] = Counter()
    state_counter: Counter[str] = Counter()
    top_instr_words: Counter[str] = Counter()
    top_ingr_words: Counter[str] = Counter()
    cuisine_counter: dict[str, Counter[str]] = {c: Counter() for c in _CUISINE_SIGNALS}
    ner_counter: Counter[str] = Counter()

    for _, row in work.iterrows():
        instructions = row.get("instructions") or []
        ingredients = row.get("ingredients") or []
        ner_list = row.get("ner") or []

        # Instructions
        instr_text = " ".join(str(s) for s in instructions if s).lower()
        for surface, canonical, _ in extract_cooking_verbs(
            instructions if isinstance(instructions, list) else []
        ):
            verb_counter[canonical] += 1

        for word in re.findall(r"\b[a-z]{3,}\b", instr_text):
            top_instr_words[word] += 1

        # Ingredients
        ingr_text = " ".join(str(i) for i in ingredients if i).lower()
        for word in re.findall(r"\b[a-z]{3,}\b", ingr_text):
            top_ingr_words[word] += 1

        for ingr in (ingredients if isinstance(ingredients, list) else []):
            parsed = parse_ingredient_string(str(ingr))
            if parsed["unit"]:
                unit_counter[parsed["unit"]] += 1
            if parsed["state"]:
                for s in parsed["state"].split(", "):
                    state_counter[s.strip()] += 1

        # NER terms
        if isinstance(ner_list, list):
            for term in ner_list:
                if isinstance(term, str) and term.strip():
                    ner_counter[term.lower().strip()] += 1

        # Cuisine signals
        combined = instr_text + " " + ingr_text
        for cuisine, signals in _CUISINE_SIGNALS.items():
            for signal in signals:
                if signal in combined:
                    cuisine_counter[cuisine][signal] += 1

    return {
        "cooking_verbs": verb_counter.most_common(100),
        "measurement_units": unit_counter.most_common(30),
        "ingredient_states": state_counter.most_common(30),
        "ner_terms": ner_counter.most_common(50),
        "top_instruction_words": top_instr_words.most_common(50),
        "top_ingredient_words": top_ingr_words.most_common(50),
        "cuisine_signals": {
            c: counter.most_common(10) for c, counter in cuisine_counter.items()
            if counter
        },
    }


# ──────────────────────────────────────────────────────────────────────────────
# 5.  NER validation against raw ingredient strings
# ──────────────────────────────────────────────────────────────────────────────

def validate_ner_against_ingredients(
    df: pd.DataFrame,
    sample_size: int | None = 1_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Check how well NER terms are grounded in the raw ingredient strings.

    For each sampled recipe:
    - Every NER term should appear (approximately) in the ingredient strings.
    - Cases where a NER term has no match are either extraction errors or
      data quality issues.

    Args:
        df: Recipe DataFrame with 'ingredients' and 'ner' columns.
        sample_size: Number of recipes to sample. None = use every recipe.
        seed: Random seed.

    Returns:
        Dict with coverage stats and examples of ungrounded NER terms.
    """
    if sample_size and len(df) > sample_size:
        sample = df.sample(n=sample_size, random_state=seed)
    else:
        sample = df

    total_recipes = 0
    total_ner_terms = 0
    grounded_ner_terms = 0
    ungrounded_examples: list[dict] = []

    for _, row in sample.iterrows():
        ner_list = row.get("ner") or []
        ingredients = row.get("ingredients") or []

        if not isinstance(ner_list, list) or not ner_list:
            continue
        if not isinstance(ingredients, list) or not ingredients:
            continue

        # Concatenate all ingredient strings for fuzzy matching
        ingr_text = " ".join(str(i) for i in ingredients).lower()
        total_recipes += 1

        for term in ner_list:
            if not isinstance(term, str) or not term.strip():
                continue
            total_ner_terms += 1
            term_lower = term.strip().lower()
            # Approximate match: any significant word from the NER term
            # appears in the ingredient text
            significant_words = [
                w for w in re.split(r"\s+", term_lower) if len(w) >= 3
            ]
            if any(w in ingr_text for w in significant_words):
                grounded_ner_terms += 1
            elif len(ungrounded_examples) < 30:
                ungrounded_examples.append(
                    {
                        "title": row.get("title", ""),
                        "ner_term": term,
                        "ingredients_sample": ingredients[:3],
                    }
                )

    return {
        "recipes_sampled": total_recipes,
        "total_ner_terms": total_ner_terms,
        "grounded_ner_terms": grounded_ner_terms,
        "grounded_pct": round(
            100 * grounded_ner_terms / max(total_ner_terms, 1), 2
        ),
        "ungrounded_pct": round(
            100 * (total_ner_terms - grounded_ner_terms) / max(total_ner_terms, 1), 2
        ),
        "ungrounded_examples": ungrounded_examples,
    }
