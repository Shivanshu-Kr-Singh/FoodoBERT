"""Data quality detection for RecipeNLG.

Detectors for every problem class discovered during the Week 1 manual
inspection of 100 sampled recipes. All functions are pure: they inspect
values and return structured findings, never mutating input.

Repairs live in ``src.data.repair``. This module only *detects*.

Design constraints:
    - Legitimate culinary Unicode (degree symbols, accents, vulgar fractions,
      curly quotes) is NEVER reported as an issue. Only genuine mojibake is.
    - Fraction-corruption detection must not fire on valid text such as
      "12 jalapenos LARGE" or "14 oz. can tomatoes".
    - This module must not import ``src.data.statistics`` (statistics imports
      quality, not the reverse).

Usage:
    from src.data.quality import assess_dataframe, summarize_assessment

    flags = assess_dataframe(df)
    summary = summarize_assessment(flags)
"""

import re
from collections import Counter
from urllib.parse import urlparse

import pandas as pd

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Digit pairs that result from deleting the slash in a common recipe fraction.
_CONFIDENCE_RANK: dict[str, int] = {"medium": 1, "high": 2}

CORRUPTED_FRACTION_MAP: dict[str, str] = {
    "12": "1/2",
    "13": "1/3",
    "14": "1/4",
    "15": "1/5",
    "16": "1/6",
    "18": "1/8",
    "23": "2/3",
    "25": "2/5",
    "34": "3/4",
    "35": "3/5",
    "38": "3/8",
    "45": "4/5",
    "56": "5/6",
    "58": "5/8",
    "78": "7/8",
}

VOLUME_UNITS: set[str] = {
    "cup", "cups", "c", "c.",
    "tsp", "tsp.", "teaspoon", "teaspoons",
    "tbsp", "tbsp.", "tablespoon", "tablespoons",
    "pint", "pints", "quart", "quarts", "gallon", "gallons",
    "oz", "oz.", "ounce", "ounces",
    "lb", "lb.", "lbs", "lbs.", "pound", "pounds",
    "ml", "l", "liter", "liters", "litre", "litres",
    "gram", "grams", "g", "kg",
}

# Units where a value of 12 or more is implausible for a single ingredient.
SMALL_VOLUME_UNITS: set[str] = {
    "tsp", "tsp.", "teaspoon", "teaspoons",
    "tbsp", "tbsp.", "tablespoon", "tablespoons",
}

# Units that may legitimately follow a fraction-shaped digit pair.
# Deliberately excludes weight and metric units: "2 12 oz. cans" is a valid
# construction meaning two twelve-ounce cans, and must not be rewritten.
CUP_UNITS: set[str] = {"cup", "cups", "c", "c."}
FRACTION_TRIGGER_UNITS: set[str] = SMALL_VOLUME_UNITS | CUP_UNITS

# NER terms that are a bare unit rather than a food.
#
# Deliberately excludes "clove"/"cloves": while "3 cloves garlic" uses clove as
# a unit, "1 tsp. cloves" is the spice, and bare "cloves" in the NER column is
# usually the latter. Dropping it would destroy ~1,000 legitimate spice entries
# per 100K records. Unit usage is still handled, because "clove garlic" is
# caught by UNIT_PREFIX_WORDS and repaired to "garlic".
UNIT_ONLY_NER_TERMS: set[str] = {
    "roll", "rolls", "bottle", "bottles", "can", "cans",
    "package", "packages", "pkg", "box", "boxes", "jar", "jars",
    "stalk", "stalks", "handful",
    "liter", "liters", "lump of butter", "x", "bunch", "pinch", "dash",
    "slice", "slices", "stick", "sticks", "envelope", "sprig",
    "head", "whole", "weight",
}

# Unit words that appear as a prefix on an otherwise valid NER term,
# e.g. "stalks celery" or "clove garlic". Repairable by stripping the prefix.
UNIT_PREFIX_WORDS: tuple[str, ...] = (
    "lump of", "handful", "stalks", "stalk", "cloves", "clove",
    "liters", "liter", "bunch", "sprig", "head", "whole", "weight",
    "slices", "slice", "sticks", "stick", "bottles", "bottle",
)

# Section headers and editorial words captured as if they were foods.
STRUCTURAL_NER_TERMS: set[str] = {
    "ingredients", "ingredient", "directions", "direction",
    "accompaniment", "accompaniments", "gravy ingredients", "condiments",
    "topping", "toppings", "watch", "tastebuds", "note", "notes",
    "optional", "garnish", "plus", "to taste", "instructions", "method",
}

# Short terms that are genuine foods and must never be flagged as too short.
SHORT_FOOD_ALLOWLIST: set[str] = {
    "ham", "egg", "oil", "rum", "soy", "gin", "ice", "jam", "pea",
    "rye", "yam", "fig", "cod",
}

# Genuine encoding damage (UTF-8 read as Latin-1, or replacement chars).
MOJIBAKE_PATTERNS: tuple[str, ...] = (
    r"Ã[\u00a9\u00a8\u00a1\u00ad\u00b1\u00bc\u009f ]",
    r"â€™",
    r"â€œ",
    r"â€\u009d",
    r"â€“",
    r"Â[\u00b0\u00a0\u00ae]",
    r"\ufffd",
)

# Culinary Unicode that is expected and legitimate: degree signs, vulgar
# fractions, curly quotes, accented Latin letters, en/em dashes.
EXPECTED_UNICODE_PATTERN = (
    r"[\u00b0\u00bc-\u00be\u2018\u2019\u201c\u201d"
    r"\u00c0-\u00ff\u2013\u2014\u2153-\u215e]"
)

# Paywall / referral stubs where the method is absent.
STUB_PATTERNS: tuple[str, ...] = (
    r"read\s+(the\s+)?(full|complete|rest\s+of|more|entire)",
    r"(see|visit|find|view)\s+(the\s+)?(full|complete|original)",
    r"(full|complete)\s+(directions|instructions|recipe)\s+at",
    r"directions\s+at\b",
    r"recipe\s+at\b",
    r"click\s+here",
    r"for\s+(the\s+)?(full|complete)\s+recipe",
)

DOMAIN_TOKEN_PATTERN = r"\b[\w-]+\.(com|net|org|co|blog|info|me)\b"

# Headers, separators and attributions that were captured as instruction steps.
HEADER_STEP_PATTERNS: tuple[str, ...] = (
    r"^(directions|ingredients|instructions|method|preparation|notes?)\.?$",
    r"^[A-Za-z][A-Za-z\s'&-]{0,30}:\.?$",
    r"^[-=_*~]{5,}\.?$",
    r"^\(?recipe\s+(courtesy|adapted|from|by)\b",
    r"^\(?adapted\s+from\b",
    r"^source\s*:",
)

# Base-form imperative verbs that signal instruction text.
IMPERATIVE_COOKING_VERBS: tuple[str, ...] = (
    "preheat", "bake", "stir", "mix", "combine", "heat", "cook", "add",
    "pour", "whisk", "beat", "fold", "simmer", "boil", "saute", "saut\u00e9",
    "fry", "roast", "grill", "chill", "refrigerate", "freeze", "serve",
    "drain", "season", "sprinkle", "spread", "place", "remove", "transfer",
    "cover", "blend", "knead", "roll", "cut", "slice", "chop",
)

# Artifacts from OCR and from bad automated unit-expansion regexes.
OCR_ARTIFACT_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"\bl(\d)\b", "letter_l_for_digit_1"),
    (r"\bcps\b", "cps_for_cups"),
    (r"\bback inches\b", "in_expanded_to_inches"),
    (r"\bfor inches\b", "in_expanded_to_inches"),
    (r"\b\w{4,}nothing\b", "merged_words_lost_punctuation"),
    (r"\b\w{5,}(?:something|anything)\b", "merged_words_lost_punctuation"),
)

# High-frequency food nouns, drawn from the verified top-NER terms plus staples.
COMMON_FOOD_TERMS: set[str] = {
    "salt", "sugar", "butter", "flour", "eggs", "egg", "onion", "onions",
    "garlic", "milk", "water", "vanilla", "pepper", "tomatoes", "tomato",
    "cinnamon", "oil", "nuts", "cheese", "chocolate", "cocoa", "asparagus",
    "shortening", "margarine", "mayonnaise", "ketchup", "mustard", "vinegar",
    "rice", "pasta", "chicken", "beef", "pork", "bacon", "cream", "honey",
    "yeast", "oats", "oatmeal", "pecans", "walnuts", "almonds", "raisins",
    "cranberries", "dates", "celery", "carrots", "potatoes", "mushrooms",
    "spinach", "corn", "beans", "peas", "apples", "bananas", "strawberries",
    "lemon", "lime", "orange", "parsley", "basil", "thyme", "oregano", "sage",
    "rosemary", "paprika", "cumin", "ginger", "nutmeg", "cloves", "jalapeno",
    "cilantro", "mint", "dill", "wine", "broth", "stock", "soup", "sauce",
    "syrup", "jam", "pickles", "ham", "sausage", "shrimp", "salmon", "clams",
    "crab", "tuna", "turkey", "lard", "schmaltz", "buttermilk", "cornmeal",
    "breadcrumbs", "biscuits", "tortilla", "pita", "bread", "pumpkin",
    "rhubarb", "coconut", "peanut", "cashews", "molasses", "gelatin",
}

# Food terms whose appearance in instructions is too generic to flag reliably.
GHOST_INGREDIENT_IGNORE: set[str] = {"water", "salt", "pepper", "oil", "ice"}

# Food nouns that are also common cooking verbs. "Cream the butter and sugar"
# uses "cream" as a verb, not as a missing ingredient.
VERB_LIKE_FOOD_TERMS: set[str] = {
    "cream", "butter", "flour", "sugar", "salt", "pepper", "oil", "milk",
    "juice", "spice", "stock", "brown", "cube", "grate", "mash", "season",
    "water", "ice", "sauce",
}


# ---------------------------------------------------------------------------
# Regex construction helpers
# ---------------------------------------------------------------------------

def _alternation(words) -> str:
    """Build a regex alternation, longest-first so longer units win."""
    return "|".join(re.escape(w) for w in sorted(words, key=len, reverse=True))


_PAIR_ALT = _alternation(CORRUPTED_FRACTION_MAP.keys())
_FRACTION_UNIT_ALT = _alternation(FRACTION_TRIGGER_UNITS)
_SMALL_UNIT_ALT = _alternation(SMALL_VOLUME_UNITS)
_CUP_SINGULAR_ALT = _alternation({"cup", "c.", "c"})
_UNIT_BOUNDARY = r"(?=[\s,;.)]|$)"

# "1 12 cups flour" -> whole number followed by a corrupted fraction.
RE_FRACTION_MIXED = re.compile(
    rf"(?<![\d/])(\d+)\s+({_PAIR_ALT})\s+({_FRACTION_UNIT_ALT}){_UNIT_BOUNDARY}",
    re.IGNORECASE,
)

# "11/2 teaspoons" -> the space between whole number and fraction was deleted.
RE_FRACTION_GLUED = re.compile(r"(?<!\d)([1-9])([1-9]/[2-9])(?!\d)")

# "14 teaspoon salt" -> bare corrupted fraction before a small-volume unit.
RE_FRACTION_SMALL_UNIT = re.compile(
    rf"(?<![\d/])({_PAIR_ALT})\s+({_SMALL_UNIT_ALT}){_UNIT_BOUNDARY}",
    re.IGNORECASE,
)

# "12 cup sugar" -> singular "cup" with a plural quantity is a grammar tell.
RE_FRACTION_CUP_SINGULAR = re.compile(
    rf"(?<![\d/])({_PAIR_ALT})\s+({_CUP_SINGULAR_ALT})(?=[\s,;)]|$)",
    re.IGNORECASE,
)

# "12 cups water" -> possible but rare; medium confidence only.
RE_FRACTION_CUP_PLURAL = re.compile(
    rf"(?<![\d/])({_PAIR_ALT})\s+(cups){_UNIT_BOUNDARY}",
    re.IGNORECASE,
)

RE_MOJIBAKE = re.compile("|".join(MOJIBAKE_PATTERNS))
RE_EXPECTED_UNICODE = re.compile(EXPECTED_UNICODE_PATTERN)
RE_STUB = re.compile("|".join(STUB_PATTERNS), re.IGNORECASE)
RE_DOMAIN_TOKEN = re.compile(DOMAIN_TOKEN_PATTERN, re.IGNORECASE)
RE_HEADER_STEP = re.compile("|".join(HEADER_STEP_PATTERNS), re.IGNORECASE)
RE_ORPHAN_PUNCT = re.compile(r"^[\s\W_]+$")
RE_BULLET_LINE = re.compile(r"^\s*[-\u2022*\u00b7]\s+\S")
RE_QUANTITY_START = re.compile(r"^\s*\d")
RE_DANGLING_PREPOSITION = re.compile(
    r"\b(to|with|in|on|of|for|and|or|into|from|at)\s*\.?$", re.IGNORECASE
)

_VERB_ALT = _alternation(IMPERATIVE_COOKING_VERBS)
RE_EMBEDDED_INSTRUCTION = re.compile(
    rf"\b({_VERB_ALT})\s+(the|a|an|to|oven|in|until|for|with|over)\b",
    re.IGNORECASE,
)
RE_INGREDIENT_LINE = re.compile(
    rf"^\s*\d[\d\s/.\-]*\s*({_alternation(VOLUME_UNITS | {'pkg', 'package', 'can', 'box', 'jar', 'bottle'})})\b",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def extract_domain(link: str) -> str:
    """Extract a bare host name from a recipe source link.

    RecipeNLG links often omit the protocol, e.g.
    ``www.cookbooks.com/Recipe-Details.aspx?id=44874``.
    """
    if not isinstance(link, str) or not link.strip():
        return "unknown"

    candidate = link.strip()
    if "//" not in candidate:
        candidate = "http://" + candidate

    host = urlparse(candidate).netloc.lower()
    if host.startswith("www."):
        host = host[4:]
    return host or "unknown"


def _as_list(value) -> list[str]:
    """Coerce a cell into a list of strings, tolerating unparsed values."""
    if isinstance(value, list):
        return [v for v in value if isinstance(v, str)]
    if isinstance(value, str) and value.strip():
        return [value]
    return []


def _join(items) -> str:
    return " ".join(_as_list(items))


def _normalize(term: str) -> str:
    """Lowercase, collapse whitespace, strip edge punctuation and possessives."""
    if not isinstance(term, str):
        return ""
    cleaned = term.strip().lower()
    cleaned = re.sub(r"[\u2019']s\b", "", cleaned)
    cleaned = re.sub(r"^[\W_]+|[\W_]+$", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned


# ---------------------------------------------------------------------------
# 1. Corrupted fractions
# ---------------------------------------------------------------------------

def detect_corrupted_fractions(text: str) -> list[dict]:
    """Detect fractions whose slash was deleted, e.g. "12 cup" meaning 1/2 cup.

    This is the most damaging defect in RecipeNLG: a naive parser reads
    ``"12 cup rice"`` as twelve cups instead of one half cup.

    Deliberately does NOT fire on:
        - ``"12 jalapenos LARGE"``   (no unit follows the number)
        - ``"14 oz. can tomatoes"``  (legitimate can size; weight units excluded)
        - ``"12 large mushrooms"``   (no unit follows)
        - ``"1/2 cup sugar"``        (already correct)

    Args:
        text: A single ingredient or instruction string.

    Returns:
        List of findings, each with keys: pattern, matched, suggested,
        confidence ("high" or "medium").
    """
    if not isinstance(text, str) or not text.strip():
        return []

    candidates: list[dict] = []
    seen: set[tuple[int, int]] = set()

    def _add(match, suggested: str, pattern: str, confidence: str) -> None:
        span = match.span()
        if span in seen:
            return
        seen.add(span)
        candidates.append(
            {
                "pattern": pattern,
                "matched": match.group(0),
                "suggested": suggested,
                "confidence": confidence,
                "span": span,
            }
        )

    # "1 12 cups flour" -> "1 1/2 cups flour"
    for m in RE_FRACTION_MIXED.finditer(text):
        whole, pair, unit = m.group(1), m.group(2), m.group(3)
        frac = CORRUPTED_FRACTION_MAP[pair]
        _add(m, f"{whole} {frac} {unit}", "mixed_number_missing_slash", "high")


    # "11/2 teaspoons" -> "1 1/2 teaspoons"
    for m in RE_FRACTION_GLUED.finditer(text):
        whole, frac = m.group(1), m.group(2)
        numerator, denominator = frac.split("/")
        if int(numerator) >= int(denominator):
            continue
        _add(m, f"{whole} {frac}", "mixed_number_missing_space", "high")

    # "14 teaspoon baking soda" -> "1/4 teaspoon baking soda"
    for m in RE_FRACTION_SMALL_UNIT.finditer(text):
        pair, unit = m.group(1), m.group(2)
        frac = CORRUPTED_FRACTION_MAP[pair]
        _add(m, f"{frac} {unit}", "bare_fraction_small_unit", "high")

    # "12 cup icing sugar" -> "1/2 cup icing sugar"
    # Singular "cup" alongside a plural quantity is a strong grammatical signal.
    for m in RE_FRACTION_CUP_SINGULAR.finditer(text):
        pair, unit = m.group(1), m.group(2)
        frac = CORRUPTED_FRACTION_MAP[pair]
        _add(m, f"{frac} {unit}", "bare_fraction_singular_cup", "high")

    # "12 cups water" -> possible but genuinely ambiguous.
    for m in RE_FRACTION_CUP_PLURAL.finditer(text):
        pair, unit = m.group(1), m.group(2)
        frac = CORRUPTED_FRACTION_MAP[pair]
        _add(m, f"{frac} {unit}", "bare_fraction_plural_cups", "medium")

    return _resolve_overlaps(candidates)


def _resolve_overlaps(candidates: list[dict]) -> list[dict]:
    """Keep the best finding per text region.

    ``"1 12 cups flour"`` matches both the mixed-number rule (span "1 12 cups",
    high) and the bare-plural-cups rule (span "12 cups", medium). Only the
    wider, higher-confidence finding should be reported, otherwise the same
    defect is counted twice.

    Preference order: wider span first, then higher confidence.
    """
    ranked = sorted(
        candidates,
        key=lambda f: (
            f["span"][1] - f["span"][0],
            _CONFIDENCE_RANK.get(f["confidence"], 0),
        ),
        reverse=True,
    )

    accepted: list[dict] = []
    for candidate in ranked:
        start, end = candidate["span"]
        if any(
            start < kept["span"][1] and end > kept["span"][0] for kept in accepted
        ):
            continue
        accepted.append(candidate)

    return sorted(accepted, key=lambda f: f["span"])


def cross_validate_fractions(
    ingredients: list[str], instructions: list[str]
) -> list[dict]:
    """Confirm suspected fraction corruption against the instruction text.

    Recipe 1774769 was proved corrupted this way: the ingredient said
    ``"1 12 cups all-purpose flour"`` while the instructions retained
    ``"stir 1/2 cup flour with the oats"``.

    Args:
        ingredients: Ingredient strings (possibly corrupted).
        instructions: Instruction strings (often retain correct fractions).

    Returns:
        Findings with an added ``confirmed`` boolean and the source ingredient.
    """
    instruction_text = _join(instructions)
    results: list[dict] = []

    for ingredient in _as_list(ingredients):
        for finding in detect_corrupted_fractions(ingredient):
            fraction = next(
                (tok for tok in finding["suggested"].split() if "/" in tok), None
            )
            confirmed = bool(fraction) and fraction in instruction_text
            enriched = dict(finding)
            enriched["ingredient"] = ingredient
            enriched["confirmed"] = confirmed
            results.append(enriched)

    return results


# ---------------------------------------------------------------------------
# 2. NER column garbage
# ---------------------------------------------------------------------------

def detect_ner_garbage(ner_list: list[str]) -> dict:
    """Classify defective entries in the NER column.

    The NER column is the planned Week 6 weak-supervision gazetteer, so its
    defects would propagate directly into training labels.

    Args:
        ner_list: Extracted ingredient names for one recipe.

    Returns:
        Dict with keys: punctuation_only, single_char, unit_only,
        unit_prefixed, structural, unbalanced_parens, duplicates.
    """
    terms = _as_list(ner_list)
    result: dict[str, list] = {
        "punctuation_only": [],
        "single_char": [],
        "unit_only": [],
        "unit_prefixed": [],
        "structural": [],
        "unbalanced_parens": [],
        "duplicates": [],
    }

    for term in terms:
        stripped = term.strip()
        normalized = _normalize(term)

        # "\u00bc", "+", "-": nothing alphabetic survives.
        if not re.search(r"[A-Za-z]", stripped):
            result["punctuation_only"].append(term)
            continue

        # "\u2019s": a possessive fragment left behind by a curly apostrophe.
        if re.fullmatch(r"[\u2018\u2019']s", stripped):
            result["punctuation_only"].append(term)
            continue

        if not normalized:
            result["punctuation_only"].append(term)
            continue

        if len(normalized) <= 2 and normalized not in SHORT_FOOD_ALLOWLIST:
            result["single_char"].append(term)
            continue

        if normalized in STRUCTURAL_NER_TERMS:
            result["structural"].append(term)
            continue

        if normalized in UNIT_ONLY_NER_TERMS:
            result["unit_only"].append(term)
            continue

        if stripped.count("(") != stripped.count(")"):
            result["unbalanced_parens"].append(term)
            continue

        for prefix in UNIT_PREFIX_WORDS:
            if normalized.startswith(prefix + " "):
                result["unit_prefixed"].append(term)
                break

    counts = Counter(_normalize(t) for t in terms if _normalize(t))
    result["duplicates"] = [term for term, n in counts.items() if n > 1]

    return result


# ---------------------------------------------------------------------------
# 3. Stub recipes
# ---------------------------------------------------------------------------

def detect_stub_recipe(instructions: list[str]) -> dict:
    """Detect paywall / referral stubs whose method is absent.

    Recipe 1632674 lists nine ingredients and exactly one instruction:
    ``"Read full directions at 5boysbaker.com"``.

    Args:
        instructions: Instruction strings for one recipe.

    Returns:
        Dict with keys: is_stub, reason, very_short, total_chars.
    """
    steps = _as_list(instructions)
    text = " ".join(steps).strip()
    total_chars = len(text)

    result = {
        "is_stub": False,
        "reason": None,
        "very_short": total_chars < 40,
        "total_chars": total_chars,
    }

    if not steps:
        result["is_stub"] = True
        result["reason"] = "no_instructions"
        return result

    stub_match = RE_STUB.search(text)
    if stub_match:
        result["is_stub"] = True
        result["reason"] = f"referral_phrase: {stub_match.group(0)!r}"
        return result

    if len(steps) == 1:
        domain_match = RE_DOMAIN_TOKEN.search(steps[0])
        if domain_match:
            result["is_stub"] = True
            result["reason"] = f"single_step_with_domain: {domain_match.group(0)!r}"

    return result


# ---------------------------------------------------------------------------
# 4. Field contamination
# ---------------------------------------------------------------------------

def detect_field_contamination(
    ingredients: list[str], instructions: list[str]
) -> dict:
    """Detect content that landed in the wrong field.

    Recipe 1929529 has ``"2 tsp salt Preheat the oven to 325 degrees F."`` as an
    ingredient. Recipe 1345812 has a bulleted ingredient list inside its
    instructions.

    Preparation participles such as ``"1 large onion, diced"`` or
    ``"chicken, cooked and drained"`` are NOT contamination and must not fire.

    Args:
        ingredients: Ingredient strings.
        instructions: Instruction strings.

    Returns:
        Dict with keys: instruction_in_ingredients, ingredient_in_instructions.
    """
    result: dict[str, list[str]] = {
        "instruction_in_ingredients": [],
        "ingredient_in_instructions": [],
    }

    for ingredient in _as_list(ingredients):
        # Only consider strings that begin like a real ingredient line.
        if not RE_QUANTITY_START.search(ingredient):
            continue
        match = RE_EMBEDDED_INSTRUCTION.search(ingredient)
        if not match:
            continue
        # A base-form verb mid-string, capitalised or after a sentence break,
        # is instruction text rather than a preparation note.
        verb = match.group(1)
        if verb[0].isupper() or re.search(rf"[.;]\s*{re.escape(verb)}\b", ingredient):
            result["instruction_in_ingredients"].append(ingredient)
        elif match.start() > 0 and ingredient[: match.start()].strip().endswith(
            tuple(".;:")
        ):
            result["instruction_in_ingredients"].append(ingredient)

    for step in _as_list(instructions):
        stripped = step.strip()
        if not stripped:
            continue

        if RE_BULLET_LINE.match(stripped):
            result["ingredient_in_instructions"].append(step)
            continue

        if RE_INGREDIENT_LINE.match(stripped) and len(stripped.split()) < 8:
            if not RE_EMBEDDED_INSTRUCTION.search(stripped):
                result["ingredient_in_instructions"].append(step)

    return result


# ---------------------------------------------------------------------------
# 5. Malformed arrays
# ---------------------------------------------------------------------------

def detect_malformed_array(items: list[str]) -> dict:
    """Detect structural damage inside a list column.

    Covers empty interleaved elements (recipes 1334975, 1276424, 1274133),
    literal tab characters (recipe 1274133) and orphaned punctuation steps
    such as ``")."`` (recipe 2187257).

    Args:
        items: Elements of an ingredients or instructions list.

    Returns:
        Dict with keys: empty_elements, whitespace_only, tab_chars,
        orphan_punctuation.
    """
    result: dict = {
        "empty_elements": 0,
        "whitespace_only": 0,
        "tab_chars": 0,
        "orphan_punctuation": [],
    }

    for item in _as_list(items):
        if item == "":
            result["empty_elements"] += 1
            continue
        if item.strip() == "":
            result["whitespace_only"] += 1
            continue
        if "\t" in item:
            result["tab_chars"] += 1
        if RE_ORPHAN_PUNCT.match(item):
            result["orphan_punctuation"].append(item)

    return result


# ---------------------------------------------------------------------------
# 6. Headers as instruction steps
# ---------------------------------------------------------------------------

def detect_header_as_step(instructions: list[str]) -> list[str]:
    """Detect section headers, separators and attributions used as steps.

    Examples found: ``"Directions"``, ``"TO USE:."``, ``"The condiments:"``,
    ``"----------------------------."``, ``"Recipe courtesy Aaron McCargo Jr."``

    Args:
        instructions: Instruction strings.

    Returns:
        The offending elements.
    """
    offenders: list[str] = []
    for step in _as_list(instructions):
        stripped = step.strip()
        if not stripped:
            continue
        if RE_HEADER_STEP.match(stripped):
            offenders.append(step)
    return offenders


# ---------------------------------------------------------------------------
# 7. Multiple recipes concatenated
# ---------------------------------------------------------------------------

def detect_multi_recipe(ner_list: list[str], threshold: int = 3) -> dict:
    """Detect records holding several recipes at once.

    Recipe 1691409 "Black Chocolate Cake" contains a 2-cup cake, a 3-cup cake
    and a frosting, so Flour/Sugar/Salt/Vanilla each appear three times.

    Args:
        ner_list: Extracted ingredient names.
        threshold: Repeat count that triggers the flag.

    Returns:
        Dict with keys: is_multi_recipe, repeated_terms.
    """
    counts = Counter(_normalize(t) for t in _as_list(ner_list) if _normalize(t))
    repeated = {term: n for term, n in counts.items() if n >= threshold}
    return {"is_multi_recipe": bool(repeated), "repeated_terms": repeated}


# ---------------------------------------------------------------------------
# 8. OCR and regex-substitution artifacts
# ---------------------------------------------------------------------------

def detect_ocr_artifacts(text: str) -> list[dict]:
    """Detect OCR damage and bad automated substitutions.

    Examples: ``"about l5 minutes"`` (letter l for digit 1),
    ``"1-1/4 cps cheese"``, ``"chunks of chicken back inches"``
    (the word "in" expanded to "inches" by a unit regex).

    Args:
        text: Any recipe text.

    Returns:
        List of findings with keys: pattern, matched.
    """
    if not isinstance(text, str) or not text.strip():
        return []

    findings: list[dict] = []
    for pattern, label in OCR_ARTIFACT_PATTERNS:
        for match in re.finditer(pattern, text, re.IGNORECASE):
            findings.append({"pattern": label, "matched": match.group(0)})
    return findings


# ---------------------------------------------------------------------------
# 9. Encoding issues (the Week 1 false alarm)
# ---------------------------------------------------------------------------

def detect_encoding_issues(text: str) -> dict:
    """Separate genuine mojibake from legitimate culinary Unicode.

    The Week 1 run flagged 549,576 records (24.6%) as having non-ASCII
    characters at HIGH severity. That was a false alarm: degree symbols in
    ``"Bake 8 minutes at 350\u00b0."`` and accents in ``"saut\u00e9"`` are valid
    culinary text. Only sequences such as ``Ã©`` or ``â€™`` indicate damage.

    Args:
        text: Any recipe text.

    Returns:
        Dict with keys: mojibake, has_expected_unicode.
    """
    if not isinstance(text, str) or not text:
        return {"mojibake": [], "has_expected_unicode": False}

    mojibake = [m.group(0) for m in RE_MOJIBAKE.finditer(text)]
    return {
        "mojibake": mojibake,
        "has_expected_unicode": bool(RE_EXPECTED_UNICODE.search(text)),
    }


# ---------------------------------------------------------------------------
# 10. Truncated strings
# ---------------------------------------------------------------------------

def detect_truncated_text(text: str) -> list[str]:
    """Detect strings that were cut off mid-thought.

    Examples: ``"2 cups strawberries cleaned &"``,
    ``"...and cilantro to."``, ``"...for drizzling (optional"``.

    Args:
        text: Any recipe text.

    Returns:
        List of reason labels.
    """
    if not isinstance(text, str) or not text.strip():
        return []

    reasons: list[str] = []
    stripped = text.strip()

    if stripped.endswith("&"):
        reasons.append("ends_with_ampersand")
    if stripped.endswith(","):
        reasons.append("ends_with_comma")
    if RE_DANGLING_PREPOSITION.search(stripped):
        reasons.append("dangling_preposition")
    if stripped.count("(") != stripped.count(")"):
        reasons.append("unbalanced_parentheses")

    return reasons


# ---------------------------------------------------------------------------
# 11. Ghost ingredients
# ---------------------------------------------------------------------------

def detect_ghost_ingredients(
    ner_list: list[str],
    instructions: list[str],
    ingredients: list[str] | None = None,
    max_results: int = 10,
) -> list[str]:
    """Find foods the method requires that the ingredient list omits.

    Recipe 1305606 "Rice And Asparagus Salad" instructs ``"Cut asparagus into
    1 inch pieces."`` while asparagus, the title ingredient, is absent from the
    ingredient list.

    Heuristic and lexical: expect some false positives. Very generic terms
    (water, salt, pepper, oil, ice) are ignored because they are routinely
    used without being listed.

    Args:
        ner_list: Extracted ingredient names.
        instructions: Instruction strings.
        ingredients: Raw ingredient strings, used as a second check.
        max_results: Cap on returned terms.

    Returns:
        Food terms present in the method but absent from the ingredients.
    """
    instruction_text = _join(instructions).lower()
    if not instruction_text:
        return []

    known = " ".join(_normalize(t) for t in _as_list(ner_list))
    if ingredients is not None:
        known += " " + _join(ingredients).lower()

    ghosts: list[str] = []
    for term in sorted(COMMON_FOOD_TERMS):
        if term in GHOST_INGREDIENT_IGNORE:
            continue
        if not re.search(rf"\b{re.escape(term)}\b", instruction_text):
            continue
        if re.search(rf"\b{re.escape(term)}", known):
            continue
        if term in VERB_LIKE_FOOD_TERMS and _is_imperative_usage(
            term, instruction_text
        ):
            continue
        ghosts.append(term)
        if len(ghosts) >= max_results:
            break

    return sorted(ghosts)


def _is_imperative_usage(term: str, text: str) -> bool:
    """True when every occurrence of a verb-like food word is used as a verb.

    ``"Cream the butter and sugar."`` opens a sentence with "cream" followed by
    a determiner, which is imperative usage rather than a missing ingredient.
    """
    pattern = rf"(?:^|[.;!?]\s*){re.escape(term)}\s+(?:the|a|an|it|them|in|into|with|over|until|together)\b"
    imperative_hits = len(re.findall(pattern, text))
    total_hits = len(re.findall(rf"\b{re.escape(term)}\b", text))
    return total_hits > 0 and imperative_hits >= total_hits


# ---------------------------------------------------------------------------
# 12. Record and corpus level assessment
# ---------------------------------------------------------------------------

ASSESSMENT_COLUMNS: tuple[str, ...] = (
    "id",
    "source",
    "domain",
    "n_corrupted_fractions",
    "corrupted_fraction_confirmed",
    "n_ner_garbage",
    "ner_punctuation_only",
    "ner_unit_only",
    "ner_unit_prefixed",
    "ner_structural",
    "ner_unbalanced_parens",
    "n_ner_duplicates",
    "is_stub",
    "very_short_instructions",
    "instruction_in_ingredients",
    "ingredient_in_instructions",
    "n_empty_elements",
    "has_tab_chars",
    "n_orphan_punctuation",
    "n_header_steps",
    "is_multi_recipe",
    "n_ocr_artifacts",
    "has_mojibake",
    "has_expected_unicode",
    "n_truncated_strings",
    "n_ghost_ingredients",
    "any_critical_issue",
)


def assess_record(record: dict) -> dict:
    """Run every detector against a single recipe.

    Args:
        record: A recipe dict or Series with keys id, source, link,
            ingredients, instructions, ner.

    Returns:
        Flat dict of flags, one per key in ``ASSESSMENT_COLUMNS``.
    """
    if isinstance(record, pd.Series):
        record = record.to_dict()

    ingredients = _as_list(record.get("ingredients"))
    instructions = _as_list(record.get("instructions"))
    ner = _as_list(record.get("ner"))
    all_text = " ".join([str(record.get("title") or "")] + ingredients + instructions)

    fraction_findings = cross_validate_fractions(ingredients, instructions)
    ner_garbage = detect_ner_garbage(ner)
    stub = detect_stub_recipe(instructions)
    contamination = detect_field_contamination(ingredients, instructions)
    malformed_instructions = detect_malformed_array(instructions)
    malformed_ingredients = detect_malformed_array(ingredients)
    header_steps = detect_header_as_step(instructions)
    multi = detect_multi_recipe(ner)
    ocr = detect_ocr_artifacts(all_text)
    encoding = detect_encoding_issues(all_text)
    ghosts = detect_ghost_ingredients(ner, instructions, ingredients)

    truncated = 0
    for item in ingredients + instructions:
        if detect_truncated_text(item):
            truncated += 1

    n_ner_garbage = sum(
        len(ner_garbage[key])
        for key in (
            "punctuation_only",
            "single_char",
            "unit_only",
            "unit_prefixed",
            "structural",
            "unbalanced_parens",
        )
    )

    flags = {
        "id": record.get("id"),
        "source": record.get("source"),
        "domain": extract_domain(record.get("link", "")),
        "n_corrupted_fractions": len(fraction_findings),
        "corrupted_fraction_confirmed": any(
            f["confirmed"] for f in fraction_findings
        ),
        "n_ner_garbage": n_ner_garbage,
        "ner_punctuation_only": len(ner_garbage["punctuation_only"])
        + len(ner_garbage["single_char"]),
        "ner_unit_only": len(ner_garbage["unit_only"]),
        "ner_unit_prefixed": len(ner_garbage["unit_prefixed"]),
        "ner_structural": len(ner_garbage["structural"]),
        "ner_unbalanced_parens": len(ner_garbage["unbalanced_parens"]),
        "n_ner_duplicates": len(ner_garbage["duplicates"]),
        "is_stub": stub["is_stub"],
        "very_short_instructions": stub["very_short"],
        "instruction_in_ingredients": len(contamination["instruction_in_ingredients"]),
        "ingredient_in_instructions": len(contamination["ingredient_in_instructions"]),
        "n_empty_elements": (
            malformed_instructions["empty_elements"]
            + malformed_instructions["whitespace_only"]
            + malformed_ingredients["empty_elements"]
            + malformed_ingredients["whitespace_only"]
        ),
        "has_tab_chars": bool(
            malformed_instructions["tab_chars"] or malformed_ingredients["tab_chars"]
        ),
        "n_orphan_punctuation": len(malformed_instructions["orphan_punctuation"])
        + len(malformed_ingredients["orphan_punctuation"]),
        "n_header_steps": len(header_steps),
        "is_multi_recipe": multi["is_multi_recipe"],
        "n_ocr_artifacts": len(ocr),
        "has_mojibake": bool(encoding["mojibake"]),
        "has_expected_unicode": encoding["has_expected_unicode"],
        "n_truncated_strings": truncated,
        "n_ghost_ingredients": len(ghosts),
    }

    flags["any_critical_issue"] = bool(
        flags["n_corrupted_fractions"]
        or flags["ner_punctuation_only"]
        or flags["ner_structural"]
        or flags["is_stub"]
        or flags["instruction_in_ingredients"]
        or flags["ingredient_in_instructions"]
        or flags["is_multi_recipe"]
        or flags["has_mojibake"]
    )

    return flags


def assess_dataframe(df: pd.DataFrame, show_progress: bool = True) -> pd.DataFrame:
    """Run the full assessment over a recipe DataFrame.

    Row-wise Python evaluation, so expect several minutes on the full 2.23M
    corpus. Use ``load_recipenlg(nrows=...)`` for quick iteration.

    Args:
        df: Recipe DataFrame from ``load_recipenlg(parse_lists=True)``.
        show_progress: Display a tqdm progress bar.

    Returns:
        DataFrame of flags, one row per input record.
    """
    records = df.to_dict(orient="records")

    if show_progress:
        try:
            from tqdm import tqdm

            records = tqdm(records, desc="Assessing quality", unit="recipe")
        except ImportError:
            pass

    return pd.DataFrame([assess_record(r) for r in records])


def summarize_assessment(
    flags_df: pd.DataFrame, top_domains: int = 25, min_domain_records: int = 100
) -> dict:
    """Aggregate per-record flags into corpus-level prevalence.

    Args:
        flags_df: Output of ``assess_dataframe``.
        top_domains: Number of domains to include in the per-domain table.
        min_domain_records: Minimum records for a domain to be reported,
            avoiding small-sample noise in the rates.

    Returns:
        Dict with keys: total_records, prevalence, by_source, by_domain,
        critical_records, critical_pct.
    """
    total = len(flags_df)
    if total == 0:
        return {
            "total_records": 0,
            "prevalence": {},
            "by_source": {},
            "by_domain": {},
            "critical_records": 0,
            "critical_pct": 0.0,
        }

    boolean_flags = [
        "corrupted_fraction_confirmed",
        "is_stub",
        "very_short_instructions",
        "has_tab_chars",
        "is_multi_recipe",
        "has_mojibake",
        "has_expected_unicode",
        "any_critical_issue",
    ]
    count_flags = [
        "n_corrupted_fractions",
        "n_ner_garbage",
        "ner_punctuation_only",
        "ner_unit_only",
        "ner_unit_prefixed",
        "ner_structural",
        "ner_unbalanced_parens",
        "n_ner_duplicates",
        "instruction_in_ingredients",
        "ingredient_in_instructions",
        "n_empty_elements",
        "n_orphan_punctuation",
        "n_header_steps",
        "n_ocr_artifacts",
        "n_truncated_strings",
        "n_ghost_ingredients",
    ]

    prevalence: dict[str, dict] = {}

    for flag in boolean_flags:
        if flag not in flags_df.columns:
            continue
        affected = int(flags_df[flag].sum())
        prevalence[flag] = {
            "records_affected": affected,
            "pct_of_corpus": round(100 * affected / total, 4),
        }

    for flag in count_flags:
        if flag not in flags_df.columns:
            continue
        affected = int((flags_df[flag] > 0).sum())
        prevalence[flag] = {
            "records_affected": affected,
            "pct_of_corpus": round(100 * affected / total, 4),
            "total_occurrences": int(flags_df[flag].sum()),
        }

    critical_flags = [
        "n_corrupted_fractions",
        "ner_punctuation_only",
        "ner_structural",
        "is_stub",
        "instruction_in_ingredients",
        "ingredient_in_instructions",
        "is_multi_recipe",
        "has_mojibake",
    ]

    by_source: dict[str, dict] = {}
    if "source" in flags_df.columns:
        for source, group in flags_df.groupby("source"):
            n = len(group)
            entry = {"records": n}
            for flag in critical_flags:
                if flag not in group.columns:
                    continue
                affected = int(
                    group[flag].sum()
                    if group[flag].dtype == bool
                    else (group[flag] > 0).sum()
                )
                entry[flag] = {
                    "records_affected": affected,
                    "pct": round(100 * affected / max(n, 1), 3),
                }
            by_source[str(source)] = entry

    by_domain: dict[str, dict] = {}
    if "domain" in flags_df.columns:
        counts = flags_df["domain"].value_counts()
        eligible = counts[counts >= min_domain_records].head(top_domains)
        for domain in eligible.index:
            group = flags_df[flags_df["domain"] == domain]
            n = len(group)
            by_domain[str(domain)] = {
                "records": n,
                "corrupted_fraction_pct": round(
                    100 * (group["n_corrupted_fractions"] > 0).sum() / n, 3
                ),
                "stub_pct": round(100 * group["is_stub"].sum() / n, 3),
                "ner_garbage_pct": round(
                    100 * (group["n_ner_garbage"] > 0).sum() / n, 3
                ),
                "ocr_artifact_pct": round(
                    100 * (group["n_ocr_artifacts"] > 0).sum() / n, 3
                ),
                "critical_pct": round(
                    100 * group["any_critical_issue"].sum() / n, 3
                ),
            }

    critical_records = int(flags_df["any_critical_issue"].sum())

    return {
        "total_records": total,
        "prevalence": prevalence,
        "by_source": by_source,
        "by_domain": by_domain,
        "critical_records": critical_records,
        "critical_pct": round(100 * critical_records / total, 4),
    }
