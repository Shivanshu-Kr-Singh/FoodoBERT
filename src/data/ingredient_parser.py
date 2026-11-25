"""Production ingredient-string parser for RecipeNLG (Week 3).

Turns a free-text ingredient line such as ``"1 (14 oz.) can finely chopped
tomatoes, drained"`` into a structured record:

    {
        "raw": "1 (14 oz.) can finely chopped tomatoes, drained",
        "quantity": "1",
        "quantity_normalized": 1.0,
        "unit": "can",
        "unit_canonical": "can",
        "unit_type": "container",
        "size": "14 oz",
        "state": "finely chopped",
        "name": "tomatoes",
        "notes": "drained",
        "confidence": "high",
    }

Design goals (Week-3 plan):
  * Handle integers, decimals, fractions, mixed numbers, unicode fractions,
    and ranges ("2-3", "2 to 3").
  * Capture parenthetical size/count info ("(14 oz.)") instead of discarding it
    (a bug in the Week-2 diagnostic parser).
  * Canonicalize units (tsp/t./teaspoon -> teaspoon).
  * Extract preparation state and trailing notes ("to taste", "divided",
    "optional", "for garnish").
  * Emit ``None`` / low confidence rather than guessing.

Pure Python, no pandas dependency, so it can be unit-tested in isolation and
reused by the streaming pipeline.
"""

from __future__ import annotations

import re
from fractions import Fraction

# Sentinel emitted when a field cannot be reliably extracted. The Week-3 plan
# is explicit: "If something cannot be reliably extracted, emit UNKNOWN rather
# than guessing."
UNKNOWN = "UNKNOWN"

# ──────────────────────────────────────────────────────────────────────────────
# Unicode fractions
# ──────────────────────────────────────────────────────────────────────────────

_FRACTION_UNICODE: dict[str, str] = {
    "½": "1/2", "⅓": "1/3", "⅔": "2/3", "¼": "1/4", "¾": "3/4",
    "⅕": "1/5", "⅖": "2/5", "⅗": "3/5", "⅘": "4/5",
    "⅙": "1/6", "⅚": "5/6", "⅛": "1/8", "⅜": "3/8", "⅝": "5/8", "⅞": "7/8",
    "⅐": "1/7", "⅑": "1/9", "⅒": "1/10",
}


def _normalise_fractions(text: str) -> str:
    """Replace unicode vulgar fractions with ASCII "a/b" form.

    Inserts a space before a fraction glued to a preceding digit so "1½"
    becomes "1 1/2" rather than "11/2".
    """
    for uni, ascii_frac in _FRACTION_UNICODE.items():
        text = re.sub(rf"(?<=\d){re.escape(uni)}", f" {ascii_frac}", text)
        text = text.replace(uni, ascii_frac)
    return text


# ──────────────────────────────────────────────────────────────────────────────
# Units: surface form -> (canonical, type)
# ──────────────────────────────────────────────────────────────────────────────

_UNIT_CANON: dict[str, tuple[str, str]] = {}


def _add_unit(canonical: str, unit_type: str, *surfaces: str) -> None:
    for s in (canonical, *surfaces):
        _UNIT_CANON[s.lower()] = (canonical, unit_type)


# Volume
_add_unit("teaspoon", "volume", "teaspoons", "tsp", "tsp.", "t.")
_add_unit("tablespoon", "volume", "tablespoons", "tbsp", "tbsp.", "tbs", "tbs.",
          "tbl", "tbls")
_add_unit("cup", "volume", "cups", "c.")
_add_unit("pint", "volume", "pints", "pt", "pt.")
_add_unit("quart", "volume", "quarts", "qt", "qt.")
_add_unit("gallon", "volume", "gallons", "gal", "gal.")
_add_unit("fluid ounce", "volume", "fluid ounces", "fl oz", "fl. oz.", "fl oz.")
_add_unit("milliliter", "volume", "milliliters", "millilitre", "millilitres",
          "ml", "ml.", "cc")
_add_unit("liter", "volume", "liters", "litre", "litres", "l.")
# Weight
_add_unit("ounce", "weight", "ounces", "oz", "oz.")
_add_unit("pound", "weight", "pounds", "lb", "lb.", "lbs", "lbs.")
_add_unit("gram", "weight", "grams", "g.", "gr")
_add_unit("kilogram", "weight", "kilograms", "kg", "kg.")
_add_unit("milligram", "weight", "milligrams", "mg", "mg.")
# Containers / count
_add_unit("can", "container", "cans")
_add_unit("package", "container", "packages", "pkg", "pkg.", "pkgs", "pkt")
_add_unit("box", "container", "boxes")
_add_unit("jar", "container", "jars")
_add_unit("bottle", "container", "bottles")
_add_unit("bag", "container", "bags")
_add_unit("carton", "container", "cartons")
_add_unit("container", "container", "containers")
_add_unit("envelope", "container", "envelopes", "packet", "packets")
_add_unit("stick", "container", "sticks")
# Pieces
_add_unit("clove", "piece", "cloves")
_add_unit("stalk", "piece", "stalks")
_add_unit("slice", "piece", "slices")
_add_unit("sprig", "piece", "sprigs")
_add_unit("head", "piece", "heads")
_add_unit("piece", "piece", "pieces")
_add_unit("fillet", "piece", "fillets", "filet", "filets")
_add_unit("ear", "piece", "ears")
# Approximate
_add_unit("pinch", "small_measure", "pinches")
_add_unit("dash", "small_measure", "dashes")
_add_unit("drop", "small_measure", "drops")
_add_unit("handful", "approximate", "handfuls")
_add_unit("bunch", "approximate", "bunches")

# Ambiguous single letters ("l" for liter, "g" for gram, "c" for cup, "t" for
# teaspoon, "T" for tablespoon) are intentionally NOT registered: they collide
# with words and hurt precision. Their dotted/plural forms are registered above.

_UNIT_SURFACES = sorted(_UNIT_CANON.keys(), key=len, reverse=True)
_UNIT_ALT = "|".join(re.escape(u) for u in _UNIT_SURFACES)
# A unit token at the start of the remainder, on a word boundary, followed by
# a space, a period, or end of string.
_UNIT_RE = re.compile(rf"^({_UNIT_ALT})(?=[\s.]|$)", re.IGNORECASE)


# ──────────────────────────────────────────────────────────────────────────────
# Preparation states / modifiers
# ──────────────────────────────────────────────────────────────────────────────

_STATE_PHRASES: list[str] = [
    "finely chopped", "coarsely chopped", "roughly chopped", "freshly ground",
    "thinly sliced", "thickly sliced", "cut into cubes", "cut into strips",
    "room temperature", "at room temperature", "lightly beaten",
    "well beaten", "firmly packed", "loosely packed", "coarsely grated",
    "finely grated", "finely diced", "finely minced",
]
_STATE_WORDS: list[str] = [
    "chopped", "diced", "minced", "sliced", "grated", "shredded", "julienned",
    "peeled", "cored", "trimmed", "pitted", "deveined", "deboned", "boned",
    "cooked", "uncooked", "raw", "precooked", "parboiled", "blanched",
    "frozen", "thawed", "chilled", "softened", "melted", "warmed",
    "crushed", "ground", "mashed", "pureed", "puréed", "sifted", "packed",
    "toasted", "roasted", "cubed", "quartered", "halved", "whole",
    "dried", "fresh", "canned", "smoked", "cured", "pickled",
    "boiled", "steamed", "drained", "rinsed", "washed", "seeded", "stemmed",
    "beaten", "crumbled", "shelled", "husked",
    "finely", "coarsely", "roughly", "thinly", "thickly", "lightly", "freshly",
]

_STATE_PHRASE_RE = re.compile(
    r"\b(" + "|".join(re.escape(s) for s in
                      sorted(_STATE_PHRASES, key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)
_STATE_WORD_RE = re.compile(
    r"\b(" + "|".join(re.escape(s) for s in
                      sorted(_STATE_WORDS, key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)

# ──────────────────────────────────────────────────────────────────────────────
# Trailing notes
# ──────────────────────────────────────────────────────────────────────────────

_NOTE_PATTERNS: list[str] = [
    r"to taste",
    r"or (?:more|less|to taste)",
    r"as needed",
    r"if desired",
    r"optional",
    r"divided",
    r"for garnish",
    r"for serving",
    r"for dusting",
    r"plus (?:more|extra)[^,]*",
    r"at room temperature",
]
_NOTE_RE = re.compile(r"\b(" + "|".join(_NOTE_PATTERNS) + r")\b", re.IGNORECASE)

# ──────────────────────────────────────────────────────────────────────────────
# Quantity
# ──────────────────────────────────────────────────────────────────────────────

_QTY_RE = re.compile(
    r"^\s*("
    r"\d+\s*(?:-|–|to)\s*\d+"    # range "2-3" / "2 to 3"
    r"|\d+\s+\d+/\d+"           # mixed "1 1/2"
    r"|\d+/\d+"                 # fraction "1/2"
    r"|\d+\.\d+"               # decimal "1.5"
    r"|\d+"                     # integer "2"
    r")"
)

_RANGE_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*(?:-|–|to)\s*(\d+(?:\.\d+)?)")
_LEADING_ARTICLE_RE = re.compile(r"^(?:a|an|the)\s+", re.IGNORECASE)
_OF_RE = re.compile(r"^of\s+", re.IGNORECASE)


def _to_float(qty: str | None) -> float | None:
    """Best-effort convert a quantity string to a float (low end for ranges)."""
    if qty is None:
        return None
    q = qty.strip().replace("–", "-")
    m = _RANGE_RE.match(q)
    if m:
        try:
            return float(m.group(1))
        except ValueError:
            return None
    try:
        parts = q.split()
        if len(parts) == 2 and "/" in parts[1]:
            return float(int(parts[0]) + Fraction(parts[1]))
        if "/" in q:
            return float(Fraction(q))
        return float(q)
    except (ValueError, ZeroDivisionError):
        return None


_PARENS_RE = re.compile(r"\(([^)]*)\)")
_SIZE_IN_PARENS_RE = re.compile(
    r"\d+(?:[./]\d+)?\s*(?:oz|ounce|ounces|lb|lbs|pound|pounds|g|gram|grams|kg|"
    r"ml|l|liter|litre|cup|cups|inch|in|cm)\b",
    re.IGNORECASE,
)

_EMPTY_RESULT_KEYS = (
    "raw", "name", "qty", "unit", "state",
    "quantity", "quantity_normalized", "unit_surface", "unit_canonical",
    "unit_type", "size", "notes", "confidence",
)


def _empty(raw) -> dict:
    d = {k: None for k in _EMPTY_RESULT_KEYS}
    d["raw"] = raw
    d["name"] = UNKNOWN
    d["qty"] = UNKNOWN
    d["unit"] = UNKNOWN
    d["confidence"] = "none"
    return d


def parse_ingredient(raw: str) -> dict:
    """Parse one raw ingredient line into structured fields.

    Args:
        raw: The raw ingredient string.

    Returns:
        Dict with keys: raw, quantity, quantity_normalized, unit,
        unit_canonical, unit_type, size, state, name, notes, confidence.
        Missing fields are ``None``; ``confidence`` is one of
        "high" | "medium" | "low" | "none".
    """
    if not isinstance(raw, str) or not raw.strip():
        return _empty(raw)

    original = raw
    text = _normalise_fractions(raw.strip())

    # 1. Parenthetical size/count.
    size = None
    for content in _PARENS_RE.findall(text):
        if _SIZE_IN_PARENS_RE.search(content):
            size = re.sub(r"\s+", " ", content.strip().rstrip("."))
            break
    working = _PARENS_RE.sub(" ", text)
    working = re.sub(r"\s+", " ", working).strip()

    # 2. Trailing notes.
    notes_found: list[str] = []

    def _grab_note(m: re.Match) -> str:
        notes_found.append(m.group(0).lower())
        return " "

    working = _NOTE_RE.sub(_grab_note, working)
    working = re.sub(r"\s+", " ", working).strip(" ,;")

    # 3. Quantity.
    quantity = None
    qty_match = _QTY_RE.match(working)
    if qty_match:
        quantity = re.sub(r"\s+", " ", qty_match.group(1).strip())
        working = working[qty_match.end():].strip()
        working = re.sub(r"^x\s+", "", working, flags=re.IGNORECASE)
    quantity_normalized = _to_float(quantity) if quantity else None

    # 4. Unit right after the quantity.
    unit = unit_canonical = unit_type = None
    unit_match = _UNIT_RE.match(working)
    if unit_match:
        unit = unit_match.group(1)
        unit_canonical, unit_type = _UNIT_CANON[unit.lower()]
        working = working[unit_match.end():].lstrip(" .")

    # "a pinch of salt": no numeric qty but a small-measure/piece unit leads.
    if quantity is None and unit is None:
        lead = _LEADING_ARTICLE_RE.sub("", working)
        um = _UNIT_RE.match(lead)
        if um and _UNIT_CANON[um.group(1).lower()][1] in {
            "small_measure", "approximate", "piece", "container"
        }:
            unit = um.group(1)
            unit_canonical, unit_type = _UNIT_CANON[unit.lower()]
            working = lead[um.end():].lstrip(" .")

    # 5. Leading "of" / articles.
    working = _OF_RE.sub("", working)
    working = _LEADING_ARTICLE_RE.sub("", working)

    # 6. States / modifiers.
    states: list[str] = []

    def _grab_state(m: re.Match) -> str:
        states.append(m.group(0).lower())
        return " "

    working = _STATE_PHRASE_RE.sub(_grab_state, working)
    working = _STATE_WORD_RE.sub(_grab_state, working)
    working = re.sub(r"\s+", " ", working).strip(" ,;.-")

    # 7. Name = remainder.
    name = re.sub(r"^(?:of|and|or|with)\s+", "", working, flags=re.IGNORECASE)
    # Keep only the head phrase before the first comma: the tail is a
    # description ("lettuce, cut up or shredded" -> "lettuce").
    if "," in name:
        head = name.split(",", 1)[0].strip()
        if head:
            name = head
    # Drop a dangling trailing conjunction left after clause removal
    # ("cut up or" -> ""), and trailing "or"/"and"/"to".
    name = re.sub(r"\s+(?:or|and|to|with)\s*$", "", name, flags=re.IGNORECASE)
    name = re.sub(r"\s+", " ", name).strip(" ,;.-")
    name_lower = name.lower() if name else None

    seen: set[str] = set()
    ordered_states = [s for s in states if not (s in seen or seen.add(s))]
    state = ", ".join(ordered_states) if ordered_states else None
    notes = ", ".join(dict.fromkeys(notes_found)) if notes_found else None

    # 8. Confidence.
    if name_lower and (quantity or unit):
        confidence = "high"
    elif name_lower and (state or size or notes):
        confidence = "medium"
    elif name_lower:
        confidence = "medium" if len(name_lower.split()) <= 4 else "low"
    else:
        confidence = "none"

    # PDF-spec fields: {name, qty, unit, state}. The plan says to emit UNKNOWN
    # rather than guess when a field cannot be reliably extracted.
    qty_spec = quantity if quantity is not None else UNKNOWN
    unit_spec = (unit_canonical or unit) if (unit_canonical or unit) else UNKNOWN
    name_spec = (
        name_lower if (name_lower and re.search(r"[a-zA-Zà-ÿ]", name_lower))
        else UNKNOWN
    )
    state_spec = state if state else None  # state is genuinely optional, not UNKNOWN

    return {
        "raw": original,
        # --- PDF-specified schema: {name, qty, unit, state} ---
        "name": name_spec,
        "qty": qty_spec,
        "unit": unit_spec,
        "state": state_spec,
        # --- richer fields retained for the ontology/KG and downstream tasks ---
        "quantity": quantity,
        "quantity_normalized": quantity_normalized,
        "unit_surface": unit,
        "unit_canonical": unit_canonical,
        "unit_type": unit_type,
        "size": size,
        "notes": notes,
        "confidence": confidence,
    }


def canonicalize_unit(unit: str | None) -> str | None:
    """Return the canonical form of a unit surface string, or None."""
    if not unit:
        return None
    return _UNIT_CANON.get(unit.strip().lower(), (None, None))[0]
