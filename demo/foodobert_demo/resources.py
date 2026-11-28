"""Word lists and compiled patterns shared by the extractors (no Streamlit, no torch)."""
from __future__ import annotations

import json
import re
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# Ingredient state / preparation adjectives.
STATES: list[str] = [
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

# A curated utensil gazetteer, matched against instruction text.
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


def _load_process_surface() -> dict[str, str]:
    """surface form -> canonical process; same filter as the KG builder."""
    path = DATA_DIR / "process_vocab.json"
    surface: dict[str, str] = {}
    for t in json.loads(path.read_text(encoding="utf-8"))["terms"]:
        if t["confidence"] != "high" and t["corpus_count"] < 1000:
            continue
        for f in t["surface_forms"].split(", "):
            surface.setdefault(f.strip().lower(), t["canonical_term"])
    return surface


PROCESS_SURFACE: dict[str, str] = _load_process_surface()

PROC_RE = re.compile(r"(?<![a-zà-ÿ-])(" + "|".join(
    re.escape(k) for k in sorted(PROCESS_SURFACE, key=len, reverse=True)) + r")(?![a-zà-ÿ-])")
UTENSIL_RE = re.compile(r"(?<![a-z])(" + "|".join(
    re.escape(k) for k in sorted(UTENSIL_GAZETTEER, key=len, reverse=True)) + r")(?![a-z])")
STATE_RE = re.compile(r"(?<![a-zà-ÿ-])(" + "|".join(
    re.escape(k) for k in sorted(set(STATES), key=len, reverse=True)) + r")(?![a-zà-ÿ-])")
