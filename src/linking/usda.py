"""Link top ingredients to USDA FoodData Central SR Legacy (Week 12).

Run:  python -m src.linking.usda --top 500
Writes knowledge_graph/usda_links.tsv (ingredient, fdc_id, usda_description,
score, method) and knowledge_graph/usda_nutrients.json (per-100g values).

Matching is deterministic and auditable:
  exact   - ingredient equals the head segment of the USDA description
            ("butter" -> "Butter, salted"); fewest extra segments wins
  overlap - token Jaccard >= 0.6 between ingredient and full description
Anything below threshold stays unlinked (no guessing).
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

from src.kg.build_kg import normalize_name, singular

ROOT = Path(__file__).resolve().parents[2]
SR = ROOT / "data/external/usda/FoodData_Central_sr_legacy_food_csv_2018-04"
NUTRIENT_IDS = {"1008": "Energy", "1003": "Protein", "1004": "Fat", "1005": "Carbohydrate",
                "1079": "Fiber", "2000": "Sugar", "1093": "Sodium"}
PREFER = ("raw", "unsalted", "whole", "all-purpose", "granulated", "plain")


MODIFIERS = {"small", "medium", "large", "extra", "fresh", "freshly", "dry", "dried", "can", "canned",
             "squeezed", "coarse", "coarsely", "fine", "finely", "chopped", "sliced", "diced", "minced",
             "ground", "whole", "boneless", "skinless", "lean", "frozen", "cooked", "uncooked", "ripe",
             "salted", "sweet", "packed", "firmly", "pure", "organic", "plain", "flaked",
             "unsalted", "yellow", "slivered", "shredded", "grated", "crushed", "light", "heavy", "thick", "thin"}
# curated aliases: ingredient -> USDA head segment (only for frequent misses)
ALIASES = {"scallion": "onions", "green onion": "onions", "cilantro": "coriander (cilantro) leaves",
           "breadcrumb": "bread crumbs", "bread crumb": "bread crumbs", "red wine": "alcoholic beverage",
           "white wine": "alcoholic beverage", "wine": "alcoholic beverage", "mint leave": "spearmint",
           "mint": "spearmint", "vanilla": "vanilla extract", "baking soda": "leavening agents",
           "baking powder": "leavening agents", "cream of tartar": "leavening agents", "wesson oil": "oil",
           "vegetable oil": "oil", "cooking oil": "oil", "crescent roll": "rolls", "pepper": "spices",
           "black pepper": "spices", "chili powder": "spices", "cinnamon": "spices", "nutmeg": "spices",
           "garlic salt": "salt", "sea salt": "salt", "kosher salt": "salt", "coarse salt": "salt",
           "tuna": "fish", "canned tuna": "fish", "shrimp": "crustaceans", "milk": "milk", "egg": "egg", "eggs": "egg",
           "brown sugar": "sugars", "sugar": "sugars", "powdered sugar": "sugars", "flour": "wheat flour",
           "all-purpose flour": "wheat flour", "cornstarch": "cornstarch", "oil": "oil",
           "cream cheese": "cheese", "sour cream": "cream", "heavy cream": "cream", "whipping cream": "cream",
           "chocolate chip": "chocolate", "semisweet chocolate chip": "chocolate",
           "butternut squash": "squash", "sunflower seed": "seeds", "coconut": "nuts"}


def strip_mods(n: str) -> str:
    t = [w for w in n.split(" ") if w not in MODIFIERS]
    return " ".join(t) if t else n


def toks(s: str) -> set[str]:
    return {singular(t) for t in re.findall(r"[a-z]+", s.lower()) if len(t) > 1}


BAD = ("salad", "sauteed", "substitute", "imitation", "babyfood", "restaurant", "fast food",
       "cooked", "fried", "canned", "dried", "sheep", "goat", "buffalo", "human", "tuna salad", "added", "meatless", "low sodium", "roll", "oven-roasted", "reduced", "fat free", "nonfat", "analog", "diet", "lite", "babyfood", "dehydrated", "spread", "prepared", "frozen", "juice", "mix")


def adjust(desc: str, name: str) -> int:
    """Lower is better. Penalise processed variants not asked for; reward 'without salt' for unsalted."""
    d, pen = desc.lower(), 0
    for b in BAD:
        if b in d and b not in name:
            pen += 2
    if "unsalted" in name:
        pen -= 3 if "without salt" in d else -2 if "salted" in d and "unsalted" not in d else 0
    return pen


def load_foods() -> list[dict]:
    sr_ids = {r["fdc_id"] for r in csv.DictReader(open(SR / "sr_legacy_food.csv"))}
    foods = []
    for r in csv.DictReader(open(SR / "food.csv")):
        if r["fdc_id"] in sr_ids:
            segs = [normalize_name(x) for x in r["description"].split(",")]
            foods.append({"fdc_id": r["fdc_id"], "desc": r["description"], "head": segs[0],
                          "n_seg": len(segs), "tokens": toks(r["description"]),
                          "prefer": sum(p in r["description"].lower() for p in PREFER)})
    return foods


def link(name: str, foods: list[dict]) -> tuple[dict | None, float, str]:
    n = normalize_name(name)
    if n in ALIASES:
        al = ALIASES[n]
        cands = [f for f in foods if f["head"] == normalize_name(al)
                 and all(w in f["tokens"] for w in toks(n) - toks(al) if len(w) > 3)]
        cands = cands or [f for f in foods if f["head"] == normalize_name(al)
                          and any(w in f["tokens"] for w in toks(n) if len(w) > 3)]
        if cands:
            return min(cands, key=lambda f: (adjust(f["desc"], n) + f["n_seg"] - f["prefer"], len(f["desc"]))), 0.8, "alias"
    raw_n = n
    n = strip_mods(n)
    exact = [f for f in foods if f["head"] == n]
    if exact:
        best = min(exact, key=lambda f: (adjust(f["desc"], raw_n) + f["n_seg"] - f["prefer"], len(f["desc"])))
        return best, 1.0, "exact"
    nt = toks(n)
    if not nt:
        return None, 0.0, "none"
    best, bs = None, 0.0
    for f in foods:
        j = len(nt & f["tokens"]) / len(nt | f["tokens"])
        j += 0.02 * f["prefer"] - 0.005 * f["n_seg"] - 0.03 * max(0, adjust(f["desc"], raw_n))
        if j > bs:
            best, bs = f, j
    if best is not None and bs >= 0.6:
        return best, round(bs, 3), "overlap"
    return None, round(bs, 3), "none"


def main(top: int) -> None:
    vocab = json.loads((ROOT / "data/processed/ingredient_vocabulary.json").read_text())["terms"]
    vocab = sorted(vocab, key=lambda t: -t["recipe_count"])
    seen, names = set(), []
    for t in vocab:
        n = normalize_name(t["canonical_term"])
        if n and n not in seen:
            seen.add(n)
            names.append((n, t["recipe_count"]))
        if len(names) >= top:
            break
    foods = load_foods()
    links = {}
    for n, rc in names:
        f, sc, m = link(n, foods)
        links[n] = (f, sc, m, rc)
    ids = {f["fdc_id"] for f, *_ in links.values() if f}
    amounts: dict[str, dict[str, float]] = {i: {} for i in ids}
    for r in csv.DictReader(open(SR / "food_nutrient.csv")):
        if r["fdc_id"] in ids and r["nutrient_id"] in NUTRIENT_IDS and r["amount"]:
            amounts[r["fdc_id"]][NUTRIENT_IDS[r["nutrient_id"]]] = float(r["amount"])
    out = ROOT / "knowledge_graph"
    with open(out / "usda_links.tsv", "w") as fh:
        fh.write("ingredient\trecipe_count\tfdc_id\tusda_description\tscore\tmethod\n")
        for n, (f, sc, m, rc) in links.items():
            fh.write(f"{n}\t{rc}\t{f['fdc_id'] if f else ''}\t{f['desc'] if f else ''}\t{sc}\t{m}\n")
    nut = {n: {"fdc_id": f["fdc_id"], "per100g": amounts[f["fdc_id"]]}
           for n, (f, sc, m, rc) in links.items() if f}
    (out / "usda_nutrients.json").write_text(json.dumps(nut, indent=1))
    linked = sum(1 for v in links.values() if v[0])
    cover = sum(v[3] for v in links.values() if v[0]) / max(1, sum(v[3] for v in links.values()))
    print(json.dumps({"requested": len(names), "linked": linked,
                      "exact": sum(1 for v in links.values() if v[2] == "exact"),
                      "overlap": sum(1 for v in links.values() if v[2] == "overlap"),
                      "recipe_weighted_coverage": round(cover, 3)}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=500)
    main(ap.parse_args().top)
