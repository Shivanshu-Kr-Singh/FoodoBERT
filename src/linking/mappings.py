"""Generate ontology/mappings.sssom.tsv (Week 11): schema.org, FoodOn, USDA.

Run:  python -m src.linking.mappings [--top 500] [--no-foodon]
  * schema.org: hand-curated class/property mappings (semapv:ManualMappingCuration)
  * FoodOn:     exact-label lookups for the top ingredients through the EBI OLS4 API;
                only exact (case-insensitive, singular/plural) label matches are kept
  * USDA:       from knowledge_graph/usda_links.tsv (confidence = linker score)
SSSOM (https://mapping-commons.github.io/sssom/) with a YAML metadata header.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

from src.kg.ontology import slug

ROOT = Path(__file__).resolve().parents[2]
FO = "fo:"
SCHEMA = [  # (fo local, schema.org term, predicate, comment)
    ("Recipe", "Recipe", "skos:exactMatch", ""),
    ("CookingStep", "HowToStep", "skos:exactMatch", ""),
    ("Nutrient", "NutritionInformation", "skos:broadMatch", "schema:NutritionInformation bundles values; here one Nutrient per kind"),
    ("Utensil", "HowToTool", "skos:closeMatch", ""),
    ("Cuisine", "recipeCuisine", "skos:relatedMatch", "schema:recipeCuisine is a property, fo:Cuisine a class"),
    ("VeganRecipe", "VeganDiet", "skos:relatedMatch", "schema:VeganDiet is a RestrictedDiet value"),
    ("VegetarianRecipe", "VegetarianDiet", "skos:relatedMatch", ""),
    ("GlutenFreeRecipe", "GlutenFreeDiet", "skos:relatedMatch", ""),
    ("containsIngredient", "recipeIngredient", "skos:closeMatch", "schema value is free text"),
    ("hasStep", "recipeInstructions", "skos:closeMatch", ""),
    ("belongsToCuisine", "recipeCuisine", "skos:closeMatch", ""),
    ("hasDietaryAttribute", "suitableForDiet", "skos:closeMatch", ""),
    ("hasDuration", "performTime", "skos:relatedMatch", "per step; schema:cookTime is per recipe"),
    ("nextStep", "nextItem", "skos:closeMatch", "schema:nextItem on ListItem"),
]
HEADER = """#curie_map:
#  fo: http://foodobert.org/ontology#
#  schema: https://schema.org/
#  FOODON: http://purl.obolibrary.org/obo/FOODON_
#  usda: https://fdc.nal.usda.gov/fdc-app.html#/food-details/
#  skos: http://www.w3.org/2004/02/skos/core#
#  semapv: https://w3id.org/semapv/vocab/
#mapping_set_id: http://foodobert.org/ontology/mappings
#license: https://creativecommons.org/licenses/by/4.0/
"""
COLS = ["subject_id", "subject_label", "predicate_id", "object_id", "object_label",
        "mapping_justification", "confidence", "comment"]


def foodon_exact(label: str) -> tuple[str, str] | None:
    q = urllib.parse.urlencode({"q": label, "ontology": "foodon", "rows": 8, "exact": "true",
                                "queryFields": "label", "fieldList": "iri,label"})
    try:
        with urllib.request.urlopen(f"https://www.ebi.ac.uk/ols4/api/search?{q}", timeout=20) as r:
            docs = json.load(r)["response"]["docs"]
    except Exception:  # noqa: BLE001
        return None
    want = {label.lower(), label.lower() + "s"}
    for d in docs:
        if d["label"].lower() in want and "FOODON_" in d["iri"]:
            return d["iri"].rsplit("FOODON_", 1)[1], d["label"]
    return None


def main(top: int, foodon: bool) -> None:
    rows = []
    for fo, sc, pred, com in SCHEMA:
        rows.append([f"fo:{fo}", fo, pred, f"schema:{sc}", sc, "semapv:ManualMappingCuration", "1.0", com])
    with open(ROOT / "knowledge_graph/usda_links.tsv") as fh:
        links = [r for r in csv.DictReader(fh, delimiter="\t")]
    n_usda = 0
    for r in links:
        if r["fdc_id"]:
            rows.append([f"fo:ing_{slug(r['ingredient'])}", r["ingredient"], "skos:closeMatch",
                         f"usda:{r['fdc_id']}", r["usda_description"], "semapv:LexicalMatching",
                         str(r["score"]), f"method={r['method']}"])
            n_usda += 1
    n_food = 0
    if foodon:
        for r in links[:top]:
            hit = foodon_exact(r["ingredient"])
            time.sleep(0.05)
            if hit:
                rows.append([f"fo:ing_{slug(r['ingredient'])}", r["ingredient"], "skos:exactMatch",
                             f"FOODON:{hit[0]}", hit[1], "semapv:LexicalMatching", "0.95", "exact label via OLS4"])
                n_food += 1
    out = ROOT / "ontology/mappings.sssom.tsv"
    with open(out, "w", newline="") as fh:
        fh.write(HEADER)
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        w.writerow(COLS)
        w.writerows(rows)
    print(json.dumps({"schema_org": len(SCHEMA), "usda": n_usda, "foodon": n_food, "total": len(rows)}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=500)
    ap.add_argument("--no-foodon", action="store_true")
    a = ap.parse_args()
    main(a.top, not a.no_foodon)
