"""HermiT consistency + dietary classification checks (Week 11 gate).

Run:  python -m src.kg.reasoning
Builds a small closed-world ABox of test recipes, runs HermiT (via owlready2,
needs Java) and checks that
  1. the ontology + ABox is consistent,
  2. no class is unsatisfiable,
  3. recipes are classified exactly as expected
     (vegan / vegetarian / non-vegan / gluten-free), and the property chain
     hasIngredient o refersToIngredient yields containsIngredient,
  4. an injected contradiction (a Meat that is also a PlantProduct) IS detected.
Exit code 1 on any failure, so it can run in CI.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ONTO = ROOT / "ontology" / "ontology.owl"


def _load():
    from owlready2 import World
    w = World()
    onto = w.get_ontology(f"file://{ONTO}").load()
    return w, onto


def _add_recipe(onto, name: str, ingredients: dict[str, str]):
    """ingredients: ingredient name -> category class name. Closes the list."""
    ns = onto
    specs, ings = [], []
    for i, (ing, cat) in enumerate(ingredients.items()):
        ind = getattr(ns, f"ing_{ing}", None) or ns[cat](f"ing_{ing}")
        spec = ns.IngredientSpecification(f"{name}_spec{i}")
        spec.refersToIngredient = ind
        specs.append(spec)
        ings.append(ind)
    r = ns.Recipe(name)
    r.hasIngredient = specs
    r.hasStep = [ns.CookingStep(f"{name}_step0")]
    return r, ings


def run() -> int:
    from owlready2 import (  # noqa: F401
        AllDisjoint,
        Imp,
        OwlReadyInconsistentOntologyError,
        default_world,
        destroy_entity,
        sync_reasoner_hermit,
    )
    w, onto = _load()
    failures: list[str] = []
    with onto:
        pantry = {
            "vegan_curry": {"chickpea": "Legume", "tomato": "Fruit", "coconut_milk": "NutSeed"},
            "veg_omelette": {"egg": "Egg", "pepper": "SpiceHerb"},
            "chicken_pasta": {"chicken": "Meat", "penne": "Grain"},
            "gf_salad": {"lettuce": "Vegetable", "olive_oil": "OilFat"},
        }
        recipes = {}
        for name, ings in pantry.items():
            recipes[name], objs = _add_recipe(onto, name, ings)
        # gluten typing
        onto.ing_penne.is_a.append(onto.GlutenSource)
        for n in ("chickpea", "tomato", "coconut_milk", "egg", "pepper", "chicken", "lettuce", "olive_oil"):
            getattr(onto, f"ing_{n}").is_a.append(onto.GlutenFreeIngredient)
        # close world: each recipe's containsIngredient is exactly its ingredients
        from owlready2 import OneOf
        for name, r in recipes.items():
            ings = [getattr(onto, f"ing_{i}") for i in pantry[name]]
            r.is_a.append(onto.containsIngredient.only(OneOf(ings)))
        # make ingredient individuals pairwise distinct
        from owlready2 import AllDifferent
        AllDifferent(list(onto.individuals()))
    try:
        sync_reasoner_hermit(w, infer_property_values=True, debug=0)
    except OwlReadyInconsistentOntologyError:
        failures.append("ontology + test ABox reported inconsistent")
        print("FAIL: inconsistent")
        return 1
    unsat = list(w.inconsistent_classes())
    if unsat:
        failures.append(f"unsatisfiable classes: {unsat}")

    def types(n):
        return {c.name for c in recipes[n].is_a if hasattr(c, "name")} | \
               {c.name for c in recipes[n].INDIRECT_is_a if hasattr(c, "name")}

    expect = {
        "vegan_curry": {"VeganRecipe", "VegetarianRecipe", "GlutenFreeRecipe"},
        "veg_omelette": {"VegetarianRecipe", "NonVeganRecipe", "GlutenFreeRecipe"},
        "chicken_pasta": {"NonVeganRecipe"},
        "gf_salad": {"VeganRecipe", "GlutenFreeRecipe"},
    }
    forbid = {
        "vegan_curry": {"NonVeganRecipe"},
        "veg_omelette": {"VeganRecipe"},
        "chicken_pasta": {"VeganRecipe", "VegetarianRecipe", "GlutenFreeRecipe"},
        "gf_salad": {"NonVeganRecipe"},
    }
    for n in recipes:
        t = types(n)
        for e in expect[n]:
            if e not in t:
                failures.append(f"{n} should be {e}, got {sorted(t)}")
        for f in forbid[n]:
            if f in t:
                failures.append(f"{n} must NOT be {f}")
    chain_ok = onto.ing_chicken in recipes["chicken_pasta"].containsIngredient
    if not chain_ok:
        failures.append("property chain did not infer containsIngredient")
    print("classification:", {n: sorted(types(n) & {"VeganRecipe", "VegetarianRecipe", "NonVeganRecipe", "GlutenFreeRecipe"}) for n in recipes})

    # --- negative control: an injected contradiction must be detected ---
    w2, onto2 = _load()
    with onto2:
        bad = onto2.Meat("bad_ingredient")
        bad.is_a.append(onto2.PlantProduct)
    detected = False
    try:
        sync_reasoner_hermit(w2, debug=0)
        detected = bool(list(w2.inconsistent_classes())) or False
    except OwlReadyInconsistentOntologyError:
        detected = True
    if not detected:
        failures.append("injected Meat+PlantProduct contradiction was NOT detected")
    print("contradiction detected:", detected)

    if failures:
        print("FAIL:\n  " + "\n  ".join(failures))
        return 1
    print("OK: consistent, classification correct, chain inferred, contradiction detected")
    return 0


if __name__ == "__main__":
    sys.exit(run())
