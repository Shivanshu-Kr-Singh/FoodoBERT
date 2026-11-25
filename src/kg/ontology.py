"""Build the FoodoBERT OWL ontology (Week 11).

Run:  python -m src.kg.ontology
Writes ontology/ontology.owl (RDF/XML), ontology/ontology.ttl, and the
human-readable ontology/classes.md and ontology/properties.md.

Modelling summary (see reports/week11_ontology_report.md):
  * Recipe -hasIngredient-> IngredientSpecification -refersToIngredient-> Ingredient
    (reified, per-recipe qty/unit/state live on the specification)
  * property chain  hasIngredient o refersToIngredient  ->  containsIngredient
  * FoodCategory classes are subclasses of Ingredient (a category *is* a group
    of ingredients); ingredient individuals are typed into them.
  * VeganRecipe / VegetarianRecipe / GlutenFreeRecipe are DEFINED classes
    (necessary and sufficient conditions) so a reasoner classifies recipes.
    NonVeganRecipe is open-world safe (existential); the positive definitions
    require the recipe's ingredient list to be closed (see shapes.ttl and
    src/kg/reasoning.py).
"""
from __future__ import annotations

import json
from pathlib import Path

from rdflib import BNode, Graph, Literal, Namespace, URIRef
from rdflib.collection import Collection
from rdflib.namespace import DCTERMS, OWL, RDF, RDFS, SKOS, XSD

ROOT = Path(__file__).resolve().parents[2]
FO = Namespace("http://foodobert.org/ontology#")
ONTO_IRI = URIRef("http://foodobert.org/ontology")

FAMILIES = ["dry_heat", "moist_heat", "fat_cooking", "cutting", "mixing",
            "preparation", "heat_control", "finishing", "texture"]


def camel(s: str) -> str:
    return "".join(p.capitalize() for p in s.replace("-", "_").split("_"))


def slug(s: str) -> str:
    import re
    return re.sub(r"[^A-Za-z0-9]+", "_", s.strip()).strip("_").lower()


class OntologyBuilder:
    def __init__(self) -> None:
        self.g = Graph()
        g = self.g
        g.bind("fo", FO)
        g.bind("owl", OWL)
        g.bind("skos", SKOS)
        g.bind("dcterms", DCTERMS)

    # ---- helpers -----------------------------------------------------
    def cls(self, name: str, parent: str | URIRef | None = None, comment: str = "") -> URIRef:
        c = FO[name]
        self.g.add((c, RDF.type, OWL.Class))
        self.g.add((c, RDFS.label, Literal(name)))
        if parent is not None:
            self.g.add((c, RDFS.subClassOf, FO[parent] if isinstance(parent, str) else parent))
        if comment:
            self.g.add((c, RDFS.comment, Literal(comment)))
        return c

    def prop(self, name: str, kind: str, domain: str | None = None, rng=None,
             comment: str = "", *chars: str, inverse_of: str | None = None,
             sub_of: str | None = None) -> URIRef:
        p = FO[name]
        t = {"object": OWL.ObjectProperty, "data": OWL.DatatypeProperty,
             "annotation": OWL.AnnotationProperty}[kind]
        self.g.add((p, RDF.type, t))
        self.g.add((p, RDFS.label, Literal(name)))
        if domain:
            self.g.add((p, RDFS.domain, FO[domain]))
        if rng is not None:
            self.g.add((p, RDFS.range, FO[rng] if isinstance(rng, str) else rng))
        if comment:
            self.g.add((p, RDFS.comment, Literal(comment)))
        for ch in chars:
            self.g.add((p, RDF.type, getattr(OWL, ch)))
        if inverse_of:
            self.g.add((p, OWL.inverseOf, FO[inverse_of]))
        if sub_of:
            self.g.add((p, RDFS.subPropertyOf, FO[sub_of]))
        return p

    def disjoint(self, names: list[str]) -> None:
        n = BNode()
        self.g.add((n, RDF.type, OWL.AllDisjointClasses))
        lst = BNode()
        Collection(self.g, lst, [FO[x] for x in names])
        self.g.add((n, OWL.members, lst))

    def union(self, members: list[URIRef]) -> BNode:
        b, lst = BNode(), BNode()
        self.g.add((b, RDF.type, OWL.Class))
        Collection(self.g, lst, members)
        self.g.add((b, OWL.unionOf, lst))
        return b

    def intersection(self, members: list) -> BNode:
        b, lst = BNode(), BNode()
        self.g.add((b, RDF.type, OWL.Class))
        Collection(self.g, lst, members)
        self.g.add((b, OWL.intersectionOf, lst))
        return b

    def complement(self, c) -> BNode:
        b = BNode()
        self.g.add((b, RDF.type, OWL.Class))
        self.g.add((b, OWL.complementOf, c))
        return b

    def restriction(self, prop: str, kind: str, filler, card: int | None = None) -> BNode:
        r = BNode()
        self.g.add((r, RDF.type, OWL.Restriction))
        self.g.add((r, OWL.onProperty, FO[prop]))
        if kind == "some":
            self.g.add((r, OWL.someValuesFrom, filler))
        elif kind == "only":
            self.g.add((r, OWL.allValuesFrom, filler))
        elif kind == "value":
            self.g.add((r, OWL.hasValue, filler))
        else:  # min / max / exactly with qualified class
            pred = {"min": OWL.minQualifiedCardinality, "max": OWL.maxQualifiedCardinality,
                    "exactly": OWL.qualifiedCardinality}[kind]
            self.g.add((r, pred, Literal(card, datatype=XSD.nonNegativeInteger)))
            self.g.add((r, OWL.onClass, filler))
        return r

    def defined(self, name: str, parent: str, expr: BNode, comment: str) -> URIRef:
        c = self.cls(name, parent, comment)
        self.g.add((c, OWL.equivalentClass, expr))
        return c

    def individual(self, name: str, klass: str, label: str | None = None) -> URIRef:
        i = FO[name]
        self.g.add((i, RDF.type, OWL.NamedIndividual))
        self.g.add((i, RDF.type, FO[klass]))
        self.g.add((i, RDFS.label, Literal(label or name)))
        return i

    # ---- build -------------------------------------------------------
    def build(self) -> Graph:
        g = self.g
        g.add((ONTO_IRI, RDF.type, OWL.Ontology))
        g.add((ONTO_IRI, DCTERMS.title, Literal("FoodoBERT Recipe Ontology")))
        g.add((ONTO_IRI, DCTERMS.creator, Literal("Shivanshu Kumar Singh")))
        g.add((ONTO_IRI, OWL.versionInfo, Literal("1.0")))
        g.add((ONTO_IRI, RDFS.comment, Literal(
            "Ontology for recipes: reified ingredient specifications, procedural steps, "
            "state transitions and reasoner-derived dietary attributes. Built with SAMOD "
            "(test-driven: every Week-5 competency question is a SPARQL test).")))

        # core classes
        core = {
            "Recipe": "A cooking recipe (document-level entity).",
            "Ingredient": "A food item, independent of any recipe.",
            "IngredientSpecification": "Reified per-recipe use of an ingredient: carries quantity, unit and state.",
            "IngredientState": "A preparation/processing state of an ingredient (chopped, melted ...).",
            "CookingProcess": "A cooking action/technique (bake, saute ...).",
            "CookingStep": "One instruction step of a recipe.",
            "Cuisine": "A regional cuisine.",
            "Utensil": "Cooking equipment.",
            "DietaryAttribute": "A dietary property (Vegan, Vegetarian, GlutenFree).",
            "Nutrient": "A nutrient (energy, protein ...), values come from USDA FoodData Central.",
            "NutrientAmount": "Amount of a nutrient per 100 g of an ingredient.",
            "Unit": "A measurement unit.",
            "StateTransition": "Reified edge of the procedural state graph: fromState --viaProcess--> toState.",
        }
        for n, c in core.items():
            self.cls(n, comment=c)
        self.disjoint(list(core))

        # FoodCategory (subclasses of Ingredient)
        self.cls("FoodCategory", "Ingredient", "Group of ingredients; individuals are ingredients of that group.")
        self.cls("AnimalProduct", "FoodCategory")
        self.cls("PlantProduct", "FoodCategory")
        animal = ["Meat", "Seafood", "Dairy", "Egg", "Honey", "AnimalDerivedOther"]
        plant = ["SpiceHerb", "OilFat", "Sweetener", "Legume", "NutSeed", "Grain", "Fruit",
                 "Vegetable", "Beverage", "Condiment", "BakingIngredient"]
        for a in animal:
            self.cls(a, "AnimalProduct")
        for p in plant:
            self.cls(p, "PlantProduct")
        self.cls("OtherFood", "FoodCategory", "Unclassified ingredient (fallback).")
        self.disjoint(animal)
        self.disjoint(["AnimalProduct", "PlantProduct"])
        self.g.add((FO.AnimalProduct, OWL.equivalentClass, self.union([FO[a] for a in animal])))
        self.cls("NonVegetarianIngredient", "AnimalProduct",
                 "Meat, seafood or animal-derived (gelatin, stock) ingredient.")
        self.g.add((FO.NonVegetarianIngredient, OWL.equivalentClass,
                    self.union([FO.Meat, FO.Seafood, FO.AnimalDerivedOther])))
        self.cls("GlutenSource", "Ingredient", "Ingredient containing gluten (wheat, barley, rye ...).")
        self.cls("GlutenFreeIngredient", "Ingredient", "Ingredient known to contain no gluten.")
        self.disjoint(["GlutenSource", "GlutenFreeIngredient"])

        # cooking process families
        for f in FAMILIES:
            self.cls(camel(f) + "Process", "CookingProcess", f"Technique family: {f}.")
        self.disjoint([camel(f) + "Process" for f in FAMILIES])

        # object properties
        self.prop("hasIngredient", "object", "Recipe", "IngredientSpecification",
                  "Recipe uses an ingredient specification.")
        self.prop("refersToIngredient", "object", "IngredientSpecification", "Ingredient",
                  "The ingredient a specification is about.", "FunctionalProperty")
        self.prop("containsIngredient", "object", "Recipe", "Ingredient",
                  "Derived: recipe contains ingredient (chain hasIngredient o refersToIngredient).")
        self.prop("ingredientOf", "object", "Ingredient", "Recipe", inverse_of="containsIngredient")
        chain = BNode()
        Collection(g, chain, [FO.hasIngredient, FO.refersToIngredient])
        g.add((FO.containsIngredient, OWL.propertyChainAxiom, chain))
        self.prop("hasStep", "object", "Recipe", "CookingStep", "Recipe has an instruction step.")
        self.prop("stepOf", "object", "CookingStep", "Recipe", inverse_of="hasStep")
        self.prop("precedes", "object", "CookingStep", "CookingStep",
                  "Transitive step ordering.", "TransitiveProperty")
        self.prop("nextStep", "object", "CookingStep", "CookingStep",
                  "Immediate successor step.", "FunctionalProperty", "InverseFunctionalProperty",
                  sub_of="precedes")
        self.prop("previousStep", "object", "CookingStep", "CookingStep", inverse_of="nextStep")
        self.prop("usesProcess", "object", "CookingStep", "CookingProcess")
        self.prop("usesUtensil", "object", "CookingStep", "Utensil")
        self.prop("belongsToCuisine", "object", "Recipe", "Cuisine")
        self.prop("hasState", "object", "IngredientSpecification", "IngredientState")
        self.prop("hasUnit", "object", "IngredientSpecification", "Unit", "", "FunctionalProperty")
        self.prop("hasDietaryAttribute", "object", "Recipe", "DietaryAttribute",
                  "Reasoner-derived dietary attribute.")
        self.prop("hasNutrientAmount", "object", "Ingredient", "NutrientAmount")
        self.prop("ofNutrient", "object", "NutrientAmount", "Nutrient", "", "FunctionalProperty")
        self.prop("fromState", "object", "StateTransition", "IngredientState", "", "FunctionalProperty")
        self.prop("toState", "object", "StateTransition", "IngredientState", "", "FunctionalProperty")
        self.prop("viaProcess", "object", "StateTransition", "CookingProcess", "", "FunctionalProperty")
        self.prop("affectsSpecification", "object", "CookingStep", "IngredientSpecification",
                  "The step acts on this ingredient specification.")
        self.prop("resultsInState", "object", "CookingStep", "IngredientState",
                  "State the affected ingredient is in after the step.")
        self.prop("confidence", "data", None, XSD.decimal, "Confidence of a reified assertion.")
        g.add((FO.confidence, RDFS.domain, RDF.Statement))
        for name, inv, dom, rng in [
            ("isIngredientSpecOf", "hasIngredient", "IngredientSpecification", "Recipe"),
            ("processOfStep", "usesProcess", "CookingProcess", "CookingStep"),
            ("utensilOfStep", "usesUtensil", "Utensil", "CookingStep"),
            ("cuisineOfRecipe", "belongsToCuisine", "Cuisine", "Recipe"),
            ("stateOfSpecification", "hasState", "IngredientState", "IngredientSpecification"),
            ("dietaryAttributeOf", "hasDietaryAttribute", "DietaryAttribute", "Recipe"),
            ("specAffectedByStep", "affectsSpecification", "IngredientSpecification", "CookingStep"),
            ("nutrientAmountOf", "hasNutrientAmount", "NutrientAmount", "Ingredient"),
        ]:
            self.prop(name, "object", dom, rng, f"Inverse of {inv}.", inverse_of=inv)
        self.prop("transformsTo", "object", "IngredientState", "IngredientState",
                  "Direct state transition (acyclic by construction, see state_graph).")
        self.prop("substitutableWith", "object", "Ingredient", "Ingredient",
                  "Plausible substitute (symmetric); populated in Week 13.", "SymmetricProperty")
        # datatype properties
        self.prop("hasQuantity", "data", "IngredientSpecification", XSD.decimal, "", "FunctionalProperty")
        self.prop("hasTemperature", "data", "CookingStep", XSD.decimal, "Temperature in the step text (as written).")
        self.prop("hasDuration", "data", "CookingStep", XSD.decimal, "Duration in minutes.")
        self.prop("stepIndex", "data", "CookingStep", XSD.integer, "", "FunctionalProperty")
        self.prop("amountPer100g", "data", "NutrientAmount", XSD.decimal, "", "FunctionalProperty")
        self.prop("support", "data", "StateTransition", XSD.integer, "Number of recipes supporting the transition.")
        self.prop("canonicalName", "data", "Ingredient", XSD.string)

        # cardinality / existence axioms
        for sub, r in [
            ("IngredientSpecification", self.restriction("refersToIngredient", "exactly", FO.Ingredient, 1)),
            ("Recipe", self.restriction("hasIngredient", "min", FO.IngredientSpecification, 1)),
            ("Recipe", self.restriction("hasStep", "min", FO.CookingStep, 1)),
            ("StateTransition", self.restriction("fromState", "exactly", FO.IngredientState, 1)),
            ("StateTransition", self.restriction("toState", "exactly", FO.IngredientState, 1)),
        ]:
            g.add((FO[sub], RDFS.subClassOf, r))

        # dietary classification (defined classes)
        for d in ("Vegan", "Vegetarian", "GlutenFree"):
            self.individual(d, "DietaryAttribute")
        some_ing = self.restriction("containsIngredient", "some", FO.Ingredient)

        def only_not(cls_) -> BNode:
            return self.restriction("containsIngredient", "only", self.complement(cls_))

        self.defined("NonVeganRecipe", "Recipe",
                     self.intersection([FO.Recipe, self.restriction("containsIngredient", "some", FO.AnimalProduct)]),
                     "Recipe with at least one animal-product ingredient (open-world safe).")
        self.defined("VeganRecipe", "Recipe",
                     self.intersection([FO.Recipe, some_ing, only_not(FO.AnimalProduct)]),
                     "Recipe whose (closed) ingredient list has no animal product.")
        self.defined("VegetarianRecipe", "Recipe",
                     self.intersection([FO.Recipe, some_ing, only_not(FO.NonVegetarianIngredient)]),
                     "Recipe whose (closed) ingredient list has no meat, seafood or animal-derived additive.")
        self.defined("GlutenFreeRecipe", "Recipe",
                     self.intersection([FO.Recipe, some_ing,
                                        self.restriction("containsIngredient", "only", FO.GlutenFreeIngredient)]),
                     "Recipe whose (closed) ingredient list contains only known gluten-free ingredients.")
        for rc, d in (("VeganRecipe", "Vegan"), ("VegetarianRecipe", "Vegetarian"),
                      ("GlutenFreeRecipe", "GlutenFree")):
            g.add((FO[rc], RDFS.subClassOf, self.restriction("hasDietaryAttribute", "value", FO[d])))
        g.add((FO.NonVeganRecipe, OWL.disjointWith, FO.VeganRecipe))

        # controlled vocabulary individuals
        self._vocab()
        self._fill_comments()
        return g

    COMMENTS = {
        "Meat": "Meat and meat products (beef, pork, poultry, cured meats).",
        "Seafood": "Fish and shellfish.", "Dairy": "Milk and milk products.",
        "Egg": "Eggs and egg products (including mayonnaise).", "Honey": "Honey.",
        "AnimalDerivedOther": "Other animal-derived items (gelatin, bone/meat stock, rennet).",
        "AnimalProduct": "Any ingredient of animal origin.", "PlantProduct": "Ingredient of plant origin.",
        "SpiceHerb": "Spices, herbs, flavourings and salt.", "OilFat": "Cooking oils and plant fats.",
        "Sweetener": "Sugars, syrups and sweet preserves.", "Legume": "Beans, lentils, peas, soy products.",
        "NutSeed": "Nuts and seeds.", "Grain": "Cereals, flours, pasta, bread.",
        "Fruit": "Fruit (botanical fruit incl. tomato).", "Vegetable": "Vegetables and fungi.",
        "Beverage": "Liquids: juices, wines, spirits, broths.", "Condiment": "Sauces, vinegars, pastes.",
        "BakingIngredient": "Leaveners, cocoa, chocolate, thickeners.",
        "ingredientOf": "Recipes that contain an ingredient (inverse of containsIngredient).",
        "hasNutrientAmount": "Links an ingredient to a nutrient amount per 100 g.",
        "previousStep": "Immediate predecessor step.", "stepOf": "The recipe a step belongs to.",
        "hasUnit": "Unit of measure of a specification.", "toState": "Target state of a transition.",
        "belongsToCuisine": "Cuisine of a recipe (weak label).", "ofNutrient": "Which nutrient an amount is for.",
        "hasState": "Preparation state stated on the ingredient line.", "usesProcess": "Cooking process mentioned in a step.",
        "usesUtensil": "Utensil mentioned in a step.", "fromState": "Source state of a transition.",
        "viaProcess": "Process that effects a transition.", "hasQuantity": "Numeric quantity of a specification.",
        "stepIndex": "Zero-based position of a step in its recipe.", "amountPer100g": "Nutrient amount per 100 g.",
        "canonicalName": "Normalised ingredient name.", "support": "Number of recipes supporting a transition.",
        "transformsTo": "Direct state transition (derived from StateTransition nodes).",
    }

    def _fill_comments(self) -> None:
        for name, text in self.COMMENTS.items():
            if not any(self.g.objects(FO[name], RDFS.comment)):
                self.g.add((FO[name], RDFS.comment, Literal(text)))

    def _vocab(self) -> None:
        proc = json.loads((ROOT / "data/processed/cooking_process_vocabulary.json").read_text())["terms"]
        for t in proc:
            if t["confidence"] != "high" and t["corpus_count"] < 1000:
                continue
            self.individual("proc_" + slug(t["canonical_term"]), camel(t["category"]) + "Process",
                            t["canonical_term"])
        from src.data.vocabulary import _CUISINE_SIGNALS, _STATES
        for c in _CUISINE_SIGNALS:
            self.individual("cuisine_" + slug(c), "Cuisine", c)
        for s in _STATES:
            self.individual("state_" + slug(s), "IngredientState", s)
        from src.kg.lexicon import PROCESS_RESULT_STATE
        for s in sorted(set(PROCESS_RESULT_STATE.values()) | {"raw"}):
            if (FO["state_" + slug(s)], RDF.type, OWL.NamedIndividual) not in self.g:
                self.individual("state_" + slug(s), "IngredientState", s)
        from src.tokenization.culinary_vocab import UTENSIL_GAZETTEER
        for u in sorted(UTENSIL_GAZETTEER):
            self.individual("utensil_" + slug(u), "Utensil", u)
        units = json.loads((ROOT / "data/processed/unit_vocabulary.json").read_text())
        terms = units.get("terms", units) if isinstance(units, dict) else units
        seen = set()
        for t in terms:
            name = t["canonical_term"] if isinstance(t, dict) and "canonical_term" in t else (t if isinstance(t, str) else None)
            if name and name not in seen:
                seen.add(name)
                self.individual("unit_" + slug(name), "Unit", name)
        for n in ("Energy", "Protein", "Fat", "Carbohydrate", "Fiber", "Sugar", "Sodium"):
            self.individual("nutrient_" + n.lower(), "Nutrient", n)


def write_docs(g: Graph, out: Path) -> None:
    classes = sorted(s for s in g.subjects(RDF.type, OWL.Class) if isinstance(s, URIRef))
    lines = ["# Classes (generated by `python -m src.kg.ontology`)\n",
             "| Class | Parent | Description |", "|---|---|---|"]
    for c in classes:
        parents = ", ".join(sorted(str(p).split("#")[-1] for p in g.objects(c, RDFS.subClassOf)
                                   if isinstance(p, URIRef))) or "-"
        com = next(g.objects(c, RDFS.comment), "")
        lines.append(f"| {str(c).split('#')[-1]} | {parents} | {com} |")
    (out / "classes.md").write_text("\n".join(lines) + "\n")
    props = sorted(s for t in (OWL.ObjectProperty, OWL.DatatypeProperty) for s in g.subjects(RDF.type, t))
    lines = ["# Properties (generated by `python -m src.kg.ontology`)\n",
             "| Property | Kind | Domain | Range | Characteristics / notes |", "|---|---|---|---|---|"]
    chars = [OWL.FunctionalProperty, OWL.InverseFunctionalProperty, OWL.TransitiveProperty, OWL.SymmetricProperty]
    for p in props:
        kind = "object" if (p, RDF.type, OWL.ObjectProperty) in g else "data"
        dom = next(g.objects(p, RDFS.domain), None)
        rng = next(g.objects(p, RDFS.range), None)
        notes = [str(c).split("#")[-1] for c in chars if (p, RDF.type, c) in g]
        inv = next(g.objects(p, OWL.inverseOf), None)
        if inv:
            notes.append("inverse of " + str(inv).split("#")[-1])
        if (p, OWL.propertyChainAxiom, None) in g:
            notes.append("defined by property chain")
        f = lambda x: str(x).split("#")[-1] if x else "-"  # noqa: E731
        lines.append(f"| {f(p)} | {kind} | {f(dom)} | {f(rng)} | {'; '.join(notes) or '-'} |")
    (out / "properties.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    out = ROOT / "ontology"
    g = OntologyBuilder().build()
    g.serialize(out / "ontology.owl", format="xml")
    g.serialize(out / "ontology.ttl", format="turtle")
    write_docs(g, out)
    print(f"{len(g)} triples written to {out}")


if __name__ == "__main__":
    main()
