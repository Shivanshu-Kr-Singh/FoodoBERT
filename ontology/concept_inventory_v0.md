# FoodoBERT Ontology — Concept Inventory v0 (FROZEN)

**Week 5 deliverable · Entity type schema**
**Status: FROZEN** as of Week 5. This is the GATE.
The NER label set below does not change after this week — Week 6 annotation
(silver + gold) and Week 9 entity-span masking both consume it, and Weeks
11–13 build the ontology/KG on exactly these classes and properties.

Every decision here is grounded in measured coverage over the full
**2,231,142-recipe** RecipeNLG corpus (from the Week 3/4 artifacts).

---

## 1. Entity type schema (the frozen NER label set)

Six span-level entity types. These are the labels the extractor predicts and
the ontology instantiates. Chosen because each is both (a) semantically
load-bearing for culinary understanding and (b) backed by real data coverage.

| Entity type | Definition | Data support (full corpus) | Source |
|---|---|---|---|
| **INGREDIENT** | A food item used in a recipe | 87,247 distinct canonical names; 18.2M occurrences | Week-3 `ingredient_vocabulary.json` + NER column |
| **PROCESS** | A cooking action / technique verb | 85 canonical verbs; 18.4M occurrences across 19.3M steps | Week-3 `cooking_process_vocabulary.json` |
| **STATE** | An ingredient preparation / modifier | 46 curated adjectives (chopped, melted, minced, …) | `vocabulary._STATES` |
| **UTENSIL** | Equipment / cookware | 77-term curated gazetteer (pan, oven, whisk, …) | `UTENSIL_GAZETTEER` (seeded Week 5) |
| **CUISINE** | A regional cuisine label | 9 cuisines with signal-term lexicons | `vocabulary._CUISINE_SIGNALS` |
| **FOOD_TERM** | A culinary term that is none of the above | fallback bucket | residual |

> **Frozen label set:** `INGREDIENT, PROCESS, STATE, UTENSIL, CUISINE, FOOD_TERM`.
> Plus the standard `O` (outside) tag. Encoded as BIO2 for sequence labeling in
> Week 6 (`B-INGREDIENT`, `I-INGREDIENT`, … `O`).

---

## 2. Ontology classes (OWL, drafted for Week 11)

The NER entity types map to ontology classes. A few structural classes
(`Recipe`, `CookingStep`) have no NER label because they are document
structure, not spans.

| Class | NER type | In data? | Notes |
|---|---|---|---|
| **Recipe** | — (document) | ✅ 2,231,142 instances | the top-level entity |
| **Ingredient** | INGREDIENT | ✅ 87,247 distinct | canonical ingredient names |
| **IngredientState** | STATE | ✅ | realized via IngredientSpecification (below) |
| **CookingProcess** | PROCESS | ✅ 85 canonical | categorized into 9 technique families |
| **CookingStep** | — (document) | ✅ 19,317,200 steps | one per instruction sentence |
| **Cuisine** | CUISINE | ⚠️ inferred | weak-labeled from ingredient/title signals (Week 6) |
| **Utensil** | UTENSIL | ✅ gazetteer | matched in instruction text (Week 6) |
| **FoodCategory** | — (derived) | ✅ derivable | grouping of ingredients (dairy, produce, …) |
| **IngredientSpecification** | — (reified) | ✅ | the critical reification: {ingredient, qty, unit, state} per recipe |
| **Nutrient** | — | ❌ **not in RecipeNLG** | **deferred** to Week 12 via USDA FoodData Central linking |
| **DietaryAttribute** | — (inferred) | ⚠️ inferred | vegan/vegetarian/gluten-free derivable from ingredient rules (Week 11 reasoning) |

### Decisions on the "only if data supports" classes

- **Nutrient — NOT included in v0.** RecipeNLG has no nutrition fields (its
  columns are `id, title, ingredients, instructions, link, source, ner`).
  Fabricating nutrient values would be guessing. Nutrient is reintroduced in
  **Week 12** by linking the top ingredients to USDA FoodData Central, where
  the values are real and sourced.
- **DietaryAttribute — included as an *inferred* class.** We never see a
  "vegan" label in the data, but it is derivable by ontology reasoning over
  ingredients (a recipe with no `AnimalProduct` ingredient ⇒ `VeganRecipe`).
  This is exactly the database-vs-ontology distinction the project wants to
  demonstrate (Week 11), so the class is defined now but populated by the
  reasoner, not by annotation.

### IngredientSpecification — the key modeling decision

Quantities/units/states are **per-recipe**, not intrinsic to an ingredient
(one recipe uses "2 tbsp chopped onion", another "1 whole onion"). So we do
**not** attach qty/unit/state to `Ingredient`. Instead each recipe reifies an
`IngredientSpecification`:

```
IngredientSpecification_<recipe>_<i>
    hasIngredient  -> Ingredient:Onion
    hasQuantity    -> "2"
    hasUnit        -> Unit:tablespoon
    hasState       -> IngredientState:chopped
```

This is directly supported by the Week-3 `ingredients_parsed` field
(`{name, qty, unit, state}` per ingredient line).

---

## 3. Object properties (drafted for Week 11)

| Property | Domain → Range | In data? | Evidence |
|---|---|---|---|
| **hasIngredient** | Recipe → IngredientSpecification | ✅ | every recipe has `ingredients_parsed` |
| **hasStep** | Recipe → CookingStep | ✅ | 19.3M steps across the corpus |
| **nextStep** | CookingStep → CookingStep | ✅ | step order is preserved in `instructions` |
| **usesProcess** | CookingStep → CookingProcess | ✅ | `instruction_meta.actions` per step |
| **usesUtensil** | CookingStep → Utensil | ⚠️ extracted | matched from instruction text (Week 6) |
| **belongsToCuisine** | Recipe → Cuisine | ⚠️ inferred | weak cuisine labels (Week 6) |
| **hasState** | IngredientSpecification → IngredientState | ✅ | `ingredients_parsed[].state` |
| **hasQuantity** | IngredientSpecification → Quantity (literal) | ✅ | `ingredients_parsed[].qty` |
| **hasUnit** | IngredientSpecification → Unit | ✅ | `ingredients_parsed[].unit` (121 canonical units) |
| **transformsTo** | (Ingredient, State) → (Ingredient, State) | ⚠️ extracted | state-transition DAG, Week 11 |
| **hasDietaryAttribute** | Recipe → DietaryAttribute | ⚠️ inferred | reasoner-derived, Week 11 |

Datatype properties: `hasQuantityValue` (xsd:string/decimal), `hasTemperature`
(762,277 recipes), `hasDuration` (1,657,293 recipes) — all from
`instruction_meta`.

---

## 4. CookingProcess technique families (from Week 3)

The 85 processes are already categorized into 9 technique families, which the
ontology uses as `CookingProcess` subclasses:

`dry_heat, moist_heat, fat_cooking, cutting, mixing, preparation,
heat_control, finishing, texture`

Example: `bake, roast, grill, sear, broil, toast, brown` ∈ `dry_heat`.

---

## 5. Coverage evidence (full corpus, exact)

| Signal | Count | Share |
|---|---|---|
| Recipes | 2,231,142 | 100% |
| Instruction steps | 19,317,200 | — |
| Distinct ingredient names | 87,247 | — |
| Ingredient occurrences | 18,214,504 | — |
| Process-verb occurrences | 18,414,660 | — |
| Recipes with ≥1 temperature | 762,277 | 34.2% |
| Recipes with ≥1 time | 1,657,293 | 74.3% |
| Recipes with ≥1 in-step quantity | 651,324 | 29.2% |

These coverage numbers justify every class/property above and tell Week 6
annotation where labels are dense (INGREDIENT, PROCESS) vs sparse (CUISINE,
UTENSIL — which lean on gazetteers rather than frequency).

---

## 6. Freeze statement

The entity type schema in §1 is **frozen**. Any later need for a new label is
deferred to a future ontology version (v1+) and must not alter the v0 label
set that Week 6 and Week 9 consume. Competency questions that this schema must
answer are in `ontology/competency_questions.md`.
