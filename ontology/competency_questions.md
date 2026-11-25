# FoodoBERT Ontology — Competency Questions

**Week 5 deliverable.** Competency questions (CQs) are the *requirements* for
the ontology and knowledge graph: the ontology (Week 11) and KG (Week 12) are
"done" when they can answer these. Each CQ is tagged with the classes and
properties from `concept_inventory_v0.md` that it exercises, so the schema
freeze is testable.

Legend — classes: `Recipe, Ingredient, IngredientSpecification,
IngredientState, CookingProcess, CookingStep, Cuisine, Utensil, FoodCategory,
DietaryAttribute, Nutrient`. Properties: `hasIngredient, hasStep, nextStep,
usesProcess, usesUtensil, belongsToCuisine, hasState, hasQuantity, hasUnit,
transformsTo, hasDietaryAttribute`.

---

## A. Ingredient questions

1. **Which recipes contain `<ingredient>`?**
   — `Recipe, Ingredient, hasIngredient`
2. **What are the most common ingredients across the corpus?**
   — `Ingredient, hasIngredient` (aggregate)
3. **What ingredients co-occur most often with `<ingredient>`?**
   — `Recipe, Ingredient, hasIngredient`
4. **In what quantity and unit is `<ingredient>` used in recipe `<r>`?**
   — `IngredientSpecification, hasIngredient, hasQuantity, hasUnit`
5. **Which recipes use `<ingredient>` in a `<state>` form (e.g. chopped onion)?**
   — `IngredientSpecification, hasIngredient, hasState, IngredientState`
6. **What food category does `<ingredient>` belong to?**
   — `Ingredient, FoodCategory`
7. **How many distinct ingredients does recipe `<r>` have?**
   — `Recipe, hasIngredient, IngredientSpecification`

## B. Process / technique questions

8. **What cooking processes are used in recipe `<r>`?**
   — `CookingStep, usesProcess, CookingProcess`
9. **Which recipes use `<process>` (e.g. sauté)?**
   — `Recipe, hasStep, CookingStep, usesProcess`
10. **What technique family does `<process>` belong to (dry_heat, moist_heat, …)?**
    — `CookingProcess` (subclass)
11. **Which processes most commonly follow `<process>` in a recipe?**
    — `CookingStep, nextStep, usesProcess`
12. **What is the ordered sequence of steps in recipe `<r>`?**
    — `Recipe, hasStep, CookingStep, nextStep`
13. **Which recipes both `<process1>` and `<process2>` (e.g. marinate then grill)?**
    — `Recipe, hasStep, usesProcess`
14. **At what temperature / for how long is recipe `<r>` cooked?**
    — `CookingStep, hasTemperature, hasDuration`

## C. Utensil questions

15. **Which utensils are used in recipe `<r>`?**
    — `CookingStep, usesUtensil, Utensil`
16. **Which recipes require a `<utensil>` (e.g. blender)?**
    — `Recipe, hasStep, usesUtensil`
17. **Can recipe `<r>` be made with only `<utensil-set>`?**
    — `Recipe, usesUtensil, Utensil`

## D. Cuisine questions

18. **What cuisine does recipe `<r>` belong to?**
    — `Recipe, belongsToCuisine, Cuisine`
19. **What are the signature ingredients of `<cuisine>`?**
    — `Cuisine, Recipe, hasIngredient`
20. **Which cuisines use `<ingredient>` most?**
    — `Cuisine, belongsToCuisine, hasIngredient`
21. **How do `<cuisine1>` and `<cuisine2>` differ in common processes?**
    — `Cuisine, usesProcess` (aggregate)

## E. State-transition / procedural questions

22. **What state change does `<ingredient>` undergo in recipe `<r>`?**
    — `Ingredient, IngredientState, transformsTo`
23. **Which recipes caramelize onions (raw → caramelized)?**
    — `transformsTo, Ingredient, IngredientState, CookingProcess`
24. **What is the intermediate product after step `<n>` of recipe `<r>`?**
    — `CookingStep, nextStep, transformsTo`
25. **Which processes cause a `<state>` outcome (e.g. what makes things crispy)?**
    — `CookingProcess, transformsTo, IngredientState`

## F. Dietary / substitution questions (reasoning)

26. **Is recipe `<r>` vegan / vegetarian / gluten-free?**
    — `Recipe, hasIngredient, DietaryAttribute, hasDietaryAttribute` (reasoner)
27. **Which recipes are vegan?** (inferred, no animal-product ingredient)
    — `Recipe, hasDietaryAttribute, DietaryAttribute` (reasoner)
28. **What can substitute for `<ingredient>` in recipe `<r>` keeping it vegan?**
    — `Ingredient, FoodCategory, DietaryAttribute, hasIngredient`
29. **What is a plausible substitute for `<ingredient>` of the same food category?**
    — `Ingredient, FoodCategory` (+ embedding neighbors, Week 13)
30. **Which recipes become vegan by swapping exactly one ingredient?**
    — `Recipe, hasIngredient, Ingredient, DietaryAttribute` (reasoner)

## G. Nutrient questions (Week 12, USDA-linked)

31. **What is the approximate calorie / macro profile of `<ingredient>`?**
    — `Ingredient, Nutrient` (USDA linking, Week 12)
32. **Which recipes are high in `<nutrient>` based on their ingredients?**
    — `Recipe, hasIngredient, Ingredient, Nutrient`

## H. Cross-cutting / retrieval questions

33. **Find recipes similar to `<r>` by ingredients and technique.**
    — `Recipe, hasIngredient, usesProcess` (+ embeddings, Week 13)
34. **Find quick recipes (≤ `<t>` minutes) using `<ingredient>`.**
    — `Recipe, hasIngredient, CookingStep, hasDuration`
35. **Which recipes use `<ingredient>` but never `<process>` (e.g. raw).**
    — `Recipe, hasIngredient, hasStep, usesProcess` (negation)
36. **What recipes can I make from this pantry (ingredient set)?**
    — `Recipe, hasIngredient, Ingredient`
37. **Which recipes share ≥ `k` ingredients with recipe `<r>`?**
    — `Recipe, hasIngredient, Ingredient` (overlap)

---

## Coverage check

Of the 37 CQs:

- **Answerable from frozen-schema structured data (Weeks 11–12):** A1–7, B8–14,
  C15–17, D18–21, E22–25, H33–37.
- **Require reasoning (Week 11 OWL/SHACL):** F26–30.
- **Require external linking (Week 12 USDA):** G31–32.

No CQ requires an entity type outside the frozen v0 label set, confirming the
schema freeze is sufficient for the ontology/KG requirements.
