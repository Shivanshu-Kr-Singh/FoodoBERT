# Culinary NER — Annotation Guidelines

**Project:** FoodoBERT · **Week 6** · **Task:** span annotation of cooking instruction sentences.

These guidelines govern the **gold** test set (hand-annotated) and document how
the **silver** set was weakly labeled. The label set is **frozen** (Week 5) and
must not change: `INGREDIENT, PROCESS, STATE, UTENSIL, CUISINE`, encoded as
BIO2 (`B-<LABEL>`, `I-<LABEL>`, `O`).

---

## 1. What you are annotating

Each item is **one instruction sentence** from a recipe (e.g. *"Add the finely
chopped onion to the hot skillet and sauté until golden."*). You assign a label
to every entity span. Everything not an entity is `O` (outside).

You will see a **pre-filled** prediction from the weak-supervision system. Your
job is to **correct** it: add missed spans, remove wrong ones, fix boundaries
and labels. Do not trust the pre-fill — it is a starting point, not an answer.

---

## 2. The five entity types

### INGREDIENT — a food item
Tag the food noun phrase, not its quantity/unit.
- ✅ *"2 cups of **flour**"* → `flour` = INGREDIENT (not "2 cups of")
- ✅ *"**brown sugar**", "**boneless chicken breast**"* → full head noun phrase
- ✅ Multi-word ingredients are a single span: `B-INGREDIENT I-INGREDIENT`
- ❌ Do not tag "oil" in "oil the pan" (there it is a verb → PROCESS-ish; tag `O` if not a food being added)

### PROCESS — a cooking action verb
Tag the cooking verb in its active/imperative sense.
- ✅ *"**Sauté** the onion", "**Bake** for 20 minutes", "**Stir** well"*
- ✅ Only the verb token(s): "stir-fry" is one span
- ❌ A verb used as an adjective describing an ingredient's state is STATE, not PROCESS (see below)

### STATE — ingredient preparation / modifier
Tag preparation adjectives and manner adverbs that describe how an ingredient is prepared.
- ✅ *"**finely chopped** onion"* → `finely chopped` = STATE, `onion` = INGREDIENT
- ✅ *"**melted** butter", "**softened** cream cheese", "**fresh** basil"*
- Rule of thumb: if the word is a past participle/adjective attached to an
  ingredient ("chopped", "diced", "minced", "grated", "melted"), it is STATE —
  **even though the same lemma can be a verb elsewhere**.

### UTENSIL — equipment / cookware
Tag cooking tools and vessels.
- ✅ *"the **skillet**", "a large **bowl**", "**baking sheet**", "**food processor**"*
- Multi-word utensils are one span: `baking sheet`, `slow cooker`.

### CUISINE — a regional cuisine
Rarely appears in instruction text; tag only an explicit cuisine word.
- ✅ *"an **Italian** sauce", "**Thai** curry paste"*
- Note: cuisine is primarily a **recipe-level weak label** (derived from
  ingredient signatures), not usually a span. Only tag an explicit mention.

---

## 3. Span boundary rules (BIO2)

- A span's **first** token is `B-<LABEL>`, subsequent tokens `I-<LABEL>`.
- Tag the **maximal** head phrase for INGREDIENT ("all-purpose flour", not just
  "flour") but exclude quantity/unit words ("2 cups", "a pinch of").
- Include internal hyphens/apostrophes in a single token ("stir-fry", "chef's").
- Do **not** change the tokenization. Each item ships with a fixed token list;
  correct the **tag per token**. If a token is wrong, flag it in a comment, do
  not re-split.
- Punctuation tokens are almost always `O`.
- When unsure between two labels, prefer: INGREDIENT > PROCESS > STATE >
  UTENSIL > CUISINE (same priority the label model uses), but use judgment —
  the gold set is the arbiter.

---

## 4. Edge cases

| Case | Decision |
|---|---|
| "salt and pepper to taste" | `salt` = INGREDIENT, `pepper` = INGREDIENT, "to taste" = O |
| "oil" as in "oil the pan" | not an INGREDIENT (it's an action); tag O unless clearly a food added |
| "water" | INGREDIENT when added as an ingredient; O when incidental ("water bath") — use judgment |
| "chopped" alone (no ingredient) | STATE |
| "heat" (noun) vs "heat" (verb) | PROCESS when a cooking action ("heat the oil"); O when a noun ("medium heat") |
| brand names ("Crisco", "Pillsbury") | INGREDIENT if it names the food used |
| "1 (14 oz) can tomatoes" | `tomatoes` = INGREDIENT; "can"/"14 oz" = O (unit/qty) |

---

## 5. Workflow

1. **Format.** Two inputs are provided per sentence:
   - A **Label Studio** task file (`gold_tasks.labelstudio.json`) with the
     pre-fill as "predictions" — import it into Label Studio for span editing.
   - A **CSV** (`gold_todo.csv`) with columns `tokens` and `prefilled_tags`;
     fill the `corrected_tags` column with your final space-separated BIO2 tags
     (same length as `tokens`).
2. **Two annotators** independently label the **overlap subset**
   (`overlap_annotatorA.csv`, `overlap_annotatorB.csv`) — at least 100
   sentences — so we can compute **Cohen's κ** inter-annotator agreement.
3. **Agreement.** After both overlap files are filled, run:
   ```python
   from src.extraction.agreement import token_level_agreement
   token_level_agreement("annotations/culinary_ner/gold/overlap_annotatorA.csv",
                         "annotations/culinary_ner/gold/overlap_annotatorB.csv")
   ```
   Aim for κ ≥ 0.6 (substantial). If lower, reconcile disagreements and refine
   these guidelines before finishing the full gold set.
4. **The gold set is the credibility anchor** — every Week-10+ evaluation number
   is measured against it. Annotate carefully.

---

## 6. Weak labels disclaimer

The silver set and the weak cuisine labels are produced automatically and are
**not ground truth**. Always describe them as "weakly labeled" in any report.
Only the hand-annotated gold set is treated as ground truth.

---

## 7. Optional external gazetteers (recall boosters)

The pipeline runs without these; they only add ingredient recall. To enable,
place files under `annotations/external/` and re-run with external gazetteers on.

- **FoodOn** (food ontology, CC-BY): download the OWL/CSV from
  https://foodon.org or OBO Foundry, export food labels to
  `annotations/external/foodon_labels.txt` (one label per line) or
  `annotations/external/foodon.csv` (a `label` column).
- **USDA FoodData Central** (public domain): download the "Foundation Foods" or
  "SR Legacy" CSV from https://fdc.nal.usda.gov/download-datasets.html and place
  the `food.csv` as `annotations/external/usda_food.csv` (needs a `description`
  column).

Absent these files, `src/extraction/gazetteers.py` skips them with a warning —
the internal NER-derived gazetteer (87K ingredient names from RecipeNLG) is the
default and is already strong.

---

## 8. v1.1 clarifications (gold test set v1, 2026-10-28)

These rules were added while the 1,000-sentence gold test set
(`gold/gold_test_v1.jsonl`) was annotated. They refine sections 2-4 and win
where they are more specific. They are copied from `gold/work/DECISIONS.md`;
each logged rule names the batch and gold_id where it was first met (gold_id
values refer to `gold_test_v1.jsonl`).

Workflow note for v1: the gold set was annotated blind and from scratch by an
LLM annotator (Claude Opus 5.5). The weak-supervision pre-fill described in
sections 1 and 5 was not shown during annotation; it was used afterwards only
to measure silver-label quality. The 150-sentence overlap (gold_id 0-149) was
annotated twice in independent passes. See `reports/gold_ner_annotation.md`.

Rule ids: G = general, I = INGREDIENT, P = PROCESS, S = STATE, U = UTENSIL,
C = CUISINE.

### G — General

- **G1** Tokenization is fixed; one tag per token; spans cover whole tokens.
  Words split by the tokenizer (non-ASCII: `Saut é`, `jalape ñ o`, `pur é e`)
  get one span across all their pieces (`Saut é` = B-PROCESS I-PROCESS).
- **G2** Numbers, fractions, times, temperatures, units, measures, degrees,
  `°`, `F`, `C` and punctuation are O. Size/dimension words and prefixes are O:
  `9x13`, `9-inch`, `2-quart`, `1-inch`, `large`, `medium`, `small`, `thick`,
  `bite-size`.
- **G3** A contiguous run of modifiers with the same label is one span
  (`finely chopped fresh` = one STATE span; `hot cooked` = one STATE span).
  Coordinated items are separate spans (`salt and pepper` = 2 INGREDIENT spans;
  `peeled and chopped` = 2 STATE spans; `and` = O).
- **G4** Label by function in context, not by surface form: `heat` verb =
  PROCESS / noun = O; `grill`, `microwave`, `whisk`, `broil` nouns = UTENSIL /
  verbs = PROCESS; `oil` noun = INGREDIENT / verb = see P5.
- **G5** Determiners, pronouns, prepositions, conjunctions, adverbs of degree or
  manner on verbs (`well`, `constantly`, `gently`, `thoroughly`, `together`,
  `occasionally`) are O.
- **G6** Sentences that are not instructions (yields, credits, nutrition, web
  boilerplate such as `MyRecipes is working with`) are annotated the same way;
  usually all O. `Makes 4 servings` = O (make = O).

### I — INGREDIENT

- **I1** Any specifically named food or edible product, including dishes and
  named intermediates (dough, batter, sauce, gravy, glaze, frosting, icing,
  crust, pie crust, filling, topping, stuffing, marinade, dressing, broth,
  stock, syrup, cake, cookies, bread, pie, soup, salad, casserole as food,
  meatballs, patties used as a food reference) and brand-name foods (Bisquick,
  Cool Whip, Velveeta, Crisco, PAM, Jell-O). Food-category nouns count: meat,
  poultry, fish, vegetables, veggies, fruit, cheese, nuts, spices, seasoning(s),
  herbs, greens, pasta, noodles.
- **I2** Tag the maximal head noun phrase including food-type / variety /
  compound modifiers: colour (`brown sugar`, `green onions`, `red bell
  pepper`), grade or variety (`all-purpose flour`, `whole wheat flour`, `extra
  virgin olive oil`, `sharp cheddar cheese`, `heavy cream`, `unsalted butter`,
  `low-fat`, `fat-free`, `lean`, `dry white wine`, `dry mustard`, `instant`,
  `quick-cooking oats`, `plain yogurt`, `light corn syrup`, `dark chocolate`,
  `sweet potatoes`, `hot sauce`, `sweetened` / `unsweetened`), butchery cuts
  (`boneless skinless chicken breasts` per guidelines §2), compound foods
  (`chicken broth`, `lemon juice`, `egg whites`, `cream of mushroom soup`,
  `cooking spray`, `baking soda`, `cake mix`, `pan drippings`, `pie crust`),
  brand words preceding the food (`Kraft Parmesan cheese`).
- **I3** Excluded from the span: quantities, units and containers or packaging
  used as units (`2 cups`, `1 can`, `package`, `envelope`, `jar of`, `stick`,
  `pinch`, `dash`, `slices of`, `cloves of`, `sprig of` = O); preparation /
  condition words (→ STATE, see S1); size words (`large eggs`: large = O);
  reference modifiers `remaining`, `reserved`, `prepared`, `leftover`,
  `additional`, `extra` (= O; but `extra virgin` is variety, I2).
- **I4** Generic or anaphoric references are O: `mixture`, `ingredients`, `dry
  ingredients`, `wet ingredients`, `remaining ingredients`, `contents`, `the
  rest`, `it`, `them`, `all`, `everything`, `liquid`, `cooking liquid`,
  `solids`, `food`, `dish` (as food). In `X mixture` with a food X (`egg
  mixture`, `flour mixture`, `cream cheese mixture`), X = INGREDIENT and
  `mixture` = O.
- **I5** `water` (and `ice`, `ice water`) = INGREDIENT whenever it is added to,
  cooked in, soaked in or rinsed over food (`add water`, `boiling water`,
  `rinse under cold water`). O in `water bath` and for hands/equipment.
- **I6** `salt and pepper to taste` → `salt`, `pepper` = INGREDIENT; `to
  taste` = O.
- **I7** Shape / portion nouns are O when they are the target of cutting or
  shaping (`cut into cubes`, `shape into balls`, `form into patties`, `into a
  loaf`) or a bare reference to portions (`pieces`, `slices`, `squares`,
  `bars`, `balls`, `rounds`, `strips`, `halves`, `layers`). Part nouns after a
  food word are inside the food span (`chicken pieces`, `apple slices`,
  `garlic cloves`, `basil leaves`, `potato cubes`).
- **I8** Purpose phrases are O (`for garnish`, `for serving`, `for dusting`),
  except gerunds of PROCESS verbs (`for frying` → frying = PROCESS, P7).
- **I9** Edible substances removed from food still count (`drain the fat`,
  `skim the grease`, `pan juices`, `discard the bay leaf` → INGREDIENT).
  Inedible parts that are discarded are O (`bones`, `pits`, `stems`, `cores`,
  `shells`, `husks`, `seeds` of a pepper, `skins` being removed, `membranes`).
  Doneness phrases are O (`until juices run clear`). `foam`, `scum` = O.
- **I10** Lexicalized participle products/dishes are one INGREDIENT span (the
  participle is not STATE): `ground beef/pork/turkey/chicken/lamb/veal/meat/
  sausage/chuck/round` (meat products; other `ground X` → `ground` = STATE),
  `evaporated milk`, `condensed milk`, `condensed ... soup`, `whipped cream`,
  `whipped topping`, `mashed potatoes`, `refried beans`, `baked beans`, `hash
  browns`, `corned beef`, `rolled oats`, `crushed red pepper` (flakes),
  `seasoned salt`, `seasoned bread crumbs`, `prepared mustard`, `prepared
  horseradish`, `fried rice`, `French fried onions`. Everything else with a
  preparation participle is STATE + INGREDIENT (`crushed tomatoes`, `shredded
  coconut`, `smoked sausage`, `roasted red peppers`, `dried cranberries`).

### P — PROCESS

- **P1** A verb (any inflection: imperative, finite, infinitive, gerund such as
  `while stirring` / `stirring constantly`) naming a cooking or food-preparation
  technique:
  - heating/cooling: heat, preheat, cook, bake, boil (verb), simmer, fry,
    deep-fry, stir-fry, saute, brown (verb), sear, toast, roast, broil, grill,
    barbecue, microwave (verb), steam, poach, braise, stew, scald, blanch,
    melt, warm, reheat, cool, chill, refrigerate, freeze, thaw, defrost;
  - cutting: cut, chop, slice, dice, mince, cube, halve, quarter, peel, core,
    seed, pit, trim, grate, shred, crush, mash, puree, grind, zest, score,
    pierce, prick, devein, debone;
  - mixing: mix, stir, combine, blend, whisk, beat, whip, fold, toss, cream
    (verb), knead, process / pulse (food processor), dissolve, emulsify;
  - applying/assembling: add, pour, spread, sprinkle, season, salt (verb), top,
    layer, drizzle, brush, coat, dip, dredge, bread (verb), dust, dot, spoon,
    ladle, pipe, garnish, decorate, glaze, frost, ice (verb), baste, stuff,
    fill (food with food), roll (food), roll out, roll up, shape, form, press /
    pack (food into a pan), flatten, drop (dough by spoonfuls), wrap (food in
    food);
  - separating/cleaning: drain, strain, sift, rinse, wash (food), skim,
    separate (eggs), squeeze, juice, pat dry, dry (food);
  - soaking/curing/rising: marinate, soak, steep, brine, cure, rise / proof
    (dough), thicken, reduce (a sauce), deglaze, caramelize.
- **P2** Logistics / positioning / timing / serving verbs are O: place, put,
  set, set aside, transfer, remove, return, move, arrange, lay, let, allow,
  stand, sit, rest, leave, keep, store, repeat, continue, serve, bring, turn,
  flip, invert, cover, uncover, wrap (in foil/plastic), insert, test, check,
  taste, adjust, divide, reserve, discard, measure, weigh, make, prepare, use,
  enjoy, begin, start, wait, watch, follow, proceed, yield.
- **P3** Noun uses are O (`medium heat`, `a boil`, `bring to a boil`, `a
  simmer`, `a rolling boil`, `the heat`).
- **P4** Heat-control verbs are O (`reduce heat`, `lower the heat`, `turn off
  the heat`, `increase heat`). `reduce the sauce by half` = PROCESS (P1).
- **P5** Pan-preparation verbs whose object is a utensil are O, following
  guidelines §4 ("oil the pan" → O): grease, oil, butter, flour, spray, line,
  coat, brush with a pan/dish/sheet/rack object (`Grease and flour a 9x13 pan`
  → only `pan` = UTENSIL). With a food object they are PROCESS (`brush the
  dough with egg`, `spray the chicken`).
- **P6** Particles and degree adverbs are O (`stir in`: in = O; `roll out`:
  out = O; `mix well`, `chop finely`). Technique names written as two tokens
  are one span: `pat dry`, `deep fry`, `pan fry`, `stir fry`.
- **P7** Gerunds of P1 verbs are PROCESS also in prepositional phrases (`for
  frying`, `before baking`, `after cooking`) unless part of a compound noun
  (`baking dish` = UTENSIL, `cooking spray` = INGREDIENT, `cooking time` = O,
  `cooking liquid` = O).
- **P8** Change-of-state verbs whose subject is the food inside an
  `until`/`when` clause are O as doneness targets (`until the cheese melts`,
  `until it thickens`, `until bubbles form`, `until it boils`).

### S — STATE

- **S1** Preparation or condition modifiers of food, attributive or appositive
  (`1 can corn, drained`): chopped, diced, minced, sliced, grated, shredded,
  ground (except I10 meats), crushed, mashed, melted, softened, beaten,
  whipped (except I10), sifted, packed, drained, rinsed, peeled, deveined,
  seeded, cored, pitted, halved, quartered, cubed, cooked, uncooked, raw,
  toasted, roasted, fried, boiled, hard-boiled, thawed, frozen, fresh, dried,
  ripe, canned, smoked, salted (`salted water`; `salted butter` is variety,
  I2), room temperature, cold, chilled, warm, hot, lukewarm, boiling and
  simmering (`boiling water`), whole (= uncut, `whole chicken`; `whole milk`
  and `whole wheat` are variety, I2), dissolved. Manner adverbs inside the
  modifier belong to the span: `finely chopped`, `thinly sliced`, `lightly
  beaten`, `firmly packed`, `freshly ground`, `well drained`.
- **S2** Predicative uses (`until X`, `when X`, `X is`) are STATE only for the
  phase-change prep states melted, softened, thawed, dissolved (`until
  melted`, `until butter is softened`).
- **S3** All other predicative doneness / texture / colour / temperature
  targets are O: golden, golden brown, browned, brown, tender, fork-tender,
  crisp, crisp-tender, crispy, smooth, creamy, fluffy, light, thick, thickened,
  bubbly, done, cooked, cooked through, heated through, set, firm, wilted,
  translucent, opaque, caramelized, combined, blended, mixed, incorporated,
  doubled, no longer pink, hot, warm, cold, chilled, crumbly; texture
  comparisons (`resembles coarse crumbs` → crumbs = O). Serving temperatures
  (`serve warm`, `serve chilled`) are O.
- **S4** Modifiers of non-food things are O: `hot oven`, `warm place`, `large
  bowl`, `greased`, `ungreased`, `floured`, `lined`, `prepared`, `buttered`,
  `clean`, `dry` (pan).

### U — UTENSIL

- **U1** Cookware, appliances, tools, vessels, cooking surfaces and kitchen
  supplies: pan, skillet, saucepan, pot, stockpot, Dutch oven, wok, bowl,
  baking dish, casserole (dish), pie plate, baking sheet, cookie sheet, muffin
  tin / cups / liners, loaf pan, springform pan, oven, microwave, broiler,
  grill, stove, stovetop, burner, refrigerator, fridge, freezer, slow cooker,
  crock pot, blender, food processor, mixer, beaters, whisk, spoon (wooden,
  slotted), spatula, fork, knife, ladle, tongs, colander, sieve, strainer,
  cutting board, board, work surface, surface, counter, rack, wire rack,
  foil, aluminum foil, wax(ed) paper, parchment paper, plastic wrap, paper
  towel(s), toothpick, skewer(s), jar (as a vessel), container, plastic bag,
  lid, plate, platter, serving dish, cup (vessel: custard cups), glass,
  ramekins, mold, thermometer, rolling pin, pastry bag, cookie cutter, tray.
- **U2** Include type/material modifiers in the span (baking, mixing,
  roasting, nonstick, cast-iron, glass, wooden, slotted, electric, wire,
  springform, Bundt, loaf, tube, muffin, double (boiler), heavy-duty, airtight,
  resealable, zip-top, plastic, aluminum, waxed, parchment, microwave-safe,
  ovenproof, heatproof, serving, broiler, jelly roll). Exclude size/dimension
  (G2) and weight/shape adjectives (`heavy`, `deep`, `shallow`) and conditions
  (S4).
- **U3** Heat settings and temperatures are O (`medium heat`, `high`, `low`,
  `350 degrees`). Heat sources that are not equipment are O (`heat`, `flame`,
  `fire`, `coals`). Oven positions are O (`center`, `middle`, `top`) except
  the utensil noun (`oven rack` = UTENSIL).
- **U4** Containers used as quantity units (`1 can`, `a package of`, `a jar
  of`) and product packaging (`remove from package`, `the can`, `box`,
  `carton`, `bottle`, `envelope`) are O.
- **U5** `tablespoon`, `teaspoon`, `spoonfuls`, `cup` as measures are O (G2).

### C — CUISINE

- **C1** An explicit cuisine / nationality word that makes a cuisine claim is
  CUISINE (`Italian sauce` → Italian = CUISINE, sauce = INGREDIENT;
  `Mexican-style`, `Asian flavors`, `Chinese restaurant` → the nationality word).
- **C2** Lexicalized names where the nationality word is part of a product,
  dish or utensil name stay one span of the head type, no CUISINE: Dutch oven
  (UTENSIL); Swiss cheese, Swiss chard, French fries, French bread, French
  toast, French onion soup, English muffin, Italian seasoning, Italian
  dressing, Italian sausage, Italian bread, Greek yogurt, Spanish onion,
  Mexican cheese blend, Cajun seasoning, Creole seasoning, German chocolate,
  Dijon mustard (INGREDIENT).

### Log of rules added during annotation

(Each entry: rule id, date, batch where first met, examples, and whether earlier
batches had to be revised.)

- **P9** (a_00, gold 18) `cover` = O for lids, foil, plastic wrap or bare
  `cover` (P2), but `cover with <food>` (= top / coat with a food) = PROCESS:
  `cover with milk chocolate pieces` → cover = PROCESS. No earlier batches.
- **P10** (a_00, gold 18) After `let` / `allow (to)` the change verb is PROCESS
  like `let cool`, `let rise`: `allow to melt` → melt = PROCESS. P8 (O) applies
  only inside `until` / `when` / `as` clauses with the food as subject
  (`stir as mixture thickens` → thickens = O, gold 33).
- **P11** (a_00, gold 30) `salt`, `pepper` used as imperative verbs (`Salt and
  pepper chicken.`) = PROCESS; as nouns = INGREDIENT.
- **S5** (a_00, gold 27) STATE modifiers of generic food references keep STATE
  even though the head is O: `creamed mixture` → creamed = STATE, mixture = O.
- **S6** (a_00, gold 22, 25) Participles describing a utensil are O like S4:
  `surface lightly dusted with flour`, `pie plate ... sprayed with` → O.
- **I4b** (a_01, gold 53) I4 also covers `X ingredients`: `filling
  ingredients` → filling = INGREDIENT, ingredients = O (same for `cake
  ingredients`, `sauce ingredients`, `topping ingredients`).
- **P1b** (a_01, gold 63) `break (up)` food into pieces (florets, chunks) is a
  cutting-type technique = PROCESS (`up` = O, P6). `break` an egg = PROCESS too.
- **P12** (a_01, gold 86) Technique verbs acting on a non-food object are O:
  `peel off paper cups`, `remove paper` (the paper/cups themselves = UTENSIL).
- **I7b** (a_01, gold 50) `to form (coarse) crumbs` is a texture/shape target:
  form = O, crumbs = O. `crumbs` / `bread crumbs` used as a food elsewhere =
  INGREDIENT.
- **P1c** (a_02, gold 126) `tear` food (into pieces) = PROCESS, like `break`
  (P1b). No earlier batches affected.
- **P13** (a_02, gold 117) `roll` with a food object = PROCESS also when the
  food is rolled in plastic wrap or foil (`roll tightly in Saran Wrap`); the
  verb `wrap` (in foil/plastic) stays O (P2). `Form into rolls` → form =
  PROCESS (P1 shape/form), rolls = O (I7).
- **P14** (a_03, gold 151) `rub (in)` fat into flour, or seasoning onto food =
  PROCESS.
- **P15** (a_03, gold 195) `pat` food into a pan (= press) = PROCESS
  (`Pat half of mixture in a greased pan`); `pat dry` is one span (P6).
- **P16** (a_03, gold 180) over-/under- compounds of P1 verbs (`overbake`,
  `overcook`, `overmix`, `overbeat`) = PROCESS, also in negated instructions
  (`Do not overbake`).
- **P2b** (a_02, a_03) More logistics verbs = O (P2): `lift (out)` (gold 101),
  `save` = reserve (gold 121), `stop` (gold 163), `scrape down the sides of`
  a container (gold 163, P12).
- **S7** (a_02, gold 119) `buttered` / `unbuttered` / `greased` describing a
  food (bread, a tortilla side) = STATE; describing a utensil or hands = O
  (S4; `Have fingers greased`, gold 56).
- **S8** (a_03, gold 150) `dry` as the unprepared condition of a mix (`dry
  Jell-O`, `dry pudding mix`) = STATE; inside variety names (`dry mustard`,
  `dry white wine`, `nonfat dry milk`) it is part of the INGREDIENT (I2); `dry
  ingredients` = O (I4); predicative `until dry` = O (S3).
- **S9** (a_02, a_03) More predicative targets = O (S3): `transparent` (gold
  111), `until cooled` (gold 168), `cool to lukewarm` (gold 190), `until dry`
  (gold 129), storage conditions (`Keep dough refrigerated`, gold 154).
  `covered` / `uncovered` describing a pan or dish (`Bake, uncovered`, `in
  covered container`) = O (S4; gold 77, 128, 158, 167).
- **U6** (a_02, gold 145) Parts / locations of a utensil are O (`edge`,
  `sides`, `bottom`, `center`, the `cone` / tube of a tube pan); only the
  utensil noun is UTENSIL (`scrape down sides of blender` → blender, gold
  163; `bottom of baking dish`, gold 87). `lid` is a separate object =
  UTENSIL (U1).
- **U7** (a_02 gold 115, a_03 gold 196) Oven / roasting bags and bags used to
  shake or coat food = UTENSIL, also as a noun modifier (`as bag instructions
  indicate` → bag = UTENSIL). Product packaging bags = O (U4).
- **U8** (a_02, gold 101, 117; a_03, gold 193) Brand-name kitchen supplies =
  UTENSIL (`Saran Wrap`, `Reynolds Wrap`, `Ziploc bag`); `pancake turner` =
  UTENSIL; sealing/type modifiers belong to the span (`seal proof lid`, U2).
- **I11** (a_02, a_03) Named foods confirmed: `pastry shell` / `pie shell`
  (gold 104, 152), chocolate `morsels` (gold 153), `oleo` (gold 123), `liquid
  smoke` (gold 134), `juice` drained from a canned food (gold 194), `m.s.g.`
  (gold 188), `pan drippings` (gold 121).
- **I12** (a_03, gold 160, 181) A specific food that is the subject of a
  doneness clause stays INGREDIENT (`until cheese is bubbly`, `until fish
  flakes easily with fork`, `until noodles are tender` gold 20); only the
  predicate is O (S3, P8). Exception: the fixed idiom `until juices run clear`
  (I9).
- **G1b** (a_03, gold 188) An abbreviation split into pieces by the tokenizer
  (`m . s . g .`) is one span including its trailing period.
- **P8b** (a_04 gold 233, 237; a_05 gold 275, 287) P8 covers change-of-state
  result verbs only (melts, thickens, boils, sets, bubbles, burns, forms). A
  technique verb describing the ongoing cooking in an `as` / `while` clause is
  PROCESS even with the food as subject (`As the chicken roasts` → roasts =
  PROCESS). Result verbs stay O also outside `until` clauses (`if the sugar
  ... starts to burn`, `until a dough forms`, `will just begin to bubble`).
  Earlier batches checked: no change.
- **P10b** (a_04 gold 207, 231; a_05 gold 262) Purpose infinitives follow P10:
  the verb is PROCESS when it is a P1 technique (`place on paper towels to
  dry`, `Remove to a countertop to cool`, `Stir to mix` gold 172, `to thicken`
  gold 185); result verbs that are not techniques are O (`put in the fridge to
  firm up`, `to set`, `to harden`). Earlier batches consistent.
- **P2c** (a_04, a_05) More O verbs (P2): `circle(d) around` = arrange (gold
  278), `Select` an appliance function (gold 213), `Get ready` (gold 261),
  `reduce the cooking time` (gold 297; P4 covers only reducing a liquid),
  `use` (gold 287, 297).
- **I4c** (a_04 gold 212; a_05 gold 287) `mix` as a noun meaning a mixture made
  in the recipe is O like `mixture` (I4), with the food word = INGREDIENT
  (`Yeast mix` → Yeast; `Flour mix` → Flour; `combined rice and vegetable mix`
  → rice, vegetable). Packaged mixes stay one INGREDIENT span (I2: `cake mix`,
  `pudding mix`, `margarita mix`, `pie mix` as directed, gold 82).
- **I5b** (a_05, gold 288) Water used only as a heating medium under or around
  a vessel (double boiler: `Put over a saucepan of simmering water`; water
  bath) = O, and its modifiers are O (S4). Water that food is cooked in stays
  INGREDIENT (I5: `a large pot of lightly salted water`, gold 218).
- **I9b** (a_04 gold 223, 233; a_05 gold 278) Parts or surfaces of an
  already-named food used as locations are O: `paint the skin`, `cut side
  down` (`cut` = O here), `centre` / `center`, `the outside of the salmon`,
  `the top`. Food parts named as foods stay INGREDIENT (`egg whites`,
  `asparagus spears`, `squash halves`; I7).
- **I13** (a_04, gold 210) `bottom crust` / `top crust` (pie components) = one
  INGREDIENT span; `pie crust dough` = one span (gold 211).
- **I14** (a_04, gold 243) A preparation participle that modifies a non-head
  noun inside a compound dish / sub-recipe name stays inside the INGREDIENT
  span (`Toasted Pecan Vinaigrette`: the vinaigrette is not toasted). A
  participle modifying the head food is STATE (`Sun Dried Tomatoes` → `Sun
  Dried` = STATE, `Tomatoes` = INGREDIENT, gold 246; I10).
- **S2b** (a_05, gold 259, 290) S2 is applied by surface form: predicative
  `softened` = STATE also for vegetables (`cook ... until softened`); the
  adjective `soft` stays O (S3, `saute until soft`, gold 263). Earlier
  batches: no predicative `softened`.
- **S9b** (a_04, gold 223) Doneness tests built on technique participles are O
  (`until easily pierced with a knife` → pierced = O; knife = UTENSIL, I12).
- **S10** (a_04 gold 237; a_05 gold 273, 294) Post-nominal participles
  describing a food are STATE (extends the S1 appositive case): `nut meats
  broken`, `dates cut in pieces`, `a pinch of flour sprinkled into the oil`,
  `cake (cooled or uncooled)`. Post-nominal participles about utensils are O
  (`thermometer inserted into the center`, gold 216; S6).
- **S11** (a_04 gold 212; a_05 gold 294) Attributive `combined` describing a
  food = STATE like `creamed` (S5); predicative `until combined` = O (S3).
  Attributive temperature words on generic food references are STATE (`pour
  hot mixture`; S1, S5).
- **U9** (a_04, a_05) Appliance settings / functions are O (`Saute function`,
  `high power`, `medium speed`). Brand-name appliances = UTENSIL (`Instant
  Pot`, gold 213). Feature / type / material modifiers belong to the span
  (`multi-functional electric pressure cooker`, `heavy duty mixer`,
  `instant-read thermometer`, `airtight container`, `salad bowl`, `serving
  knife`, `glass bowl`, `clay pot`); size and shape words stay O (`long`,
  `shallow`, `large`). A food word naming the type of a utensil is inside the
  UTENSIL span (`gelatin mold pan`, gold 227). A bag used to hold food for
  crushing or shaking is UTENSIL (`large paper bag`, gold 206; U7).
  `countertop` = UTENSIL like `counter` (gold 262).
- **G3b** (a_04, gold 249) Elliptical coordination: each conjunct gets its own
  span of the shared head's type (`cut snow and sugar snap peas` → `snow` =
  INGREDIENT, `sugar snap peas` = INGREDIENT).
- **G6b** (a_05, gold 277) Nutrition lines: nutrient names and diet-exchange
  categories are O (`fat`, `carb`, `pro`, `chol`, `low fat meat`, `veg`
  exchanges).
- **P17** (a_06, gold 332, 341) Dough / pastry handling techniques = PROCESS:
  `punch (down)` dough (`down` = O, P6), `crimp` / `flute` pastry edges
  (`edges` = O, I9b). Earlier batches: none.
- **S12** (a_06 gold 321, 329; a_07 gold 384) Depictive participles or prep
  adjectives giving the condition in which a food is used or served are STATE
  (extends S10): `use the burritos frozen`, `Serve unfrosted or dusted with
  icing sugar`, `serve hot, topped with extra thyme` (topped = STATE). Serving
  temperatures stay O (S3: `serve hot`, `serve warm`). Earlier batches: none.
- **S13** (a_07, gold 393) Approximators (`almost`, `nearly`, `about`) are
  outside STATE spans (`until almost melted` → melted = STATE). Preparation
  manner / degree adverbs stay inside (S1: `lightly salted`, `finely chopped`,
  `partially thawed`). Earlier batches: none.
- **U10** (a_06, a_07) More UTENSIL nouns (U1): `spray bottle` for oil (gold
  303), `kettle` (gold 309), `fondue pot` (gold 380; food word naming the type,
  U9), `kitchen towel` (gold 396), `paper toweling` (gold 121).
- **I15** (a_06, gold 340) Water mixed with a food is INGREDIENT even when the
  mixture is for a non-eating purpose (`mix 1 cup of water with 2 tablespoons
  rice vinegar` for dipping hands); the O case of I5 is water used directly on
  hands or equipment (`wet your hands with water`).
- **I2b** (a_06 gold 323; a_07 gold 352, 371) Salt grades are variety (I2):
  `fine sea salt`, `coarse salt`, `kosher salt` = one INGREDIENT span.
  Packaged blends are one span: `brown sugar blend`, `taco seasoning mix` (I4c).
- **I10b** (a_07, gold 386) `powdered sugar` (= icing / confectioners' sugar)
  and `powdered milk` are lexicalized products, one INGREDIENT span like
  `icing sugar`; other `powdered X` follow I10 (STATE + INGREDIENT).
- **I7c** (a_06, a_07) A bare food-part noun that names the edible food itself
  is INGREDIENT (`Tear the leaves` of salad greens, gold 382; `florets`,
  `yolks`, `whites`); bare portion / shape nouns stay O (I7: `pieces`,
  `rounds`, `slit`). Food + shape / portion noun is one span (`tortilla half`
  gold 307, `phyllo round` gold 396, `beef cubes` gold 354, `lime strips` gold
  368). A texture target built on a food noun is O (`for desired glaze
  consistency`, gold 386; I7b).
- **G6c** (a_06 gold 338; a_07 gold 389) Section headers naming a dish or
  component tag the food word (`FOR THE CAKE:` → CAKE = INGREDIENT); generic
  headers are O (`Preparation:`).
- **G7** (a_06 gold 315; a_07 gold 396) Obvious typos and truncations are
  labelled as the intended word (`St into butter mixture` → St = PROCESS;
  `kithen towel` = UTENSIL).
- **C3** (a_07, gold 361) Nationality words naming a language or a people are
  O (`The author quotes in Japanese`). Earlier batches: none.
- **I2c** (a_08, gold 403) Coordinated cut / variety modifiers separated by a
  comma stay in one INGREDIENT span, comma included (`boneless, skinless
  chicken breasts` = one span). Earlier batches: no such pattern.
- **I4d** (a_09, gold 470) `sides of` / `a side of` (side dishes as a serving
  term) = O like `dish` (I4); the named foods after it are tagged normally.
- **I7d** (a_08 gold 422, 423; a_09 gold 470, 490) A part / portion noun
  followed by `of` + food is O like `slices of` (I3): `a few cubes of ice`,
  `the segments of fruit` → ice, fruit = INGREDIENT. Food + part noun
  compounds stay one span (`watercress leaves` gold 432, `lime slices` gold
  470, `ice cream slice` gold 490; I7).
- **I7e** (a_09, gold 497) `form` / `forming` whose object is the resulting
  figure or texture is O (`Arrange on a cake board, forming a mummy`; like
  `to form crumbs`, I7b). `form X into` with a food object = PROCESS (P13).
- **I9c** (a_09, gold 477) A preparation participle on a part of a named food
  is STATE while the part noun is O (`Brush the grilled side with oil` →
  grilled = STATE; same as `unbuttered side of each tortilla`, S7). The
  orientation idiom `cut side down / up` stays O (I9b).
- **I14b** (a_08, gold 411) French post-nominal participles in dish names
  follow I14: `Noisettes Caramelisees` → Noisettes = INGREDIENT,
  Caramelisees = STATE (it modifies the head food).
- **P8c** (a_08, gold 418, 434, 436) Colour / integrity changes with the food
  as subject are result verbs, O (P8b): `prevent garlic from browning`, `can
  break easily`. Verbs describing what an ingredient does to the dish are O
  (`remaining salt helps flavor the salad`); the same verbs as instructions
  are PROCESS (`Brown the meat`, `flavor with salt`).
- **P18** (a_08 gold 434, 441, 443; a_09 gold 454) Informal synonyms of `add`
  (`throw in`, `toss in`) = PROCESS; `shake` a jar / shaker / bag of food to
  mix or coat = PROCESS (like toss); `pour off` fat or grease = PROCESS
  (separating, like drain; `off` = O). `drape` = positioning, O like `lay`
  (P2). Earlier batches: none of these verbs.
- **P19** (a_08 gold 411, 437; a_09 gold 458, 488) `heat` with a utensil
  object or an elided object is PROCESS like `preheat` (`Heat the oven to`,
  `Heat a pan`, `heat to 375°`, `heat through`); P5 covers only coating /
  lining verbs. `heat` as a noun stays O (P3).
- **S2c** (a_09, gold 494) Predicative cutting / grinding participles from the
  S1 list after `until` are STATE, following guidelines §4 (`chopped` alone →
  STATE): `pulse until chopped`. Texture, mixing and doneness targets stay O
  (S3: smooth, combined, blended, crumbly). Only occurrence in the 1,000
  inputs.
- **S9c** (a_09, gold 460) `undisturbed` (manner of cooking / cooling) = O,
  as in gold 262.
- **U3b** (a_08, gold 449) Fuel is O like `coals` (U3): `briquets`, `ash`;
  `light` the briquets and `let burn` (fuel) = O. `charcoal grill` = UTENSIL.
- **U11** (a_08 gold 403; a_09 gold 461, 476, 490) Bare `plastic` meaning
  plastic wrap or plastic bags = UTENSIL (`wrap in plastic`; `plastic or wax
  paper sandwich bags` → `plastic`, `wax paper sandwich bags` by G3b). A
  bottle or jar that food is strained or poured into is a vessel = UTENSIL
  (`Strain vodka into bottle`); packaging stays O (U4). `gallon bag` →
  gallon = size (G2), bag = UTENSIL; `cake board` = UTENSIL (U9).
- **I9d** (a_11, gold 586) Bones added to a pot as a flavouring ingredient
  (soup bones, a ham bone) = INGREDIENT (`Add in barley, beans, potatoes,
  bones and garlic`). Bones that are removed or discarded stay O (I9). Earlier
  batches: no `bone(s)`.
- **P8d** (a_11, gold 587) A technique verb used intransitively with the food
  as subject in a completed-state `when` / `until` / `once` clause is a
  doneness target, O like P8 (`When they have cooked thoroughly` = `when
  cooked through`, S3). Ongoing `as` / `while` clauses stay PROCESS (P8b).
  Earlier batches consistent (`When chicken has rested`, `until the lamb is
  browned`, `until all ingredients are mixed`: all O).
- **P20** (a_11, gold 576) `run` / `pass` / `feed` dough or food through a
  pasta machine, grinder or food mill = PROCESS (machine processing, like
  `process` P1). The machine's `settings` are O (U9). Earlier batches: none.
- **S14** (a_10 gold 520; also a_14) `homemade` (and `store-bought`) describe
  how the food was prepared / obtained = STATE, like `canned`, `fresh` (S1):
  `homemade sugar cookies` → homemade = STATE, sugar cookies = INGREDIENT.
  Anaphoric reference modifiers stay O (I3: `prepared`, `leftover`,
  `remaining`). Earlier batches: none.
- **U6b** (a_10 gold 524; also a_17) `the bowl of a stand mixer` / `of an
  electric mixer` / `of a food processor`: the bowl is a detachable vessel
  (like `lid`) = its own UTENSIL span, the appliance another UTENSIL span.
  Fixed parts of a utensil stay O (U6: `slot of your toaster`, gold 530).
  Earlier batches: none.
- **U11b** (a_10, gold 516) Packaging that a food is poured into and set in,
  i.e. used as the mould, is a vessel = UTENSIL (`Pour the prepared Jell-O
  into the can of pineapple` → can = UTENSIL). Packaging that only holds the
  product stays O (U4: `put the box of Jell-O`, gold 170).
- **U12** (a_10 gold 515, 517) Bare `sheet` meaning the baking sheet =
  UTENSIL (`allow them to cool on the sheet`); `a sheet of parchment paper` →
  sheet = O (unit, I3), parchment paper = UTENSIL. `mugs`, `toaster`,
  `pasta machine` = UTENSIL (U1).
- **P21** (a_12, gold 608) `fill` a vessel (cups, shells, jars, moulds) with
  food = PROCESS (assembling, like `spoon` / `pour into`; `Fill each cup with
  ... chocolate chips`; `Fill the pie shell with apples`, gold 279). Filling a
  pan with water for a water bath stays O (I5b, gold 304). Earlier batches:
  consistent, no change.
- **P1d** (a_12 gold 607, 609, 642; a_13 gold 685, 695) More technique verbs =
  PROCESS: `scrub` food (cleaning, like wash), `pare` (= peel), `fluff` rice
  with a fork (light mixing), `scoop out` seeds / flesh (hollowing, like
  core), `swirl in` oil (= add, P18), `shaking` the pan while sauteing (P18).
  Negated technique verbs stay PROCESS like P16 (`do not puncture bottoms` →
  puncture = pierce). Earlier batches: none of these verbs.
- **P2d** (a_12 gold 602, 635; a_13 gold 657) More O verbs (P2): `substitute`
  (recipe planning, like `use`), `separate` canned dough into biscuits /
  pieces (portioning, like `divide`; `separate eggs` stays PROCESS, P1),
  `wipe` a pan clean (P12). The resulting `biscuits` are a named food =
  INGREDIENT (not a shape noun, I7). Earlier batches: none.
- **P3b** (a_13, gold 652) `heat ... just to boiling` = the target `to a boil`
  (P3, gold 68) = O. P7 gerunds name the activity (`before baking`), not a
  target point.
- **P10c** (a_12, gold 617) `wait for <food> to <technique verb>` is `let
  <food> <verb>` (P10): `wait for the chocolate to cool` → cool = PROCESS. P8
  stays limited to until / when / as / once clauses.
- **P16b** (a_12, gold 638) `over-dress` (a salad) = over- compound of the
  applying technique `dress` (P16) = PROCESS.
- **S1b** (a_12 gold 601; a_13 gold 680, 696) `torn` (basil) = STATE (prep
  participle, like `broken`); `whole` in counts = uncut = STATE (`(2 whole)
  pork tenderloin`, `3 to 4 whole basil leaves`; S1). Earlier batches: no
  `whole` / `torn`.
- **S2d** (a_12, gold 626) Predicative `frozen` (`once frozen`) = STATE, the
  phase-change state of S2 (with melted, thawed). Only occurrence in the
  1,000 inputs.
- **S9d** (a_12, gold 614) Passive result participles (`stir it around to get
  coated in the spice mixture`) = O like `until cooled` (S9); the active
  purpose infinitive `to coat` stays PROCESS (P10b, gold 71, 350). Only
  occurrence of `coated` in the 1,000 inputs.
- **I2d** (a_13, gold 684) A food noun with a purpose / dish modifier is one
  INGREDIENT span (`topping vegetables`); compare `filling ingredients`
  (I4b), where the head is generic and O.
- **I4e** (a_12, gold 645) `leftovers` = anaphoric reference to the dish = O
  (I4; the modifier `leftover` is O by I3, gold 502).
- **I7f** (a_13, gold 685) Mass edible-substance nouns for a part of a food
  (`flesh`) are INGREDIENT also before `of` / `from` + food (`some of flesh
  from apples` → flesh, apples = INGREDIENT); count part / portion nouns stay
  O (I7d: `cubes of ice`, `segments of fruit`). Apple `seeds` scooped out =
  discarded part, O (I9).
- **I9e** (a_12 gold 647; a_13 gold 698) Water squeezed out of cooked food
  (`squeeze out excess water`) = INGREDIENT (I5, I9; `excess` = reference
  modifier O, I3). A `film` skimmed off the top = O like `scum` / `foam` (I9).
- **U10b** (a_12 gold 630; a_13 gold 668, 685) More UTENSIL: noun `cover` =
  lid (`a casserole dish with a cover`; the verb stays P9); `rolling surface`
  (U1 surface + U2 type); `melon-ball cutter`; `teaspoon measure` used as a
  scooping tool (the physical measuring spoon; as a quantity it stays O, U5).
  Earlier batches: no noun `cover`.
- **P1e** (a_14 gold 725, 730; a_15 gold 752, 788) More technique verbs =
  PROCESS: `scatter` food (= sprinkle; also a_19), `slow cook` (two-token
  technique name, one span like `pan fry`, P6; `let it slow cook` by P10),
  `bruise` herbs (= crush), `finish with <food>` (= top / garnish with; the
  aspectual `finish cooking` stays O, gold 527). Earlier batches: none.
- **P2e** (a_14, a_15) More O verbs (P2): `lift` (P2b), `expose`, `slide` (a
  protector below), `eat` (= enjoy; gold 587), `make` slits (the verb is O,
  slits = shape noun, I7; `cut a slit` stays PROCESS, gold 399), `assemble(d)`
  (= make / prepare), `scrape the contents of the skillet into a bowl` (=
  transfer, P2b). Earlier batches consistent.
- **P8e** (a_14, gold 720) over- compounds follow P8c when the food is the
  subject (`to be sure it doesn't overbrown` → O); imperative or negated
  instructions to the cook stay PROCESS (P16: `Do not overbake`).
- **P22** (a_14 gold 737; a_15 gold 790) Passive technique verbs: a modal
  passive naming the action the cook performs is PROCESS (`so that mixture
  can be spread over dough` → spread); a passive in a completed-state
  temporal clause is a target, O (`from the minute it's stirred together` =
  once mixed; P8d, S3), except the S2 phase-change states (`will be
  dissolved` = STATE, gold 95). Earlier passives were P2 verbs (`can be put`,
  `can be circled`, `may be used`) = O; consistent.
- **S9e** (a_14 gold 702; a_15 gold 750; also a_17) `until reduced by two
  thirds`, `juices are reduced to 1 cup`, `till reduced by 1/2` = quantity /
  doneness target, O (S3; like `until it reduces`, gold 622, P8). The active
  `reduce the sauce` stays PROCESS (P4).
- **S15** (a_14, gold 747) Attributive `crisp` describing a food's condition
  (`crisp green salad`) = STATE like `fresh` (S1); predicative `crisp` /
  `crispy` stays O (S3). Evaluative adjectives are O (`real`, `good`,
  `quick`, `light`, `rich`; gold 348, 724). Only attributive occurrence in the
  1,000 inputs.
- **U13** (a_14 gold 720, 721, 738) `deep fryer` = one UTENSIL span
  (appliance name; `deep` as a shape adjective of a pan stays O, U2: `large,
  deep nonstick skillet`, gold 735). Material + food-type modifiers belong to
  the span (`foil oven protector`, `foil candy liners`; U2, U9).
- **I16** (a_14 gold 724; a_15 gold 760) Lexicalized dish / product names
  containing `and` or a participle are one INGREDIENT span: `mac and cheese`
  (like `half and half`, gold 395), `grilled cheese sandwich halves` (I10 +
  portion noun, I7c). Ordinary coordination stays separate spans (G3).
- **I4f** (a_14 gold 721, 724) Playful or generic food references are O like
  `it` (I4): `the little darlings`, `this stuff`.
- **I17** (a_14 gold 746; a_15 gold 764, 765, 788) Citrus `peel` / `white
  pith` cut away and discarded = O like `skins being removed` (I9). Vanilla
  `seeds` scraped from the bean are the edible flavouring = INGREDIENT (I7c;
  discarded pepper / apple / tomato seeds stay O, I9). Bread intermediates
  `starter`, `pre-ferment`, `soaker` = INGREDIENT (I1); `commercial yeast` =
  yeast type, one span (I2). `the filet of snapper` follows I7d (count cut
  noun before `of` = O, snapper = INGREDIENT); bare `fillets` stay
  INGREDIENT (I7c, gold 453).
- **P1f** (a_16 gold 846; a_17 gold 883) More technique verbs = PROCESS:
  `soften` as an instruction to the cook (`Soften ice cream enough to mix`;
  the phase-change family of melt / thaw, S2), `smooth (over)` the surface of
  a food (levelling, like flatten / spread), `press the edges (of a food)
  together` (sealing, P1 press, P17). With the food as subject in a result
  clause `soften` stays O (`until beginning to soften`, gold 372, 669; P8);
  the adjective `until smooth` stays O (S3). Earlier batches consistent.
- **P2f** (a_16 gold 824; a_17 gold 850, 861) More O verbs (P2): `omit` (recipe
  planning, like `substitute`, P2d), `hold` food by a part (positioning),
  `run a knife around the sides` of a pan and `release the spring` (unmoulding
  with a utensil object, P12; the spring = utensil part, U6). `release the
  flavour` = O (gold 752). Earlier batches consistent.
- **P22b** (a_17, gold 864) `it can be made ahead and frozen in pan` → frozen =
  PROCESS: a modal passive naming the cook's action (P22). The S2d STATE
  reading applies to completed-state clauses (`once frozen`, gold 626) and
  depictives (`use the burritos frozen`, S12).
- **S2c** addendum (a_16, gold 827) Second occurrence: `cook until all berries
  are mashed` → mashed = STATE (crushing participle from the S1 list).
- **G1c** (a_17, gold 866) A token with an attached dash (`wine-`, `BAG-`
  gold 403) is labelled as the word it contains.
- **I9f** (a_17, gold 850) Strawberry `hull` = inedible part, O (I9, like
  stems).
- **I18** (a_16 gold 800; a_17 gold 851) Named foods confirmed: `rivels`
  (dumplings), `bouillon cube` (one span, like `ice cube`, gold 234),
  `imitation flavoring` (imitation = variety, I2). Time words in a recipe
  name are O (`5 Minute Guacamole` → Guacamole, G2).
- **U14** (a_16 gold 841; a_17 gold 885) More UTENSIL: `rotary beater` (type
  modifier inside, U2), `frypan`, `cookie cutters`. `sharp` and `flat` are
  quality / shape adjectives, O (U2; `sharp knife`, gold 587).
- **P23** (a_18 gold 907, 908, 913, 919; a_19 gold 961, 990) More technique
  verbs = PROCESS: `french` a rack of lamb (butchery trimming; a verb, not
  CUISINE, C3), `dab` frosting (= dot, P1), `looping` licorice ends (shaping,
  P1 shape), `gather` dough scraps into a round (shaping, P17), `stamp out`
  rounds (= cut out with a cutter; `out` = O, P6), `to loosen the mixture` with
  broth (consistency adjustment, the counterpart of `to thicken`, gold 185),
  `Let "Season"` (flavour maturing after let, P10, like let marinate).
  `allow flavors to mellow` → mellow = result verb, O (P10b). Earlier
  batches: none of these verbs.
- **P2g** (a_19, gold 988) `put in <food>` (= add) stays O: `put` is a listed
  P2 verb and is O in every earlier batch (gold 170, 432, 840); only idiomatic
  add synonyms are PROCESS (P18: `throw in`, `toss in`).
- **P8f** (a_19 gold 964, 982) Intransitive technique verbs whose subject is
  the food (or an elided food / appliance) in a condition clause are result
  conditions, O: `When oil begins to heat` (inceptive target, like `begin to
  brown`, `begin to soften`), `If does not blend correctly`. The imperatives
  stay PROCESS (`Heat oil`, P19; `Blend-`, G1c). Earlier batches: none.
- **S16** (a_19, gold 965) A two-token compound preparation modifier
  (`liquid removed peas` = drained peas) is one STATE span like `Sun Dried`
  (I14, G3); `liquid` as a generic noun stays O (I4). Only occurrence.
- **I19** (a_18 gold 905, 913; a_19 gold 961, 969, 972, 981, 990, 992, 993)
  Named foods confirmed: food colouring (`black food gel`, colour inside, I2),
  `dumpling wrappers`, chicken `tenders`, `baby peas` (`baby` = produce
  variety, I2, not a size word, G2), `Southwest Essence` (brand spice blend,
  one span, no CUISINE, C2), `loaf` as a reference to the food item (`top each
  loaf`, like `patties`, I1, gold 437; `shape into a loaf` stays O, I7),
  `cilantro stems` added as food (food + part noun, I7; discarded stems stay
  O, I9), `mao` = typo of mayo (G7). O: `racks of` / `eyes of` meat (cut nouns
  before `of`, I7d, I17), dough `scraps` and `ropes` (bare portion / shape
  nouns, I7), `gluten` as a property of flour (G6b). Earlier batches: none.
- **U15** (a_18 gold 917, 936, 947; a_19 gold 963, 978, 984) `pizza stone` =
  UTENSIL (food word naming the type, U9); `microwave proof dish` = one span
  (two-token type modifier, U2 microwave-safe); bare `towels` for draining =
  paper towels, UTENSIL (U1). O: cans used as weights (packaging, U4), a
  microwave power level named `roast` (setting, U9), `silicone` (material).
- **G1c** addendum (a_19, gold 993) Two words fused by dashes into one token
  (`cream--some`) are labelled by the content word: cream = INGREDIENT.
- **G7b** (a_18, gold 934) G7 applies only to obvious typos; otherwise the
  grammatical reading wins: `Heat oil and sauteed garlic till fragrant` →
  sauteed = STATE (participle attached to a food, guidelines §2 rule of
  thumb), even though the writer may have meant the imperative `saute`.
