# Consistency audit (step 5)

Input: the final tags before audit fixes (pass A for gold 150-999, the
adjudicated consensus for gold 0-149).

## Method

1. `python -m src.extraction.gold_finalize inventory` → `label_inventory.md`:
   124 lowercased surface forms carry more than one label (O counts as a label).
2. Every occurrence of all 124 forms was read by hand in a keyword-in-context
   listing (1,531 lines: minority and majority occurrences; only the majority-O
   occurrences of `and` (501) and `over` (62) were skipped) and checked against
   `DECISIONS.md`.
3. Read-only script checks (no labels proposed):
   - Multi-token spans: for each of the 315 distinct (token sequence, label)
     multi-token spans, every other occurrence of the same token sequence in
     the 1,000 sentences has the same span or sits inside a larger span of the
     same label. 0 conflicts.
   - Preparation words from the S1 list (and any `-ed` word) tagged O directly
     before an INGREDIENT span: only `prepared` (4) and `reserved` (4), O by
     I3.
   - P1 technique-verb forms that never got a label (31 forms, e.g. `browned`,
     `blended`, `thickens`, `reduces`, `pierces`, `separates`, `mixed`): all
     doneness / texture targets (S3, S9), result verbs (P8, P8f), nouns, or
     recipe-planning uses (`reducing the ingredient amounts`, P2c). P2 verb
     forms with a label (`removed` in S16, `stand mixer`, `serving dish`,
     `cover with <food>`, `teaspoon measure`, noun `leaves`): all
     rule-conformant.
   - Read through the 714 alphabetic forms that never got a label, the unique
     INGREDIENT (508), PROCESS (148) and UTENSIL (131) span surfaces, and all
     115 STATE spans.

## Result

No genuine inconsistency found. Every label difference depends on context and
is covered by a DECISIONS.md rule. No tag was changed, so `audit_fixes.jsonl`
is empty and the final tags equal the pre-audit tags.

Judgement calls re-examined and kept:

- 611 `Remove to a rack to cold` → cold = PROCESS (obvious typo for cool, G7);
  762 `Preheat over to 325` → over = UTENSIL (typo for oven, G7).
- 655 `until the butter has melted` → O (finite result verb, P8) vs `until
  melted` / `is melted` = STATE (S2, 9 cases).
- 309, 424 `cover with water` = PROCESS (P9) vs 741, 994 `enough water to
  cover` = O (a quantity phrase, not an instruction).
- 305 `sweet or dill pickle relish`, 624 `the prepared green, poblano, ...
  chiles` → `sweet`, `green` = INGREDIENT by elliptical coordination (G3b).
- 18 `before icing` = PROCESS (gerund, P7) vs `icing` the food = INGREDIENT.

## Per-form verdicts (all 124 forms; all kept)

Verb vs noun / instruction vs result (G4, P2-P11, P8):
- `blend` verb PRO; `brown sugar blend` ING (I2b); 982 `does not blend` O (P8f).
- `boil` verb PRO; `a boil` O (P3); 978 `begins to boil` O (P8).
- `break` PRO (P1b); 418 `can break easily` O (P8c).
- `brown` verb PRO (584, 812); colour targets O incl. `begin to brown` (S3, P8); `brown sugar` / `brown rice` ING (I2).
- `butter` noun ING; on a pan O (131, 227; P5); `butter each sheet of phyllo` PRO (799).
- `chop` PRO; `pork chop` ING.
- `cream` noun ING; creaming verb PRO (38, 70, 291, 313, 345, 524).
- `dip` PRO; the dish ING (348, 650); `dip your hands` O (340, P12).
- `grill` noun UTE; verb PRO (314, 742).
- `heat` noun O (P3, P4; 964 `begins to heat` P8f; 984 `resists heat`); verb PRO (P19).
- `microwave` noun UTE; verb PRO (264).
- `mix` verb PRO; packaged mixes ING; recipe-made `X mix` O (212, 287; I4c).
- `pepper`, `salt` noun ING; imperative verbs PRO (30, P11).
- `process` PRO; `repeat the process` O (433).
- `punch` dough PRO (332, P17); `taste punch` O (261).
- `puree` PRO; `tomato puree` / `pumpkin puree` ING.
- `roast` the meat ING (39, 955); verb PRO; microwave setting O (978, U15).
- `roll` PRO; `steak roll` ING (406).
- `rub` PRO; spice rub ING (275).
- `simmer` PRO; `a simmer` O (417, P3).
- `slice` PRO; `ice cream slice`, `bacon slice` ING (I7).
- `spoon` verb PRO; utensil UTE.  `whisk` verb PRO; utensil UTE (711).
- `layer` PRO (491, 898); portion noun O (608, 962; I7, I7d); `cheesecake layer` header ING (524, G6c).
- `top` PRO; location O (I9b); `top pastry` ING (531, I13).
- `cover` lid / foil / bare O (P9); `cover with <food>` PRO; `enough water to cover` O; noun lid UTE (630, U10b).
- `wrap` in plastic O (490, P2); `wrap jalapeno with bacon` PRO (967); `plastic wrap`, `Saran Wrap` UTE.
- `saute` PRO; appliance function O (213, U9).  `seasoning` noun ING; gerund PRO (962).
- `peel` PRO; non-food object O (86, P12); citrus peel noun O (746, I17).
- `leaves` noun ING; verb `leaves the pan` O (425).  `stand` O (P2); `stand mixer` UTE (524).
- `run` through a pasta machine PRO (576, P20); `run a knife` O (861, P2f).
- `finish with <food>` PRO (788, P1e); `finish cooking` O (527).
- `fill` a vessel with food PRO (P21); water bath O (304, I5b).
- `form into` PRO (P13); `to form crumbs / a cavity` O (50, 685; I7b, I7e).
- `soften` instruction PRO (846, P1f); result clause O (372, 669; P8).
- `smooth` `until smooth` O (S3); `smooth over` PRO (883, P1f).
- `coat` PRO; `coat the bottom of the pan` O (789, P5).  `wash` PRO; hands O (303).
- `reduce` heat / time / temperature O (P4, P2c); a liquid PRO (258, 683).
- `cool` verb PRO; predicative / adjectival O (S3); `Cool Whip` ING.
- `deep fryer` UTE / `deep fry` PRO / shape adjective O (U13).  `slow cooker` UTE / `slow cook` PRO / `slow rolling boil` O.
- `dry` verb PRO; `dry ingredients` O (I4); `until dry` O (S3); unprepared mix STATE (150, 957; S8).
- `cold` attributive on water STATE; predicative O (231, S3); typo PRO (611, G7).
- `warm up` bread PRO (420); `Luke warm water` STATE (287); `keep warm`, `pan is warm` O (S3, S4).
- `frozen` depictive / completed state STATE (321, 626; S12, S2d); modal passive PRO (864, P22b).
- `icing` the food ING; gerund PRO (18, P7).

Compounds and lexicalized names (I2, I10, I13, I14, I16, U2, U9):
- `and` O; inside `half and half` (395), `mac and cheese` (724) ING (I16).
- `baking` utensil compounds UTE; `baking powder` / `baking soda` ING; `Continue baking` PRO (511).
- `bread` ING; `bread pan` UTE (739, U9).  `cake` ING; `cake board` UTE (497, U11).
- `candy` ING; `foil candy liners` UTE (738, U13).  `cookie` in `cookie sheet` / `cookie cutters` UTE; the food 880 ING.
- `food processor` UTE; `black food gel` ING (905, I19).  `frying pan` UTE (960); gerund PRO (57).
- `mixing bowl` UTE; gerund PRO (240, 400, 958).  `pancake turner` UTE (101, U8); the food ING (900).
- `pasta` ING; `pasta machine` UTE (576, U12).  `pie shell` / `pie mix` / `pie crust dough` ING; `pie plate` / `pie pan` UTE.
- `pizza` ING; `pizza stone` UTE (917, U15).  `salad` ING; `salad bowl` UTE (271).
- `sandwich` ING; `wax paper sandwich bags` UTE (461, U11).  `wine` ING; `wine glass` UTE (422).
- `serving` `before serving` / `per serving` O (P2); `serving dish / knife / plates` UTE (U2).
- `spray` `Mazola oil spray` ING (25, I2); `spray bottle` UTE (303, U10).  `work surface` UTE (969); `from work` O (457).
- `rolling pin` / `rolling surface` UTE; `begin rolling again` PRO (303); `rolling boil` O (946, P3).
- `heavy` weight / shape adjective O (U2); `heavy duty mixer` UTE (291, U9).
- `pan` UTE; `pan drippings` / `pan juices` ING (121, 394); `pan fry` PRO (726, P6); `pan fried fish` STATE (792).
- `sheet` UTE (U12); `a sheet of parchment paper`, `each sheet of phyllo` O (515, 799; I3).
- `surface` work surface UTE; surface of food or water O (365, 508, 567; I9b, U6).
- `teaspoon` measure O (U5); `teaspoon measure` used as a scoop UTE (685, U10b).
- `cup` / `cups` measures O (U5); vessel UTE (608, P21; `paper cups` 86).
- `can` modal / packaging O (U4); mould UTE (516, U11b).
- `crushed red pepper` ING (895, I10); `crushed Ritz crackers` STATE (621).  `ground beef` ING (467, I10); other `ground X` STATE.
- `grilled cheese sandwich halves` ING (760, I16); `grilled side` STATE (477, I9c).
- `Toasted Pecan Vinaigrette` ING (243, I14); `toasted baguette slices` STATE (653).
- `evaporated milk` ING (786, I10); `liquid has evaporated` O (460, 607; P8).
- `extra virgin olive oil` ING (767, I2); `extra` reference modifier O (384, 898; I3).
- `hot pepper sauce` ING (761, I2); attributive on food STATE (294, 456, 689); utensil / predicative / serving O (S3, S4).
- `sour cream` ING; `sour characteristics` O (764).  `liquid smoke` ING (134); `liquid removed` STATE (965, S16); generic `liquid` O (I4).
- `loaf pan` UTE; `top each loaf` ING (981, I19).  `bottom` location O (U6, I9b); `bottom crust` / `bottom bread shell` ING (210, 505; I13).

Part, portion and texture nouns (I7, I7b-I7f, I17):
- `balls` O; `rice balls` ING (699).  `circles` O; `zucchini circles` ING (904).  `cubes` O; `beef cubes` ING (354).
- `crumbs` food ING; `to form course crumbs` O (50, I7b).  `glaze` ING; `glaze consistency` O (386, I7c).  `paste` ING; `to coarse paste` O (976, I7c).
- `half` fractions / portions O; `tortilla half`, `lemon half`, `half and half` ING.
- `piece` O; `candy piece` ING (908).  `pieces` O; `milk chocolate pieces` ING (18).  `round` O; `phyllo round` ING (396).
- `slices` bare or before `of` O; food + slices ING.  `flakes` `bran flakes` ING (590); `fish flakes easily` O (160, P8, I12).
- `seeds` discarded O (I9); vanilla seeds ING (765, I17); `flax seeds` ING.

Edible vs inedible, food vs non-food (I4, I5b, I9, G6b, G7):
- `bones` discarded O; soup bones added to the pot ING (586, I9d).
- `fat` removed / drained fat ING (I9); nutrition lines O (277, 824; G6b).
- `grease` pan-greasing verb O (P5); poured-off grease ING (454, P18).
- `meat` ING; `low fat meat` exchange O (277, G6b).
- `water` ING; double boiler / water bath O (288, 304, 986; I5b).
- `simmering` / `boiling` STATE on cooking water; double-boiler water O (288, I5b); `just to boiling` O (652, P3b).
- `dish` UTE; `A very easy tasty dish` O (149, I4); `Dish out and serve` O (543, P2).
- `cut` PRO; `cut side down / up` O (223, 777; I9b); attributive / post-nominal STATE (249, 273; S10).
- `over` preposition O; typo for oven UTE (762, G7).

Predicative vs attributive states and adverbs (S1-S3, S11, S13, P7):
- `combined` attributive STATE (212, S11); `until combined` O (S3).
- `completely` O on verbs / targets; inside `completely melted` / `completely softened` STATE (884, 918; S13).
- `cooked` attributive STATE; predicative O (S3, P8d).  `cooled` attributive / appositive STATE; predicative O (168, 656).
- `crisp` attributive STATE (747, S15); predicative O.  `dusted` utensil O (22, S6); depictive on food STATE (329, S12).
- `melted` STATE (S1, S2); 655 `has melted` O (P8).  `hard boiled` STATE (281); `hard to tell` O (693).
- `lightly` O on verbs / targets / utensils; inside `lightly salted` STATE (218, 644).
- `slightly` O; inside `slightly softened` STATE (581, S13).  `thinly` O on the O verb in 789; inside `thinly sliced` STATE (867).
- `cooking` gerund PRO (314, 527, 719); `cooking time(s)` O (P7).
