# USDA link audit (Week 12)

50 links sampled at random (seed 42) from the 226 linked ingredients in `knowledge_graph/usda_links.tsv`. Judged by an AI agent, not a domain expert; strict on generic-to-specific variants (e.g. `chicken` -> ground chicken). Unweighted by recipe frequency.

**Precision: 38/50 = 0.76.** By method: overlap 12/12 (1.00), exact 21/30 (0.70), alias 5/8 (0.62).

Recurring errors: generic ingredient mapped to a specific variant (cheese, pork, shortening, noodle), and a size/state word ignored (`small can pineapple` -> raw).

| # | ingredient | USDA description | method | verdict | note |
|---|---|---|---|---|---|
| 0 | maraschino cherry | Maraschino cherries, canned, drained | exact | correct |  |
| 1 | mayonnaise | Mayonnaise, made with tofu | exact | incorrect | tofu mayo, not mayonnaise |
| 2 | milk | Milk, buttermilk, fluid, whole | alias | incorrect | buttermilk, not plain milk |
| 3 | coconut oil | Oil, coconut | overlap | correct |  |
| 4 | broccoli | Broccoli, raw | exact | correct |  |
| 5 | cheese | Cheese, caraway | exact | incorrect | caraway cheese, too specific |
| 6 | chicken | Chicken, ground, raw | exact | incorrect | ground chicken, not generic |
| 7 | worcestershire sauce | Sauce, worcestershire | overlap | correct |  |
| 8 | poultry seasoning | Spices, poultry seasoning | overlap | correct |  |
| 9 | oil | Oil, oat | alias | incorrect | oat oil |
| 10 | corn syrup | Syrups, corn, dark | overlap | correct |  |
| 11 | yellow squash | Squash, Indian, raw (Navajo) | exact | incorrect | Indian squash, not yellow squash |
| 12 | pork | Pork, pickled pork hocks | exact | incorrect | pickled hocks |
| 13 | margarine | Margarine, regular, hard, soybean (hydrogenated) | exact | correct |  |
| 14 | cauliflower | Cauliflower, raw | exact | correct |  |
| 15 | cooking oil | Oil, PAM cooking spray, original | alias | incorrect | PAM spray, not cooking oil |
| 16 | pepper | Spices, pepper, black | alias | correct |  |
| 17 | onion | Onions, raw | exact | correct |  |
| 18 | vegetable oil | Oil, vegetable, soybean, refined | alias | correct |  |
| 19 | raisin | Raisins, seeded | exact | correct |  |
| 20 | pineapple | Pineapple, raw, all varieties | exact | correct |  |
| 21 | caper | Capers, canned | exact | correct |  |
| 22 | yellow onion | Onions, raw | exact | correct |  |
| 23 | yogurt | Yogurt, plain, whole milk | exact | correct |  |
| 24 | medium tomato | Tomatoes, green, raw | exact | incorrect | green tomato |
| 25 | shortening | Shortening, confectionery, fractionated palm | exact | incorrect | confectionery palm shortening |
| 26 | small can pineapple | Pineapple, raw, all varieties | exact | incorrect | raw, not canned |
| 27 | tuna | Fish, tuna, fresh, bluefin, raw | alias | correct |  |
| 28 | white bread | Bread, white wheat | overlap | correct |  |
| 29 | radish | Radishes, raw | exact | correct |  |
| 30 | swiss cheese | Cheese, swiss | overlap | correct |  |
| 31 | large onion | Onions, raw | exact | correct |  |
| 32 | sweetened condensed milk | Milk, canned, condensed, sweetened | overlap | correct |  |
| 33 | cherry pie filling | Pie fillings, canned, cherry | overlap | correct |  |
| 34 | peanut butter | Peanut Butter, smooth (Includes foods for USDA's Food Distribution Program) | exact | correct |  |
| 35 | sugar | Sugars, granulated | alias | correct |  |
| 36 | cornstarch | Cornstarch | alias | correct |  |
| 37 | tortilla chip | Tortilla chips, yellow, plain, salted | exact | correct |  |
| 38 | noodle | Noodles, chinese, chow mein | exact | incorrect | chow mein noodle |
| 39 | apple | Apples, raw, without skin | exact | correct |  |
| 40 | onion soup mix | Soup, onion, dry, mix | overlap | correct |  |
| 41 | medium onion | Onions, raw | exact | correct |  |
| 42 | squeezed lemon juice | Lemon juice, raw | exact | correct |  |
| 43 | balsamic vinegar | Vinegar, balsamic | overlap | correct |  |
| 44 | arugula | Arugula, raw | exact | correct |  |
| 45 | poppy seed | Spices, poppy seed | overlap | correct |  |
| 46 | sharp cheddar cheese | Cheese, cheddar, sharp, sliced | overlap | correct |  |
| 47 | vanilla extract | Vanilla extract | exact | correct |  |
| 48 | mustard | Mustard, prepared, yellow | exact | correct |  |
| 49 | corn | Corn, sweet, white, raw | exact | correct |  |
