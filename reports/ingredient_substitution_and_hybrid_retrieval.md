# Week 13 (c, d): substitution v2 and hybrid retrieval

Data: `kg.nt` only (3000 recipes, 6351 ingredients). Reproduce: `python -m src.pipeline.eval_substitute`.

## Embedding source
`experiments/kg_embeddings/` holds only `results.json` (metrics), so there are **no RotatE entity vectors** locally. Two substitutes were used and compared:
- `foodobert`: mean of FoodoBERT-v1 input word-piece embeddings of the ingredient name (no forward pass).
- `cooccurrence`: PPMI of recipe-level ingredient co-occurrence in kg.nt, SVD to 64 dims.

## Substitution: before/after the KG filter (top-10, 300 most frequent ingredients)
Filter: same FoodCategory and original's dietary attributes (vegetarian/vegan/gluten_free) preserved, all read from kg.nt. Candidates come from the 50 nearest neighbours. Filtered rates are 1.0 by construction; the informative numbers are the unfiltered rates and how many candidates survive.

| source | same-category before | diet preserved before | after (both) | mean candidates after | queries with none | random same-category |
|---|---|---|---|---|---|---|
| cooccurrence | 0.176 | 0.781 | 1.00 / 1.00 | 6.18 | 10 | 0.092 |
| foodobert | 0.586 | 0.907 | 1.00 / 1.00 | 8.94 | 0 | 0.092 |

Caveats: the KG filter only enforces the KG's own labels, so these rates are not independent human validation. FoodoBERT neighbours are mostly name variants (`onion` -> `red_onion`, `small_onion`), which is easy to keep in-category but is a weak substitute signal. Co-occurrence neighbours are complements (`salt` -> `flour`, `egg`), hence the low raw same-category rate; the filter removes them but leaves few candidates (10 of 300 queries end empty). RotatE is not used because its vectors are unavailable and its reported same-category@10 (0.118 vs random 0.093) is near chance.

## Examples (25 ingredients per source, top-5 before -> after)

### cooccurrence

| ingredient (category) | before | after |
|---|---|---|
| salt (SpiceHerb) | flour, egg, baking_powder, all_purpose_flour, milk | pepper, vanilla_flavoring, cinnamon, nutmeg, black_pepper |
| water (Beverage) | sugar, onion, celery, salt_and_pepper, carrot | - |
| onion (Vegetable) | celery, carrot, pepper, salt_and_pepper, beef | celery, carrot, garlic, potato, medium_onion |
| brown_sugar (Sweetener) | baking_soda, cinnamon, shortening, oatmeal, cranberry_sauce | white_sugar, corn_syrup |
| vanilla (SpiceHerb) | egg, nut, soda, cocoa, white_karo | vanilla_flavoring, cinnamon, ginger_ale |
| salt_and_pepper (SpiceHerb) | onion, parsley, pepper, medium_onion, garlic | parsley, pepper, green_pepper, garlic_clove, thyme |
| vegetable_oil (OilFat) | soy_sauce, garlic, oyster_sauce, snow_pea, fish_sauce | canola_oil, oil, olive_oil |
| margarine (OilFat) | egg, crunchy_peanut_butter, nut, oleo, flour | wesson_oil |
| green_onion (Vegetable) | medium_avocado, flour_tortilla, sour_cream, cheddar_cheese, soy_sauce | garlic, black_olive, iceberg_lettuce, ripe_olive, small_red_onion |
| honey (Honey) | pumpkin_seed, oat, tart_apple, cranberry, coarse_salt_and_black_pepper | - |
| kosher_salt (SpiceHerb) | extra_virgin_olive_oil, black_pepper, unsalted_butter, olive_oil, garlic_clove | black_pepper, garlic_clove, flaky_sea_salt, rosemary_leave, cumin_seed |
| cumin (SpiceHerb) | cilantro, black_bean, chili_powder, large_white_onion, poblano_chile | cilantro, chili_powder, red_bell_pepper, cayenne, garlic_clove |
| extra_virgin_olive_oil (OilFat) | kosher_salt, kosher_salt_and_black_pepper, black_pepper, parmigiano_reggiano, garlic_clove | olive_oil |
| worcestershire_sauce (AnimalDerivedOther) | ketchup, mustard, white_vinegar, tabasco_sauce, chuck_roast | - |
| small_onion (Vegetable) | medium_onion, garlic_clove, spaghetti_sauce, large_can_tomato, plum_tomato | medium_onion, medium_potato, mixed_vegetable, medium_zucchini, onion |
| buttermilk (Dairy) | vanilla_flavoring, vegetable_shortening, cherry, self_rising_flour, ripe_banana | cheddar, whipped_cream, sour_milk, cream_style_corn, soft_butter |
| shortening (OilFat) | soda, cocoa, baking_powder, sour_milk, flour | vegetable_shortening, soft_margarine |
| lemon (Fruit) | g_salt, creme_fraiche, marjoram_leave, orange_liqueur, wine | orange_liqueur, large_lemon, granny_smith_apple, large_avocado, orange |
| clove (SpiceHerb) | cinnamon, pumpkin_puree, nutmeg, mace, ginger_paste | cinnamon, nutmeg, ginger_paste, allspice, crystallized_ginger |
| butter_or_margarine (Dairy) | butterscotch_chip, macadamia_nut, nut, velveeta, each_egg | velveeta, condensed_milk, swiss_cheese, eagle_brand_milk, reduced_fat_sour_cream |
| soda (Beverage) | cocoa, sour_milk, shortening, vanilla_flavoring, flour | lukewarm_water, baking_soda, hot_water |
| red_pepper (SpiceHerb) | velveeta, kraft_parmesan_cheese, red_wine_vinegar, oscar_mayer_bacon, provolone_cheese | onion_salt, basil, yellow_pepper, garlic_clove, green_pepper |
| tomato_sauce (Fruit) | velveeta_cheese, italian_sausage, cottage_cheese, meat, mozzarella | tomato_soup, can_tomato, tomato_paste, roma_tomato |
| canola_oil (OilFat) | rice_wine_vinegar, edamame, apple_cider, low_sodium_soy_sauce, light_sour_cream | vegetable_oil, cooking_spray |
| egg_white (Egg) | almond_butter, applesauce, small_apple, baking_soda, flax_seed | egg_substitute |

### foodobert

| ingredient (category) | before | after |
|---|---|---|
| salt (SpiceHerb) | salt_pepper, garlic_salt, onion_salt, sea_salt, fine_salt | salt_pepper, garlic_salt, onion_salt, sea_salt, fine_salt |
| water (Beverage) | cold_water, ice_water, hot_water, warm_water, cups_water | cold_water, ice_water, hot_water, warm_water, cups_water |
| onion (Vegetable) | small_onion, large_onion, yellow_onion, green_onion, onion_salt | small_onion, large_onion, yellow_onion, green_onion, red_onion |
| brown_sugar (Sweetener) | dark_brown_sugar, light_brown_sugar, cup_brown_sugar, sugar, white_sugar | dark_brown_sugar, light_brown_sugar, cup_brown_sugar, sugar, white_sugar |
| vanilla (SpiceHerb) | vanilla_extract, vanilla_essence, vanilla_bean, pure_vanilla_extract, vanilla_flavoring | vanilla_extract, vanilla_essence, vanilla_bean, pure_vanilla_extract, vanilla_flavoring |
| salt_and_pepper (SpiceHerb) | salt_and_black_pepper, salt_pepper, coarse_salt_and_black_pepper, salt_black_pepper, kosher_salt_and_pepper | salt_and_black_pepper, salt_pepper, coarse_salt_and_black_pepper, salt_black_pepper, kosher_salt_and_pepper |
| vegetable_oil (OilFat) | peanut_or_vegetable_oil, vegetable, peanut_oil, salad_oil, cooking_oil | peanut_or_vegetable_oil, peanut_oil, salad_oil, cooking_oil, coconut_oil |
| margarine (OilFat) | soft_margarine, margarine_or_butter, butter_or_margarine, butter_or_cup_margarine, butter_or_possibly_margarine | soft_margarine |
| green_onion (Vegetable) | green_onion_slice, onion, red_onion, white_onion, yellow_onion | green_onion_slice, onion, red_onion, white_onion, yellow_onion |
| honey (Honey) | liquid_honey, pure_maple_syrup, golden_syrup, apple_cider_vinegar, maple_syrup | liquid_honey |
| kosher_salt (SpiceHerb) | kosher_salt_and_pepper, kosher_salt_and_black_pepper, coarse_sea_salt, coarse_salt, seasoned_salt | kosher_salt_and_pepper, kosher_salt_and_black_pepper, coarse_sea_salt, coarse_salt, seasoned_salt |
| cumin (SpiceHerb) | cumin_powder, cumin_seed, mirin, sirloin_steak, pork_tenderloin | cumin_powder, cumin_seed, chipotle_peppers_in_adobo_sauce, medium_cloves_garlic, peppermint_extract |
| extra_virgin_olive_oil (OilFat) | olive_oil, olive_oil_flavored_cooking_spray, olive, ripe_olive, walnut_oil | olive_oil, olive_oil_flavored_cooking_spray, walnut_oil, grapeseed_oil, vegetable_oil |
| worcestershire_sauce (AnimalDerivedOther) | worcestershire, barbecue_sauce, tomato_sauce, sauce, soy_sauce | worcestershire |
| small_onion (Vegetable) | large_onion, small_red_onion, small_yellow_onion, onion, large_red_onion | large_onion, small_red_onion, small_yellow_onion, onion, large_red_onion |
| buttermilk (Dairy) | low_fat_buttermilk, soymilk, egg_yolk, large_egg_yolk, butter_or_tablespoons_margarine | low_fat_buttermilk, butter_or_tablespoons_margarine, butter_or_possibly_margarine, butter_or_cup_margarine, margarine_or_butter |
| shortening (OilFat) | vegetable_shortening, unsweetened_applesauce, unsweetened_cocoa_powder, unsweetened_strawberry, sweetened_condensed_milk | vegetable_shortening, olive_oil_flavored_cooking_spray, crisco_oil, wesson_oil, grapeseed_oil |
| lemon (Fruit) | large_lemon, lemon_juice, lemon_wedge, lemon_pepper, lemon_peel | large_lemon, lemon_juice, lemon_wedge, lemon_peel, juice_of_lemon |
| clove (SpiceHerb) | garlic_clove, large_garlic_clove, small_garlic_clove, each_garlic_clove, medium_garlic_clove | garlic_clove, large_garlic_clove, small_garlic_clove, each_garlic_clove, medium_garlic_clove |
| butter_or_margarine (Dairy) | margarine_or_butter, butter_or_cup_margarine, butter_or_possibly_margarine, margarine, butter_or_tablespoons_margarine | margarine_or_butter, butter_or_cup_margarine, butter_or_possibly_margarine, butter_or_tablespoons_margarine, butter_or_oleo |
| soda (Beverage) | baking_soda, club_soda, bicarbonate_of_soda, cocoa_powder, vanilla_instant_pudding_mix | baking_soda, club_soda, bicarbonate_of_soda, sherry_vinegar, instant_coffee_granule |
| red_pepper (SpiceHerb) | red_bell_pepper, sweet_red_pepper, small_red_bell_pepper, medium_red_bell_pepper, white_pepper | red_bell_pepper, sweet_red_pepper, small_red_bell_pepper, medium_red_bell_pepper, white_pepper |
| tomato_sauce (Fruit) | tomato, sauce, worcestershire_sauce, tomato_soup, spaghetti_sauce | tomato, tomato_soup, tomato_juice, tomato_paste, condensed_tomato_soup |
| canola_oil (OilFat) | walnut_oil, olive_oil_flavored_cooking_spray, vegetable_oil, olive_oil, coconut_oil | walnut_oil, olive_oil_flavored_cooking_spray, vegetable_oil, olive_oil, coconut_oil |
| egg_white (Egg) | large_egg_white, egg, large_egg, hard_egg, hard_large_egg | large_egg_white, egg, large_egg, hard_egg, hard_large_egg |

## Hybrid retrieval
score = alpha*KG overlap (0.6 ingredients, 0.2 processes, 0.2 diet; query items found in recipe) + (1-alpha)*embedding cosine (mean ingredient vectors, co-occurrence source), alpha=0.5. Each hit lists the shared items. Not evaluated against relevance labels; only a demo plus unit tests.

Query: `{'ingredients': ['chicken', 'garlic', 'lemon'], 'processes': ['bake'], 'diet': ['gluten free']}`

| recipe | score | why |
|---|---|---|
| Chicken With Lemons And Olives Emshmel | 0.802 | shares 3/3 ingredients (chicken, garlic, lemon); shares 0/1 processes; dietary: glutenfree; embedding similarity 0.80 |
| Lemon-Herb Roasted Chicken | 0.704 | shares 2/3 ingredients (garlic, lemon); shares 1/1 processes (bake); dietary: glutenfree; embedding similarity 0.61 |
| Crispy Roasted Potatoes With Lemon, Garlic, And Sage | 0.698 | shares 2/3 ingredients (garlic, lemon); shares 0/1 processes; dietary: glutenfree; embedding similarity 0.80 |
| Boiled Artichokes | 0.691 | shares 2/3 ingredients (garlic, lemon); shares 0/1 processes; dietary: glutenfree; embedding similarity 0.78 |
| Chicken Hearts | 0.69 | shares 2/3 ingredients (chicken, garlic); shares 0/1 processes; dietary: glutenfree; embedding similarity 0.78 |

Note: the demo hit "Boiled Artichokes" matches only garlic+lemon, showing the embedding term can promote loosely related recipes.

## Tests
`tests/test_substitute_retrieve.py` (4 tests, synthetic index).
