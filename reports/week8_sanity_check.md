# FoodoBERT v1 — Qualitative MLM Sanity Check

| Prompt | Expectation | BERT-base top-5 | FoodoBERT-v1 top-5 |
| --- | --- | --- | --- |
| `Add the [MASK] to the pan.` | an ingredient | water(0.074), sauce(0.0627), salt(0.0529), oil(0.0429), sugar(0.0368) | butter(0.2021), oil(0.1401), water(0.1015), mixture(0.0356), sauce(0.0336) |
| `[MASK] the onions until golden.` | a cooking verb (sauté / fry / cook / brown) | keep(0.0524), peel(0.0505), boil(0.0437), cut(0.0331), add(0.032) | cook(0.8225), fry(0.0467), sweat(0.0231), heat(0.0144), turn(0.0111) |
| `Cut the [MASK] into small pieces.` | a food item | wood(0.0635), paper(0.0421), leaves(0.0219), meat(0.0201), bark(0.0188) | meat(0.216), chicken(0.0776), fruit(0.0645), bread(0.0386), candy(0.0365) |
| `Bake the [MASK] for 20 minutes.` |  | bread(0.1514), cake(0.1207), dough(0.101), cookies(0.0698), food(0.033) | oven(0.3895), microwave(0.0614), 350(0.0355), crust(0.0278), bread(0.0205) |
| `Season with salt and [MASK].` |  | pepper(0.2894), water(0.1228), vinegar(0.0884), salt(0.0443), wine(0.0198) | pepper(0.9981), sugar(0.0003), vinegar(0.0002), fat(0.0002), garlic(0.0001) |
