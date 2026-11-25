"""Rule-based food-category lexicon and process->state map (Week 11/12).

Used for two things:
  1. assigning ingredients to FoodCategory classes (so the reasoner can derive
     dietary attributes such as VeganRecipe), and
  2. extracting the procedural state-transition DAG.

Rules are keyword based on whole tokens/phrases of the canonical ingredient
name. "Plant exceptions" (peanut butter, coconut milk, eggplant ...) are checked
first so they are not mistaken for animal products. This is a deliberately
simple, auditable rule set; its accuracy is measured in reports/week11.
"""
from __future__ import annotations

import re

# --- animal / dietary rules ------------------------------------------------
PLANT_EXCEPTIONS = [
    "peanut butter", "almond butter", "cashew butter", "nut butter", "apple butter",
    "cocoa butter", "shea butter", "butter bean", "butter lettuce", "butternut",
    "buttercup", "butterscotch", "coconut milk", "coconut cream", "almond milk",
    "soy milk", "soymilk", "oat milk", "rice milk", "cashew milk", "hemp milk",
    "milk chocolate", "cream of tartar", "eggplant", "egg noodle", "egg roll",
    "egg replacer", "vegan", "dairy-free", "dairy free", "non-dairy", "nondairy",
    "tofu", "seitan", "tempeh", "vegetable broth", "vegetable stock", "mushroom broth",
    "honeydew", "buttermilk biscuit", "sunflower butter", "margarine",
    "fish sauce vegan", "root beer", "ginger beer", "nutmeg", "pumpkin seed",
    "sea salt", "kosher salt", "salt", "cream soda", "coconut oil",
]

ANIMAL_RULES: dict[str, list[str]] = {
    "Meat": [
        "beef", "pork", "chicken", "turkey", "bacon", "ham", "sausage", "lamb",
        "veal", "steak", "ribs", "brisket", "duck", "venison", "salami",
        "pepperoni", "prosciutto", "chorizo", "meatball", "hot dog", "hotdog",
        "ground meat", "pastrami", "bologna", "liver", "goose", "rabbit",
        "mutton", "oxtail", "lard", "tallow", "suet", "bratwurst", "kielbasa",
        "gizzard", "drumstick", "wings", "roast beef", "corned beef", "spam",
        "frankfurter", "mortadella", "pancetta", "meat",
    ],
    "Seafood": [
        "fish", "salmon", "tuna", "shrimp", "prawn", "crab", "lobster", "clam",
        "oyster", "mussel", "scallop", "squid", "anchovy", "anchovies", "cod",
        "tilapia", "trout", "sardine", "halibut", "catfish", "mackerel",
        "crawfish", "crayfish", "calamari", "octopus", "haddock", "herring",
        "snapper", "bass", "swordfish", "caviar", "roe", "surimi", "seafood",
    ],
    "Dairy": [
        "milk", "cheese", "butter", "cream", "yogurt", "yoghurt", "buttermilk",
        "cheddar", "mozzarella", "parmesan", "ricotta", "feta", "gouda",
        "brie", "ghee", "whey", "casein", "custard", "half-and-half",
        "half and half", "sour cream", "cottage cheese", "mascarpone",
        "provolone", "swiss", "gruyere", "gruyère", "paneer", "kefir",
        "ice cream", "evaporated milk", "condensed milk", "velveeta",
        "cool whip", "whipped topping", "creme fraiche", "crème fraîche",
    ],
    "Egg": ["egg", "eggs", "egg yolk", "egg white", "mayonnaise", "mayo", "meringue"],
    "Honey": ["honey"],
    "AnimalDerivedOther": ["gelatin", "gelatine", "bone broth", "chicken broth",
                           "beef broth", "chicken stock", "beef stock", "bouillon",
                           "worcestershire", "isinglass", "rennet"],
}
# Animal subcategories that are NOT vegetarian-compatible
NON_VEGETARIAN = {"Meat", "Seafood"}
# bouillon / broth / gelatin / lard are non-vegetarian too
NON_VEGETARIAN_TERMS = ["gelatin", "gelatine", "chicken broth", "beef broth",
                        "chicken stock", "beef stock", "bouillon", "rennet",
                        "worcestershire", "bone broth"]

GLUTEN_TERMS = [
    "wheat", "flour", "bread", "pasta", "noodle", "spaghetti", "macaroni",
    "couscous", "barley", "rye", "semolina", "cracker", "tortilla", "pita",
    "biscuit", "cookie", "cake mix", "bulgur", "seitan", "soy sauce",
    "breadcrumb", "bread crumbs", "panko", "malt", "beer", "pretzel", "farro",
    "spelt", "lasagna", "fettuccine", "linguine", "penne", "ravioli", "orzo",
    "croissant", "bagel", "dough", "pie crust", "pizza crust", "graham",
    "oats", "oatmeal",
]
GLUTEN_EXCEPTIONS = [
    "rice flour", "almond flour", "corn flour", "coconut flour", "buckwheat",
    "gluten-free", "gluten free", "tapioca flour", "potato flour", "chickpea flour",
    "cornmeal", "rice noodle", "corn tortilla", "cornstarch", "flourless",
    "rice paper", "glass noodle", "bean thread", "sweet rice flour",
    "root beer", "ginger beer", "cocoa", "chocolate chip",
]

# --- general FoodCategory rules (first match wins, after animal rules) --------
CATEGORY_RULES: list[tuple[str, list[str]]] = [
    ("SpiceHerb", ["pepper", "cinnamon", "cumin", "paprika", "oregano", "basil",
                   "thyme", "rosemary", "parsley", "cilantro", "coriander",
                   "turmeric", "ginger", "nutmeg", "clove", "cardamom", "dill",
                   "sage", "mint", "bay leaf", "chili powder", "garlic powder",
                   "onion powder", "curry", "saffron", "vanilla", "allspice",
                   "seasoning", "spice", "mustard seed", "fennel", "tarragon",
                   "salt", "cayenne", "chives", "extract"]),
    ("OilFat", ["oil", "shortening", "margarine", "cooking spray", "lard"]),
    ("Sweetener", ["sugar", "syrup", "molasses", "sweetener", "stevia",
                   "agave", "jaggery", "candy", "marshmallow", "frosting",
                   "icing", "jam", "jelly", "preserves"]),
    ("Legume", ["bean", "lentil", "chickpea", "pea", "soy", "tofu", "tempeh",
                "edamame", "hummus", "dal"]),
    ("NutSeed", ["almond", "walnut", "pecan", "cashew", "pistachio", "hazelnut",
                 "peanut", "sesame", "sunflower seed", "pumpkin seed", "flaxseed",
                 "chia", "nuts", "pine nut", "macadamia", "coconut"]),
    ("Grain", ["rice", "flour", "bread", "pasta", "noodle", "oat", "cornmeal",
               "quinoa", "barley", "wheat", "cereal", "couscous", "tortilla",
               "cracker", "dough", "spaghetti", "macaroni", "cornstarch",
               "breadcrumb", "panko", "semolina", "bulgur", "granola"]),
    ("Fruit", ["apple", "banana", "orange", "lemon", "lime", "berry", "strawberry",
               "blueberry", "raspberry", "cherry", "peach", "pear", "plum",
               "grape", "mango", "pineapple", "melon", "raisin", "cranberry",
               "date", "fig", "apricot", "avocado", "pomegranate", "kiwi",
               "papaya", "currant", "prune", "fruit", "tomato"]),
    ("Vegetable", ["onion", "garlic", "carrot", "potato", "celery", "spinach",
                   "lettuce", "cabbage", "broccoli", "cauliflower", "mushroom",
                   "zucchini", "squash", "pumpkin", "cucumber", "corn", "kale",
                   "eggplant", "beet", "radish", "turnip", "leek", "shallot",
                   "asparagus", "olive", "pickle", "yam", "vegetable", "greens",
                   "scallion", "jalapeno", "chile", "capsicum", "okra", "sprout"]),
    ("Beverage", ["wine", "beer", "vodka", "rum", "whiskey", "brandy", "liqueur",
                  "juice", "coffee", "tea", "water", "soda", "cola", "broth",
                  "stock", "sherry", "bourbon", "tequila", "champagne"]),
    ("Condiment", ["sauce", "ketchup", "vinegar", "mustard", "mayonnaise", "dressing",
                   "salsa", "paste", "relish", "marinade", "pesto"]),
    ("BakingIngredient", ["baking powder", "baking soda", "yeast", "cocoa",
                          "chocolate", "cornstarch", "gelatin", "pectin"]),
]

_TOKEN_SPLIT = re.compile(r"[^a-zà-ÿ'&-]+")


def _has_term(name: str, term: str) -> bool:
    """Whole-word (or whole-phrase) match; allows simple plural 's'/'es'."""
    return re.search(rf"(?<![a-z]){re.escape(term)}(?:s|es)?(?![a-z])", name) is not None


def _mask(name: str, phrases: list[str]) -> str:
    for p in sorted(phrases, key=len, reverse=True):
        name = re.sub(rf"(?<![a-z]){re.escape(p)}(?:s|es)?(?![a-z])", " ", name)
    return name


def animal_categories(name: str) -> set[str]:
    """Animal-derived subcategories present in an ingredient name."""
    n = name.lower()
    n = _mask(n, PLANT_EXCEPTIONS)
    return {cat for cat, terms in ANIMAL_RULES.items() if any(_has_term(n, t) for t in terms)}


def is_non_vegetarian(name: str) -> bool:
    n = _mask(name.lower(), PLANT_EXCEPTIONS)
    cats = animal_categories(name)
    return bool(cats & NON_VEGETARIAN) or any(_has_term(n, t) for t in NON_VEGETARIAN_TERMS)


def has_gluten(name: str) -> bool:
    n = _mask(name.lower(), GLUTEN_EXCEPTIONS)
    return any(_has_term(n, t) for t in GLUTEN_TERMS)


def food_category(name: str) -> str:
    """Single primary FoodCategory label (class local name)."""
    n = name.lower()
    cats = animal_categories(name)
    for c in ("Meat", "Seafood", "Dairy", "Egg", "Honey"):
        if c in cats:
            return c
    if "AnimalDerivedOther" in cats:
        return "AnimalDerivedOther"
    for cat, terms in CATEGORY_RULES:
        if any(_has_term(n, t) for t in terms):
            return cat
    return "OtherFood"


# --- process -> resulting state map (for the state-transition DAG) ----------
# verb canonical -> (resulting state label). Only verbs that act on an
# ingredient and leave a describable state.
PROCESS_RESULT_STATE: dict[str, str] = {
    "chop": "chopped", "dice": "diced", "mince": "minced", "slice": "sliced",
    "grate": "grated", "shred": "shredded", "julienne": "julienned",
    "peel": "peeled", "core": "cored", "trim": "trimmed", "cube": "cubed",
    "quarter": "quartered", "halve": "halved", "crush": "crushed",
    "grind": "ground", "mash": "mashed", "purée": "pureed", "sift": "sifted",
    "crumble": "crumbled", "strain": "strained", "drain": "drained",
    "melt": "melted", "soften": "softened", "toast": "toasted", "roast": "roasted",
    "bake": "baked", "boil": "boiled", "simmer": "simmered", "steam": "steamed",
    "fry": "fried", "sauté": "sautéed", "stir-fry": "stir-fried", "grill": "grilled",
    "broil": "broiled", "sear": "seared", "brown": "browned", "poach": "poached",
    "braise": "braised", "blanch": "blanched", "caramelize": "caramelized",
    "caramelise": "caramelized", "marinate": "marinated", "whip": "whipped",
    "beat": "beaten", "whisk": "whisked", "knead": "kneaded", "freeze": "frozen",
    "chill": "chilled", "cool": "cooled", "refrigerate": "chilled",
    "thicken": "thickened", "reduce": "reduced", "soak": "soaked",
    "rinse": "rinsed", "season": "seasoned", "coat": "coated", "stuff": "stuffed",
    "debone": "deboned", "blend": "blended", "mix": "mixed", "combine": "combined",
}
# A cooking-state ordering used to keep the DAG acyclic: a transition may only
# move to an equal-or-later stage.  raw(0) -> prepared(1) -> cooked(2) -> finished(3)
STATE_STAGE: dict[str, int] = {}
for _s in ("chopped diced minced sliced grated shredded julienned peeled cored trimmed "
           "cubed quartered halved crushed ground mashed pureed sifted crumbled "
           "strained drained softened soaked rinsed marinated seasoned coated "
           "stuffed deboned blended mixed combined whipped beaten whisked kneaded "
           "melted").split():
    STATE_STAGE[_s] = 1
for _s in ("toasted roasted baked boiled simmered steamed fried sautéed stir-fried "
           "grilled broiled seared browned poached braised blanched caramelized "
           "thickened reduced").split():
    STATE_STAGE[_s] = 2
for _s in ("frozen chilled cooled").split():
    STATE_STAGE[_s] = 3
STATE_STAGE["raw"] = 0
