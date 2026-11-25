# RecipeNLG Data Dictionary

## Dataset Metadata

| Property | Value |
|----------|-------|
| **Dataset** | RecipeNLG |
| **Source** | Kaggle — https://www.kaggle.com/datasets/saldenisov/recipenlg |
| **Original paper** | Bień et al., INLG 2020 (Poznań University of Technology) |
| **Download date** | [TO FILL] |
| **License** | CC BY-NC-SA |
| **Total recipes** | 2,231,142 |
| **File** | full_dataset.csv (~2.29 GB) |
| **Format** | CSV with JSON-encoded list columns |
| **Missing values** | Zero (confirmed across all columns) |
| **Sources** | Gathered: ~74%, Recipes1M: ~26% |

## Schema

| Column | Raw Name | Normalized Name | Type (raw CSV) | Type (parsed) | Unique Values | Description |
|--------|----------|-----------------|----------------|---------------|---------------|-------------|
| 0 | (unnamed) | `id` | int | int | 2,231,142 | Sequential row identifier |
| 1 | `title` | `title` | str | str | 1,312,871 | Recipe name |
| 2 | `ingredients` | `ingredients` | str (JSON list) | list[str] | 2,226,362 | Ingredient strings with quantities |
| 3 | `directions` | `instructions` | str (JSON list) | list[str] | 2,211,644 | Cooking instruction steps |
| 4 | `link` | `link` | str | str | 2,231,142 | Source URL |
| 5 | `source` | `source` | str | str | 2 | "Gathered" or "Recipes1M" |
| 6 | `NER` | `ner` | str (JSON list) | list[str] | 2,133,496 | Extracted ingredient names (no qty/unit) |

## Column Details

### id (int)
- **Description:** Unique sequential row identifier (0 to 2,231,141)
- **Example:** `0`, `1`, `2231141`
- **Missingness:** 0%
- **FoodoBERT use:** Dedup key, split control, entity URI
- **Ontology use:** Recipe entity identifier

### title (str)
- **Description:** Recipe name/title
- **Example:** `"No-Bake Nut Cookies"`, `"Chicken Curry"`
- **Missingness:** 0% (but some are empty strings)
- **Unique:** 1,312,871 (41% have non-unique titles)
- **FoodoBERT use:** Corpus (all variants), contrastive view
- **Ontology use:** Recipe.name

### ingredients (list[str])
- **Description:** List of ingredient strings including quantities, units, and preparation states
- **Example:** `["2 lbs boneless chicken thighs", "1 large onion, diced", "1 tbsp garam masala"]`
- **Raw format in CSV:** JSON-encoded string: `'["2 lbs boneless chicken thighs", ...]'`
- **Missingness:** 0%
- **FoodoBERT use:** Corpus B/C, NER training, contrastive view, ingredient parsing
- **Ontology use:** hasIngredient, IngredientSpecification (qty/unit/state/name)
- **Key observation:** Quantities, units, and states are EMBEDDED in strings (not structured)

### instructions (list[str]) — renamed from `directions`
- **Description:** List of cooking instruction step strings
- **Example:** `["Heat oil in a large pan.", "Add diced onion and cook until golden."]`
- **Raw format in CSV:** JSON-encoded string: `'["Heat oil in a large pan.", ...]'`
- **Missingness:** 0% (but some are empty lists `[]`)
- **FoodoBERT use:** Corpus A/B/C, NER training, step ordering objective
- **Ontology use:** hasStep, CookingProcess extraction, state transitions

### link (str)
- **Description:** Source URL where the recipe was scraped from
- **Example:** `"www.cookbooks.com/Recipe-Details.aspx?id=44874"`
- **Missingness:** 0%
- **Unique:** 2,231,142 (every recipe has a unique URL)
- **FoodoBERT use:** Not used in training
- **Ontology use:** Provenance (prov:wasDerivedFrom)

### source (str)
- **Description:** Origin of the recipe record
- **Values:** `"Gathered"` (~74%) or `"Recipes1M"` (~26%)
- **Missingness:** 0%
- **FoodoBERT use:** Stratified splitting, source-specific evaluation, RecipeBERT comparability
- **Ontology use:** Provenance metadata

### ner (list[str]) — renamed from `NER`
- **Description:** Pre-extracted ingredient names WITHOUT quantities, units, or preparation states
- **Example:** `["brown sugar", "milk", "vanilla", "nuts", "butter"]`
- **Raw format in CSV:** JSON-encoded string: `'["brown sugar", "milk", ...]'`
- **Missingness:** 0%
- **Unique:** 2,133,496 distinct NER lists
- **FoodoBERT use:** FREE gazetteer for Week 6 weak supervision, validation of ingredient parser
- **Ontology use:** Canonical ingredient entity names, entity resolution

## Relationships

```
Recipe (id)
│
├── has title         → string (recipe name)
├── has ingredients   → list[string]
│   └── each string contains: [quantity] [unit] [state] ingredient_name
│       Example: "2 tbsp finely chopped onion"
│                 qty  unit  state      name
├── has instructions  → list[string] (ordered cooking steps)
├── has link          → string (source URL, provenance)
├── has source        → "Gathered" | "Recipes1M"
└── has ner           → list[string] (cleaned ingredient names only)
    └── Maps to: ingredient_name from the ingredients field
```

## Key Answered Questions

**Q: Are quantities/units/states structured or embedded?**
- **A: EMBEDDED.** The `ingredients` column contains free-text strings like `"2 tbsp finely chopped onion"`. However, the `ner` column provides the extracted ingredient NAME separately (`"onion"`). This means:
  - Week 3 ingredient parser must extract qty/unit/state from strings
  - The NER column serves as validation/ground truth for the ingredient name extraction
  - This is the typical pattern for recipe datasets

**Q: Is there an official train/val/test split?**
- **A: NO.** We create our own with stratification by source. See `create_splits()` in `src/data/loader.py`.

**Q: What's the relationship between ingredients and NER?**
- **A:** NER is a SUBSET of information from ingredients. It contains only the ingredient names, stripped of quantities, units, and preparation states. Example:
  - ingredients: `"1/2 c. firmly packed brown sugar"`
  - ner: `"brown sugar"`

## Field Usage Mapping

| Field | FoodoBERT Corpus | FoodoBERT NER | Contrastive | Ontology/KG | Evaluation |
|-------|-----------------|---------------|-------------|-------------|------------|
| title | ✓ (B, C) | — | ✓ (view 1) | Recipe.name | — |
| ingredients | ✓ (B, C) | training data | ✓ (view 2) | IngredientSpec | — |
| instructions | ✓ (A, B, C) | training data | ✓ (view 3) | CookingStep | — |
| ner | — | gazetteer/labels | — | Entity resolution | Gold ingredient names |
| source | — | — | — | Provenance | Stratification |
| link | — | — | — | Provenance | — |
| id | — | — | — | Entity URI | Split control |

## Source Distribution

| Source | Count | Percentage | Description |
|--------|-------|-----------|-------------|
| Gathered | ~1,651,000 | ~74% | Web-scraped from multiple cooking sites |
| Recipes1M | ~580,000 | ~26% | Original Recipe1M+ text data |

## Notes and Observations

*[TO FILL after running exploration script]*

- Title duplicates: ~41% non-unique — requires careful dedup analysis
- NER column is a massive head start for weak supervision (Week 6)
- Zero missing data simplifies pipeline significantly
- Some recipes have empty instruction lists (need to quantify)
- Unicode characters present (e.g., degree symbols: `275°`)
