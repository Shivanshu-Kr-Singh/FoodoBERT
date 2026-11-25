# Week 1 Report: RecipeNLG Dataset Understanding

**Date:** [TO FILL]  
**Author:** [TO FILL]  
**Status:** [In Progress / Complete]

---

## 1. Dataset Overview

| Property | Value |
|----------|-------|
| Name | RecipeNLG |
| Source | Kaggle (https://www.kaggle.com/datasets/saldenisov/recipenlg) |
| Original paper | Bień et al., INLG 2020 |
| Download date | [TO FILL] |
| License | CC BY-NC-SA |
| File | full_dataset.csv |
| File size | ~2.29 GB |
| Total recipes | 2,231,142 |
| Columns | 7 (id, title, ingredients, instructions, link, source, ner) |
| Missing values | 0 (confirmed) |

## 2. Source Distribution

| Source | Count | Percentage | Description |
|--------|-------|-----------|-------------|
| Gathered | [TO FILL] | ~74% | Web-scraped from cooking sites |
| Recipes1M | [TO FILL] | ~26% | Original Recipe1M+ text data |

## 3. Data Format and Schema

### Column types (after loader processing)

| Column | Raw CSV Type | Parsed Type | Unique Values |
|--------|-------------|-------------|---------------|
| id | int (unnamed col) | int | 2,231,142 |
| title | str | str | [TO FILL] |
| ingredients | str (JSON list) | list[str] | [TO FILL] |
| instructions | str (JSON list) | list[str] | [TO FILL] |
| link | str | str | 2,231,142 |
| source | str | str | 2 |
| ner | str (JSON list) | list[str] | [TO FILL] |

### Example record
```python
# [TO FILL — paste one real recipe here after loading]
```

## 4. Statistics

### Ingredient statistics
| Metric | Value |
|--------|-------|
| Total ingredient records | [TO FILL] |
| Unique ingredient strings | [TO FILL] |
| Average ingredients per recipe | [TO FILL] |
| Min ingredients per recipe | [TO FILL] |
| Max ingredients per recipe | [TO FILL] |
| Median ingredients per recipe | [TO FILL] |
| Recipes with 0 ingredients | [TO FILL] |

### Instruction statistics
| Metric | Value |
|--------|-------|
| Total instruction steps | [TO FILL] |
| Average steps per recipe | [TO FILL] |
| Min steps per recipe | [TO FILL] |
| Max steps per recipe | [TO FILL] |
| Median steps per recipe | [TO FILL] |
| Recipes with 0 steps | [TO FILL] |
| Average words per step | [TO FILL] |
| Max words per step | [TO FILL] |

### NER (extracted ingredient names) statistics
| Metric | Value |
|--------|-------|
| Total NER records | [TO FILL] |
| Unique NER terms | [TO FILL] |
| Average NER per recipe | [TO FILL] |
| Min NER per recipe | [TO FILL] |
| Max NER per recipe | [TO FILL] |
| Recipes with 0 NER | [TO FILL] |

### Top 15 ingredients (from NER column)
| Rank | Ingredient | Count |
|------|-----------|-------|
| 1 | [TO FILL] | |
| 2 | | |
| 3 | | |
| ... | | |

## 5. Example Recipes

### Example 1: Typical recipe (Gathered source)
```
[TO FILL]
```

### Example 2: Recipe1M source recipe
```
[TO FILL]
```

### Example 3: Simple recipe (few ingredients/steps)
```
[TO FILL]
```

### Example 4: Problematic recipe (issues discovered)
```
[TO FILL]
```

## 6. Problems Discovered

During manual inspection of 100 randomly sampled recipes:

| Problem Type | Count | Severity | Notes |
|-------------|-------|----------|-------|
| Empty titles | [TO FILL] | | |
| Empty instructions | [TO FILL] | | |
| Very short recipes (<2 ingredients) | [TO FILL] | | |
| HTML artifacts in text | [TO FILL] | | |
| Non-ASCII / encoding issues | [TO FILL] | | |
| Extremely long ingredient strings | [TO FILL] | | |
| Single-word instructions | [TO FILL] | | |
| Duplicate titles (41% non-unique) | Expected | LOW | Same name, different recipes — not necessarily duplicates |

### Specific observations
- [TO FILL]
- [TO FILL]
- [TO FILL]

## 7. NER vs Raw Ingredients Analysis

The NER column provides pre-extracted ingredient names (no quantities/units/states).

**Key finding:** Quantities/units/states ARE embedded in ingredient strings. The NER column strips them.

| Raw Ingredient | NER Extraction |
|---------------|----------------|
| [TO FILL] | [TO FILL] |
| [TO FILL] | [TO FILL] |
| [TO FILL] | [TO FILL] |

**Implications for the project:**
- Week 3 ingredient parser must extract qty/unit/state from raw strings
- NER column serves as validation for the parser's ingredient-name output
- NER column is a free gazetteer for Week 6 weak supervision

## 8. How Data Will Be Used

### For FoodoBERT (language model)
- **Title:** Corpus B/C, contrastive alignment view 1
- **Ingredients:** Corpus B/C, contrastive view 2, NER training
- **Instructions:** All corpus variants, primary training text, step ordering objective
- **NER:** Gazetteer for distant supervision, parser validation
- **Source:** Stratified splitting, evaluation by source

### For Ontology / Knowledge Graph
- **Title:** Recipe entity name
- **Ingredients:** hasIngredient, IngredientSpecification (qty/unit/state/name)
- **Instructions:** CookingStep extraction, CookingProcess, state transitions
- **NER:** Canonical ingredient entity names, entity resolution
- **Link:** Provenance (prov:wasDerivedFrom)

## 9. Initial Architecture Decisions

| Decision | Choice | Rationale |
|----------|--------|-----------|
| Dataset | Full RecipeNLG (2.23M) | Larger corpus = better DAPT. Contains Recipe1M+ subset for comparability. |
| Splits | Custom 80/10/10, stratified by source | No official splits exist. Stratification maintains source ratio. |
| NER column usage | Gazetteer + parser validation | Free weak supervision labels, massive time savings in Week 6 |
| Ingredient parsing | Needed (embedded in strings) | Confirmed: quantities/units/states are in free text |
| Recipe1M subset | Filterable via source column | Direct comparability with RecipeBERT without separate download |

## 10. Next Steps

- [ ] Complete this report with actual statistics (run exploration script)
- [ ] Begin Week 2: duplicate analysis (41% non-unique titles), quality deep-dive
- [ ] Create train/val/test splits with dedup-aware strategy
- [ ] Start building preprocessing pipeline based on problems discovered

---

## Appendix: Environment

```json
[TO FILL — output of record_environment(), saved to reports/week1_environment.json]
```
