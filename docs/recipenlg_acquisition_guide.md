# RecipeNLG Dataset Acquisition Guide

## Overview

**RecipeNLG** is the largest publicly available recipe text dataset, developed by Poznań University of Technology. It is an expansion of Recipe1M+, containing over **2.23 million** recipes with structured text data.

Key advantages:
- **2x larger** than Recipe1M+ (2.23M vs ~1M recipes)
- **Publicly accessible** on Kaggle (immediate download)
- **Includes Recipe1M+ subset** (26% of records, marked via `source` column)
- **Pre-extracted NER labels** — cleaned ingredient names already available
- **Text-focused** — no image dependencies
- **Zero missing values** across all columns

## Download

### Option A: Kaggle CLI (recommended)

```bash
# Install kaggle CLI if needed
pip install kaggle

# Set up Kaggle API credentials:
# 1. Go to https://www.kaggle.com/settings → API → Create New Token
# 2. Place kaggle.json in ~/.kaggle/ (macOS/Linux) or C:\Users\<user>\.kaggle\ (Windows)
# 3. chmod 600 ~/.kaggle/kaggle.json (macOS/Linux only)

# Download
kaggle datasets download -d saldenisov/recipenlg -p dataset/
unzip dataset/recipenlg.zip -d dataset/
```

### Option B: Manual download

1. Go to: **https://www.kaggle.com/datasets/saldenisov/recipenlg**
2. Sign in with a free Kaggle account
3. Click "Download" (downloads a zip file)
4. Extract the zip
5. Place `full_dataset.csv` in the `dataset/` folder at the project root

### Verify file placement

```
BTP/
├── dataset/
│   └── full_dataset.csv    (~2.29 GB)
├── src/
├── tests/
...
```

### Verify with the loader

```python
from src.data.loader import load_recipenlg

# Quick test (first 1000 rows)
df = load_recipenlg(nrows=1000)
print(f"Loaded {len(df)} recipes")
print(df.columns.tolist())
print(df["source"].value_counts())
```

## Dataset Structure

### File: `full_dataset.csv` (~2.29 GB)

| Column | Type | Description | Example |
|--------|------|-------------|---------|
| (index) | int | Row identifier | `0` |
| `title` | str | Recipe name | `"No-Bake Nut Cookies"` |
| `ingredients` | str (JSON list) | Ingredients with quantities | `'["1 c. brown sugar", ...]'` |
| `directions` | str (JSON list) | Cooking steps | `'["Mix brown sugar...", ...]'` |
| `link` | str | Source URL | `"www.cookbooks.com/..."` |
| `source` | str | Origin | `"Gathered"` or `"Recipes1M"` |
| `NER` | str (JSON list) | Extracted ingredient names | `'["brown sugar", "milk"]'` |

### Format notes

- **`ingredients`, `directions`, `NER`** are JSON-encoded strings in the CSV. Our loader parses them into Python lists automatically.
- **`source`** distinguishes Recipe1M+ data (26%) from newly gathered data (74%).
- **No official train/val/test split** — we create our own using `create_splits()`.

### Example record (after parsing)

```python
{
    "id": 0,
    "title": "No-Bake Nut Cookies",
    "ingredients": [
        "1 c. firmly packed brown sugar",
        "1/2 c. evaporated milk",
        "1/2 tsp. vanilla",
        "1/2 c. broken nuts (pecans)",
        "2 Tbsp. butter or margarine",
        "3 1/2 c. bite size shredded rice biscuits"
    ],
    "instructions": [
        "In a heavy 2-quart saucepan, mix brown sugar, nuts, evaporated milk and butter.",
        "Stir over medium heat until mixture bubbles all over top.",
        "Boil and stir 5 minutes more. Take off heat.",
        "Stir in vanilla and cereal; mix well.",
        "Using 2 teaspoons, drop and shape into 30 clusters on wax paper.",
        "Let stand until firm, about 30 minutes."
    ],
    "link": "www.cookbooks.com/Recipe-Details.aspx?id=44874",
    "source": "Gathered",
    "ner": ["brown sugar", "milk", "vanilla", "nuts", "butter",
            "bite size shredded rice biscuits"]
}
```

## Source Distribution

| Source | Count | Percentage | Description |
|--------|-------|-----------|-------------|
| Gathered | ~1,650,000 | ~74% | Web-scraped from cooking sites |
| Recipes1M | ~581,000 | ~26% | Original Recipe1M+ text data |

## Relationship to Recipe1M+

RecipeNLG is a **superset** that includes Recipe1M+ text data:
- We use the **full RecipeNLG** (2.23M recipes) as our primary training corpus
- We can filter `source == "Recipes1M"` for direct comparison with RecipeBERT
- This gives us both a larger training corpus AND a comparability path to prior work

## License and Citation

**License:** CC BY-NC-SA (non-commercial, share-alike)

**Citation:**

```bibtex
@inproceedings{bien-etal-2020-recipenlg,
    title = "{R}ecipe{NLG}: A Cooking Recipes Dataset for Semi-Structured Text Generation",
    author = "Bie{\'n}, Micha{\l} and Gilski, Micha{\l} and Maciejewska, Martyna
              and Taisner, Wojciech and Wisniewski, Dawid and Lawrynowicz, Agnieszka",
    booktitle = "Proceedings of the 13th International Conference on Natural Language Generation",
    year = "2020",
    pages = "22--28",
    publisher = "Association for Computational Linguistics",
}
```

## Week 1 Checklist

After downloading, verify and record:

- [ ] File exists at `dataset/full_dataset.csv`
- [ ] File size ~2.29 GB
- [ ] `load_recipenlg(nrows=5)` works without errors
- [ ] 7 columns present after loading
- [ ] Source distribution matches expected (~74/26 split)
- [ ] Run `python notebooks/01_recipe1m_exploration.py --quick` for initial stats

## Troubleshooting

**Kaggle CLI says "403 Forbidden":**
- Ensure `kaggle.json` is in the right location and has correct permissions
- Re-download the token from Kaggle settings

**CSV too large to load on 8GB Mac:**
- Use `nrows` parameter: `load_recipenlg(nrows=100000)` for 100K rows
- Full load uses ~4-5GB RAM; close other apps if on 8GB machine
- For 16GB: loads comfortably in ~30-60 seconds

**JSON parsing errors:**
- Our loader uses `ast.literal_eval` with error handling
- Failed parses return empty lists — check the warning log for counts
- Run exploration script to quantify parse failures

**Unzip issues on Windows:**
- Use 7-Zip instead of built-in Windows extractor for large files
- Or use Python: `import zipfile; zipfile.ZipFile('file.zip').extractall('dataset/')`
