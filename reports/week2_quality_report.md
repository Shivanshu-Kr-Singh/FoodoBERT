# Week 2 Report: RecipeNLG Data Quality Prevalence

**Records analysed:** 100,000 of 2,231,142
**Sampling:** random sample, seed 42 — representative

Measured with `src/data/quality.py`. Defect classes were identified by
reading 100 sampled recipes in full during Week 1; this report establishes
how common each one is so the Week 3 pipeline can be scoped from evidence.

## Overall prevalence

| Defect class | Records | % of corpus | Occurrences |
|---|---:|---:|---:|
| corrupted_fraction_confirmed | 1,696 | 1.696% | — |
| is_stub | 98 | 0.098% | — |
| very_short_instructions | 827 | 0.827% | — |
| has_tab_chars | 682 | 0.682% | — |
| is_multi_recipe | 1,234 | 1.234% | — |
| has_mojibake | 0 | 0.000% | — |
| n_corrupted_fractions | 8,699 | 8.699% | 25,676 |
| n_ner_garbage | 10,449 | 10.449% | 12,611 |
| ner_punctuation_only | 2,016 | 2.016% | 3,205 |
| ner_unit_only | 1,588 | 1.588% | 1,621 |
| ner_unit_prefixed | 6,427 | 6.427% | 6,822 |
| ner_structural | 828 | 0.828% | 873 |
| ner_unbalanced_parens | 62 | 0.062% | 90 |
| n_ner_duplicates | 13,074 | 13.074% | 20,654 |
| instruction_in_ingredients | 139 | 0.139% | 150 |
| ingredient_in_instructions | 429 | 0.429% | 1,188 |
| n_empty_elements | 1,663 | 1.663% | 5,591 |
| n_orphan_punctuation | 897 | 0.897% | 1,046 |
| n_header_steps | 2,380 | 2.380% | 3,522 |
| n_ocr_artifacts | 13 | 0.013% | 13 |
| n_truncated_strings | 5,008 | 5.008% | 8,282 |
| n_ghost_ingredients | 33,746 | 33.746% | 48,865 |

**Records with at least one critical issue:** 12,738 (12.738%)

## Corrupted fractions

Fraction slashes were deleted from the ingredients field, so `12 cup` means
half a cup. A naive parser reads it as twelve cups, a 24x error.

- Records affected: **8,699** (8.699%)
- Total corrupted quantities: **25,676**
- Cross-validated against instruction text: **1,696**

### Top domains by corruption rate (min 100 records)

| Domain | Records | Affected | Rate |
|---|---:|---:|---:|
| food.com | 22,475 | 7,465 | 33.215% |
| vegetariantimes.com | 205 | 58 | 28.293% |
| delish.com | 184 | 44 | 23.913% |
| recipeland.com | 1,072 | 251 | 23.414% |
| cooking.nytimes.com | 686 | 144 | 20.991% |
| lovefood.com | 101 | 7 | 6.931% |
| tastykitchen.com | 3,441 | 236 | 6.858% |
| seriouseats.com | 602 | 15 | 2.492% |
| food52.com | 2,174 | 52 | 2.392% |
| epicurious.com | 5,735 | 122 | 2.127% |
| cookstr.com | 377 | 7 | 1.857% |
| recipes-plus.com | 972 | 16 | 1.646% |
| chowhound.com | 246 | 4 | 1.626% |
| foodnetwork.com | 2,273 | 36 | 1.584% |
| foodrepublic.com | 114 | 1 | 0.877% |

## NER gazetteer garbage

The NER column is the planned Week 6 weak-supervision label source, so
these defects would propagate directly into training labels.

| Category | Records | % of corpus |
|---|---:|---:|
| punctuation / too short | 2,016 | 2.016% |
| bare unit as ingredient | 1,588 | 1.588% |
| unit prefix on real food | 6,427 | 6.427% |
| section header as food | 828 | 0.828% |
| unterminated parenthesis | 62 | 0.062% |
| duplicate terms in record | 13,074 | 13.074% |

### Most frequent garbage terms

| Term | Occurrences |
|---|---:|
| `¼` | 1,887 |
| `cloves` | 916 |
| `T` | 381 |
| `Topping` | 234 |
| `topping` | 181 |
| `_____` | 160 |
| `rolls` | 156 |
| `O` | 149 |
| `Ingredients` | 141 |
| `clove` | 127 |
| `+` | 124 |
| `'S` | 107 |
| `handful` | 79 |
| `roll` | 76 |
| `¾` | 57 |
| `I` | 54 |
| `TOPPING` | 41 |
| `toppings` | 40 |
| `N` | 39 |
| `bottles` | 37 |
| `Accompaniment` | 37 |
| `INGREDIENTS` | 36 |
| `Topping:` | 36 |
| `liter` | 36 |
| `ingredients` | 34 |
| `If` | 30 |
| `head` | 29 |
| `stalks` | 24 |
| `Handful` | 24 |
| `Toppings` | 22 |

## Encoding: correcting the Week 1 false alarm

- Legitimate culinary Unicode: **25,055** (25.055%) — not a defect
- Genuine mojibake: **0** (0.000%) — real damage

Week 1 flagged 549,576 records (24.6%) as `non_ascii_chars` at HIGH
severity. Those were degree symbols, accented culinary terms and vulgar
fractions. The counter has been split so the two are no longer conflated.

## By source

| Defect class | Gathered | Recipes1M |
|---|---:|---:|
| corrupted fractions | 488 (0.662%) | 8,211 (31.181%) |
| NER punctuation garbage | 1,781 (2.418%) | 235 (0.892%) |
| NER structural garbage | 664 (0.901%) | 164 (0.623%) |
| stubs | 80 (0.109%) | 18 (0.068%) |
| instr in ingredients | 56 (0.076%) | 83 (0.315%) |
| ingr in instructions | 249 (0.338%) | 180 (0.684%) |
| multi-recipe | 833 (1.131%) | 401 (1.523%) |
| mojibake | 0 (0.000%) | 0 (0.000%) |

## By domain (top 25, min 100 records)

| Domain | Records | Fractions | Stubs | NER garbage | OCR | Critical |
|---|---:|---:|---:|---:|---:|---:|
| cookbooks.com | 40,133 | 0.33% | 0.04% | 7.49% | 0.00% | 1.58% |
| food.com | 22,475 | 33.22% | 0.07% | 8.53% | 0.04% | 35.59% |
| epicurious.com | 5,735 | 2.13% | 0.40% | 16.79% | 0.05% | 14.07% |
| tastykitchen.com | 3,441 | 6.86% | 0.12% | 42.55% | 0.00% | 38.80% |
| allrecipes.com | 2,933 | 0.44% | 0.00% | 11.97% | 0.00% | 2.49% |
| myrecipes.com | 2,921 | 0.79% | 0.03% | 5.72% | 0.00% | 3.15% |
| cookpad.com | 2,705 | 0.15% | 0.15% | 14.23% | 0.00% | 3.92% |
| cookeatshare.com | 2,654 | 0.83% | 0.11% | 8.93% | 0.00% | 4.26% |
| tasteofhome.com | 2,366 | 0.63% | 0.00% | 4.86% | 0.04% | 3.51% |
| yummly.com | 2,321 | 0.82% | 0.82% | 8.88% | 0.00% | 5.08% |
| foodnetwork.com | 2,273 | 1.58% | 0.04% | 9.41% | 0.00% | 10.91% |
| food52.com | 2,174 | 2.39% | 0.28% | 19.04% | 0.00% | 10.21% |
| kraftrecipes.com | 1,890 | 0.48% | 0.00% | 15.61% | 0.00% | 11.53% |
| recipeland.com | 1,072 | 23.41% | 0.09% | 6.90% | 0.00% | 24.72% |
| recipes-plus.com | 972 | 1.65% | 0.00% | 16.77% | 0.00% | 3.40% |
| cooking.nytimes.com | 686 | 20.99% | 0.15% | 12.24% | 0.00% | 22.16% |
| foodandwine.com | 675 | 0.30% | 0.00% | 6.22% | 0.00% | 1.93% |
| seriouseats.com | 602 | 2.49% | 0.00% | 16.45% | 0.00% | 6.15% |
| foodgeeks.com | 398 | 0.25% | 0.00% | 10.80% | 0.00% | 4.52% |
| cookstr.com | 377 | 1.86% | 0.00% | 14.85% | 0.00% | 4.24% |
| chowhound.com | 246 | 1.63% | 0.00% | 11.38% | 0.00% | 7.32% |
| online-cookbook.com | 233 | 0.00% | 0.43% | 9.01% | 0.00% | 3.43% |
| vegetariantimes.com | 205 | 28.29% | 0.00% | 18.05% | 0.00% | 29.27% |
| delish.com | 184 | 23.91% | 0.00% | 16.30% | 0.00% | 23.91% |
| landolakes.com | 114 | 0.00% | 0.00% | 2.63% | 0.00% | 2.63% |

## Corpus loss under filtering strategies

| Strategy | Description | Dropped | Retained |
|---|---|---:|---:|
| A | drop stubs only | 98 (0.098%) | 99,902 |
| B | drop stubs + multi-recipe + field contamination | 1,877 (1.877%) | 98,123 |
| C | B + unconfirmed corrupted fractions | 8,773 (8.773%) | 91,227 |

Corrupted fractions are repairable in place via `src/data/repair.py`, so
strategy C is a conservative upper bound rather than a recommendation.

## Recommended Week 3 actions

1. **Repair fractions before any quantity parsing.** 8,699 records (8.699%) carry at least one corrupted quantity. Apply `repair_fractions` at high confidence and keep the originals for the Week 14 ablation.
2. **Clean the NER gazetteer before Week 6.** 10,449 records (10.449%) contain at least one defective term. Run `clean_ner_list` and keep the dropped-term log.
3. **Filter stubs from the pretraining corpus.** 98 records have no usable method and contribute no culinary language.
4. **Quarantine multi-recipe records.** 1,234 records hold several recipes at once and would produce nonsense nodes in the Week 12 KG.
5. **No mojibake found.** Preserve culinary Unicode as-is; the Week 1 non-ASCII alarm was a false positive.
6. **Treat ghost ingredients as signal, not just noise.** They are exactly the inconsistency the Week 13 neuro-symbolic validation loop is designed to catch.
