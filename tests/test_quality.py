"""Tests for RecipeNLG data quality detectors.

Fixtures use verbatim strings from the Week 1 manual inspection of 100
sampled recipes, so these tests encode ground truth we actually verified.
Recipe IDs are cited in comments for traceability.
"""

import pandas as pd
import pytest

from src.data.quality import (
    assess_dataframe,
    assess_record,
    cross_validate_fractions,
    detect_corrupted_fractions,
    detect_encoding_issues,
    detect_field_contamination,
    detect_ghost_ingredients,
    detect_header_as_step,
    detect_malformed_array,
    detect_multi_recipe,
    detect_ner_garbage,
    detect_ocr_artifacts,
    detect_stub_recipe,
    detect_truncated_text,
    extract_domain,
    summarize_assessment,
)


class TestDetectCorruptedFractions:
    """Fraction slash deletion, the most damaging defect in RecipeNLG."""

    # --- Positive cases, all from real records ---

    def test_mixed_number_missing_slash(self):
        """Recipe 1774769: "1 12 cups" means 1 1/2 cups."""
        findings = detect_corrupted_fractions("1 12 cups all-purpose flour")
        assert len(findings) == 1
        assert findings[0]["confidence"] == "high"
        assert findings[0]["suggested"] == "1 1/2 cups"

    def test_bare_fraction_two_thirds(self):
        """Recipe 1774769: "23 cup butter" means 2/3 cup."""
        findings = detect_corrupted_fractions("23 cup butter, chilled and cut into chunks")
        assert len(findings) >= 1
        assert findings[0]["confidence"] == "high"
        assert "2/3" in findings[0]["suggested"]

    def test_bare_fraction_small_unit(self):
        """Recipe 1906021: 14 teaspoons of anything is implausible."""
        findings = detect_corrupted_fractions("14 teaspoon baking soda")
        assert len(findings) >= 1
        assert findings[0]["confidence"] == "high"
        assert "1/4" in findings[0]["suggested"]

    def test_glued_mixed_number(self):
        """Recipe 1377734: "11/2 teaspoons" means 1 1/2, space was deleted."""
        findings = detect_corrupted_fractions("11/2 teaspoons coarse salt")
        assert len(findings) >= 1
        assert findings[0]["confidence"] == "high"
        assert findings[0]["suggested"] == "1 1/2"

    def test_singular_cup_is_high_confidence(self):
        """Recipe 1774769: singular "cup" with a plural quantity is a grammar tell."""
        findings = detect_corrupted_fractions("12 cup icing sugar")
        assert len(findings) >= 1
        assert findings[0]["confidence"] == "high"
        assert "1/2" in findings[0]["suggested"]

    def test_plural_cups_is_medium_confidence(self):
        """"12 cups water" could legitimately be twelve cups."""
        findings = detect_corrupted_fractions("12 cups water")
        assert len(findings) >= 1
        assert findings[0]["confidence"] == "medium"

    def test_multiple_findings_in_one_string(self):
        """Recipe 1805102: "13 cup butter or 13 cup margarine"."""
        findings = detect_corrupted_fractions("13 cup butter or 13 cup margarine")
        assert len(findings) == 2

    @pytest.mark.parametrize(
        "text,expected_fraction",
        [
            ("12 cup rice, uncooked", "1/2"),  # recipe 2187257
            ("13 cup flour", "1/3"),  # recipe 2187257
            ("34 cup buttermilk", "3/4"),  # recipe 1906021
            ("13 cup water warm", "1/3"),  # recipe 2179744
            ("12 cup skim milk powder", "1/2"),  # recipe 1805102
        ],
    )
    def test_real_corrupted_records(self, text, expected_fraction):
        findings = detect_corrupted_fractions(text)
        assert findings, f"expected a finding for {text!r}"
        assert expected_fraction in findings[0]["suggested"]

    # --- False-positive guards. Corrupting clean data is worse than
    # --- leaving corruption in place, so these are mandatory.

    def test_guard_genuine_count_with_no_unit(self):
        """Recipe 1610498: "12 jalapenos LARGE" is genuinely twelve jalapenos."""
        assert detect_corrupted_fractions("12 jalapenos LARGE") == []

    def test_guard_legitimate_can_size(self):
        """"14 oz. can" is a real can size; weight units must not trigger."""
        assert detect_corrupted_fractions("14 oz. can tomatoes") == []

    def test_guard_multiple_cans_of_fixed_size(self):
        """"2 12 oz. cans" means two twelve-ounce cans, not 2 1/2 ounces."""
        assert detect_corrupted_fractions("2 12 oz. cans tomatoes") == []

    @pytest.mark.parametrize(
        "text",
        [
            "12 large mushrooms, 1 1/2 to 2 inches in diameter",  # recipe 1672111
            "12 large mushrooms",
            "2 eggs",
            "1/2 cup sugar",
            "3 cups chicken broth",
            "30 regular marshmallows",  # recipe 178984
            "90 pecan halves (about 1 1/2 c.)",  # recipe 745320
            "2 1/4 cups flour",
            "8-1/2 teaspoons honey, divided",  # recipe 1530671
            "1-3/4 cup Flour",  # recipe 1563945
            "1 (16 oz.) bottle ketchup",
            "12 slices Texas toast bread",  # recipe 1632674
        ],
    )
    def test_guard_clean_strings_untouched(self, text):
        assert detect_corrupted_fractions(text) == [], f"false positive on {text!r}"

    def test_handles_empty_and_none(self):
        assert detect_corrupted_fractions("") == []
        assert detect_corrupted_fractions(None) == []


class TestCrossValidateFractions:
    """Confirming corruption against fractions retained in the instructions."""

    def test_confirms_from_instruction_text(self):
        """Recipe 1774769: ingredients corrupted, instructions intact."""
        ingredients = ["1 12 cups all-purpose flour", "13 cup all-purpose flour"]
        instructions = [
            "Meanwhile, in a medium-size bowl, stir 1/2 cup flour with the oats.",
            "In a large bowl, stir the caramel sauce with 1/3 cup flour.",
        ]
        findings = cross_validate_fractions(ingredients, instructions)
        assert any(f["confirmed"] for f in findings)

    def test_unconfirmed_when_instructions_silent(self):
        findings = cross_validate_fractions(
            ["12 cup icing sugar"], ["Mix everything together and bake."]
        )
        assert findings
        assert not any(f["confirmed"] for f in findings)

    def test_records_source_ingredient(self):
        findings = cross_validate_fractions(["14 teaspoon salt"], [])
        assert findings[0]["ingredient"] == "14 teaspoon salt"


class TestDetectNerGarbage:
    """Defects in the NER column, our planned Week 6 gazetteer."""

    def test_vulgar_fraction_is_punctuation_only(self):
        """Recipes 1578268 and 1547470 both emit the character U+00BC."""
        result = detect_ner_garbage(["\u00bc", "Honey", "Butter"])
        assert result["punctuation_only"] == ["\u00bc"]

    def test_curly_possessive_fragment(self):
        """Recipe 1603141: "Nestle's" left behind U+2019 + s."""
        result = detect_ner_garbage(["flour", "\u2019s", "bacon"])
        assert result["punctuation_only"] == ["\u2019s"]

    def test_plus_sign(self):
        """Recipe 2046401: "1 c. + 3/4 teaspoon Sugar" emitted "+"."""
        result = detect_ner_garbage(["Pie Shell", "eggs", "+", "Salt"])
        assert result["punctuation_only"] == ["+"]

    def test_unit_only_roll(self):
        """Recipe 507774: "1 roll Ritz crackers" emitted just "roll"."""
        result = detect_ner_garbage(["roll", "almonds"])
        assert result["unit_only"] == ["roll"]

    def test_unit_only_bottles(self):
        """Recipes 1589700 and 64583 both emitted "bottles"."""
        result = detect_ner_garbage(["bottles", "wieners"])
        assert result["unit_only"] == ["bottles"]

    def test_structural_header(self):
        """Recipe 1305606 had "Ingredients:" as ingredient #1."""
        result = detect_ner_garbage(["Ingredients", "rice", "scallions"])
        assert result["structural"] == ["Ingredients"]

    def test_structural_accompaniment(self):
        """Recipe 1905565: "Accompaniment: freshly grated Parmesan"."""
        result = detect_ner_garbage(["Accompaniment", "pasta"])
        assert result["structural"] == ["Accompaniment"]

    def test_unbalanced_parentheses(self):
        """Recipe 978340 emitted "cream of mushroom soup (Campbell"."""
        result = detect_ner_garbage(["cream of mushroom soup (Campbell", "salsa"])
        assert result["unbalanced_parens"] == ["cream of mushroom soup (Campbell"]

    def test_unit_prefixed_terms(self):
        """Recipe 1608734: "2 stalks celery" emitted "stalks celery"."""
        result = detect_ner_garbage(
            ["stalks celery", "handful grape tomatoes", "clove garlic"]
        )
        assert len(result["unit_prefixed"]) == 3

    def test_duplicates_are_case_insensitive(self):
        """Recipe 1691409 repeats Flour/Sugar/Salt/Vanilla across three recipes."""
        result = detect_ner_garbage(["flour", "Flour", "FLOUR"])
        assert result["duplicates"] == ["flour"]

    def test_short_real_foods_are_allowlisted(self):
        result = detect_ner_garbage(["ham", "egg", "oil", "rum", "soy"])
        assert result["single_char"] == []

    def test_empty_list(self):
        result = detect_ner_garbage([])
        assert all(v == [] for v in result.values())


class TestDetectStubRecipe:
    """Paywall and referral stubs where the method is absent."""

    def test_paywall_stub(self):
        """Recipe 1632674: nine ingredients, no method."""
        result = detect_stub_recipe(["Read full directions at 5boysbaker.com"])
        assert result["is_stub"] is True
        assert result["reason"] is not None

    def test_normal_recipe_is_not_stub(self):
        result = detect_stub_recipe(
            [
                "Heat oil in a large pan over medium-high heat.",
                "Add diced onion and cook until golden brown.",
                "Add chicken and coconut milk, simmer 25 minutes.",
            ]
        )
        assert result["is_stub"] is False

    def test_minimal_legitimate_recipe_is_not_stub(self):
        """Recipe 140310 "Bachelor's Soup" is terse but genuine."""
        result = detect_stub_recipe(["Mix in saucepan and heat."])
        assert result["is_stub"] is False
        assert result["very_short"] is True

    def test_empty_instructions_is_stub(self):
        result = detect_stub_recipe([])
        assert result["is_stub"] is True
        assert result["reason"] == "no_instructions"


class TestDetectFieldContamination:
    """Content that landed in the wrong column."""

    def test_instruction_text_inside_ingredients(self):
        """Recipe 1929529 ingredient #7 contains a Preheat instruction."""
        result = detect_field_contamination(
            ["1 1/2 tsp salt", "2 tsp salt Preheat the oven to 325 degrees F."], []
        )
        assert len(result["instruction_in_ingredients"]) == 1

    def test_preparation_participles_are_not_contamination(self):
        """Guard: "diced" and "cooked and drained" are normal ingredient notes."""
        result = detect_field_contamination(
            [
                "1 large onion, diced",
                "2 lbs chicken, cooked and drained",
                "1 cup rice, uncooked",
                "3 cloves garlic, minced",
                "2 cups strawberries, cleaned and hulled",
            ],
            [],
        )
        assert result["instruction_in_ingredients"] == []

    def test_bulleted_ingredient_in_instructions(self):
        """Recipe 1345812 opens its instructions with a condiment list."""
        result = detect_field_contamination(
            [], ["The condiments:", "- Large prawns, fried in batter"]
        )
        assert len(result["ingredient_in_instructions"]) == 1

    def test_quantity_line_in_instructions(self):
        """Recipe 1059409 embeds a second ingredient list in its method."""
        result = detect_field_contamination([], ["4 teaspoons water."])
        assert len(result["ingredient_in_instructions"]) == 1

    def test_real_instruction_not_flagged(self):
        result = detect_field_contamination(
            [], ["Add 2 cups of flour and stir until the mixture is smooth."]
        )
        assert result["ingredient_in_instructions"] == []


class TestDetectMalformedArray:
    """Structural damage inside list columns."""

    def test_empty_interleaved_elements(self):
        """Recipe 1334975 has empty strings between every real step."""
        result = detect_malformed_array(
            ["Mix all dry ingredients in a bowl.", "", "Add crisco and cut in.", ""]
        )
        assert result["empty_elements"] == 2

    def test_tab_characters(self):
        """Recipe 1274133 prefixes every ingredient with a literal tab."""
        result = detect_malformed_array(["\t3/4 pound center-cut salmon fillet"])
        assert result["tab_chars"] == 1

    def test_orphan_punctuation_step(self):
        """Recipe 2187257 has a step that is only ")."."""
        result = detect_malformed_array(["Then whisk in the eggs.", ")."])
        assert result["orphan_punctuation"] == [")."]

    def test_clean_array(self):
        result = detect_malformed_array(["Heat oil.", "Add onions."])
        assert result["empty_elements"] == 0
        assert result["tab_chars"] == 0
        assert result["orphan_punctuation"] == []


class TestDetectHeaderAsStep:
    """Headers, separators and attributions captured as instruction steps."""

    def test_bare_directions_header(self):
        """Recipe 1276424 has "Directions" as its first step."""
        result = detect_header_as_step(["Directions", "", "Preheat oven to 350 F."])
        assert result == ["Directions"]

    def test_ascii_separator_and_caps_header(self):
        """Recipe 1059409 has an ASCII rule and "TO USE:." as steps."""
        result = detect_header_as_step(["----------------------------.", "TO USE:."])
        assert len(result) == 2

    def test_attribution_line(self):
        """Recipe 1276424 ends with a courtesy credit."""
        result = detect_header_as_step(["Recipe courtesy Aaron McCargo Jr."])
        assert len(result) == 1

    def test_parenthetical_attribution(self):
        """Recipe 1563945 credits Dorie Greenspan as a step."""
        result = detect_header_as_step(["(Recipe adapted from Dorie Greenspan.)"])
        assert len(result) == 1

    def test_colon_headers(self):
        """Recipes 1345812 and 51232 use colon-terminated section headers."""
        result = detect_header_as_step(["The condiments:", "Individual pizzas:"])
        assert len(result) == 2

    def test_real_step_not_flagged(self):
        result = detect_header_as_step(
            ["Heat oil in a large pan over medium-high heat."]
        )
        assert result == []


class TestDetectMultiRecipe:
    """Records holding several recipes at once."""

    def test_three_concatenated_recipes(self):
        """Recipe 1691409: a 2-cup cake, a 3-cup cake and a frosting."""
        ner = ["Flour", "Sugar", "Salt", "Vanilla"] * 3
        result = detect_multi_recipe(ner)
        assert result["is_multi_recipe"] is True
        assert "flour" in result["repeated_terms"]

    def test_normal_recipe(self):
        result = detect_multi_recipe(["flour", "sugar", "butter", "eggs"])
        assert result["is_multi_recipe"] is False

    def test_single_duplicate_below_threshold(self):
        """Recipe 834573 lists cream cheese twice; that is not a multi-recipe."""
        result = detect_multi_recipe(["cream cheese", "cream cheese", "eggs"])
        assert result["is_multi_recipe"] is False


class TestDetectOcrArtifacts:
    """OCR damage and bad automated substitutions."""

    def test_letter_l_for_digit_one(self):
        """Recipe 2014128: "about l5 minutes"."""
        assert detect_ocr_artifacts("bake until lightly golden, about l5 minutes")

    def test_cps_for_cups(self):
        """Recipe 1519820: "1-1/4 cps cheese"."""
        assert detect_ocr_artifacts("combine soup, milk, chicken and 1-1/4 cps cheese")

    def test_in_expanded_to_inches(self):
        """Recipe 1123353: a unit regex replaced "in" with "inches"."""
        assert detect_ocr_artifacts("add chunks of chicken back inches.")

    def test_merged_words(self):
        """Recipe 2163766: an em dash was deleted, merging two words."""
        assert detect_ocr_artifacts("be carefulnothing splashes quite like tomatoes")

    def test_clean_text(self):
        assert detect_ocr_artifacts("Bake for 15 minutes.") == []


class TestDetectEncodingIssues:
    """Separating genuine mojibake from legitimate culinary Unicode.

    The Week 1 run flagged 549,576 records (24.6%) as non-ASCII at HIGH
    severity. That was a false alarm these tests lock down.
    """

    def test_degree_symbol_is_not_mojibake(self):
        """Recipe 116562: "Bake 8 minutes at 350 degrees"."""
        result = detect_encoding_issues("Bake 8 minutes at 350\u00b0.")
        assert result["mojibake"] == []
        assert result["has_expected_unicode"] is True

    def test_accented_culinary_term_is_not_mojibake(self):
        result = detect_encoding_issues("Saut\u00e9 until golden.")
        assert result["mojibake"] == []

    def test_vulgar_fraction_is_not_mojibake(self):
        result = detect_encoding_issues("1\u00bc cups flour")
        assert result["mojibake"] == []

    def test_curly_apostrophe_is_not_mojibake(self):
        result = detect_encoding_issues("don\u2019t put herbs directly on chicken")
        assert result["mojibake"] == []

    def test_real_mojibake_detected(self):
        result = detect_encoding_issues("Caf\u00c3\u00a9 au lait")
        assert result["mojibake"]

    def test_utf8_read_as_latin1_detected(self):
        result = detect_encoding_issues("don\u00e2\u20ac\u2122t stir")
        assert result["mojibake"]

    def test_plain_ascii(self):
        result = detect_encoding_issues("Mix well and serve.")
        assert result["mojibake"] == []
        assert result["has_expected_unicode"] is False


class TestDetectTruncatedText:
    """Strings cut off mid-thought."""

    def test_ends_with_ampersand(self):
        """Recipe 1636219: "2 cups strawberries cleaned &"."""
        assert "ends_with_ampersand" in detect_truncated_text(
            "2 cups strawberries cleaned &"
        )

    def test_dangling_preposition(self):
        """Recipe 1578268: "...green onions and cilantro to."."""
        assert "dangling_preposition" in detect_truncated_text(
            "Add the lime juice, sugar, green onions and cilantro to."
        )

    def test_unbalanced_parenthesis(self):
        """Recipe 1274133: "...for drizzling (optional"."""
        assert "unbalanced_parentheses" in detect_truncated_text(
            "Aged balsamic vinegar or balsamic vinegar reduction for drizzling (optional"
        )

    def test_clean_text(self):
        assert detect_truncated_text("Mix well.") == []

    def test_balanced_parentheses_ok(self):
        assert detect_truncated_text("Bake (about 10 minutes) until golden.") == []


class TestDetectGhostIngredients:
    """Foods the method requires that the ingredient list omits."""

    def test_title_ingredient_missing(self):
        """Recipe 1305606: asparagus is used but never listed."""
        ghosts = detect_ghost_ingredients(
            ["rice", "scallions", "olive oil", "soy sauce"],
            ["Cook 1 cup of rice until done.", "Cut asparagus into 1 inch pieces."],
            ["1 cup of rice, basmati, or both", "2 scallions finely chopped"],
        )
        assert "asparagus" in ghosts

    def test_listed_ingredients_are_not_ghosts(self):
        ghosts = detect_ghost_ingredients(
            ["flour", "butter", "sugar"],
            ["Cream the butter and sugar.", "Add the flour."],
            ["2 cups flour", "1 cup butter", "1 cup sugar"],
        )
        assert ghosts == []

    def test_generic_terms_ignored(self):
        """Water, salt, pepper and oil are routinely used without being listed."""
        ghosts = detect_ghost_ingredients(
            ["flour"],
            ["Add water and season with salt and pepper.", "Heat the oil."],
            ["2 cups flour"],
        )
        assert ghosts == []


class TestExtractDomain:
    """Domain extraction, needed for the per-domain corruption breakdown."""

    @pytest.mark.parametrize(
        "link,expected",
        [
            ("www.cookbooks.com/Recipe-Details.aspx?id=44874", "cookbooks.com"),
            ("http://www.food.com/recipe/x-1", "food.com"),
            ("cookeatshare.com/recipes/x-1", "cookeatshare.com"),
            ("https://recipeland.com/recipe/v/x-5470", "recipeland.com"),
            ("tastykitchen.com/recipes/drinks/banana-slush/", "tastykitchen.com"),
            ("", "unknown"),
            (None, "unknown"),
        ],
    )
    def test_extract_domain(self, link, expected):
        assert extract_domain(link) == expected


class TestAssessRecord:
    """Whole-record assessment."""

    @pytest.fixture
    def corrupted_record(self):
        """Reconstruction of recipe 1774769, the proven fraction-corruption case."""
        return {
            "id": 1774769,
            "title": "Cranberry Caramel Streusel Squares",
            "ingredients": [
                "1 12 cups all-purpose flour",
                "12 cup icing sugar",
                "23 cup butter, chilled and cut into chunks",
            ],
            "instructions": [
                "Meanwhile, stir 1/2 cup flour with the oats.",
                "In a large bowl, stir the caramel sauce with 1/3 cup flour.",
            ],
            "link": "www.food.com/recipe/cranberry-caramel-streusel-squares-218404",
            "source": "Recipes1M",
            "ner": ["flour", "icing sugar", "butter", "flour"],
        }

    def test_returns_all_expected_keys(self, corrupted_record):
        from src.data.quality import ASSESSMENT_COLUMNS

        flags = assess_record(corrupted_record)
        assert set(ASSESSMENT_COLUMNS).issubset(flags.keys())

    def test_flags_corrupted_fractions(self, corrupted_record):
        flags = assess_record(corrupted_record)
        assert flags["n_corrupted_fractions"] >= 3

    def test_flags_critical_issue(self, corrupted_record):
        flags = assess_record(corrupted_record)
        assert flags["any_critical_issue"] is True

    def test_extracts_domain(self, corrupted_record):
        flags = assess_record(corrupted_record)
        assert flags["domain"] == "food.com"

    def test_detects_ner_duplicate(self, corrupted_record):
        flags = assess_record(corrupted_record)
        assert flags["n_ner_duplicates"] >= 1

    def test_clean_record_has_no_critical_issue(self):
        clean = {
            "id": 1,
            "title": "Glazed Carrots",
            "ingredients": ["3 to 4 carrots", "1 1/2 Tbsp. butter", "1/3 c. brown sugar"],
            "instructions": [
                "Cook carrots; cut crosswise in 1-inch pieces.",
                "Add butter and brown sugar.",
                "Heat slowly until nicely glazed, about 15 minutes.",
            ],
            "link": "www.cookbooks.com/Recipe-Details.aspx?id=1011892",
            "source": "Gathered",
            "ner": ["carrots", "butter", "brown sugar"],
        }
        flags = assess_record(clean)
        assert flags["any_critical_issue"] is False

    def test_accepts_pandas_series(self, corrupted_record):
        flags = assess_record(pd.Series(corrupted_record))
        assert flags["id"] == 1774769


class TestAssessDataframe:
    """Corpus-level assessment."""

    def test_one_row_per_record(self, tmp_dataset_dir):
        from src.data.loader import load_recipenlg

        df = load_recipenlg(data_dir=str(tmp_dataset_dir))
        flags = assess_dataframe(df, show_progress=False)
        assert len(flags) == len(df)

    def test_has_assessment_columns(self, tmp_dataset_dir):
        from src.data.loader import load_recipenlg
        from src.data.quality import ASSESSMENT_COLUMNS

        df = load_recipenlg(data_dir=str(tmp_dataset_dir))
        flags = assess_dataframe(df, show_progress=False)
        assert set(ASSESSMENT_COLUMNS).issubset(flags.columns)


class TestSummarizeAssessment:
    """Prevalence aggregation."""

    @pytest.fixture
    def flags_df(self, tmp_dataset_dir):
        from src.data.loader import load_recipenlg

        df = load_recipenlg(data_dir=str(tmp_dataset_dir))
        return assess_dataframe(df, show_progress=False)

    def test_returns_expected_sections(self, flags_df):
        summary = summarize_assessment(flags_df)
        for key in (
            "total_records",
            "prevalence",
            "by_source",
            "by_domain",
            "critical_records",
            "critical_pct",
        ):
            assert key in summary

    def test_total_matches_input(self, flags_df):
        summary = summarize_assessment(flags_df)
        assert summary["total_records"] == len(flags_df)

    def test_prevalence_entries_have_counts_and_pct(self, flags_df):
        summary = summarize_assessment(flags_df)
        for entry in summary["prevalence"].values():
            assert "records_affected" in entry
            assert "pct_of_corpus" in entry

    def test_by_source_present(self, flags_df):
        summary = summarize_assessment(flags_df)
        assert set(summary["by_source"].keys()) <= {"Gathered", "Recipes1M"}

    def test_handles_empty_dataframe(self):
        summary = summarize_assessment(pd.DataFrame())
        assert summary["total_records"] == 0
        assert summary["critical_records"] == 0
