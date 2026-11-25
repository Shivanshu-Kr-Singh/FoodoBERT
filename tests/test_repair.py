"""Tests for RecipeNLG non-destructive repair utilities.

Fixtures use verbatim strings from the Week 1 manual inspection, with recipe
IDs cited in comments. The false-positive guards are the most important tests
here: corrupting clean data is worse than leaving corruption in place.
"""

import pandas as pd
import pytest

from src.data.repair import (
    clean_ner_list,
    fix_spacing_artifacts,
    normalize_ner_term,
    remove_empty_elements,
    repair_dataframe,
    repair_fractions,
    strip_control_chars,
)


class TestRepairFractions:
    """Restoring deleted fraction slashes and spaces."""

    def test_mixed_number(self):
        """Recipe 1774769."""
        out, confidence, changes = repair_fractions("1 12 cups all-purpose flour")
        assert out == "1 1/2 cups all-purpose flour"
        assert confidence == "high"
        assert len(changes) == 1

    def test_bare_two_thirds(self):
        """Recipe 1774769."""
        out, _, _ = repair_fractions("23 cup butter, chilled and cut into chunks")
        assert out == "2/3 cup butter, chilled and cut into chunks"

    def test_glued_mixed_number(self):
        """Recipe 1377734."""
        out, _, _ = repair_fractions("11/2 teaspoons coarse salt")
        assert out == "1 1/2 teaspoons coarse salt"

    def test_small_unit(self):
        """Recipe 1906021."""
        out, _, _ = repair_fractions("14 teaspoon kosher salt")
        assert out == "1/4 teaspoon kosher salt"

    def test_two_repairs_in_one_string(self):
        """Recipe 1805102."""
        out, _, changes = repair_fractions("13 cup butter or 13 cup margarine")
        assert out == "1/3 cup butter or 1/3 cup margarine"
        assert len(changes) == 2

    @pytest.mark.parametrize(
        "text,expected",
        [
            ("12 cup cornmeal", "1/2 cup cornmeal"),  # recipe 1805102
            ("12 cup rice, uncooked", "1/2 cup rice, uncooked"),  # recipe 2187257
            ("34 cup buttermilk", "3/4 cup buttermilk"),  # recipe 1906021
            ("13 cup water warm", "1/3 cup water warm"),  # recipe 2179744
            ("1 12 cups milk", "1 1/2 cups milk"),  # recipe 2068043
        ],
    )
    def test_real_corrupted_records(self, text, expected):
        out, _, _ = repair_fractions(text)
        assert out == expected

    def test_changes_record_before_and_after(self):
        _, _, changes = repair_fractions("12 cup icing sugar")
        assert changes[0]["before"] == "12 cup"
        assert changes[0]["after"] == "1/2 cup"
        assert "rule" in changes[0]

    # --- False-positive guards ---

    def test_guard_genuine_count(self):
        """Recipe 1610498: twelve jalapenos, not one half."""
        out, confidence, changes = repair_fractions("12 jalapenos LARGE")
        assert out == "12 jalapenos LARGE"
        assert confidence == "none"
        assert changes == []

    def test_guard_legitimate_can_size(self):
        out, confidence, _ = repair_fractions("14 oz. can tomatoes")
        assert out == "14 oz. can tomatoes"
        assert confidence == "none"

    def test_guard_multiple_cans_of_fixed_size(self):
        out, _, _ = repair_fractions("2 12 oz. cans tomatoes")
        assert out == "2 12 oz. cans tomatoes"

    @pytest.mark.parametrize(
        "text",
        [
            "1/2 cup sugar",
            "2 1/4 cups flour",
            "3 cups chicken broth",
            "2 eggs",
            "12 large mushrooms",
            "30 regular marshmallows",
            "8-1/2 teaspoons honey, divided",
            "1-3/4 cup Flour",
        ],
    )
    def test_guard_clean_strings_unchanged(self, text):
        out, confidence, _ = repair_fractions(text)
        assert out == text
        assert confidence == "none"

    def test_medium_confidence_withheld_by_default(self):
        """"12 cups water" is genuinely ambiguous, so leave it alone."""
        out, _, _ = repair_fractions("12 cups water")
        assert out == "12 cups water"

    def test_medium_confidence_applied_when_requested(self):
        out, confidence, _ = repair_fractions("12 cups water", min_confidence="medium")
        assert out == "1/2 cups water"
        assert confidence == "medium"

    def test_idempotent(self):
        """Repairing twice must equal repairing once."""
        once, _, _ = repair_fractions("1 12 cups flour and 14 teaspoon salt")
        twice, _, _ = repair_fractions(once)
        assert twice == once
        assert once == "1 1/2 cups flour and 1/4 teaspoon salt"

    def test_handles_empty_and_none(self):
        assert repair_fractions("") == ("", "none", [])
        assert repair_fractions(None) == (None, "none", [])


class TestCleanNerList:
    """Cleaning the Week 6 weak-supervision gazetteer."""

    def test_drops_vulgar_fraction(self):
        """Recipes 1578268 and 1547470."""
        cleaned, dropped = clean_ner_list(["\u00bc", "Honey", "Butter"])
        assert cleaned == ["Honey", "Butter"]
        assert dropped[0]["term"] == "\u00bc"
        assert dropped[0]["reason"] == "punctuation_only"

    def test_drops_possessive_fragment(self):
        """Recipe 1603141: "Nestle's" left behind a curly apostrophe plus s."""
        cleaned, dropped = clean_ner_list(["flour", "\u2019s", "bacon"])
        assert cleaned == ["flour", "bacon"]
        assert dropped[0]["reason"] == "possessive_fragment"

    def test_drops_plus_sign(self):
        """Recipe 2046401."""
        cleaned, _ = clean_ner_list(["Pie Shell", "eggs", "+", "Salt"])
        assert cleaned == ["Pie Shell", "eggs", "Salt"]

    def test_repairs_unbalanced_parenthesis(self):
        """Recipe 978340: truncate rather than discard the whole term."""
        cleaned, _ = clean_ner_list(["cream of mushroom soup (Campbell", "salsa"])
        assert cleaned == ["cream of mushroom soup", "salsa"]

    def test_drops_unit_only_term(self):
        """Recipe 507774."""
        cleaned, dropped = clean_ner_list(["roll", "Ritz crackers"])
        assert cleaned == ["Ritz crackers"]
        assert dropped[0]["reason"] == "unit_only"

    def test_keeps_unit_only_when_disabled(self):
        cleaned, _ = clean_ner_list(["roll", "Ritz crackers"], drop_unit_only=False)
        assert "roll" in cleaned

    def test_drops_structural_header(self):
        """Recipe 1305606."""
        cleaned, dropped = clean_ner_list(["Ingredients", "rice", "scallions"])
        assert cleaned == ["rice", "scallions"]
        assert dropped[0]["reason"] == "structural_header"

    def test_strips_unit_prefix(self):
        """Recipe 1608734: recover the food rather than discarding the term."""
        cleaned, _ = clean_ner_list(["stalks celery", "handful grape tomatoes"])
        assert cleaned == ["celery", "grape tomatoes"]

    def test_dedupes_preserving_first_casing(self):
        cleaned, dropped = clean_ner_list(["flour", "Flour"])
        assert cleaned == ["flour"]
        assert dropped[0]["reason"] == "duplicate"

    def test_keeps_duplicates_when_disabled(self):
        cleaned, _ = clean_ner_list(["flour", "Flour"], dedupe=False)
        assert len(cleaned) == 2

    def test_keeps_short_real_foods(self):
        cleaned, _ = clean_ner_list(["ham", "egg", "oil"])
        assert cleaned == ["ham", "egg", "oil"]

    def test_every_removal_is_accounted_for(self):
        """Invariant: each input term is either kept or dropped with a reason."""
        terms = [
            "\u00bc",
            "Honey",
            "roll",
            "flour",
            "Flour",
            "Ingredients",
            "stalks celery",
        ]
        cleaned, dropped = clean_ner_list(terms)
        assert len(cleaned) + len(dropped) == len(terms)
        assert all("reason" in d and "term" in d for d in dropped)

    def test_empty_list(self):
        cleaned, dropped = clean_ner_list([])
        assert cleaned == []
        assert dropped == []


class TestNormalizeNerTerm:
    """Canonical comparison form for gazetteer terms."""

    def test_trailing_possessive_apostrophe(self):
        """Recipe 2014128: "Confectioners' sugar"."""
        assert normalize_ner_term("Confectioners' sugar") == "confectioners sugar"

    def test_collapses_whitespace(self):
        assert normalize_ner_term("  Fresh  Basil ") == "fresh basil"

    def test_lowercases_brand(self):
        """Recipe 2181478: "PHILADELPHIA Cream Cheese"."""
        assert normalize_ner_term("PHILADELPHIA Cream Cheese") == "philadelphia cream cheese"

    def test_strips_leading_article(self):
        assert normalize_ner_term("the flour") == "flour"

    def test_handles_non_string(self):
        assert normalize_ner_term(None) == ""


class TestStripControlChars:
    """Removing control characters while preserving culinary Unicode."""

    def test_removes_tab(self):
        """Recipe 1274133."""
        assert (
            strip_control_chars("\t3/4 pound center-cut salmon fillet")
            == "3/4 pound center-cut salmon fillet"
        )

    def test_preserves_degree_symbol(self):
        assert strip_control_chars("Bake at 350\u00b0") == "Bake at 350\u00b0"

    def test_preserves_accent(self):
        assert strip_control_chars("Saut\u00e9 until golden") == "Saut\u00e9 until golden"

    def test_preserves_vulgar_fraction(self):
        assert strip_control_chars("1\u00bc cups") == "1\u00bc cups"

    def test_preserves_curly_apostrophe(self):
        assert strip_control_chars("don\u2019t stir") == "don\u2019t stir"

    def test_converts_non_breaking_space(self):
        assert strip_control_chars("2\u00a0cups") == "2 cups"

    def test_collapses_space_runs(self):
        assert strip_control_chars("2    cups   flour") == "2 cups flour"

    def test_handles_non_string(self):
        assert strip_control_chars(None) is None


class TestFixSpacingArtifacts:
    """Inserting spaces after punctuation glued to the next word."""

    def test_comma_glued_to_word(self):
        """Recipe 1223674."""
        assert (
            fix_spacing_artifacts("2 inches green,cut into 1 inch pieces")
            == "2 inches green, cut into 1 inch pieces"
        )

    def test_comma_glued_to_word_second_case(self):
        """Recipe 2068043."""
        assert (
            fix_spacing_artifacts("1/4 inch slices,put in lemon juice")
            == "1/4 inch slices, put in lemon juice"
        )

    def test_guard_thousands_separator(self):
        assert fix_spacing_artifacts("1,000 calories") == "1,000 calories"

    def test_guard_abbreviation_period(self):
        assert fix_spacing_artifacts("tsp. salt") == "tsp. salt"

    def test_already_spaced_unchanged(self):
        assert fix_spacing_artifacts("onion, diced") == "onion, diced"


class TestRemoveEmptyElements:
    """Dropping empty and orphan-punctuation list elements."""

    def test_removes_empties_and_orphans(self):
        assert remove_empty_elements(["a", "", "b", "   ", "c", "."]) == ["a", "b", "c"]

    def test_preserves_order(self):
        assert remove_empty_elements(["first", "", "second"]) == ["first", "second"]

    def test_empty_input(self):
        assert remove_empty_elements([]) == []


class TestRepairDataframe:
    """DataFrame-level repair must never touch the originals."""

    @pytest.fixture
    def df(self):
        return pd.DataFrame(
            [
                {
                    "id": 1774769,
                    "title": "Cranberry Caramel Streusel Squares",
                    "ingredients": [
                        "1 12 cups all-purpose flour",
                        "12 cup icing sugar",
                    ],
                    "instructions": ["Stir 1/2 cup flour with the oats.", ""],
                    "link": "www.food.com/recipe/x-218404",
                    "source": "Recipes1M",
                    "ner": ["flour", "icing sugar", "flour", "\u00bc"],
                },
                {
                    "id": 1610498,
                    "title": "Jalapeno Salsa Dona",
                    "ingredients": ["12 jalapenos LARGE", "6 cloves roasted garlic"],
                    "instructions": ["Rinse the jalapenos."],
                    "link": "www.yummly.com/recipe/x-1660799",
                    "source": "Gathered",
                    "ner": ["garlic", "olive oil"],
                },
            ]
        )

    def test_originals_unchanged(self, df):
        before = df.copy(deep=True)
        result = repair_dataframe(df)
        for col in ("ingredients", "instructions", "ner"):
            assert list(result[col]) == list(before[col])

    def test_adds_expected_columns(self, df):
        result = repair_dataframe(df)
        for col in (
            "ingredients_repaired",
            "ingredients_repair_confidence",
            "ingredients_n_changes",
            "instructions_repaired",
            "instructions_n_changes",
            "ner_cleaned",
            "ner_n_dropped",
            "ner_dropped_terms",
        ):
            assert col in result.columns

    def test_repairs_corrupted_record(self, df):
        result = repair_dataframe(df)
        row = result[result["id"] == 1774769].iloc[0]
        assert row["ingredients_repaired"][0] == "1 1/2 cups all-purpose flour"
        assert row["ingredients_repaired"][1] == "1/2 cup icing sugar"
        assert row["ingredients_repair_confidence"] == "high"
        assert row["ingredients_n_changes"] == 2

    def test_leaves_clean_record_alone(self, df):
        result = repair_dataframe(df)
        row = result[result["id"] == 1610498].iloc[0]
        assert row["ingredients_repaired"] == ["12 jalapenos LARGE", "6 cloves roasted garlic"]
        assert row["ingredients_n_changes"] == 0

    def test_cleans_ner(self, df):
        result = repair_dataframe(df)
        row = result[result["id"] == 1774769].iloc[0]
        assert "\u00bc" not in row["ner_cleaned"]
        assert row["ner_n_dropped"] == 2  # the vulgar fraction and the duplicate
        assert "\u00bc" in row["ner_dropped_terms"]

    def test_can_disable_ner_cleaning(self, df):
        result = repair_dataframe(df, apply_ner_cleaning=False)
        assert "ner_cleaned" not in result.columns

    def test_spacing_off_by_default(self, df):
        result = repair_dataframe(df)
        assert "ingredients_repaired" in result.columns
