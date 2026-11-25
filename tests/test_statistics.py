"""Tests for RecipeNLG statistics module."""

import json

import pandas as pd
import pytest

from src.data.statistics import (
    compute_all_stats,
    compute_basic_stats,
    compute_ingredient_stats,
    compute_instruction_stats,
    compute_missing_stats,
    compute_ner_stats,
    compute_source_stats,
    identify_potential_issues,
)


@pytest.fixture
def sample_df():
    """Create a DataFrame matching RecipeNLG schema with parsed lists."""
    return pd.DataFrame(
        {
            "id": [0, 1, 2, 3, 4],
            "title": ["Chicken Curry", "Pasta Carbonara", "Simple Salad", "Cookies", ""],
            "ingredients": [
                ["2 lbs chicken", "1 onion", "garlic", "garam masala", "coconut milk"],
                ["1 lb spaghetti", "pancetta", "egg yolks", "pecorino"],
                ["lettuce", "cucumber", "olive oil"],
                ["flour", "butter", "sugar", "eggs", "vanilla", "chocolate chips"],
                ["1 cup rice"],
            ],
            "instructions": [
                ["Heat oil.", "Add onion.", "Add chicken.", "Simmer 25 min."],
                ["Cook pasta.", "Cook pancetta.", "Toss together."],
                ["Wash lettuce.", "Toss with oil."],
                ["Cream butter.", "Add eggs.", "Mix flour.", "Fold chips.", "Bake."],
                [],
            ],
            "link": [
                "example.com/1",
                "example.com/2",
                "example.com/3",
                "example.com/4",
                "example.com/5",
            ],
            "source": ["Recipes1M", "Gathered", "Gathered", "Recipes1M", "Gathered"],
            "ner": [
                ["chicken", "onion", "garlic", "garam masala", "coconut milk"],
                ["spaghetti", "pancetta", "egg yolks", "pecorino"],
                ["lettuce", "cucumber", "olive oil"],
                ["flour", "butter", "sugar", "eggs", "vanilla", "chocolate chips"],
                ["rice"],
            ],
        }
    )


class TestComputeBasicStats:
    """Tests for compute_basic_stats."""

    def test_returns_dict(self, sample_df):
        result = compute_basic_stats(sample_df)
        assert isinstance(result, dict)

    def test_total_recipes_correct(self, sample_df):
        result = compute_basic_stats(sample_df)
        assert result["total_recipes"] == 5

    def test_source_counts_present(self, sample_df):
        result = compute_basic_stats(sample_df)
        assert "source_counts" in result
        assert result["source_counts"]["Gathered"] == 3
        assert result["source_counts"]["Recipes1M"] == 2

    def test_unique_titles(self, sample_df):
        result = compute_basic_stats(sample_df)
        assert result["unique_titles"] == 5  # all unique (empty counts as unique)

    def test_columns_listed(self, sample_df):
        result = compute_basic_stats(sample_df)
        assert "id" in result["columns"]
        assert "title" in result["columns"]


class TestComputeSourceStats:
    """Tests for compute_source_stats."""

    def test_returns_counts(self, sample_df):
        result = compute_source_stats(sample_df)
        assert result["source_counts"]["Gathered"] == 3
        assert result["source_counts"]["Recipes1M"] == 2

    def test_returns_percentages(self, sample_df):
        result = compute_source_stats(sample_df)
        assert result["source_percentages"]["Gathered"] == 60.0
        assert result["source_percentages"]["Recipes1M"] == 40.0

    def test_handles_missing_column(self):
        df = pd.DataFrame({"id": [1, 2], "title": ["a", "b"]})
        result = compute_source_stats(df)
        assert "error" in result


class TestComputeIngredientStats:
    """Tests for compute_ingredient_stats."""

    def test_returns_dict(self, sample_df):
        result = compute_ingredient_stats(sample_df)
        assert isinstance(result, dict)

    def test_total_records(self, sample_df):
        # 5 + 4 + 3 + 6 + 1 = 19
        result = compute_ingredient_stats(sample_df)
        assert result["total_ingredient_records"] == 19

    def test_min_max_correct(self, sample_df):
        result = compute_ingredient_stats(sample_df)
        assert result["min_ingredients_per_recipe"] == 1  # "1 cup rice"
        assert result["max_ingredients_per_recipe"] == 6  # Cookies

    def test_unique_count_positive(self, sample_df):
        result = compute_ingredient_stats(sample_df)
        assert result["unique_ingredient_strings"] > 0

    def test_top_ingredients_is_list(self, sample_df):
        result = compute_ingredient_stats(sample_df)
        assert isinstance(result["top_30_ingredients"], list)

    def test_handles_missing_column(self):
        df = pd.DataFrame({"id": [1, 2], "title": ["a", "b"]})
        result = compute_ingredient_stats(df)
        assert "error" in result


class TestComputeInstructionStats:
    """Tests for compute_instruction_stats."""

    def test_returns_dict(self, sample_df):
        result = compute_instruction_stats(sample_df)
        assert isinstance(result, dict)

    def test_total_steps(self, sample_df):
        # 4 + 3 + 2 + 5 + 0 = 14
        result = compute_instruction_stats(sample_df)
        assert result["total_instruction_steps"] == 14

    def test_zero_step_recipes(self, sample_df):
        result = compute_instruction_stats(sample_df)
        assert result["recipes_with_zero_steps"] == 1  # Recipe 4 (empty title)

    def test_avg_words_positive(self, sample_df):
        result = compute_instruction_stats(sample_df)
        assert result["avg_words_per_step"] > 0

    def test_handles_missing_column(self):
        df = pd.DataFrame({"id": [1], "title": ["a"]})
        result = compute_instruction_stats(df)
        assert "error" in result


class TestComputeNerStats:
    """Tests for compute_ner_stats."""

    def test_returns_dict(self, sample_df):
        result = compute_ner_stats(sample_df)
        assert isinstance(result, dict)

    def test_total_ner_records(self, sample_df):
        # 5 + 4 + 3 + 6 + 1 = 19
        result = compute_ner_stats(sample_df)
        assert result["total_ner_records"] == 19

    def test_unique_terms(self, sample_df):
        result = compute_ner_stats(sample_df)
        # All terms are unique except maybe duplicates across recipes
        assert result["unique_ner_terms"] > 0

    def test_top_terms_is_list(self, sample_df):
        result = compute_ner_stats(sample_df)
        assert isinstance(result["top_30_ner_terms"], list)

    def test_handles_missing_column(self):
        df = pd.DataFrame({"id": [1], "title": ["a"]})
        result = compute_ner_stats(df)
        assert "error" in result

    def test_avg_ner_per_recipe(self, sample_df):
        result = compute_ner_stats(sample_df)
        # (5+4+3+6+1)/5 = 3.8
        assert result["avg_ner_per_recipe"] == 3.8


class TestComputeMissingStats:
    """Tests for compute_missing_stats."""

    def test_returns_dict_per_column(self, sample_df):
        result = compute_missing_stats(sample_df)
        assert "title" in result
        assert "ingredients" in result

    def test_detects_empty_title(self, sample_df):
        result = compute_missing_stats(sample_df)
        # Recipe 4 has empty title ""
        assert result["title"]["missing_count"] == 1

    def test_detects_empty_instructions(self, sample_df):
        result = compute_missing_stats(sample_df)
        # Recipe 4 has empty instructions []
        assert result["instructions"]["missing_count"] == 1

    def test_percentage_calculated(self, sample_df):
        result = compute_missing_stats(sample_df)
        # 1 out of 5 = 20%
        assert result["title"]["missing_pct"] == 20.0


class TestIdentifyPotentialIssues:
    """Tests for identify_potential_issues."""

    def test_returns_dict(self, sample_df):
        result = identify_potential_issues(sample_df)
        assert isinstance(result, dict)

    def test_detects_empty_titles(self, sample_df):
        result = identify_potential_issues(sample_df)
        assert result["empty_titles"] == 1

    def test_detects_very_short_recipes(self, sample_df):
        result = identify_potential_issues(sample_df)
        # Recipe 4 has only 1 ingredient
        assert result["very_short_recipes"] >= 1

    def test_detects_empty_instructions(self, sample_df):
        result = identify_potential_issues(sample_df)
        assert result["empty_instructions"] == 1

    def test_has_expected_keys(self, sample_df):
        result = identify_potential_issues(sample_df)
        expected_keys = {
            "very_short_recipes",
            "very_long_recipes",
            "empty_titles",
            "html_artifacts",
            "empty_instructions",
            # Encoding, split out of the old non_ascii_chars counter
            "expected_unicode",
            "mojibake",
            # Structural classes found in the Week 1 manual inspection
            "corrupted_fractions",
            "ner_garbage_records",
            "stub_recipes",
            "field_contamination",
            "header_steps",
            "multi_recipe",
            "ocr_artifacts",
            "tab_chars",
            "empty_array_elements",
        }
        assert expected_keys.issubset(result.keys())

    def test_non_ascii_chars_counter_removed(self, sample_df):
        """The old counter conflated legitimate culinary Unicode with damage."""
        result = identify_potential_issues(sample_df)
        assert "non_ascii_chars" not in result

    def test_degree_symbol_is_not_mojibake(self):
        """A recipe using "350 degrees" must not be flagged as damaged."""
        df = pd.DataFrame(
            [
                {
                    "id": 1,
                    "title": "Baked Something",
                    "ingredients": ["1 cup flour"],
                    "instructions": ["Bake 8 minutes at 350\u00b0.", "Saut\u00e9 the onion."],
                    "link": "example.com/x",
                    "source": "Gathered",
                    "ner": ["flour"],
                }
            ]
        )
        result = identify_potential_issues(df)
        assert result["mojibake"] == 0
        assert result["expected_unicode"] == 1

    def test_real_mojibake_is_flagged(self):
        df = pd.DataFrame(
            [
                {
                    "id": 1,
                    "title": "Caf\u00c3\u00a9 Cake",
                    "ingredients": ["1 cup flour"],
                    "instructions": ["Mix well."],
                    "link": "example.com/x",
                    "source": "Gathered",
                    "ner": ["flour"],
                }
            ]
        )
        result = identify_potential_issues(df)
        assert result["mojibake"] == 1

    def test_detects_corrupted_fractions(self):
        """Reconstruction of recipe 1774769."""
        df = pd.DataFrame(
            [
                {
                    "id": 1774769,
                    "title": "Cranberry Caramel Streusel Squares",
                    "ingredients": ["1 12 cups all-purpose flour", "12 cup icing sugar"],
                    "instructions": ["Stir 1/2 cup flour with the oats."],
                    "link": "www.food.com/recipe/x",
                    "source": "Recipes1M",
                    "ner": ["flour", "icing sugar"],
                }
            ]
        )
        result = identify_potential_issues(df)
        assert result["corrupted_fractions"] == 1

    def test_detects_stub_recipe(self):
        """Reconstruction of recipe 1632674."""
        df = pd.DataFrame(
            [
                {
                    "id": 1632674,
                    "title": "Sloppy Joe Grilled Cheese",
                    "ingredients": ["1 pound ground beef"],
                    "instructions": ["Read full directions at 5boysbaker.com"],
                    "link": "www.yummly.com/recipe/x",
                    "source": "Gathered",
                    "ner": ["ground beef"],
                }
            ]
        )
        result = identify_potential_issues(df)
        assert result["stub_recipes"] == 1

    def test_deep_false_skips_structural_detectors(self):
        df = pd.DataFrame(
            [
                {
                    "id": 1,
                    "title": "X",
                    "ingredients": ["12 cup icing sugar"],
                    "instructions": ["Mix well."],
                    "link": "example.com/x",
                    "source": "Gathered",
                    "ner": ["icing sugar"],
                }
            ]
        )
        assert identify_potential_issues(df, deep=True)["corrupted_fractions"] == 1
        assert identify_potential_issues(df, deep=False)["corrupted_fractions"] == 0


class TestComputeAllStats:
    """Tests for compute_all_stats (integration)."""

    def test_returns_all_sections(self, sample_df):
        result = compute_all_stats(sample_df)
        assert "basic" in result
        assert "source" in result
        assert "ingredients" in result
        assert "instructions" in result
        assert "ner" in result
        assert "missing" in result
        assert "issues" in result

    def test_serializable_to_json(self, sample_df):
        result = compute_all_stats(sample_df)
        json_str = json.dumps(result, default=str)
        assert len(json_str) > 0

    def test_handles_empty_dataframe(self):
        df = pd.DataFrame(
            {
                "id": pd.Series([], dtype="int64"),
                "title": pd.Series([], dtype="str"),
                "ingredients": pd.Series([], dtype="object"),
                "instructions": pd.Series([], dtype="object"),
                "link": pd.Series([], dtype="str"),
                "source": pd.Series([], dtype="str"),
                "ner": pd.Series([], dtype="object"),
            }
        )
        result = compute_all_stats(df)
        assert result["basic"]["total_recipes"] == 0
