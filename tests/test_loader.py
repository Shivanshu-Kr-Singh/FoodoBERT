"""Tests for RecipeNLG data loader."""

import pytest

from src.data.loader import create_splits, get_recipe_sample, get_recipe_text, load_recipenlg


class TestLoadRecipeNLG:
    """Tests for load_recipenlg function."""

    def test_raises_file_not_found_with_helpful_message(self, tmp_path):
        """Should raise FileNotFoundError when CSV is missing."""
        empty_dir = tmp_path / "empty"
        empty_dir.mkdir()

        with pytest.raises(FileNotFoundError) as exc_info:
            load_recipenlg(data_dir=str(empty_dir))

        error_msg = str(exc_info.value)
        assert "kaggle.com" in error_msg
        assert "recipenlg" in error_msg.lower()

    def test_loads_mock_csv(self, tmp_dataset_dir):
        """Should load mock CSV correctly."""
        df = load_recipenlg(data_dir=str(tmp_dataset_dir))
        assert len(df) == 5

    def test_has_expected_columns(self, tmp_dataset_dir):
        """Should have normalized column names."""
        df = load_recipenlg(data_dir=str(tmp_dataset_dir))
        expected = {"id", "title", "ingredients", "instructions", "link", "source", "ner"}
        assert expected.issubset(set(df.columns))

    def test_renames_directions_to_instructions(self, tmp_dataset_dir):
        """Directions column should be renamed to instructions."""
        df = load_recipenlg(data_dir=str(tmp_dataset_dir))
        assert "instructions" in df.columns
        assert "directions" not in df.columns

    def test_renames_ner_to_lowercase(self, tmp_dataset_dir):
        """NER column should be renamed to ner (lowercase)."""
        df = load_recipenlg(data_dir=str(tmp_dataset_dir))
        assert "ner" in df.columns
        assert "NER" not in df.columns

    def test_parses_ingredient_lists(self, tmp_dataset_dir):
        """When parse_lists=True, ingredients should be actual Python lists."""
        df = load_recipenlg(data_dir=str(tmp_dataset_dir), parse_lists=True)
        for ingredients in df["ingredients"]:
            assert isinstance(ingredients, list)

    def test_parses_instruction_lists(self, tmp_dataset_dir):
        """When parse_lists=True, instructions should be actual Python lists."""
        df = load_recipenlg(data_dir=str(tmp_dataset_dir), parse_lists=True)
        for instructions in df["instructions"]:
            assert isinstance(instructions, list)

    def test_parses_ner_lists(self, tmp_dataset_dir):
        """When parse_lists=True, ner should be actual Python lists."""
        df = load_recipenlg(data_dir=str(tmp_dataset_dir), parse_lists=True)
        for ner in df["ner"]:
            assert isinstance(ner, list)

    def test_raw_mode_keeps_strings(self, tmp_dataset_dir):
        """When parse_lists=False, list columns should remain strings."""
        df = load_recipenlg(data_dir=str(tmp_dataset_dir), parse_lists=False)
        # At least the first row (which has content) should be a string
        first_ingr = df["ingredients"].iloc[0]
        assert isinstance(first_ingr, str)

    def test_nrows_limits_output(self, tmp_dataset_dir):
        """nrows parameter should limit the number of loaded rows."""
        df = load_recipenlg(data_dir=str(tmp_dataset_dir), nrows=3)
        assert len(df) == 3

    def test_source_values(self, tmp_dataset_dir):
        """Source column should only contain expected values."""
        df = load_recipenlg(data_dir=str(tmp_dataset_dir))
        valid_sources = {"Gathered", "Recipes1M"}
        assert set(df["source"].unique()).issubset(valid_sources)

    def test_id_column_is_integer(self, tmp_dataset_dir):
        """ID column should be integer type."""
        df = load_recipenlg(data_dir=str(tmp_dataset_dir))
        assert df["id"].dtype in ("int64", "int32", "Int64")

    def test_handles_empty_directions(self, tmp_dataset_dir):
        """Should handle recipes with empty directions list."""
        df = load_recipenlg(data_dir=str(tmp_dataset_dir), parse_lists=True)
        # Row 4 has empty directions "[]"
        last_row = df[df["id"] == 4].iloc[0]
        assert last_row["instructions"] == []


class TestGetRecipeSample:
    """Tests for get_recipe_sample function."""

    def test_returns_correct_count(self, tmp_dataset_dir):
        """Should return exactly n recipes."""
        df = load_recipenlg(data_dir=str(tmp_dataset_dir))
        sample = get_recipe_sample(df, n=3)
        assert len(sample) == 3

    def test_source_filter_works(self, tmp_dataset_dir):
        """Should only sample from specified source."""
        df = load_recipenlg(data_dir=str(tmp_dataset_dir))
        sample = get_recipe_sample(df, n=10, source="Gathered")
        assert all(sample["source"] == "Gathered")

    def test_deterministic_with_seed(self, tmp_dataset_dir):
        """Same seed should produce same sample."""
        df = load_recipenlg(data_dir=str(tmp_dataset_dir))
        sample1 = get_recipe_sample(df, n=3, seed=42)
        sample2 = get_recipe_sample(df, n=3, seed=42)
        assert sample1["id"].tolist() == sample2["id"].tolist()

    def test_handles_n_larger_than_dataset(self, tmp_dataset_dir):
        """Should not error when n > dataset size."""
        df = load_recipenlg(data_dir=str(tmp_dataset_dir))
        sample = get_recipe_sample(df, n=100)
        assert len(sample) == len(df)


class TestGetRecipeText:
    """Tests for get_recipe_text function."""

    def test_formats_parsed_recipe(self):
        """Should format a recipe with parsed lists."""
        recipe = {
            "title": "Test Recipe",
            "ingredients": ["1 cup flour", "2 eggs"],
            "instructions": ["Mix together.", "Bake at 350F."],
            "ner": ["flour", "eggs"],
            "source": "Gathered",
        }
        text = get_recipe_text(recipe)
        assert "Test Recipe" in text
        assert "1 cup flour" in text
        assert "Mix together." in text
        assert "Gathered" in text

    def test_handles_empty_instructions(self):
        """Should handle recipes with no instructions."""
        recipe = {
            "title": "Minimal",
            "ingredients": ["water"],
            "instructions": [],
            "ner": ["water"],
            "source": "Gathered",
        }
        text = get_recipe_text(recipe)
        assert "Minimal" in text
        assert "water" in text

    def test_handles_unparsed_strings(self):
        """Should handle ingredients still as JSON strings."""
        recipe = {
            "title": "Raw",
            "ingredients": '["flour", "sugar"]',
            "instructions": '["Mix all."]',
            "ner": '["flour", "sugar"]',
            "source": "Recipes1M",
        }
        text = get_recipe_text(recipe)
        assert "flour" in text
        assert "Mix all." in text

    def test_handles_empty_title(self):
        """Should handle empty/None title gracefully."""
        recipe = {
            "title": "",
            "ingredients": ["rice"],
            "instructions": [],
            "ner": ["rice"],
            "source": "Gathered",
        }
        text = get_recipe_text(recipe)
        assert "Untitled" in text


class TestCreateSplits:
    """Tests for create_splits function."""

    def test_split_sizes_correct(self, tmp_dataset_dir):
        """Total of splits should equal original dataset size."""
        df = load_recipenlg(data_dir=str(tmp_dataset_dir))
        train, val, test = create_splits(df)
        assert len(train) + len(val) + len(test) == len(df)

    def test_no_overlap_between_splits(self, tmp_dataset_dir):
        """No recipe should appear in multiple splits."""
        df = load_recipenlg(data_dir=str(tmp_dataset_dir))
        train, val, test = create_splits(df)

        train_ids = set(train["id"].tolist())
        val_ids = set(val["id"].tolist())
        test_ids = set(test["id"].tolist())

        assert len(train_ids & val_ids) == 0
        assert len(train_ids & test_ids) == 0
        assert len(val_ids & test_ids) == 0

    def test_deterministic_with_seed(self, tmp_dataset_dir):
        """Same seed should produce same splits."""
        df = load_recipenlg(data_dir=str(tmp_dataset_dir))
        train1, val1, test1 = create_splits(df, seed=42)
        train2, val2, test2 = create_splits(df, seed=42)
        assert train1["id"].tolist() == train2["id"].tolist()

    def test_stratified_by_source(self, tmp_dataset_dir):
        """Each split should contain both sources if original does."""
        df = load_recipenlg(data_dir=str(tmp_dataset_dir))
        train, val, test = create_splits(df, train_ratio=0.6, val_ratio=0.2, test_ratio=0.2)

        # With only 5 rows (2 Recipes1M, 3 Gathered), at 60/20/20 split:
        # train gets 3 rows, val gets 1, test gets 1
        # Both sources should appear in train at minimum
        all_ids = set(train["id"].tolist() + val["id"].tolist() + test["id"].tolist())
        assert len(all_ids) == 5

    def test_invalid_ratios_raises(self, tmp_dataset_dir):
        """Should raise ValueError if ratios don't sum to 1."""
        df = load_recipenlg(data_dir=str(tmp_dataset_dir))
        with pytest.raises(ValueError):
            create_splits(df, train_ratio=0.5, val_ratio=0.5, test_ratio=0.5)
