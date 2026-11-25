"""Tests for the Week-3 preprocessing pipeline.

Covers text normalisation (with culinary-Unicode preservation), recipe-field
normalisation, instruction structuring, the memory-bounded vocabulary
accumulators, the parser-vs-NER matcher, and the streaming orchestrator on a
tiny fixture CSV written to a temp dir.
"""

import gzip
import json

import pandas as pd

from src.data.preprocessing import (
    IngredientVocabulary,
    ProcessVocabulary,
    _name_matches_ner,
    build_unit_vocabulary,
    normalize_recipe_fields,
    normalize_text,
    process_recipe,
    run_preprocessing,
    structure_instructions,
)


class TestNormalizeText:
    def test_html_entities(self):
        assert normalize_text("Bake at 350&deg; F") == "Bake at 350° F"
        assert normalize_text("onions &amp; garlic") == "onions & garlic"

    def test_preserves_degree_and_fraction(self):
        assert "°" in normalize_text("Preheat to 400°F.")
        assert "½" in normalize_text("Add ½ cup water")

    def test_preserves_accents(self):
        assert normalize_text("café crème") == "café crème"

    def test_strips_html_tags(self):
        assert normalize_text("<b>Mix</b> well") == "Mix well"

    def test_fixes_glued_comma(self):
        assert normalize_text("flour,then eggs") == "flour, then eggs"

    def test_empty_passthrough(self):
        assert normalize_text("") == ""
        assert normalize_text(None) is None

    def test_lowercase_flag(self):
        assert normalize_text("Salt", lowercase=True) == "salt"


class TestNormalizeRecipeFields:
    def test_adds_normalized_fields_and_repairs_fraction(self):
        recipe = {
            "title": "Grandma&#39;s Pie",
            "ingredients": ["1 12 cups all-purpose flour", "½ tsp salt"],
            "instructions": ["Bake at 350&deg;."],
            "ner": ["flour", "salt", "¼", "Ingredients"],
        }
        out = normalize_recipe_fields(recipe)
        assert out["title_normalized"] == "Grandma's Pie"
        assert out["ingredients_normalized"][0] == "1 1/2 cups all-purpose flour"
        assert out["ingredients_fraction_repairs"] == 1
        assert out["instructions_normalized"] == ["Bake at 350°."]
        # NER cleaning drops the vulgar fraction and the structural header.
        assert "flour" in out["ner_cleaned"]
        assert out["ner_dropped"] >= 2

    def test_preserves_raw(self):
        recipe = {"title": "Pie", "ingredients": ["1 cup flour"]}
        out = normalize_recipe_fields(recipe)
        assert out["ingredients"] == ["1 cup flour"]


class TestStructureInstructions:
    def test_sentence_split_and_abbrev_guard(self):
        r = structure_instructions(
            ["Preheat oven to 350 degrees F. Add 2 tsp. vanilla and stir."]
        )
        # "tsp." must NOT create a split; the degree sentence should split.
        assert r["n_steps"] == 2
        assert any("tsp." in s for s in r["steps"])

    def test_temperature_extraction(self):
        r = structure_instructions(["Bake at 350 degrees F."])
        assert {"value": 350, "unit": "F"} in r["temperatures"]
        assert r["has_temperature"] is True

    def test_time_extraction(self):
        r = structure_instructions(["Simmer for 25 to 30 minutes."])
        assert r["times"] == [{"value": "25to30", "unit": "minute"}]
        assert r["has_time"] is True

    def test_actions_extracted(self):
        r = structure_instructions(["Mix, then bake."])
        assert "bake" in r["actions"]

    def test_quantities_extracted(self):
        r = structure_instructions(["Add 2 cups flour and 1/2 teaspoon salt."])
        assert r["has_quantity"] is True
        vals = {(q["value"], q["unit_canonical"]) for q in r["quantities"]}
        assert ("2", "cup") in vals
        assert ("1/2", "teaspoon") in vals

    def test_no_quantity(self):
        r = structure_instructions(["Stir well and serve."])
        assert r["has_quantity"] is False
        assert r["quantities"] == []

    def test_accepts_string(self):
        r = structure_instructions("Chill for 30 minutes.")
        assert r["n_steps"] == 1

    def test_empty(self):
        r = structure_instructions([])
        assert r["n_steps"] == 0
        assert r["has_time"] is False


class TestVocabularies:
    def test_ingredient_vocab_groups_surfaces(self):
        from src.data.ingredient_parser import parse_ingredient
        iv = IngredientVocabulary()
        iv.update([parse_ingredient("1 tsp salt")])
        iv.update([parse_ingredient("2 tsp SALT")])
        iv.update([parse_ingredient("1 pinch salt")])
        rows = {r["canonical_term"]: r for r in iv.to_rows(min_count=1)}
        assert rows["salt"]["corpus_count"] == 3
        assert rows["salt"]["recipe_count"] == 3
        assert rows["salt"]["normalization_method"] == "parser_name_field"

    def test_process_vocab_categories(self):
        pv = ProcessVocabulary()
        pv.update_from_instructions(["Bake and stir."])
        pv.update_from_instructions(["Bake again."])
        rows = {r["canonical_term"]: r for r in pv.to_rows(min_count=1)}
        assert rows["bake"]["corpus_count"] == 2
        assert rows["bake"]["recipe_count"] == 2
        assert rows["bake"]["category"]

    def test_min_count_filter(self):
        pv = ProcessVocabulary()
        pv.update_from_instructions(["Bake."])
        assert pv.to_rows(min_count=2) == []

    def test_ingredient_vocab_ner_synonyms(self):
        from src.data.ingredient_parser import parse_ingredient
        iv = IngredientVocabulary()
        iv.update(
            [parse_ingredient("1 cup brown sugar")],
            ner_terms=["sugar", "brown sugar", "flour"],
        )
        rows = {r["canonical_term"]: r for r in iv.to_rows(min_count=1)}
        # "sugar" is a substring of "brown sugar" so it is a cross-referenced synonym.
        assert "sugar" in rows["brown sugar"]["ner_synonyms"]


class TestUnitVocabulary:
    def test_unit_mapping_table(self):
        rows = build_unit_vocabulary()
        mapping = {r["raw_term"]: r["canonical_term"] for r in rows}
        assert mapping["tsp"] == "teaspoon"
        assert mapping["t."] == "teaspoon"
        assert mapping["teaspoon"] == "teaspoon"
        assert mapping["oz."] == "ounce"
        # Audit columns present.
        assert all(
            set(r) >= {"raw_term", "canonical_term", "normalization_method", "confidence"}
            for r in rows
        )


class TestNameMatchesNer:
    def test_exact(self):
        assert _name_matches_ner("flour", ["flour"])

    def test_substring_either_direction(self):
        assert _name_matches_ner("brown sugar", ["sugar"])
        assert _name_matches_ner("flour", ["all-purpose flour"])

    def test_token_overlap(self):
        assert _name_matches_ner("chicken breast", ["boneless chicken"])

    def test_no_match(self):
        assert not _name_matches_ner("flour", ["milk", "eggs"])

    def test_empty_name(self):
        assert not _name_matches_ner("", ["flour"])


class TestOrchestrator:
    def _write_fixture_csv(self, tmp_path):
        rows = [
            {
                "id": 0,
                "title": "Test Cookies",
                "ingredients": json.dumps(
                    ["1 c. flour", "1/2 tsp. salt", "2 eggs, beaten"]
                ),
                "directions": json.dumps(
                    ["Preheat oven to 350 degrees F.", "Bake 10 minutes."]
                ),
                "link": "example.com/0",
                "source": "Test",
                "NER": json.dumps(["flour", "salt", "eggs"]),
            },
            {
                "id": 1,
                "title": "Soup",
                "ingredients": json.dumps(["2 cups water", "1 pinch pepper"]),
                "directions": json.dumps(["Simmer for 1 hour."]),
                "link": "example.com/1",
                "source": "Test",
                "NER": json.dumps(["water", "pepper"]),
            },
        ]
        csv_path = tmp_path / "fixture.csv"
        pd.DataFrame(rows).to_csv(csv_path, index=False)
        return tmp_path

    def test_process_recipe_schema(self):
        row = {
            "id": 7,
            "title": "X",
            "ingredients": ["1 c. flour"],
            "instructions": ["Bake at 350 degrees F for 10 minutes."],
            "source": "Test",
            "ner": ["flour"],
            "partition": "train",
        }
        rec = process_recipe(row)
        assert set(rec.keys()) == {
            "id", "title", "source", "partition", "ingredients_raw",
            "ingredients_parsed", "instructions", "instruction_meta", "ner",
            "fraction_repairs",
        }
        assert rec["partition"] == "train"
        assert rec["ingredients_parsed"][0]["name"] == "flour"
        # PDF-spec parsed keys must be present.
        for key in ("name", "qty", "unit", "state"):
            assert key in rec["ingredients_parsed"][0]
        assert rec["instruction_meta"]["has_temperature"] is True
        assert "quantities" in rec["instruction_meta"]
        assert "has_quantity" in rec["instruction_meta"]

    def test_run_preprocessing_end_to_end(self, tmp_path):
        data_dir = self._write_fixture_csv(tmp_path)
        out_dir = tmp_path / "out"
        stats = run_preprocessing(
            out_dir=out_dir,
            chunksize=10,
            data_dir=str(data_dir),
            filename="fixture.csv",
            splits_path="__does_not_exist__.csv",  # forces partition=None path
            min_vocab_count=1,
        )
        assert stats["n_recipes"] == 2

        jsonl = out_dir / "recipes_clean.jsonl.gz"
        assert jsonl.exists()
        with gzip.open(jsonl, "rt", encoding="utf-8") as fh:
            lines = [json.loads(line) for line in fh]
        assert len(lines) == 2
        assert lines[0]["ingredients_parsed"][0]["name"] == "flour"

        ivocab = json.loads(
            (out_dir / "ingredient_vocabulary.json").read_text(encoding="utf-8")
        )
        assert ivocab["n_terms"] >= 1
        pvocab = json.loads(
            (out_dir / "cooking_process_vocabulary.json").read_text(encoding="utf-8")
        )
        assert pvocab["n_terms"] >= 1

        uvocab = json.loads(
            (out_dir / "unit_vocabulary.json").read_text(encoding="utf-8")
        )
        assert uvocab["n_terms"] >= 1

    def test_run_preprocessing_plain(self, tmp_path):
        data_dir = self._write_fixture_csv(tmp_path)
        out_dir = tmp_path / "out_plain"
        stats = run_preprocessing(
            out_dir=out_dir,
            chunksize=10,
            plain=True,
            data_dir=str(data_dir),
            filename="fixture.csv",
            splits_path="__does_not_exist__.csv",
            min_vocab_count=1,
        )
        assert (out_dir / "recipes_clean.jsonl").exists()
        assert stats["n_recipes"] == 2
