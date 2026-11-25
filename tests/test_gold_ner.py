"""Tests for the gold culinary-NER loader and strict span-level metrics."""

import json

import pytest

from src.evaluation import gold_ner as gn


class TestBioToSpans:
    def test_basic(self):
        tags = ["B-PROCESS", "O", "B-INGREDIENT", "I-INGREDIENT", "O", "B-UTENSIL"]
        assert gn.bio_to_spans(tags) == [
            ("PROCESS", 0, 0), ("INGREDIENT", 2, 3), ("UTENSIL", 5, 5)]

    def test_adjacent_b_tags_are_separate_entities(self):
        assert gn.bio_to_spans(["B-INGREDIENT", "B-INGREDIENT", "I-INGREDIENT"]) == [
            ("INGREDIENT", 0, 0), ("INGREDIENT", 1, 2)]

    def test_label_change_inside_run(self):
        assert gn.bio_to_spans(["B-STATE", "I-INGREDIENT"]) == [
            ("STATE", 0, 0), ("INGREDIENT", 1, 1)]

    def test_orphan_i_starts_entity_conlleval_style(self):
        assert gn.bio_to_spans(["O", "I-UTENSIL", "I-UTENSIL"]) == [("UTENSIL", 1, 2)]

    def test_empty_and_all_o(self):
        assert gn.bio_to_spans([]) == []
        assert gn.bio_to_spans(["O", "O"]) == []

    def test_rejects_non_bio(self):
        with pytest.raises(ValueError):
            gn.bio_to_spans(["INGREDIENT"])


class TestIsValidBio2:
    def test_valid(self):
        assert gn.is_valid_bio2(["B-STATE", "I-STATE", "O", "B-CUISINE"])

    def test_orphan_i_invalid(self):
        assert not gn.is_valid_bio2(["O", "I-STATE"])
        assert not gn.is_valid_bio2(["B-STATE", "I-INGREDIENT"])

    def test_unknown_label_invalid(self):
        assert not gn.is_valid_bio2(["B-FOOD"])


class TestSpanPrf:
    def test_perfect(self):
        gold = [["B-PROCESS", "B-INGREDIENT", "I-INGREDIENT"]]
        out = gn.span_prf(gold, gold)
        assert out["micro"]["f1"] == 1.0
        assert out["per_label"]["INGREDIENT"]["tp"] == 1
        assert out["macro"]["labels"] == ["INGREDIENT", "PROCESS"]
        assert out["macro"]["f1"] == 1.0

    def test_boundary_error_is_fp_and_fn(self):
        gold = [["B-INGREDIENT", "I-INGREDIENT", "O"]]
        pred = [["O", "B-INGREDIENT", "O"]]
        ing = gn.span_prf(gold, pred)["per_label"]["INGREDIENT"]
        assert (ing["tp"], ing["fp"], ing["fn"]) == (0, 1, 1)
        assert ing["f1"] == 0.0

    def test_label_error(self):
        gold = [["B-STATE", "B-INGREDIENT"]]
        pred = [["B-PROCESS", "B-INGREDIENT"]]
        out = gn.span_prf(gold, pred)
        assert out["per_label"]["STATE"]["fn"] == 1
        assert out["per_label"]["PROCESS"]["fp"] == 1
        assert out["per_label"]["INGREDIENT"]["f1"] == 1.0
        # micro: tp=1, fp=1, fn=1 -> P = R = F1 = 0.5
        assert out["micro"]["precision"] == 0.5 and out["micro"]["f1"] == 0.5

    def test_macro_skips_labels_without_gold_support(self):
        gold = [["B-INGREDIENT", "O"]]
        pred = [["B-INGREDIENT", "B-CUISINE"]]
        out = gn.span_prf(gold, pred)
        assert out["macro"]["labels"] == ["INGREDIENT"]
        assert out["macro"]["f1"] == 1.0
        assert out["per_label"]["CUISINE"]["fp"] == 1
        assert out["micro"]["precision"] == 0.5

    def test_label_subset_ignores_other_labels(self):
        gold = [["B-INGREDIENT", "B-CUISINE"]]
        pred = [["B-INGREDIENT", "O"]]
        out = gn.span_prf(gold, pred, labels=gn.SILVER_LABELS)
        assert out["micro"]["f1"] == 1.0
        assert "CUISINE" not in out["per_label"]

    def test_hand_computed_counts(self):
        gold = [["B-PROCESS", "O", "B-INGREDIENT", "I-INGREDIENT"],
                ["B-UTENSIL", "I-UTENSIL", "O", "B-STATE"]]
        pred = [["B-PROCESS", "O", "B-INGREDIENT", "O"],
                ["B-UTENSIL", "I-UTENSIL", "O", "B-STATE"]]
        out = gn.span_prf(gold, pred)
        # tp: PROCESS, UTENSIL, STATE = 3; fp: INGREDIENT(2,2) = 1; fn: INGREDIENT(2,3) = 1
        assert (out["micro"]["tp"], out["micro"]["fp"], out["micro"]["fn"]) == (3, 1, 1)
        assert out["micro"]["f1"] == 0.75
        # macro F1 over 4 supported labels: (1 + 0 + 1 + 1) / 4
        assert out["macro"]["f1"] == 0.75

    def test_length_mismatch_raises(self):
        with pytest.raises(ValueError):
            gn.span_prf([["O"]], [["O", "O"]])
        with pytest.raises(ValueError):
            gn.span_prf([["O"]], [])


class TestTokenAccuracyAndEvaluate:
    def test_token_accuracy(self):
        assert gn.token_accuracy([["O", "B-STATE"]], [["O", "B-INGREDIENT"]]) == 0.5

    def test_evaluate_predictions(self):
        rows = [{"gold_id": 0, "tags": ["B-PROCESS", "O"]},
                {"gold_id": 1, "tags": ["B-UTENSIL"]}]
        out = gn.evaluate_predictions(rows, {0: ["B-PROCESS", "O"], 1: ["O"]})
        assert out["per_label"]["UTENSIL"]["fn"] == 1
        assert out["token_accuracy"] == pytest.approx(2 / 3, abs=1e-4)

    def test_evaluate_requires_all_predictions(self):
        with pytest.raises(ValueError):
            gn.evaluate_predictions([{"gold_id": 0, "tags": ["O"]}], {})


class TestLoadGoldTest:
    def _write(self, path, rows):
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))

    def test_load_sorted_and_validated(self, tmp_path):
        p = tmp_path / "gold.jsonl"
        self._write(p, [
            {"gold_id": 1, "tokens": ["Stir"], "tags": ["B-PROCESS"]},
            {"gold_id": 0, "tokens": ["Add", "salt"], "tags": ["B-PROCESS", "B-INGREDIENT"]},
        ])
        rows = gn.load_gold_test(p)
        assert [r["gold_id"] for r in rows] == [0, 1]

    def test_invalid_rows_raise(self, tmp_path):
        p = tmp_path / "gold.jsonl"
        self._write(p, [{"gold_id": 0, "tokens": ["a", "b"], "tags": ["O"]}])
        with pytest.raises(ValueError):
            gn.load_gold_test(p)
        self._write(p, [{"gold_id": 0, "tokens": ["a"], "tags": ["I-STATE"]}])
        with pytest.raises(ValueError):
            gn.load_gold_test(p)
        assert gn.load_gold_test(p, validate=False)[0]["gold_id"] == 0
