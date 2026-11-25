"""Torch-free tests for the Phase-1 significance module (paired bootstrap +
McNemar) and the prediction save/load round-trip.

None of this needs torch, transformers, datasets, or network access — it is
pure numpy/scipy over hand-built prediction lists, exactly the offline path
E1 is meant to enable.
"""

import json

import numpy as np
import pytest

from src.evaluation.predictions import (
    align_cuisine_for_significance,
    align_ner_for_significance,
    cuisine_predictions_path,
    load_cuisine_predictions,
    load_ner_predictions,
    ner_predictions_path,
    save_cuisine_predictions,
    save_ner_predictions,
)
from src.evaluation.significance import (
    all_pairs_cuisine,
    all_pairs_ner,
    mcnemar_cuisine,
    paired_bootstrap,
    paired_bootstrap_cuisine,
    paired_bootstrap_ner,
)

# ──────────────────────────────────────────────────────────────────────────────
# Generic paired bootstrap engine
# ──────────────────────────────────────────────────────────────────────────────

class TestPairedBootstrapEngine:
    def test_identical_models_zero_difference(self):
        # Two closures computing the SAME metric -> the paired difference is
        # exactly 0 on every resample, so the CI is [0, 0] and not significant.
        vals = np.array([1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0])

        def metric(idx):
            return float(vals[idx].mean())

        res = paired_bootstrap(metric, metric, len(vals), n_resamples=500, seed=0)
        assert res.diff_point == pytest.approx(0.0)
        assert res.diff_lo == pytest.approx(0.0)
        assert res.diff_hi == pytest.approx(0.0)
        assert res.significant is False

    def test_clearly_better_model_is_significant(self):
        # Model A right everywhere, B wrong everywhere: the difference is +1
        # with a degenerate (zero-width) distribution, so the CI excludes 0.
        a = np.ones(50)
        b = np.zeros(50)

        def ma(idx):
            return float(a[idx].mean())

        def mb(idx):
            return float(b[idx].mean())

        res = paired_bootstrap(ma, mb, 50, model_a="A", model_b="B", n_resamples=500, seed=1)
        assert res.diff_point == pytest.approx(1.0)
        assert res.significant is True
        assert res.diff_lo > 0.0

    def test_reproducible_from_seed(self):
        vals_a = np.array([1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0])
        vals_b = np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0])

        def ma(idx):
            return float(vals_a[idx].mean())

        def mb(idx):
            return float(vals_b[idx].mean())

        r1 = paired_bootstrap(ma, mb, 10, n_resamples=300, seed=7)
        r2 = paired_bootstrap(ma, mb, 10, n_resamples=300, seed=7)
        assert r1.diff_lo == r2.diff_lo
        assert r1.diff_hi == r2.diff_hi
        assert r1.diff_mean == r2.diff_mean

    def test_point_estimate_uses_full_data(self):
        vals = np.array([1.0, 0.0, 1.0, 0.0])

        def metric(idx):
            return float(vals[idx].mean())

        res = paired_bootstrap(metric, metric, 4, n_resamples=50, seed=0)
        assert res.a_ci.point == pytest.approx(0.5)  # full-data mean, not resampled

    def test_rejects_bad_args(self):
        def metric(idx):
            return 0.0

        with pytest.raises(ValueError):
            paired_bootstrap(metric, metric, 0, n_resamples=10)
        with pytest.raises(ValueError):
            paired_bootstrap(metric, metric, 5, n_resamples=0)
        with pytest.raises(ValueError):
            paired_bootstrap(metric, metric, 5, ci=1.5)


# ──────────────────────────────────────────────────────────────────────────────
# NER paired bootstrap (span-F1 over sentences)
# ──────────────────────────────────────────────────────────────────────────────

class TestPairedBootstrapNer:
    def _toy(self):
        # 4 sentences, each with one INGREDIENT span on token 0.
        gold = [["B-INGREDIENT", "O"], ["B-INGREDIENT", "O"],
                ["B-INGREDIENT", "O"], ["B-INGREDIENT", "O"]]
        # Model A: all correct. Model B: all wrong (predicts O).
        pred_a = [list(g) for g in gold]
        pred_b = [["O", "O"] for _ in gold]
        return gold, pred_a, pred_b

    def test_micro_f1_perfect_vs_zero(self):
        gold, pred_a, pred_b = self._toy()
        res = paired_bootstrap_ner(
            gold, pred_a, pred_b, model_a="A", model_b="B",
            scope="micro", n_resamples=300, seed=1,
        )
        assert res.a_ci.point == pytest.approx(1.0)
        assert res.b_ci.point == pytest.approx(0.0)
        assert res.diff_point == pytest.approx(1.0)
        assert res.significant is True

    def test_per_label_scope_requires_entity(self):
        gold, pred_a, pred_b = self._toy()
        with pytest.raises(ValueError):
            paired_bootstrap_ner(gold, pred_a, pred_b, scope="per_label")

    def test_per_label_entity_must_be_known(self):
        gold, pred_a, pred_b = self._toy()
        with pytest.raises(ValueError):
            paired_bootstrap_ner(gold, pred_a, pred_b, scope="per_label", entity="NOPE")

    def test_per_label_process(self):
        gold = [["B-PROCESS", "O"], ["B-PROCESS", "O"]]
        pred_a = [["B-PROCESS", "O"], ["B-PROCESS", "O"]]
        pred_b = [["O", "O"], ["B-PROCESS", "O"]]
        res = paired_bootstrap_ner(
            gold, pred_a, pred_b, scope="per_label", entity="PROCESS",
            n_resamples=200, seed=2,
        )
        assert res.a_ci.point == pytest.approx(1.0)
        assert res.metric == "ner_f1[PROCESS]"

    def test_length_mismatch_raises(self):
        with pytest.raises(ValueError):
            paired_bootstrap_ner([["O"]], [["O"]], [["O"], ["O"]])

    def test_all_pairs_three_models(self):
        gold = [["B-INGREDIENT", "O"]] * 6
        preds = {
            "perfect": [["B-INGREDIENT", "O"]] * 6,
            "half": [["B-INGREDIENT", "O"]] * 3 + [["O", "O"]] * 3,
            "zero": [["O", "O"]] * 6,
        }
        results = all_pairs_ner(gold, preds, scope="micro", n_resamples=200, seed=1)
        assert len(results) == 3  # C(3,2)
        pairs = {(r.model_a, r.model_b) for r in results}
        assert pairs == {("perfect", "half"), ("perfect", "zero"), ("half", "zero")}


# ──────────────────────────────────────────────────────────────────────────────
# Cuisine paired bootstrap + McNemar
# ──────────────────────────────────────────────────────────────────────────────

class TestCuisineSignificance:
    def test_accuracy_bootstrap(self):
        labels = ["Italian", "Chinese"]
        y_true = ["Italian", "Chinese", "Italian", "Chinese"]
        pred_a = ["Italian", "Chinese", "Italian", "Chinese"]   # 4/4
        pred_b = ["Chinese", "Chinese", "Chinese", "Chinese"]   # 2/4
        res = paired_bootstrap_cuisine(
            y_true, pred_a, pred_b, labels, scope="accuracy", n_resamples=300, seed=1,
        )
        assert res.a_ci.point == pytest.approx(1.0)
        assert res.b_ci.point == pytest.approx(0.5)
        assert res.diff_point == pytest.approx(0.5)

    def test_mcnemar_table_counts(self):
        y_true = ["I", "C", "I", "C", "I"]
        #          A: R   R   W   R   W   (3 right)
        #          B: R   W   R   R   W   (3 right)
        pred_a = ["I", "C", "X", "C", "X"]
        pred_b = ["I", "X", "I", "C", "X"]
        res = mcnemar_cuisine(y_true, pred_a, pred_b, model_a="A", model_b="B")
        assert res.n == 5
        assert res.both_correct == 2     # idx 0, 3
        assert res.a_only == 1           # idx 1 (A right, B wrong)
        assert res.b_only == 1           # idx 2 (A wrong, B right)
        assert res.both_wrong == 1       # idx 4
        assert res.n_discordant == 2

    def test_mcnemar_no_discordant_pairs_pvalue_one(self):
        y_true = ["I", "C", "I"]
        pred_a = ["I", "C", "X"]
        pred_b = ["I", "C", "X"]  # identical to A -> zero discordant
        res = mcnemar_cuisine(y_true, pred_a, pred_b)
        assert res.n_discordant == 0
        assert res.p_value == 1.0

    def test_mcnemar_strongly_one_sided_is_small_p(self):
        # A beats B on 20 discordant pairs, 0 the other way -> tiny p.
        y_true = ["I"] * 20
        pred_a = ["I"] * 20          # all right
        pred_b = ["C"] * 20          # all wrong
        res = mcnemar_cuisine(y_true, pred_a, pred_b)
        assert res.a_only == 20
        assert res.b_only == 0
        assert res.p_value < 0.001

    def test_all_pairs_cuisine_structure(self):
        labels = ["I", "C"]
        y_true = ["I", "C", "I", "C"]
        preds = {
            "a": ["I", "C", "I", "C"],
            "b": ["I", "C", "C", "C"],
        }
        out = all_pairs_cuisine(y_true, preds, labels, n_resamples=200, seed=1)
        assert len(out["bootstrap"]) == 1
        assert len(out["mcnemar"]) == 1
        assert out["bootstrap"][0].model_a == "a"
        assert out["bootstrap"][0].model_b == "b"

    def test_length_mismatch_raises(self):
        with pytest.raises(ValueError):
            mcnemar_cuisine(["I", "C"], ["I"], ["I", "C"])


# ──────────────────────────────────────────────────────────────────────────────
# Prediction save/load round-trip + alignment
# ──────────────────────────────────────────────────────────────────────────────

class TestPredictionIO:
    def _gold_rows(self):
        return [
            {"gold_id": 2, "recipe_id": 100, "tokens": ["cut", "onion"],
             "tags": ["B-PROCESS", "B-INGREDIENT"]},
            {"gold_id": 0, "recipe_id": 101, "tokens": ["boil", "water"],
             "tags": ["B-PROCESS", "B-INGREDIENT"]},
            {"gold_id": 1, "recipe_id": 102, "tokens": ["pan"], "tags": ["B-UTENSIL"]},
        ]

    def test_ner_round_trip_sorted_by_gold_id(self, tmp_path):
        gold_rows = self._gold_rows()
        predictions = {
            2: ["B-PROCESS", "O"],
            0: ["B-PROCESS", "B-INGREDIENT"],
            1: ["B-UTENSIL"],
        }
        path = tmp_path / "seed42.jsonl"
        save_ner_predictions(path, gold_rows, predictions)

        lines = [json.loads(ln) for ln in path.read_text().splitlines()]
        assert [r["gold_id"] for r in lines] == [0, 1, 2]  # sorted

        loaded = load_ner_predictions(path)
        assert loaded[0]["pred_tags"] == ["B-PROCESS", "B-INGREDIENT"]
        assert loaded[2]["gold_tags"] == ["B-PROCESS", "B-INGREDIENT"]

    def test_ner_missing_prediction_raises(self, tmp_path):
        gold_rows = self._gold_rows()
        predictions = {0: ["B-PROCESS", "B-INGREDIENT"], 1: ["B-UTENSIL"]}  # 2 missing
        with pytest.raises(ValueError):
            save_ner_predictions(tmp_path / "x.jsonl", gold_rows, predictions)

    def test_ner_pred_length_mismatch_raises(self, tmp_path):
        gold_rows = self._gold_rows()
        predictions = {2: ["B-PROCESS"], 0: ["O", "O"], 1: ["O"]}  # gold_id 2 too short
        with pytest.raises(ValueError):
            save_ner_predictions(tmp_path / "x.jsonl", gold_rows, predictions)

    def test_cuisine_round_trip_sorted_by_recipe_id(self, tmp_path):
        eval_rows = [
            {"id": 300, "text": "...", "cuisine": "Italian"},
            {"id": 100, "text": "...", "cuisine": "Chinese"},
            {"id": 200, "text": "...", "cuisine": "Indian"},
        ]
        preds = ["Italian", "Chinese", "Thai"]
        path = tmp_path / "seed42.jsonl"
        save_cuisine_predictions(path, eval_rows, preds)
        lines = [json.loads(ln) for ln in path.read_text().splitlines()]
        assert [r["recipe_id"] for r in lines] == [100, 200, 300]

        loaded = load_cuisine_predictions(path)
        assert loaded[100]["gold"] == "Chinese"
        assert loaded[200]["pred"] == "Thai"

    def test_cuisine_length_mismatch_raises(self, tmp_path):
        eval_rows = [{"id": 1, "text": "x", "cuisine": "Italian"}]
        with pytest.raises(ValueError):
            save_cuisine_predictions(tmp_path / "x.jsonl", eval_rows, ["Italian", "Chinese"])

    def test_path_helpers(self, tmp_path):
        p = ner_predictions_path("foodobert_v1", 42, experiments_dir=tmp_path)
        assert p == tmp_path / "ner" / "foodobert_v1" / "seed42.jsonl"
        c = cuisine_predictions_path("cookbert", 43, experiments_dir=tmp_path)
        assert c == tmp_path / "cuisine" / "cookbert" / "seed43.jsonl"


class TestAlignmentForSignificance:
    def test_align_ner_shared_order(self, tmp_path):
        gold_rows = [
            {"gold_id": 0, "tokens": ["a"], "tags": ["O"]},
            {"gold_id": 1, "tokens": ["b"], "tags": ["B-PROCESS"]},
        ]
        pa = tmp_path / "a.jsonl"
        pb = tmp_path / "b.jsonl"
        save_ner_predictions(pa, gold_rows, {0: ["O"], 1: ["B-PROCESS"]})
        save_ner_predictions(pb, gold_rows, {0: ["B-PROCESS"], 1: ["O"]})

        gold_tags, preds = align_ner_for_significance({"a": pa, "b": pb})
        assert gold_tags == [["O"], ["B-PROCESS"]]
        assert preds["a"] == [["O"], ["B-PROCESS"]]
        assert preds["b"] == [["B-PROCESS"], ["O"]]

    def test_align_ner_mismatched_gold_raises(self, tmp_path):
        rows_a = [{"gold_id": 0, "tokens": ["a"], "tags": ["O"]}]
        rows_b = [{"gold_id": 0, "tokens": ["a"], "tags": ["B-PROCESS"]}]  # different gold
        pa = tmp_path / "a.jsonl"
        pb = tmp_path / "b.jsonl"
        save_ner_predictions(pa, rows_a, {0: ["O"]})
        save_ner_predictions(pb, rows_b, {0: ["O"]})
        with pytest.raises(ValueError):
            align_ner_for_significance({"a": pa, "b": pb})

    def test_align_ner_different_ids_raises(self, tmp_path):
        rows_a = [{"gold_id": 0, "tokens": ["a"], "tags": ["O"]}]
        rows_b = [{"gold_id": 5, "tokens": ["a"], "tags": ["O"]}]
        pa = tmp_path / "a.jsonl"
        pb = tmp_path / "b.jsonl"
        save_ner_predictions(pa, rows_a, {0: ["O"]})
        save_ner_predictions(pb, rows_b, {5: ["O"]})
        with pytest.raises(ValueError):
            align_ner_for_significance({"a": pa, "b": pb})

    def test_align_cuisine_shared_order(self, tmp_path):
        rows = [
            {"id": 10, "text": "x", "cuisine": "Italian"},
            {"id": 20, "text": "y", "cuisine": "Chinese"},
        ]
        pa = tmp_path / "a.jsonl"
        pb = tmp_path / "b.jsonl"
        save_cuisine_predictions(pa, rows, ["Italian", "Chinese"])
        save_cuisine_predictions(pb, rows, ["Chinese", "Chinese"])
        y_true, preds = align_cuisine_for_significance({"a": pa, "b": pb})
        assert y_true == ["Italian", "Chinese"]
        assert preds["a"] == ["Italian", "Chinese"]
        assert preds["b"] == ["Chinese", "Chinese"]

    def test_end_to_end_align_then_significance(self, tmp_path):
        # Save two models' NER preds, reload via alignment, run all_pairs_ner.
        gold_rows = [{"gold_id": i, "tokens": ["w"], "tags": ["B-INGREDIENT"]}
                     for i in range(10)]
        save_ner_predictions(
            tmp_path / "perfect.jsonl", gold_rows,
            {i: ["B-INGREDIENT"] for i in range(10)},
        )
        save_ner_predictions(
            tmp_path / "zero.jsonl", gold_rows,
            {i: ["O"] for i in range(10)},
        )
        gold_tags, preds = align_ner_for_significance({
            "perfect": tmp_path / "perfect.jsonl",
            "zero": tmp_path / "zero.jsonl",
        })
        results = all_pairs_ner(gold_tags, preds, scope="micro", n_resamples=200, seed=1)
        assert len(results) == 1
        assert results[0].diff_point == pytest.approx(1.0)
        assert results[0].significant is True
