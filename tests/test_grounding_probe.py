"""Tests for the frozen-encoder grounding probe and the gold-kfold pairing."""
import gzip
import json

import numpy as np
import pytest

from src.evaluation import grounding_probe as gp
from src.evaluation.gold_kfold_pairs import compare_models, load_pooled
from src.evaluation.predictions import save_ner_predictions


class TestAuc:
    def test_matches_sklearn_with_ties(self):
        metrics = pytest.importorskip("sklearn.metrics")
        rng = np.random.default_rng(0)
        y = rng.integers(0, 2, 200)
        s = np.round(rng.normal(size=200) + y, 1)       # rounding creates ties
        assert gp.auc(y, s) == pytest.approx(metrics.roc_auc_score(y, s))

    def test_perfect_and_degenerate(self):
        assert gp.auc(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9])) == 1.0
        assert gp.auc(np.array([1, 1]), np.array([0.3, 0.4])) == 0.5


class TestExamples:
    def _corpus(self, tmp_path):
        p = tmp_path / "c.jsonl.gz"
        rows = [
            {"id": 1, "partition": "test", "ner": ["flour", "sugar", "butter", "eggs"],
             "instructions": ["Cream the butter and sugar.", "Add eggs."]},
            {"id": 2, "partition": "train", "ner": ["a1b", "c2d", "e3f"],
             "instructions": ["Mix a1b."]},
            {"id": 3, "partition": "test", "ner": ["salt"], "instructions": ["Add salt."]},
            {"id": 4, "partition": "test", "ner": ["rice", "water", "salt"],
             "instructions": ["Boil the rice in water with salt."]},
        ]
        with gzip.open(p, "wt") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")
        return p

    def test_sampling_test_partition_only_and_min_ingredients(self, tmp_path):
        recs = gp.sample_test_records(10, recipes_clean_path=self._corpus(tmp_path))
        assert {r["id"] for r in recs} == {1, 4}        # train + <3 ingredients excluded

    def test_examples_reproducible(self, tmp_path):
        recs = gp.sample_test_records(10, recipes_clean_path=self._corpus(tmp_path))
        a = gp.build_examples(recs)
        b = gp.build_examples(recs)
        assert [i for i, _ in a["ground"]] == [i for i, _ in b["ground"]]
        assert [e["pieces"] for _, e in a["swap"]] == [e["pieces"] for _, e in b["swap"]]
        assert len(a["ground"]) >= 1

    def test_split_ids_recipe_disjoint_and_stable(self):
        ids = list(range(50))
        t1 = gp.split_ids(ids, seed=3)
        assert t1 == gp.split_ids(ids, seed=3)
        assert len(t1) == 15


class TestGoldKfoldPairs:
    def _write(self, root, model, size, fold, seed, golds, preds):
        rows = [{"gold_id": gid, "tokens": ["w"] * len(g), "tags": g} for gid, g in golds]
        save_ner_predictions(root / "gold_kfold" / model / f"size{size}_fold{fold}_seed{seed}.jsonl",
                             rows, {gid: p for (gid, _), p in zip(golds, preds)})

    def test_pools_folds_and_pairs(self, tmp_path):
        gold = [(i, ["B-INGREDIENT", "O"]) for i in range(20)]
        for fold, sl in ((0, gold[:10]), (1, gold[10:])):
            self._write(tmp_path, "good", 100, fold, 42, sl, [g for _, g in sl])
            self._write(tmp_path, "bad", 100, fold, 42, sl, [["O", "O"]] * len(sl))
        pooled = load_pooled("good", 100, experiments_dir=tmp_path)
        assert len(pooled) == 20
        r = compare_models("good", "bad", 100, experiments_dir=tmp_path, n_resamples=200)
        assert r.diff_point == pytest.approx(1.0) and r.significant and r.n_units == 20

    def test_rejects_mismatched_gold(self, tmp_path):
        self._write(tmp_path, "a", 100, 0, 42, [(0, ["B-INGREDIENT"])], [["B-INGREDIENT"]])
        self._write(tmp_path, "b", 100, 0, 42, [(0, ["B-PROCESS"])], [["B-PROCESS"]])
        with pytest.raises(ValueError, match="same gold"):
            compare_models("a", "b", 100, experiments_dir=tmp_path, n_resamples=50)
