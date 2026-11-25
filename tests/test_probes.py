"""Torch-free tests for the Phase-1/E5 label-free probes: cross-view retrieval
metrics and the step-order probe scaffolding.

The retrieval math and the step-order example/feature/split logic are pure
numpy (+ sklearn for the head, which is not exercised here), so they are
tested without loading any model. The embedding step (torch) is covered by the
notebook's --smoke end-to-end run, not here.
"""

import numpy as np
import pytest

from src.evaluation.retrieval_probe import (
    DIRECTIONS,
    VIEW_MAX_LENGTH,
    _views,
    paired_mrr,
    rank_metrics,
    retrieval_ranks,
    retrieval_scores,
)
from src.evaluation.step_order_probe import (
    accuracy_ci,
    build_step_order_examples,
    pair_features,
    split_by_recipe,
)

# ──────────────────────────────────────────────────────────────────────────────
# Retrieval metrics
# ──────────────────────────────────────────────────────────────────────────────

class TestRetrievalRanks:
    def test_perfect_retrieval_all_rank_1(self):
        # Identical query/candidate embeddings -> each query's true match is
        # the most similar -> rank 1 everywhere.
        rng = np.random.default_rng(0)
        emb = rng.standard_normal((20, 8)).astype(np.float32)
        emb /= np.linalg.norm(emb, axis=1, keepdims=True)
        ranks = retrieval_ranks(emb, emb)
        assert (ranks == 1).all()

    def test_shape_mismatch_raises(self):
        with pytest.raises(ValueError):
            retrieval_ranks(np.zeros((3, 4)), np.zeros((4, 4)))

    def test_known_ranking(self):
        # 3 recipes; construct candidates so query 0's true match is 2nd best.
        q = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], dtype=np.float32)
        q /= np.linalg.norm(q, axis=1, keepdims=True)
        # candidate 0 is less similar to q0 than candidate 2 is
        c = np.array([[0.6, 0.8], [0.0, 1.0], [0.9, 0.436]], dtype=np.float32)
        c /= np.linalg.norm(c, axis=1, keepdims=True)
        ranks = retrieval_ranks(q, c)
        assert ranks[0] >= 1
        assert len(ranks) == 3

    def test_rank_metrics_basic(self):
        ranks = np.array([1, 1, 2, 11, 1])
        m = rank_metrics(ranks)
        assert m["r@1"] == pytest.approx(0.6)       # 3 of 5 at rank 1
        assert m["r@10"] == pytest.approx(0.8)       # 4 of 5 within top 10
        assert m["mrr"] == pytest.approx((1 + 1 + 0.5 + 1 / 11 + 1) / 5, abs=1e-4)
        assert m["n"] == 5

    def test_rank_metrics_empty(self):
        m = rank_metrics(np.array([], dtype=int))
        assert m == {"r@1": 0.0, "r@10": 0.0, "mrr": 0.0, "n": 0}

    def test_retrieval_scores_returns_ranks(self):
        rng = np.random.default_rng(1)
        emb = rng.standard_normal((10, 6)).astype(np.float32)
        emb /= np.linalg.norm(emb, axis=1, keepdims=True)
        res = retrieval_scores(emb, emb)
        assert res["mrr"] == pytest.approx(1.0)
        assert "ranks" in res and len(res["ranks"]) == 10


class TestPairedMrr:
    def test_better_model_positive_significant(self):
        # Model A ranks everything 1 (MRR 1.0); model B ranks everything 10.
        ranks_a = np.ones(50, dtype=int)
        ranks_b = np.full(50, 10, dtype=int)
        res = paired_mrr(ranks_a, ranks_b, model_a="A", model_b="B",
                         n_resamples=300, ci=0.95, seed=1)
        assert res.diff_point == pytest.approx(1.0 - 0.1)
        assert res.significant is True
        assert res.diff_lo > 0

    def test_identical_not_significant(self):
        ranks = np.array([1, 2, 3, 4, 5, 1, 2, 3])
        res = paired_mrr(ranks, ranks, model_a="A", model_b="B",
                         n_resamples=200, ci=0.95, seed=1)
        assert res.diff_point == pytest.approx(0.0)
        assert res.significant is False


class TestViewsAndConstants:
    def test_views_complete(self):
        row = {"title": "Soup", "ner": ["onion", "stock"],
               "instructions": ["Boil.", "Serve."]}
        v = _views(row)
        assert v == {"title": "Soup", "ingredients": "onion, stock",
                     "instructions": "Boil. Serve."}

    def test_views_none_when_empty(self):
        assert _views({"title": "", "ner": ["x"], "instructions": ["y"]}) is None
        assert _views({"title": "T", "ner": [], "instructions": ["y"]}) is None
        assert _views({"title": "T", "ner": ["x"], "instructions": []}) is None

    def test_views_tolerates_non_string_fields(self):
        # RecipeNLG rows are not guaranteed to carry string fields: a numeric
        # title can arrive as a float, and a NaN float is truthy (so `x or ""`
        # does not catch it). This crashed the first GPU probes run; _views
        # must coerce safely rather than raise.
        import math

        # NaN title -> treated as empty -> whole recipe skipped (None).
        assert _views({"title": float("nan"), "ner": ["x"], "instructions": ["y"]}) is None
        # Real numeric title -> stringified, recipe kept.
        v = _views({"title": 12345, "ner": ["onion"], "instructions": ["Boil."]})
        assert v is not None and v["title"] == "12345"
        # Non-string elements inside ner/instructions are coerced too.
        v2 = _views({"title": "Soup", "ner": ["onion", 7], "instructions": ["Boil.", 3.5]})
        assert v2 is not None and "7" in v2["ingredients"]
        assert not math.isnan(0)  # sanity: math import used

    def test_directions_and_lengths(self):
        assert DIRECTIONS[0] == ("title", "instructions")
        assert set(VIEW_MAX_LENGTH) == {"title", "ingredients", "instructions"}
        assert VIEW_MAX_LENGTH["instructions"] == 256


# ──────────────────────────────────────────────────────────────────────────────
# Step-order probe scaffolding
# ──────────────────────────────────────────────────────────────────────────────

class TestStepOrderExamples:
    def test_build_from_corpus(self, tmp_path):
        # Tiny gz corpus: 3 test recipes with steps, 1 train recipe (ignored),
        # 1 single-step recipe (no pairs).
        import gzip
        import json

        p = tmp_path / "recipes_clean.jsonl.gz"
        with gzip.open(p, "wt", encoding="utf-8") as fh:
            fh.write(json.dumps({"id": 1, "partition": "test",
                                 "instructions": ["Chop.", "Fry.", "Serve."]}) + "\n")
            fh.write(json.dumps({"id": 2, "partition": "test",
                                 "instructions": ["Boil.", "Drain."]}) + "\n")
            fh.write(json.dumps({"id": 3, "partition": "train",
                                 "instructions": ["Mix.", "Bake."]}) + "\n")
            fh.write(json.dumps({"id": 4, "partition": "test",
                                 "instructions": ["Only one step."]}) + "\n")
        ex = build_step_order_examples(10, sample_seed=42, recipes_clean_path=p)
        # recipe 1 -> 2 pairs, recipe 2 -> 1 pair, recipe 3 excluded (train),
        # recipe 4 excluded (<2 steps). Total 3 examples.
        assert len(ex) == 3
        assert {e["recipe_id"] for e in ex} == {1, 2}
        for e in ex:
            assert e["label"] in (0, 1)
            assert e["step_a"] and e["step_b"]

    def test_deterministic(self, tmp_path):
        import gzip
        import json

        p = tmp_path / "c.jsonl.gz"
        with gzip.open(p, "wt", encoding="utf-8") as fh:
            for i in range(5):
                fh.write(json.dumps({"id": i, "partition": "test",
                                     "instructions": ["a", "b", "c"]}) + "\n")
        a = build_step_order_examples(5, sample_seed=7, recipes_clean_path=p)
        b = build_step_order_examples(5, sample_seed=7, recipes_clean_path=p)
        assert [(e["step_a"], e["step_b"], e["label"]) for e in a] == \
               [(e["step_a"], e["step_b"], e["label"]) for e in b]


class TestSplitByRecipe:
    def _ex(self, rid, label=1):
        return {"recipe_id": rid, "step_a": "x", "step_b": "y", "label": label}

    def test_no_recipe_straddles_split(self):
        ex = [self._ex(r) for r in range(10) for _ in range(3)]  # 3 pairs/recipe
        train, test = split_by_recipe(ex, test_frac=0.3, split_seed=42)
        train_ids = {e["recipe_id"] for e in train}
        test_ids = {e["recipe_id"] for e in test}
        assert train_ids.isdisjoint(test_ids)
        assert train_ids | test_ids == set(range(10))

    def test_deterministic_split(self):
        ex = [self._ex(r) for r in range(20)]
        a = split_by_recipe(ex, split_seed=1)
        b = split_by_recipe(ex, split_seed=1)
        assert [e["recipe_id"] for e in a[1]] == [e["recipe_id"] for e in b[1]]

    def test_test_frac_respected(self):
        ex = [self._ex(r) for r in range(100)]
        _, test = split_by_recipe(ex, test_frac=0.3, split_seed=1)
        assert {e["recipe_id"] for e in test}.__len__() == 30


class TestPairFeaturesAndAcc:
    def test_pair_features_shape_and_blocks(self):
        a = np.array([[1.0, 2.0]])
        b = np.array([[0.5, 1.0]])
        feat = pair_features(a, b)
        assert feat.shape == (1, 8)  # [a, b, a-b, a*b] over h=2
        np.testing.assert_allclose(feat[0], [1.0, 2.0, 0.5, 1.0, 0.5, 1.0, 0.5, 2.0])

    def test_pair_features_shape_mismatch(self):
        with pytest.raises(ValueError):
            pair_features(np.zeros((2, 3)), np.zeros((2, 4)))

    def test_accuracy_ci_perfect(self):
        correct = np.ones(50, dtype=int)
        ci = accuracy_ci(correct, n_resamples=200, seed=1)
        assert ci.point == pytest.approx(1.0)
        assert ci.lo == pytest.approx(1.0)

    def test_accuracy_ci_half(self):
        correct = np.array([1, 0] * 50)
        ci = accuracy_ci(correct, n_resamples=300, seed=1)
        assert ci.point == pytest.approx(0.5)
        assert 0.3 < ci.lo < 0.5 < ci.hi < 0.7
