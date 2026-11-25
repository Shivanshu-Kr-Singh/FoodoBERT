"""Torch-free tests for the Phase-1/E3 CookBERT FoodBase NER scaffolding.

Covers config, contiguous-10%-fold construction (and equivalence to HF
`datasets` percentage splits, which CookBERT used), CookBERT's label-list
union behaviour, the fold plan, scheme aggregation, and the FoodBase↔RecipeNLG
near-dup index. None of this needs torch/transformers; the `datasets`
equivalence test is skipped if `datasets` is absent.
"""

import pytest

from src.evaluation.cookbert_suite import (
    SCHEMES,
    CookbertSuiteConfig,
    aggregate_scheme,
    build_fold_plan,
    build_label_list,
    make_contiguous_folds,
    recipe_text,
)

CONFIG_PATH = "configs/phase1_cookbert_suite.yaml"


def _fb_rows(n, n_labels_per_scheme=None):
    """Toy FoodBase rows: `n` recipes, each 3 words, with all 5 ner-* columns."""
    rows = []
    for i in range(n):
        row = {"id": f"r{i}", "words": ["bring", "water", "boil"]}
        for scheme, meta in SCHEMES.items():
            # simple alternating tags so folds see >1 label
            tag = "B-FOOD" if i % 2 == 0 else "O"
            row[meta["column"]] = [tag, "O", "O"]
        rows.append(row)
    return rows


# ──────────────────────────────────────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────────────────────────────────────

class TestConfig:
    def test_loads_yaml(self):
        c = CookbertSuiteConfig.from_yaml(CONFIG_PATH)
        assert c.k_folds == 10
        assert c.num_train_epochs == 15
        assert c.learning_rate == pytest.approx(2e-5)
        # Memory-only adjustment for the shared GPU: per-device 8 x accum 4
        # (effective batch still 32), max_seq_length capped at 512.
        assert c.per_device_train_batch_size == 8
        assert c.gradient_accumulation_steps == 4
        assert c.seed == 42
        assert c.max_seq_length == 512
        assert c.schemes == list(SCHEMES)

    def test_effective_batch_is_32(self):
        # The effective batch (per_device x accum) must stay 32 regardless of
        # how it is split, since that is the protocol-defining quantity.
        c = CookbertSuiteConfig.from_yaml(CONFIG_PATH)
        assert c.per_device_train_batch_size * c.gradient_accumulation_steps == 32

    def test_validate_rejects_unknown_scheme(self):
        with pytest.raises(ValueError):
            CookbertSuiteConfig(schemes=["food-classification", "nope"]).validate()

    def test_validate_rejects_k_lt_2(self):
        with pytest.raises(ValueError):
            CookbertSuiteConfig(k_folds=1).validate()

    def test_validate_rejects_bad_accum(self):
        with pytest.raises(ValueError):
            CookbertSuiteConfig(gradient_accumulation_steps=0).validate()


# ──────────────────────────────────────────────────────────────────────────────
# Folds
# ──────────────────────────────────────────────────────────────────────────────

class TestMakeContiguousFolds:
    def test_1000_rows_clean_100_slices(self):
        folds = make_contiguous_folds(1000, 10)
        assert len(folds) == 10
        for j, (train_idx, test_idx) in enumerate(folds):
            assert test_idx == list(range(j * 100, (j + 1) * 100))
            assert len(train_idx) == 900
            # train and test partition range(1000) exactly
            assert sorted(train_idx + test_idx) == list(range(1000))

    def test_test_folds_cover_everything_once(self):
        folds = make_contiguous_folds(1000, 10)
        all_test = sorted(i for _, test in folds for i in test)
        assert all_test == list(range(1000))

    def test_contiguous_test_slices(self):
        folds = make_contiguous_folds(1000, 10)
        for _, test_idx in folds:
            assert test_idx == list(range(test_idx[0], test_idx[-1] + 1))

    def test_floor_rounding_uneven(self):
        # n not divisible by k: boundaries are floor(j*n/k).
        folds = make_contiguous_folds(97, 10)
        bounds = [(j * 97) // 10 for j in range(11)]
        for j, (_, test_idx) in enumerate(folds):
            assert test_idx == list(range(bounds[j], bounds[j + 1]))

    def test_rejects_k_lt_2(self):
        with pytest.raises(ValueError):
            make_contiguous_folds(100, 1)

    def test_rejects_n_lt_k(self):
        with pytest.raises(ValueError):
            make_contiguous_folds(5, 10)

    def test_matches_hf_datasets_percentage_splits(self):
        # CookBERT used datasets `train[k%:k+10%]`; our contiguous slices must
        # reproduce those index ranges exactly.
        datasets = pytest.importorskip("datasets")
        if not hasattr(datasets, "load_dataset"):
            pytest.skip("HF `datasets` not importable (a local datasets/ directory shadows it)")
        n = 1000
        data = [{"x": i} for i in range(n)]
        import json
        import os
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "data.json")
            with open(p, "w") as fh:
                for row in data:
                    fh.write(json.dumps(row) + "\n")
            test_splits = datasets.load_dataset(
                path="json", data_files=p,
                split=[f"train[{k}%:{k + 10}%]" for k in range(0, 100, 10)],
            )
            folds = make_contiguous_folds(n, 10)
            for j in range(10):
                hf_test_ids = test_splits[j]["x"]
                _, our_test_idx = folds[j]
                assert hf_test_ids == our_test_idx


# ──────────────────────────────────────────────────────────────────────────────
# Label list (CookBERT get_label_list behaviour)
# ──────────────────────────────────────────────────────────────────────────────

class TestBuildLabelList:
    def test_sorted_union_of_train(self):
        train = [["O", "B-FOOD"], ["O", "I-FOOD"]]
        test = [["O"]]
        assert build_label_list(train, test) == ["B-FOOD", "I-FOOD", "O"]

    def test_test_only_labels_appended_after(self):
        train = [["O", "B-FOOD"]]
        test = [["O", "B-DRINK"]]  # B-DRINK only in test
        out = build_label_list(train, test)
        # train labels sorted first, test-only appended at the end
        assert out[:2] == ["B-FOOD", "O"]
        assert "B-DRINK" in out[2:]

    def test_no_duplicates(self):
        train = [["O", "B-FOOD"], ["B-FOOD", "O"]]
        test = [["B-FOOD"]]
        out = build_label_list(train, test)
        assert len(out) == len(set(out))


# ──────────────────────────────────────────────────────────────────────────────
# Fold plan + aggregation + helpers
# ──────────────────────────────────────────────────────────────────────────────

class TestFoldPlanAndAgg:
    def test_fold_plan_shape(self):
        rows = _fb_rows(1000)
        cfg = CookbertSuiteConfig()
        plan = build_fold_plan(rows, cfg)
        assert plan["n_recipes"] == 1000
        assert plan["k_folds"] == 10
        assert set(plan["per_scheme"]) == set(SCHEMES)
        assert plan["total_runs_per_model"] == 10 * len(SCHEMES)
        fc = plan["per_scheme"]["food-classification"]
        assert fc["cookbert_f1"] == 94.47
        assert len(fc["folds"]) == 10
        assert fc["folds"][0]["n_train"] == 900
        assert fc["folds"][0]["n_test"] == 100

    def test_fold_plan_subset_of_schemes(self):
        rows = _fb_rows(100)
        cfg = CookbertSuiteConfig(schemes=["foodon"])
        plan = build_fold_plan(rows, cfg)
        assert list(plan["per_scheme"]) == ["foodon"]
        assert plan["total_runs_per_model"] == 10

    def test_aggregate_scheme_mean_std(self):
        folds = [
            {"metrics": {"precision": 0.9, "recall": 0.8, "f1": 0.85, "accuracy": 0.95}},
            {"metrics": {"precision": 0.7, "recall": 0.8, "f1": 0.75, "accuracy": 0.93}},
        ]
        agg = aggregate_scheme(folds)
        assert agg["precision"]["mean"] == pytest.approx(0.8)
        assert agg["f1"]["mean"] == pytest.approx(0.8)
        assert agg["f1"]["n"] == 2

    def test_recipe_text(self):
        row = {"words": ["bring", "water", "to", "boil"]}
        assert recipe_text(row) == "bring water to boil"


# ──────────────────────────────────────────────────────────────────────────────
# Near-dup index (MinHashLSH is numpy-only, no torch)
# ──────────────────────────────────────────────────────────────────────────────

class TestNearDupIndex:
    def test_foodbase_index_builds(self):
        from src.data.duplicates import MinHashLSH
        from src.evaluation.foodbase_dedup import _foodbase_index

        rows = [
            {"words": ["bring", "the", "water", "to", "a", "rolling", "boil", "now"]},
            {"words": ["preheat", "the", "oven", "to", "four", "hundred", "degrees"]},
        ]
        lsh = MinHashLSH(num_perm=32, bands=8, shingle_size=2)
        sigs, buckets = _foodbase_index(rows, lsh)
        assert set(sigs) == {0, 1}
        assert all(len(s) == 32 for s in sigs.values())
        assert len(buckets) > 0

    def test_identical_text_high_jaccard(self):
        from src.data.duplicates import MinHashLSH

        lsh = MinHashLSH(num_perm=64, bands=16, shingle_size=2)
        words = "bring the water to a rolling boil and reduce heat to low"
        s = lsh.signature(words)
        assert lsh.jaccard_estimate(s, s) == pytest.approx(1.0)

    def test_near_dup_check_smoke_streaming(self, tmp_path):
        # Build a tiny RecipeNLG-like gz with one recipe that duplicates a
        # FoodBase recipe's instructions and one that doesn't; confirm the
        # streaming check flags exactly the duplicate.
        import gzip
        import json

        from src.evaluation.foodbase_dedup import near_dup_check

        fb = [
            {"words": "bring the water and quinoa to a boil in a saucepan then "
                      "reduce heat and simmer until tender".split()},
            {"words": "whisk the eggs with sugar and vanilla until pale and "
                      "fluffy then fold in the flour".split()},
        ]
        corpus = tmp_path / "recipes_clean.jsonl.gz"
        with gzip.open(corpus, "wt", encoding="utf-8") as fh:
            # near-duplicate of fb[0]
            fh.write(json.dumps({"id": 111, "instructions": [
                "Bring the water and quinoa to a boil in a saucepan then "
                "reduce heat and simmer until tender."]}) + "\n")
            # unrelated
            fh.write(json.dumps({"id": 222, "instructions": [
                "Grill the steak over high heat for four minutes per side."]}) + "\n")
        out = near_dup_check(fb, recipes_clean_path=corpus, min_jaccard=0.5,
                             num_perm=64, bands=16, shingle_size=2)
        assert out["n_foodbase"] == 2
        assert out["n_recipenlg_streamed"] == 2
        # fb[0] should have a high-jaccard match; fb[1] should not
        best0 = next(r for r in out["per_recipe"] if r["foodbase_index"] == 0)
        best1 = next(r for r in out["per_recipe"] if r["foodbase_index"] == 1)
        assert best0["best_jaccard"] >= 0.5
        assert best0["best_recipenlg_id"] == 111
        assert best1["best_jaccard"] < 0.5
        assert out["n_near_dup"] == 1
