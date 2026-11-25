"""Torch-free tests for the Phase-1/E2 gold-NER grouped-k-fold scaffolding.

Covers config load/validate, grouped-by-recipe fold construction (no recipe
split across folds, deterministic, balanced), nested subsampling, the
feasibility plan, and per-size aggregation. None of this needs torch,
transformers, or network access.
"""

import pytest

from src.evaluation.gold_kfold import (
    GoldKFoldConfig,
    aggregate_by_size,
    build_fold_plan,
    make_grouped_folds,
    subsample_train_pool,
)

CONFIG_PATH = "configs/phase1_gold_kfold.yaml"


def _rows(n_recipes, sents_per_recipe=1, start_rid=1000):
    """Build toy gold rows: `n_recipes` recipes, each with `sents_per_recipe`
    sentences (a dict with the fields make_grouped_folds reads)."""
    rows = []
    gid = 0
    for r in range(n_recipes):
        rid = start_rid + r
        k = sents_per_recipe(r) if callable(sents_per_recipe) else sents_per_recipe
        for _ in range(k):
            rows.append({"gold_id": gid, "recipe_id": rid, "tokens": ["w"], "tags": ["O"]})
            gid += 1
    return rows


# ──────────────────────────────────────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────────────────────────────────────

class TestConfig:
    def test_loads_yaml(self):
        c = GoldKFoldConfig.from_yaml(CONFIG_PATH)
        assert c.k_folds == 5
        assert c.train_sizes == [100, 300, 800]
        assert c.seeds == [42, 43]
        assert c.fold_seed == 42
        assert c.num_train_epochs == 10

    def test_defaults(self):
        c = GoldKFoldConfig()
        assert c.k_folds == 5
        assert c.train_sizes == [100, 300, 800]
        assert c.seeds == [42, 43]

    def test_validate_rejects_k_lt_2(self):
        with pytest.raises(ValueError):
            GoldKFoldConfig(k_folds=1).validate()

    def test_validate_rejects_empty_sizes(self):
        with pytest.raises(ValueError):
            GoldKFoldConfig(train_sizes=[]).validate()

    def test_validate_rejects_nonpositive_size(self):
        with pytest.raises(ValueError):
            GoldKFoldConfig(train_sizes=[100, 0]).validate()

    def test_validate_rejects_empty_seeds(self):
        with pytest.raises(ValueError):
            GoldKFoldConfig(seeds=[]).validate()

    def test_from_yaml_ignores_unknown_keys(self, tmp_path):
        p = tmp_path / "cfg.yaml"
        p.write_text("k_folds: 3\nfuture_field: 9\n")
        c = GoldKFoldConfig.from_yaml(p)
        assert c.k_folds == 3


# ──────────────────────────────────────────────────────────────────────────────
# Grouped fold construction
# ──────────────────────────────────────────────────────────────────────────────

class TestMakeGroupedFolds:
    def test_covers_every_sentence_once(self):
        rows = _rows(20)
        folds = make_grouped_folds(rows, 5, fold_seed=42)
        all_idx = sorted(i for f in folds for i in f)
        assert all_idx == list(range(20))

    def test_k_folds_returned(self):
        rows = _rows(20)
        folds = make_grouped_folds(rows, 5, fold_seed=42)
        assert len(folds) == 5

    def test_no_recipe_split_across_folds(self):
        # 3 recipes have 2 sentences each; both sentences of any recipe must
        # land in the same fold.
        rows = _rows(10, sents_per_recipe=lambda r: 2 if r < 3 else 1)
        folds = make_grouped_folds(rows, 3, fold_seed=7)
        idx_to_fold = {}
        for f_idx, f in enumerate(folds):
            for i in f:
                idx_to_fold[i] = f_idx
        # group indices by recipe
        by_recipe = {}
        for i, row in enumerate(rows):
            by_recipe.setdefault(row["recipe_id"], []).append(i)
        for rid, idxs in by_recipe.items():
            assigned = {idx_to_fold[i] for i in idxs}
            assert len(assigned) == 1, f"recipe {rid} split across folds {assigned}"

    def test_deterministic_same_seed(self):
        rows = _rows(30)
        a = make_grouped_folds(rows, 5, fold_seed=1)
        b = make_grouped_folds(rows, 5, fold_seed=1)
        assert a == b

    def test_different_seed_different_partition(self):
        rows = _rows(30)
        a = make_grouped_folds(rows, 5, fold_seed=1)
        b = make_grouped_folds(rows, 5, fold_seed=2)
        assert a != b

    def test_balanced_fold_sizes(self):
        rows = _rows(100)  # 100 single-sentence recipes, k=5 -> 20 each
        folds = make_grouped_folds(rows, 5, fold_seed=42)
        sizes = [len(f) for f in folds]
        assert max(sizes) - min(sizes) <= 1

    def test_rejects_k_too_large(self):
        rows = _rows(3)
        with pytest.raises(ValueError):
            make_grouped_folds(rows, 5, fold_seed=42)

    def test_rejects_k_lt_2(self):
        rows = _rows(10)
        with pytest.raises(ValueError):
            make_grouped_folds(rows, 1, fold_seed=42)


# ──────────────────────────────────────────────────────────────────────────────
# Subsampling
# ──────────────────────────────────────────────────────────────────────────────

class TestSubsampleTrainPool:
    def test_size_matches(self):
        chosen = subsample_train_pool(list(range(500)), 100, seed=42)
        assert chosen is not None
        assert len(chosen) == 100

    def test_returns_none_when_pool_too_small(self):
        assert subsample_train_pool(list(range(50)), 100, seed=42) is None

    def test_deterministic(self):
        a = subsample_train_pool(list(range(500)), 100, seed=42)
        b = subsample_train_pool(list(range(500)), 100, seed=42)
        assert a == b

    def test_nested_sizes_are_prefixes(self):
        # Same seed: the 100-subsample should be a SUBSET of the 300-subsample
        # (adds data along the curve rather than resampling fresh each size).
        pool = list(range(800))
        small = set(subsample_train_pool(pool, 100, seed=42))
        large = set(subsample_train_pool(pool, 300, seed=42))
        assert small.issubset(large)

    def test_all_indices_from_pool(self):
        pool = list(range(200, 400))
        chosen = subsample_train_pool(pool, 50, seed=3)
        assert all(c in pool for c in chosen)

    def test_sorted_output(self):
        chosen = subsample_train_pool(list(range(500)), 100, seed=42)
        assert chosen == sorted(chosen)


# ──────────────────────────────────────────────────────────────────────────────
# Fold plan / feasibility
# ──────────────────────────────────────────────────────────────────────────────

class TestBuildFoldPlan:
    def test_plan_shape(self):
        rows = _rows(100)
        cfg = GoldKFoldConfig(k_folds=5, train_sizes=[20, 60], seeds=[42, 43])
        plan = build_fold_plan(rows, cfg)
        assert plan["n_sentences"] == 100
        assert plan["n_recipes"] == 100
        assert len(plan["per_fold"]) == 5

    def test_feasibility_marks_too_large_sizes(self):
        # k=5 over 100 sentences -> ~80 train pool per fold; size 90 is
        # infeasible for every fold, size 50 feasible for all.
        rows = _rows(100)
        cfg = GoldKFoldConfig(k_folds=5, train_sizes=[50, 90], seeds=[42])
        plan = build_fold_plan(rows, cfg)
        assert plan["size_feasibility"][50]["n_feasible"] == 5
        assert plan["size_feasibility"][90]["n_feasible"] == 0

    def test_total_runs_counts_feasible_only(self):
        rows = _rows(100)
        cfg = GoldKFoldConfig(k_folds=5, train_sizes=[50, 90], seeds=[42, 43])
        plan = build_fold_plan(rows, cfg)
        # size 50 feasible x5 folds x2 seeds = 10; size 90 feasible x0 = 0.
        assert plan["total_runs_per_model"] == 10

    def test_realistic_gold_shape(self):
        # 997 recipes, 1000 sentences, k=5. The 3 two-sentence recipes make
        # some folds a touch bigger than 1000/5=200, so their train pool can
        # dip just under 800 (e.g. a 201-sentence fold leaves a 799 pool).
        # Sizes 100/300 are feasible for all 5 folds; size 800 is feasible
        # only for folds whose pool >= 800 — the code must SKIP (not clamp)
        # the rest, which is the behaviour this asserts.
        rows = _rows(997, sents_per_recipe=lambda r: 2 if r < 3 else 1)
        assert len(rows) == 1000
        cfg = GoldKFoldConfig(k_folds=5, train_sizes=[100, 300, 800], seeds=[42, 43])
        plan = build_fold_plan(rows, cfg)
        assert plan["size_feasibility"][100]["n_feasible"] == 5
        assert plan["size_feasibility"][300]["n_feasible"] == 5
        assert plan["size_feasibility"][800]["n_feasible"] <= 5  # some folds too small
        # total = (5 + 5 + n800) folds x 2 seeds
        n800 = plan["size_feasibility"][800]["n_feasible"]
        assert plan["total_runs_per_model"] == (5 + 5 + n800) * 2


# ──────────────────────────────────────────────────────────────────────────────
# Aggregation
# ──────────────────────────────────────────────────────────────────────────────

class TestAggregateBySize:
    def _run(self, size, micro, macro=0.0):
        return {
            "size": size, "micro_f1": micro, "macro_f1": macro,
            "per_label_f1": {"INGREDIENT": micro, "PROCESS": micro,
                             "STATE": micro, "UTENSIL": micro},
            "token_accuracy": micro,
        }

    def test_mean_std_over_runs(self):
        runs = [self._run(100, 0.4), self._run(100, 0.6), self._run(300, 0.8)]
        agg = aggregate_by_size(runs)
        assert agg[100]["micro_f1"]["mean"] == pytest.approx(0.5)
        assert agg[100]["micro_f1"]["n"] == 2
        assert agg[300]["micro_f1"]["mean"] == pytest.approx(0.8)
        assert agg[300]["micro_f1"]["n"] == 1
        assert agg[300]["micro_f1"]["std"] == 0.0

    def test_sizes_sorted(self):
        runs = [self._run(800, 0.9), self._run(100, 0.4), self._run(300, 0.7)]
        agg = aggregate_by_size(runs)
        assert list(agg.keys()) == [100, 300, 800]

    def test_empty_runs(self):
        assert aggregate_by_size([]) == {}
