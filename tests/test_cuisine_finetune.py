"""Torch-free tests for the Week-10 cuisine fine-tuning scaffolding.

Covers config validation, the stratified-capped sampling allocator,
deterministic recipe-id sampling, label-set selection from a small synthetic
weak-cuisine sample, and metric computation against hand-computed expected
values. None of this needs torch, transformers, or network access, and none
of it touches the real (multi-GB) corpus files.
"""

import csv
import gzip
import json

import pytest

from src.evaluation.cuisine_finetune import (
    CuisineFinetuneConfig,
    allocate_stratified_counts,
    compute_classification_metrics,
    compute_label_set,
    load_weak_cuisine_by_partition,
    sample_cuisine_recipe_ids,
)

CONFIG_PATH = "configs/week10_cuisine_finetune.yaml"


# ──────────────────────────────────────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────────────────────────────────────

class TestConfig:
    def test_loads_yaml(self):
        c = CuisineFinetuneConfig.from_yaml(CONFIG_PATH)
        assert c.n_train_recipes == 100_000
        assert c.n_eval_recipes == 5_000
        assert c.label_set == ["Italian", "Greek", "American", "Chinese",
                                "Mexican", "Indian", "Thai", "French"]
        assert c.sample_seed == 42
        assert c.max_class_share == pytest.approx(0.4)
        assert c.num_train_epochs == 2
        assert c.learning_rate == pytest.approx(3e-5)
        assert c.per_device_train_batch_size == 16
        assert c.max_length == 256
        assert c.seeds == [42, 43, 44]
        assert c.eval_batch_size == 32

    def test_validate_ok(self):
        CuisineFinetuneConfig.from_yaml(CONFIG_PATH).validate()  # must not raise

    def test_validate_rejects_empty_label_set(self):
        c = CuisineFinetuneConfig(label_set=[])
        with pytest.raises(ValueError):
            c.validate()

    def test_validate_rejects_duplicate_labels(self):
        c = CuisineFinetuneConfig(label_set=["Italian", "Italian", "Thai"])
        with pytest.raises(ValueError):
            c.validate()

    def test_validate_rejects_bad_max_class_share(self):
        c = CuisineFinetuneConfig(max_class_share=1.5)
        with pytest.raises(ValueError):
            c.validate()

    def test_validate_rejects_infeasible_cap(self):
        # 8 classes but a 10% cap can sum to at most 80% -- infeasible.
        c = CuisineFinetuneConfig(max_class_share=0.1)
        with pytest.raises(ValueError):
            c.validate()

    def test_validate_rejects_zero_train_recipes(self):
        c = CuisineFinetuneConfig(n_train_recipes=0)
        with pytest.raises(ValueError):
            c.validate()

    def test_validate_rejects_empty_seeds(self):
        c = CuisineFinetuneConfig(seeds=[])
        with pytest.raises(ValueError):
            c.validate()


# ──────────────────────────────────────────────────────────────────────────────
# Stratified-capped allocation
# ──────────────────────────────────────────────────────────────────────────────

class TestAllocateStratifiedCounts:
    def test_uncapped_proportional(self):
        counts = {"A": 300, "B": 100}
        alloc = allocate_stratified_counts(counts, 100, max_share=1.0)
        assert alloc == {"A": 75, "B": 25}
        assert sum(alloc.values()) == 100

    def test_cap_engages_for_dominant_classes(self):
        counts = {"A": 1000, "B": 1000, "C": 10, "D": 10, "E": 10, "F": 10, "G": 10, "H": 10}
        alloc = allocate_stratified_counts(counts, 100, max_share=0.4)
        assert alloc["A"] == 40
        assert alloc["B"] == 40
        assert sum(alloc.values()) == 100
        # Remaining 20 distributed over the 6 small-but-equal classes.
        for c in "CDEFGH":
            assert 0 < alloc[c] <= 10

    def test_never_exceeds_cap(self):
        counts = {"A": 1_000_000, "B": 1}
        alloc = allocate_stratified_counts(counts, 100, max_share=0.4)
        assert alloc["A"] == 40

    def test_never_exceeds_availability(self):
        counts = {"A": 1000, "B": 3}
        alloc = allocate_stratified_counts(counts, 100, max_share=0.4)
        assert alloc["B"] == 3  # B only has 3 examples, cannot give more
        assert alloc["A"] == 40  # capped
        assert sum(alloc.values()) == 43  # falls short of 100 -- cap + scarcity

    def test_real_world_scale_matches_real_cuisine_counts(self):
        # The real Week-10 train-partition counts (see
        # reports/week10_harness_progress.md) are mild enough that the 40%
        # cap never actually engages at n_train_recipes=100000.
        counts = {
            "Italian": 150098, "Greek": 146703, "American": 108716,
            "Chinese": 81599, "Mexican": 53466, "Indian": 31263,
            "Thai": 8974, "French": 7802,
        }
        alloc = allocate_stratified_counts(counts, 100_000, max_share=0.4)
        assert sum(alloc.values()) == 100_000
        assert max(alloc.values()) / 100_000 < 0.4

    def test_deterministic(self):
        counts = {"A": 50, "B": 30, "C": 20}
        a1 = allocate_stratified_counts(counts, 40, max_share=0.5)
        a2 = allocate_stratified_counts(counts, 40, max_share=0.5)
        assert a1 == a2


# ──────────────────────────────────────────────────────────────────────────────
# Deterministic recipe-id sampling
# ──────────────────────────────────────────────────────────────────────────────

class TestSampleCuisineRecipeIds:
    @pytest.fixture
    def by_partition(self):
        return {
            "train": {
                "Italian": list(range(0, 100)),
                "Thai": list(range(100, 110)),
            },
            "test": {
                "Italian": list(range(200, 250)),
                "Thai": list(range(250, 260)),
            },
        }

    def test_same_seed_same_ids(self, by_partition):
        a = sample_cuisine_recipe_ids(
            by_partition, ["Italian", "Thai"], n_train=20, n_eval=10, sample_seed=42)
        b = sample_cuisine_recipe_ids(
            by_partition, ["Italian", "Thai"], n_train=20, n_eval=10, sample_seed=42)
        assert a == b

    def test_different_seed_different_ids(self, by_partition):
        a = sample_cuisine_recipe_ids(
            by_partition, ["Italian", "Thai"], n_train=20, n_eval=10, sample_seed=42)
        b = sample_cuisine_recipe_ids(
            by_partition, ["Italian", "Thai"], n_train=20, n_eval=10, sample_seed=99)
        assert a != b

    def test_train_ids_come_from_train_partition_only(self, by_partition):
        train_ids, _ = sample_cuisine_recipe_ids(
            by_partition, ["Italian", "Thai"], n_train=20, n_eval=10, sample_seed=42)
        assert all(rid < 200 for rid in train_ids)

    def test_eval_ids_come_from_test_partition_only(self, by_partition):
        _, eval_ids = sample_cuisine_recipe_ids(
            by_partition, ["Italian", "Thai"], n_train=20, n_eval=10, sample_seed=42)
        assert all(rid >= 200 for rid in eval_ids)

    def test_eval_capped_at_available(self, by_partition):
        _, eval_ids = sample_cuisine_recipe_ids(
            by_partition, ["Italian", "Thai"], n_train=20, n_eval=1000, sample_seed=42)
        assert len(eval_ids) == 60  # only 50 + 10 test-partition ids exist

    def test_labels_recorded_correctly(self, by_partition):
        train_ids, eval_ids = sample_cuisine_recipe_ids(
            by_partition, ["Italian", "Thai"], n_train=20, n_eval=10, sample_seed=42)
        for rid, cuisine in train_ids.items():
            if rid < 100:
                assert cuisine == "Italian"
            else:
                assert cuisine == "Thai"
        for rid, cuisine in eval_ids.items():
            if 200 <= rid < 250:
                assert cuisine == "Italian"
            else:
                assert cuisine == "Thai"


# ──────────────────────────────────────────────────────────────────────────────
# Label-set selection from a small synthetic weak-cuisine sample
# ──────────────────────────────────────────────────────────────────────────────

class TestComputeLabelSet:
    @pytest.fixture
    def synthetic_corpus(self, tmp_path):
        """A tiny synthetic weak_cuisine.jsonl.gz + splits.csv, standing in
        for the real (2.2M-row) files."""
        weak_path = tmp_path / "weak_cuisine.jsonl.gz"
        splits_path = tmp_path / "splits.csv"

        # recipe_id -> partition
        partitions = {i: "train" for i in range(0, 8)}
        partitions.update({8: "val", 9: "test"})
        with open(splits_path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["id", "content_hash", "source", "partition"])
            for rid, part in partitions.items():
                writer.writerow([rid, f"hash{rid}", "Gathered", part])

        # recipe_id -> cuisine (weak labels). Train partition: Italian x4,
        # Greek x2, Thai x1, one null (excluded), id 7 null.
        labels = {
            0: "Italian", 1: "Italian", 2: "Italian", 3: "Italian",
            4: "Greek", 5: "Greek", 6: "Thai", 7: None,
            8: "Italian",  # val -- must not count toward train ranking
            9: "Greek",    # test
        }
        with gzip.open(weak_path, "wt", encoding="utf-8") as fh:
            for rid, cuisine in labels.items():
                fh.write(json.dumps({
                    "recipe_id": rid, "cuisine": cuisine,
                    "confidence": 1 if cuisine else 0, "scores": {},
                    "matched_signals": [], "weakly_labeled": True,
                }) + "\n")

        return {"weak_cuisine_path": weak_path, "splits_path": splits_path}

    def test_ranks_by_train_partition_count(self, synthetic_corpus):
        ranked = compute_label_set(top_k=8, **synthetic_corpus)
        assert ranked == [("Italian", 4), ("Greek", 2), ("Thai", 1)]

    def test_top_k_truncates(self, synthetic_corpus):
        ranked = compute_label_set(top_k=2, **synthetic_corpus)
        assert ranked == [("Italian", 4), ("Greek", 2)]

    def test_null_cuisine_excluded(self, synthetic_corpus):
        by_partition = load_weak_cuisine_by_partition(**synthetic_corpus)
        assert None not in by_partition["train"]
        total_train = sum(len(v) for v in by_partition["train"].values())
        assert total_train == 7  # 4 Italian + 2 Greek + 1 Thai (id 7's null excluded)

    def test_val_and_test_partitions_kept_separate(self, synthetic_corpus):
        by_partition = load_weak_cuisine_by_partition(**synthetic_corpus)
        assert by_partition["val"] == {"Italian": [8]}
        assert by_partition["test"] == {"Greek": [9]}

    def test_labels_filter_restricts_result(self, synthetic_corpus):
        by_partition = load_weak_cuisine_by_partition(labels={"Italian"}, **synthetic_corpus)
        assert set(by_partition["train"]) == {"Italian"}


# ──────────────────────────────────────────────────────────────────────────────
# Metric computation (hand-computed expected values)
# ──────────────────────────────────────────────────────────────────────────────

class TestComputeClassificationMetrics:
    def test_hand_computed_tiny_example(self):
        # y_true: A A B B C ; y_pred: A B B B C
        # Correct: idx0 (A/A), idx2 (B/B), idx3 (B/B), idx4 (C/C) -> 4/5.
        y_true = ["A", "A", "B", "B", "C"]
        y_pred = ["A", "B", "B", "B", "C"]
        labels = ["A", "B", "C"]
        m = compute_classification_metrics(y_true, y_pred, labels)

        assert m["accuracy"] == pytest.approx(0.8)
        # micro-F1 == accuracy for single-label multiclass (every example
        # gets exactly one predicted label from the full label set).
        assert m["micro_f1"] == pytest.approx(0.8)
        # Per-class: A: P=1/1=1.0, R=1/2=0.5 -> F1=2/3.
        #            B: P=2/3,     R=2/2=1.0 -> F1=0.8.
        #            C: P=1/1=1.0, R=1/1=1.0 -> F1=1.0.
        assert m["per_class_f1"]["A"] == pytest.approx(2 / 3, abs=1e-4)
        assert m["per_class_f1"]["B"] == pytest.approx(0.8, abs=1e-4)
        assert m["per_class_f1"]["C"] == pytest.approx(1.0, abs=1e-4)
        assert m["macro_f1"] == pytest.approx((2 / 3 + 0.8 + 1.0) / 3, abs=1e-4)
        assert m["support"] == {"A": 2, "B": 2, "C": 1}
        assert m["confusion_matrix"]["matrix"] == [[1, 1, 0], [0, 2, 0], [0, 0, 1]]
        assert m["n_examples"] == 5

    def test_perfect_predictions(self):
        y = ["A", "B", "C", "A"]
        m = compute_classification_metrics(y, y, ["A", "B", "C"])
        assert m["accuracy"] == 1.0
        assert m["macro_f1"] == 1.0
        assert m["micro_f1"] == 1.0
        assert all(f == 1.0 for f in m["per_class_f1"].values())

    def test_zero_support_class_does_not_crash(self):
        # "C" never appears in y_true or y_pred -- must not raise/NaN.
        y_true = ["A", "B", "A", "B"]
        y_pred = ["A", "B", "B", "B"]
        m = compute_classification_metrics(y_true, y_pred, ["A", "B", "C"])
        assert m["per_class_f1"]["C"] == 0.0
        assert m["support"]["C"] == 0

    def test_all_wrong(self):
        y_true = ["A", "A"]
        y_pred = ["B", "B"]
        m = compute_classification_metrics(y_true, y_pred, ["A", "B"])
        assert m["accuracy"] == 0.0
        assert m["macro_f1"] == 0.0
