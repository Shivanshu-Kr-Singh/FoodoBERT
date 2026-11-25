"""Torch-free tests for the Week-10 MLM perplexity/accuracy eval scaffolding.

Covers config validation, deterministic document sampling, and the
perplexity-from-loss arithmetic. None of this needs torch, transformers, or
network access.
"""

import math

import pytest

from src.evaluation.mlm_eval import (
    MlmEvalConfig,
    load_val_documents,
    perplexity_from_loss,
    sample_val_doc_ids,
)

CONFIG_PATH = "configs/week10_mlm_eval.yaml"


# ──────────────────────────────────────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────────────────────────────────────

class TestConfig:
    def test_loads_yaml(self):
        c = MlmEvalConfig.from_yaml(CONFIG_PATH)
        assert c.n_eval_docs == 2000
        assert c.max_length == 256
        assert c.mask_seed == 42
        assert c.mlm_probability == pytest.approx(0.15)
        assert c.whole_word_masking is True
        assert c.eval_batch_size == 16

    def test_defaults(self):
        c = MlmEvalConfig()
        assert c.n_eval_docs == 2000
        assert c.max_length == 256

    def test_validate_ok(self):
        MlmEvalConfig.from_yaml(CONFIG_PATH).validate()  # must not raise

    def test_validate_rejects_zero_docs(self):
        c = MlmEvalConfig(n_eval_docs=0)
        with pytest.raises(ValueError):
            c.validate()

    def test_validate_rejects_bad_mlm_probability(self):
        c = MlmEvalConfig(mlm_probability=1.0)
        with pytest.raises(ValueError):
            c.validate()

    def test_validate_rejects_negative_max_length(self):
        c = MlmEvalConfig(max_length=-1)
        with pytest.raises(ValueError):
            c.validate()

    def test_validate_rejects_bad_eval_batch_size(self):
        c = MlmEvalConfig(eval_batch_size=0)
        with pytest.raises(ValueError):
            c.validate()


# ──────────────────────────────────────────────────────────────────────────────
# Deterministic document sampling
# ──────────────────────────────────────────────────────────────────────────────

class TestSampleValDocIds:
    @pytest.fixture
    def tiny_val_file(self, tmp_path):
        p = tmp_path / "val.txt"
        p.write_text("\n".join(f"document number {i}" for i in range(1000)) + "\n")
        return p

    def test_same_seed_same_ids(self, tiny_val_file):
        a = sample_val_doc_ids(50, seed=42, val_path=tiny_val_file)
        b = sample_val_doc_ids(50, seed=42, val_path=tiny_val_file)
        assert a == b

    def test_different_seed_different_ids(self, tiny_val_file):
        a = sample_val_doc_ids(50, seed=42, val_path=tiny_val_file)
        b = sample_val_doc_ids(50, seed=43, val_path=tiny_val_file)
        assert a != b

    def test_no_duplicates(self, tiny_val_file):
        ids = sample_val_doc_ids(200, seed=1, val_path=tiny_val_file)
        assert len(ids) == len(set(ids))

    def test_sorted(self, tiny_val_file):
        ids = sample_val_doc_ids(200, seed=1, val_path=tiny_val_file)
        assert ids == sorted(ids)

    def test_within_bounds(self, tiny_val_file):
        ids = sample_val_doc_ids(200, seed=1, val_path=tiny_val_file)
        assert all(0 <= i < 1000 for i in ids)

    def test_rejects_n_larger_than_corpus(self, tiny_val_file):
        with pytest.raises(ValueError):
            sample_val_doc_ids(1001, seed=42, val_path=tiny_val_file)

    def test_zero_is_allowed(self, tiny_val_file):
        assert sample_val_doc_ids(0, seed=42, val_path=tiny_val_file) == []

    def test_load_val_documents_returns_requested_lines(self, tiny_val_file):
        ids = sample_val_doc_ids(10, seed=42, val_path=tiny_val_file)
        docs = load_val_documents(ids, val_path=tiny_val_file)
        assert len(docs) == 10
        for doc_id, text in zip(ids, docs):
            assert text == f"document number {doc_id}"

    def test_load_val_documents_empty(self, tiny_val_file):
        assert load_val_documents([], val_path=tiny_val_file) == []


# ──────────────────────────────────────────────────────────────────────────────
# Perplexity arithmetic
# ──────────────────────────────────────────────────────────────────────────────

class TestPerplexityFromLoss:
    def test_zero_loss_is_perplexity_one(self):
        assert perplexity_from_loss(0.0) == pytest.approx(1.0)

    def test_known_value(self):
        assert perplexity_from_loss(math.log(2.0)) == pytest.approx(2.0)

    def test_matches_exp(self):
        for loss in (0.1, 0.7897, 2.0, 5.0):
            assert perplexity_from_loss(loss) == pytest.approx(math.exp(loss))

    def test_none_loss_returns_none(self):
        assert perplexity_from_loss(None) is None

    def test_non_finite_loss_returns_none(self):
        assert perplexity_from_loss(float("nan")) is None
        assert perplexity_from_loss(float("inf")) is None
