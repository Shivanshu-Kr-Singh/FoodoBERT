"""Torch-free tests for the Week-8 DAPT scaffolding.

These cover everything that does NOT require torch/datasets (which live only on
the GPU server): config loading/validation, the training plan computation,
metadata structure, log-history parsing, the sanity-check prompt set, and
tokenizer special-token registration.
"""

import json

import pytest

from src.training import data as dt
from src.training import plots as pl
from src.training import pretrain as pt
from src.training import sanity_check as sc
from src.training.config import DaptConfig

CONFIG_PATH = "configs/week8_dapt.yaml"


# ──────────────────────────────────────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────────────────────────────────────

class TestConfig:
    def test_loads_week8_yaml(self):
        c = DaptConfig.from_yaml(CONFIG_PATH)
        assert c.model.base_model == "bert-base-uncased"
        assert c.data.max_length == 512
        assert c.data.variant == "structured"

    def test_special_tokens(self):
        c = DaptConfig.from_yaml(CONFIG_PATH)
        assert c.model.special_tokens == [
            "[RECIPE]", "[INGREDIENT]", "[PROCESS]", "[INSTRUCTIONS]"
        ]

    def test_effective_batch_size(self):
        c = DaptConfig.from_yaml(CONFIG_PATH)
        assert c.training.effective_batch_size == (
            c.training.per_device_train_batch_size
            * c.training.gradient_accumulation_steps
        )

    def test_bf16_default(self):
        c = DaptConfig.from_yaml(CONFIG_PATH)
        assert c.training.bf16 is True
        assert c.training.fp16 is False

    def test_validate_rejects_bad_max_length(self):
        c = DaptConfig.from_yaml(CONFIG_PATH)
        c.data.max_length = 300
        with pytest.raises(ValueError):
            c.validate()

    def test_validate_rejects_bad_mlm_prob(self):
        c = DaptConfig.from_yaml(CONFIG_PATH)
        c.mlm.mlm_probability = 1.5
        with pytest.raises(ValueError):
            c.validate()

    def test_validate_rejects_both_precisions(self):
        c = DaptConfig.from_yaml(CONFIG_PATH)
        c.training.bf16 = True
        c.training.fp16 = True
        with pytest.raises(ValueError):
            c.validate()

    def test_subset_ignores_extra_keys(self):
        # Unknown keys in a section must not crash the loader.
        from src.training.config import _subset
        kept = _subset({"base_model": "x", "nonsense": 1}, type(DaptConfig().model))
        assert "base_model" in kept and "nonsense" not in kept

    def test_config_hash_deterministic(self):
        c1 = DaptConfig.from_yaml(CONFIG_PATH)
        c2 = DaptConfig.from_yaml(CONFIG_PATH)
        assert c1.config_hash() == c2.config_hash()
        assert len(c1.config_hash()) == 12

    def test_config_hash_changes_with_hyperparams(self):
        c1 = DaptConfig.from_yaml(CONFIG_PATH)
        c2 = DaptConfig.from_yaml(CONFIG_PATH)
        c2.training.learning_rate = 1e-4
        assert c1.config_hash() != c2.config_hash()

    def test_config_hash_ignores_sanity_prompts(self):
        c1 = DaptConfig.from_yaml(CONFIG_PATH)
        c2 = DaptConfig.from_yaml(CONFIG_PATH)
        c2.sanity_prompts = ["a different prompt"]
        assert c1.config_hash() == c2.config_hash()


# ──────────────────────────────────────────────────────────────────────────────
# Week 7 — baseline config + compute-matched protocol
# ──────────────────────────────────────────────────────────────────────────────

class TestComputeMatchedProtocol:
    BASELINE_CONFIG = "configs/week7_baseline.yaml"

    def test_baseline_config_loads(self):
        c = DaptConfig.from_yaml(self.BASELINE_CONFIG)
        assert c.model.base_model == "bert-base-uncased"
        assert c.training.output_dir == "models/baseline_bert"

    def test_baseline_and_v1_are_compute_matched(self):
        baseline = DaptConfig.from_yaml(self.BASELINE_CONFIG)
        v1 = DaptConfig.from_yaml(CONFIG_PATH)
        report = pt.check_compute_matched(baseline, v1)
        assert report["compute_matched"] is True
        assert report["fields"]["total_tokens"]["match"] is True
        assert report["fields"]["total_steps"]["match"] is True

    @pytest.mark.requires_local_data
    def test_compute_matched_catches_a_real_mismatch(self):
        baseline = DaptConfig.from_yaml(self.BASELINE_CONFIG)
        v1 = DaptConfig.from_yaml(CONFIG_PATH)
        v1.training.num_train_epochs = 3  # introduce a real mismatch
        report = pt.check_compute_matched(baseline, v1)
        assert report["compute_matched"] is False
        assert report["fields"]["num_train_epochs"]["match"] is False
        assert report["fields"]["total_steps"]["match"] is False

    def test_baseline_and_v1_different_output_dirs(self):
        baseline = DaptConfig.from_yaml(self.BASELINE_CONFIG)
        v1 = DaptConfig.from_yaml(CONFIG_PATH)
        assert baseline.training.output_dir != v1.training.output_dir
        # Different run names -> different config hashes, even though compute matches.
        assert baseline.config_hash() != v1.config_hash()


# ──────────────────────────────────────────────────────────────────────────────
# Training plan + metadata
# ──────────────────────────────────────────────────────────────────────────────

class TestPlan:
    pytestmark = pytest.mark.requires_local_data
    def test_plan_full_corpus_counts(self):
        c = DaptConfig.from_yaml(CONFIG_PATH)
        plan = pt.plan_dapt(c)
        # The structured train corpus from Week 4 has 1,782,865 docs.
        assert plan["n_train_docs"] == 1_782_865
        assert plan["n_val_docs"] == 222_728

    def test_plan_step_math(self):
        c = DaptConfig.from_yaml(CONFIG_PATH)
        plan = pt.plan_dapt(c)
        import math
        expected_steps_per_epoch = math.ceil(
            plan["n_train_docs"] / plan["effective_batch_size"]
        )
        assert plan["steps_per_epoch"] == expected_steps_per_epoch
        assert plan["total_steps"] == expected_steps_per_epoch * c.training.num_train_epochs
        assert plan["warmup_steps"] == int(plan["total_steps"] * c.training.warmup_ratio)

    def test_plan_precision_and_eta(self):
        c = DaptConfig.from_yaml(CONFIG_PATH)
        plan = pt.plan_dapt(c)
        assert plan["precision"] == "bf16"
        # Shared GPU is slower than free GPU.
        assert plan["eta_hours_gpu_shared"] > plan["eta_hours_gpu_free"] > 0

    def test_metadata_structure(self):
        c = DaptConfig.from_yaml(CONFIG_PATH)
        plan = pt.plan_dapt(c)
        md = pt.build_metadata(c, plan, status="NOT_TRAINED")
        for key in ("status", "base_model", "objective", "corpus",
                    "special_tokens", "mlm", "hyperparameters", "plan", "gate"):
            assert key in md
        assert md["status"] == "NOT_TRAINED"
        assert md["gate"]["status"] == "PENDING_TRAINING"
        assert md["objective"] == "masked_language_modeling"

    def test_write_metadata(self, tmp_path):
        c = DaptConfig.from_yaml(CONFIG_PATH)
        plan = pt.plan_dapt(c)
        md = pt.build_metadata(c, plan, status="NOT_TRAINED")
        p = pt.write_metadata(md, tmp_path / "foodobert_v1")
        assert p.exists()
        loaded = json.loads(p.read_text())
        assert loaded["model_name"] == c.name
        assert "config_hash" in loaded and len(loaded["config_hash"]) == 12


# ──────────────────────────────────────────────────────────────────────────────
# Log parsing (plots)
# ──────────────────────────────────────────────────────────────────────────────

class TestLogParsing:
    def test_parse_log_history(self):
        state = {"log_history": [
            {"step": 100, "loss": 2.5},
            {"step": 2000, "loss": 1.9},
            {"step": 2000, "eval_loss": 2.0, "eval_mlm_accuracy": 0.42},
            {"step": 4000, "eval_loss": 1.8, "eval_mlm_accuracy": 0.48},
        ]}
        c = pl.parse_log_history(state)
        assert c["train"] == [(100, 2.5), (2000, 1.9)]
        assert c["eval_loss"] == [(2000, 2.0), (4000, 1.8)]
        assert c["eval_accuracy"] == [(2000, 0.42), (4000, 0.48)]

    def test_parse_absent_file(self):
        c = pl.parse_log_history("does_not_exist.json")
        assert c == {"train": [], "eval_loss": [], "eval_accuracy": []}

    def test_plot_no_log_returns_none(self):
        assert pl.plot_training_curves("does_not_exist.json") is None


# ──────────────────────────────────────────────────────────────────────────────
# Sanity check
# ──────────────────────────────────────────────────────────────────────────────

class TestSanityCheck:
    def test_prompts_include_plan_sentences(self):
        for p in ("Add the [MASK] to the pan.",
                  "[MASK] the onions until golden.",
                  "Cut the [MASK] into small pieces."):
            assert p in sc.DEFAULT_PROMPTS

    def test_pending_when_untrained(self, tmp_path):
        # Empty dir => no weights => pending.
        res = sc.compare_models(foodobert_path=tmp_path)
        assert res["status"] == "pending"

    def test_is_trained_checkpoint_false_on_empty(self, tmp_path):
        assert sc._is_trained_checkpoint(tmp_path) is False

    def test_is_trained_checkpoint_true_with_weights(self, tmp_path):
        (tmp_path / "model.safetensors").write_text("x")
        assert sc._is_trained_checkpoint(tmp_path) is True


# ──────────────────────────────────────────────────────────────────────────────
# Data helpers (torch-free parts)
# ──────────────────────────────────────────────────────────────────────────────

class TestDataHelpers:
    def test_count_corpus_lines(self, tmp_path):
        f = tmp_path / "mini.txt"
        f.write_text("a\nb\nc\n")
        assert dt.count_corpus_lines(f) == 3

    def test_count_absent_file(self, tmp_path):
        assert dt.count_corpus_lines(tmp_path / "nope.txt") == 0

    def test_default_special_tokens(self):
        assert dt.DEFAULT_SPECIAL_TOKENS == [
            "[RECIPE]", "[INGREDIENT]", "[PROCESS]", "[INSTRUCTIONS]"
        ]

    def test_tokenizer_registers_special_tokens(self):
        # Needs transformers (present) but not torch.
        tok = dt.load_tokenizer()
        vocab = tok.get_vocab()
        for t in dt.DEFAULT_SPECIAL_TOKENS:
            assert t in vocab
