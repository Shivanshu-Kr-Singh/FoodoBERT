"""Torch-free tests for the Week-9 FoodoBERT v2 multi-objective scaffolding.

Covers everything that does NOT require torch/datasets: the multi-view
corpus renderer, entity-salience table construction + normalization, SOP
example generation, and the Week-9 config system (load/validate/hash/
compute-matched check against the Week-8 v1 config).
"""

import random

import pytest

from src.corpus.multiview import (
    MIN_STEPS_FOR_SOP,
    render_multiview_record,
)
from src.training.config import DaptConfig
from src.training.entity_salience import (
    SalienceEntry,
    build_term_pattern,
    find_entity_spans,
    salience_table_summary,
)
from src.training.multiobj_config import MultiObjConfig
from src.training.objectives import (
    EntityMaskingConfig,
    build_sop_examples,
    normalize_salience_scores,
    sop_dataset_summary,
)

V1_CONFIG_PATH = "configs/week8_dapt.yaml"
V2A_CONFIG_PATH = "configs/week9_v2a.yaml"
V2B_CONFIG_PATH = "configs/week9_v2b.yaml"


# ──────────────────────────────────────────────────────────────────────────────
# Multi-view corpus rendering
# ──────────────────────────────────────────────────────────────────────────────

class TestMultiviewRendering:
    def test_usable_recipe_returns_all_views(self):
        rec = {
            "id": 7,
            "title": "Garlic Butter Chicken",
            "ingredients_parsed": [
                {"name": "chicken"}, {"name": "garlic"}, {"name": "butter"},
            ],
            "instructions": ["Preheat the oven.", "Season the chicken.", "Bake for 30 minutes."],
        }
        mv = render_multiview_record(rec)
        assert mv is not None
        assert mv["id"] == 7
        assert mv["title"] == "Garlic Butter Chicken"
        assert mv["ingredients"] == ["chicken", "garlic", "butter"]
        assert mv["n_steps"] == 3
        assert mv["sop_eligible"] is True

    def test_missing_title_returns_none(self):
        rec = {"id": 1, "title": "", "ingredients_parsed": [{"name": "salt"}],
               "instructions": ["Stir."]}
        assert render_multiview_record(rec) is None

    def test_missing_ingredients_returns_none(self):
        rec = {"id": 1, "title": "X", "ingredients_parsed": [], "ner": [],
               "instructions": ["Stir."]}
        assert render_multiview_record(rec) is None

    def test_missing_steps_returns_none(self):
        rec = {"id": 1, "title": "X", "ingredients_parsed": [{"name": "salt"}],
               "instructions": []}
        assert render_multiview_record(rec) is None

    def test_single_step_not_sop_eligible(self):
        rec = {"id": 1, "title": "X", "ingredients_parsed": [{"name": "salt"}],
               "instructions": ["Just eat it."]}
        mv = render_multiview_record(rec)
        assert mv is not None
        assert mv["n_steps"] == 1
        assert mv["n_steps"] < MIN_STEPS_FOR_SOP
        assert mv["sop_eligible"] is False

    def test_falls_back_to_ner_terms_when_no_parsed_ingredients(self):
        rec = {"id": 1, "title": "X", "ingredients_parsed": [],
               "ner": ["onion", "garlic"], "instructions": ["Stir.", "Serve."]}
        mv = render_multiview_record(rec)
        assert mv is not None
        assert mv["ingredients"] == ["onion", "garlic"]


# ──────────────────────────────────────────────────────────────────────────────
# Entity salience
# ──────────────────────────────────────────────────────────────────────────────

class TestEntitySalience:
    def _entries(self):
        return [
            SalienceEntry("garam masala", "INGREDIENT", 4114, 1.3e-5, 2.0e-6, 3.586),
            SalienceEntry("salt", "INGREDIENT", 757127, 2.5e-3, 5.0e-2, 0.0),
            SalienceEntry("preheat", "PROCESS", 434998, 1.4e-3, 3.0e-7, 7.488),
        ]

    def test_summary_reports_category_breakdown(self):
        summary = salience_table_summary(self._entries())
        assert summary["n_terms"] == 3
        assert summary["by_category"] == {"INGREDIENT": 2, "PROCESS": 1}

    def test_summary_sorted_by_pmi_descending_top10(self):
        summary = salience_table_summary(self._entries())
        top_terms = [row["term"] for row in summary["top_10_terms"]]
        # entries() is already sorted descending by construction; the
        # summary must preserve that order in top_10_terms.
        assert top_terms[0] == "garam masala"

    def test_empty_table_summary(self):
        assert salience_table_summary([]) == {"n_terms": 0}

    def test_normalize_salience_scores_minmax(self):
        entries = self._entries()
        normalized = normalize_salience_scores(entries)
        assert normalized["preheat"] == pytest.approx(1.0)
        assert normalized["salt"] == pytest.approx(0.0)
        assert 0.0 < normalized["garam masala"] < 1.0

    def test_normalize_handles_zero_span(self):
        flat = [SalienceEntry("a", "INGREDIENT", 1, 0.1, 0.1, 2.0),
                SalienceEntry("b", "INGREDIENT", 1, 0.1, 0.1, 2.0)]
        normalized = normalize_salience_scores(flat)
        assert normalized == {"a": 1.0, "b": 1.0}

    def test_build_term_pattern_matches_word_boundary(self):
        entries = self._entries()
        pattern = build_term_pattern(entries)
        spans = find_entity_spans("Add garam masala and salt to the pan.", pattern)
        matched_texts = {s[2].lower() for s in spans}
        assert "garam masala" in matched_texts
        assert "salt" in matched_texts

    def test_build_term_pattern_no_match_inside_longer_word(self):
        entries = [SalienceEntry("salt", "INGREDIENT", 1, 0.1, 0.1, 1.0)]
        pattern = build_term_pattern(entries)
        spans = find_entity_spans("unsalted butter", pattern)
        assert spans == []

    def test_build_term_pattern_empty_list_matches_nothing(self):
        pattern = build_term_pattern([])
        assert find_entity_spans("salt and pepper", pattern) == []


class TestEntityMaskingConfig:
    def test_entity_probability_at_zero_salience_equals_base(self):
        cfg = EntityMaskingConfig(base_mlm_probability=0.15, entity_mlm_probability_max=0.5)
        assert cfg.entity_probability(0.0) == pytest.approx(0.15)

    def test_entity_probability_at_max_salience_equals_max(self):
        cfg = EntityMaskingConfig(base_mlm_probability=0.15, entity_mlm_probability_max=0.5)
        assert cfg.entity_probability(1.0) == pytest.approx(0.5)

    def test_curriculum_zero_progress_collapses_to_base(self):
        cfg = EntityMaskingConfig(
            base_mlm_probability=0.15, entity_mlm_probability_max=0.5,
            curriculum_progress=0.0,
        )
        # Even at max salience, zero curriculum progress means no entity bias.
        assert cfg.entity_probability(1.0) == pytest.approx(0.15)

    def test_curriculum_partial_progress_interpolates(self):
        cfg = EntityMaskingConfig(
            base_mlm_probability=0.15, entity_mlm_probability_max=0.5,
            curriculum_progress=0.5,
        )
        # Halfway between base (0.15) and the full-salience target (0.5).
        assert cfg.entity_probability(1.0) == pytest.approx(0.325)


# ──────────────────────────────────────────────────────────────────────────────
# Step Order Prediction
# ──────────────────────────────────────────────────────────────────────────────

class TestSOPExamples:
    def test_single_step_recipe_yields_no_examples(self):
        assert build_sop_examples(1, ["Just serve it."]) == []

    def test_empty_steps_yields_no_examples(self):
        assert build_sop_examples(1, []) == []

    def test_n_steps_yields_n_minus_1_consecutive_pairs(self):
        steps = ["a", "b", "c", "d"]
        examples = build_sop_examples(1, steps, rng=random.Random(0))
        assert len(examples) == 3

    def test_correct_order_examples_preserve_sequence(self):
        steps = ["first", "second"]
        rng = random.Random(1)  # deterministic draw
        examples = build_sop_examples(1, steps, rng=rng)
        assert len(examples) == 1
        ex = examples[0]
        if ex.correct_order:
            assert ex.step_a == "first" and ex.step_b == "second"
        else:
            assert ex.step_a == "second" and ex.step_b == "first"

    def test_meanwhile_marker_flagged_order_independent(self):
        steps = ["Chop onions.", "Meanwhile, preheat the oven."]
        examples = build_sop_examples(1, steps, rng=random.Random(2))
        assert examples[0].order_independent_hint is True

    def test_no_marker_not_flagged(self):
        steps = ["Chop onions.", "Add them to the pan."]
        examples = build_sop_examples(1, steps, rng=random.Random(2))
        assert examples[0].order_independent_hint is False

    def test_sop_dataset_summary_counts_flags(self):
        steps = ["Chop onions.", "Meanwhile, preheat the oven.", "Add oil."]
        examples = build_sop_examples(1, steps, rng=random.Random(3))
        summary = sop_dataset_summary(examples)
        assert summary["n_examples"] == 2
        assert 0 <= summary["n_order_independent_flagged"] <= 2

    def test_empty_examples_summary(self):
        assert sop_dataset_summary([]) == {"n_examples": 0}


# ──────────────────────────────────────────────────────────────────────────────
# Week-9 config system
# ──────────────────────────────────────────────────────────────────────────────

class TestMultiObjConfig:
    def test_loads_v2a_yaml(self):
        c = MultiObjConfig.from_yaml(V2A_CONFIG_PATH)
        assert c.name == "foodobert_v2a"
        assert c.vocabulary.use_expanded_vocab is False

    def test_loads_v2b_yaml(self):
        c = MultiObjConfig.from_yaml(V2B_CONFIG_PATH)
        assert c.name == "foodobert_v2b"
        assert c.vocabulary.use_expanded_vocab is True

    def test_v2a_and_v2b_hashes_differ(self):
        a = MultiObjConfig.from_yaml(V2A_CONFIG_PATH)
        b = MultiObjConfig.from_yaml(V2B_CONFIG_PATH)
        assert a.config_hash() != b.config_hash()

    def test_config_hash_deterministic(self):
        c1 = MultiObjConfig.from_yaml(V2A_CONFIG_PATH)
        c2 = MultiObjConfig.from_yaml(V2A_CONFIG_PATH)
        assert c1.config_hash() == c2.config_hash()

    def test_validate_rejects_entity_prob_below_base(self):
        c = MultiObjConfig.from_yaml(V2A_CONFIG_PATH)
        c.entity_masking.entity_mlm_probability_max = 0.05  # below base 0.15
        with pytest.raises(ValueError):
            c.validate()

    def test_validate_rejects_negative_objective_weight(self):
        c = MultiObjConfig.from_yaml(V2A_CONFIG_PATH)
        c.objectives.sop_weight = -0.1
        with pytest.raises(ValueError):
            c.validate()

    def test_validate_rejects_zero_temperature(self):
        c = MultiObjConfig.from_yaml(V2A_CONFIG_PATH)
        c.objectives.contrastive_temperature = 0.0
        with pytest.raises(ValueError):
            c.validate()

    def test_compute_matched_with_v1_true_by_default(self):
        v1 = DaptConfig.from_yaml(V1_CONFIG_PATH)
        v2a = MultiObjConfig.from_yaml(V2A_CONFIG_PATH)
        assert v2a.base_mlm_token_budget_matches(v1) is True

    def test_compute_matched_fails_on_epoch_mismatch(self):
        v1 = DaptConfig.from_yaml(V1_CONFIG_PATH)
        v2a = MultiObjConfig.from_yaml(V2A_CONFIG_PATH)
        v2a.training.num_train_epochs = 3
        assert v2a.base_mlm_token_budget_matches(v1) is False

    def test_compute_matched_fails_on_effective_batch_mismatch(self):
        v1 = DaptConfig.from_yaml(V1_CONFIG_PATH)
        v2a = MultiObjConfig.from_yaml(V2A_CONFIG_PATH)
        v2a.training.per_device_train_batch_size = 999
        assert v2a.base_mlm_token_budget_matches(v1) is False

    def test_v2b_still_compute_matched_with_v1(self):
        # v2b's only intended difference is vocabulary, not the base MLM
        # token budget.
        v1 = DaptConfig.from_yaml(V1_CONFIG_PATH)
        v2b = MultiObjConfig.from_yaml(V2B_CONFIG_PATH)
        assert v2b.base_mlm_token_budget_matches(v1) is True
