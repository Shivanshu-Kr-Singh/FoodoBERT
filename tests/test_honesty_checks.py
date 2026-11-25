"""Unit tests for Week 14 honesty-check metric helpers (synthetic input)."""
import random

import pytest

from src.evaluation.honesty_checks import (
    classify_errors,
    expected_calibration_error,
    perturb_no_punct,
    perturb_quantity_noise,
)


def test_ece_perfectly_calibrated_is_zero():
    ece, _ = expected_calibration_error([1.0, 1.0, 0.5, 0.5], [1, 1, 1, 0])
    assert ece == pytest.approx(0.0)


def test_ece_overconfident():
    ece, rows = expected_calibration_error([0.9] * 4, [1, 0, 0, 0])
    assert ece == pytest.approx(0.65)
    assert sum(r["n"] for r in rows) == 4


def test_ece_empty_and_mismatch():
    assert expected_calibration_error([], [])[0] == 0.0
    with pytest.raises(ValueError):
        expected_calibration_error([0.5], [1, 0])


def test_error_taxonomy():
    gold = ["B-INGREDIENT", "I-INGREDIENT", "O", "B-PROCESS", "O", "B-UTENSIL", "O"]
    pred = ["B-INGREDIENT", "O", "O", "B-STATE", "O", "O", "B-PROCESS"]
    counts, _ = classify_errors(gold, pred)
    assert counts["boundary_error"] == 1   # ingredient span shortened
    assert counts["type_confusion"] == 1   # process -> state
    assert counts["missed"] == 1           # utensil
    assert counts["spurious"] == 1         # process at last token


def test_perturbations_keep_alignment():
    toks, tags = ["Mix", "the", "olive", "oil", "."], ["B-PROCESS", "O", "B-INGREDIENT", "I-INGREDIENT", "O"]
    t, g = perturb_quantity_noise(toks, tags, random.Random(0))
    assert len(t) == len(g) == 7 and g.count("I-INGREDIENT") == 1
    assert g[g.index("I-INGREDIENT") - 1] == "B-INGREDIENT"
    t, g = perturb_no_punct(toks, tags, random.Random(0))
    assert t == ["Mix", "the", "olive", "oil"] and len(g) == 4
