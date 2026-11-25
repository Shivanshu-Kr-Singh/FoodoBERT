"""Tests for Week-6 weak supervision (labeling functions + label model).

Covers the span primitives, each labeling function, label-model conflict
resolution, BIO2 conversion, weak cuisine signatures, and Cohen's κ. These pin
the behaviour the silver set and gold evaluation depend on.
"""

import pytest

from src.extraction import agreement as ag
from src.extraction import cuisine as cz
from src.extraction import labeling as lb

# ──────────────────────────────────────────────────────────────────────────────
# Tokenization + span primitives
# ──────────────────────────────────────────────────────────────────────────────

class TestTokenization:
    def test_offsets_roundtrip(self):
        text = "Stir the sauce."
        toks = lb.tokenize_with_offsets(text)
        for tok, s, e in toks:
            assert text[s:e] == tok

    def test_punctuation_is_its_own_token(self):
        toks = lb.tokenize_with_offsets("mix, stir.")
        tokens = [t for t, _, _ in toks]
        assert "," in tokens and "." in tokens


# ──────────────────────────────────────────────────────────────────────────────
# Distant supervision for INGREDIENT
# ──────────────────────────────────────────────────────────────────────────────

class TestIngredientDistant:
    def test_matches_ner_terms(self):
        spans = lb.lf_ingredient_distant("Add the brown sugar and milk.",
                                         ["brown sugar", "milk"])
        texts = {s.text.lower() for s in spans}
        assert "brown sugar" in texts
        assert "milk" in texts
        assert all(s.label == lb.INGREDIENT for s in spans)

    def test_word_boundary_no_substring_match(self):
        # "butter" must NOT match inside "buttermilk".
        spans = lb.lf_ingredient_distant("Add buttermilk.", ["butter"])
        assert spans == []

    def test_longest_match_first(self):
        spans = lb.lf_ingredient_distant("Use brown sugar now.",
                                         ["sugar", "brown sugar"])
        # Should match the full "brown sugar", not just "sugar".
        assert any(s.text.lower() == "brown sugar" for s in spans)

    def test_no_ner_terms(self):
        assert lb.lf_ingredient_distant("Stir well.", []) == []

    def test_offsets_are_correct(self):
        text = "Add milk slowly."
        spans = lb.lf_ingredient_distant(text, ["milk"])
        s = spans[0]
        assert text[s.start:s.end] == "milk"


# ──────────────────────────────────────────────────────────────────────────────
# PROCESS / STATE / UTENSIL labeling functions
# ──────────────────────────────────────────────────────────────────────────────

class TestLabelingFunctions:
    def test_process_verb(self):
        spans = lb.lf_process("Bake and stir the mixture.")
        texts = {s.text.lower() for s in spans}
        assert "bake" in texts and "stir" in texts

    def test_process_imperative_first_token(self):
        spans = lb.lf_process_imperative("Preheat the oven.")
        assert spans and spans[0].text.lower() == "preheat"

    def test_state_adjective(self):
        spans = lb.lf_state("Add finely chopped onion.")
        texts = {s.text.lower() for s in spans}
        assert "chopped" in texts
        assert all(s.label == lb.STATE for s in spans)

    def test_utensil_gazetteer(self):
        spans = lb.lf_utensil("Pour into the baking sheet and the bowl.")
        texts = {s.text.lower() for s in spans}
        assert "baking sheet" in texts
        assert "bowl" in texts


# ──────────────────────────────────────────────────────────────────────────────
# Label model: conflict resolution + BIO2
# ──────────────────────────────────────────────────────────────────────────────

class TestLabelModel:
    def test_longest_span_wins(self):
        spans = [
            lb.Span(0, 5, lb.CUISINE, "lf_cuisine", "sugar"),
            lb.Span(0, 11, lb.INGREDIENT, "lf_ingredient_distant", "brown sugar"),
        ]
        resolved = lb.resolve_spans(spans)
        assert len(resolved) == 1
        assert resolved[0].label == lb.INGREDIENT

    def test_priority_breaks_length_tie(self):
        spans = [
            lb.Span(0, 4, lb.CUISINE, "lf_cuisine", "mint"),
            lb.Span(0, 4, lb.INGREDIENT, "lf_ingredient_distant", "mint"),
        ]
        resolved = lb.resolve_spans(spans)
        assert resolved[0].label == lb.INGREDIENT  # higher priority

    def test_non_overlapping_kept(self):
        spans = [
            lb.Span(0, 3, lb.PROCESS, "lf_process", "Mix"),
            lb.Span(4, 9, lb.INGREDIENT, "lf_ingredient_distant", "sugar"),
        ]
        assert len(lb.resolve_spans(spans)) == 2

    def test_bio2_conversion(self):
        text = "Mix brown sugar well."
        _tokens, tags = lb.spans_to_bio2(
            text,
            [lb.Span(4, 15, lb.INGREDIENT, "lf", "brown sugar")],
        )
        assert "B-INGREDIENT" in tags
        assert "I-INGREDIENT" in tags

    def test_chopped_resolves_to_state_not_process(self):
        # Integration: STATE must win for preparation adjectives.
        r = lb.label_sentence("Add finely chopped onion.", ["onion"])
        tag_by_tok = dict(zip(r["tokens"], r["tags"]))
        assert tag_by_tok["chopped"] == "B-STATE"
        assert tag_by_tok["onion"] == "B-INGREDIENT"

    def test_label_sentence_schema(self):
        r = lb.label_sentence("Bake the bread.", ["bread"])
        assert set(r.keys()) == {"text", "tokens", "tags", "spans", "lf_spans"}
        assert len(r["tokens"]) == len(r["tags"])


# ──────────────────────────────────────────────────────────────────────────────
# Weak cuisine
# ──────────────────────────────────────────────────────────────────────────────

class TestCuisine:
    def test_indian_signature(self):
        rec = {"id": 1, "title": "Chicken Curry",
               "ingredients_parsed": [{"name": "garam masala"}, {"name": "turmeric"}],
               "ner": ["garam masala", "turmeric"]}
        lab = cz.weak_cuisine_label(rec)
        assert lab["cuisine"] == "Indian"
        assert lab["confidence"] >= 2
        assert lab["weakly_labeled"] is True

    def test_no_signal_is_none(self):
        rec = {"id": 2, "title": "Plain Toast",
               "ingredients_parsed": [{"name": "bread"}], "ner": ["bread"]}
        assert cz.weak_cuisine_label(rec)["cuisine"] is None

    def test_summary(self):
        labels = [
            {"cuisine": "Indian"}, {"cuisine": "Indian"}, {"cuisine": None},
        ]
        s = cz.summarize_cuisine_labels(labels)
        assert s["n_labeled"] == 2
        assert s["distribution"]["Indian"] == 2


# ──────────────────────────────────────────────────────────────────────────────
# Agreement / Cohen's kappa
# ──────────────────────────────────────────────────────────────────────────────

class TestAgreement:
    def test_perfect_agreement(self):
        a = ["O", "B-INGREDIENT", "O"]
        assert ag.cohen_kappa(a, a) == 1.0

    def test_partial_agreement_between_0_and_1(self):
        a = ["O", "B-INGREDIENT", "I-INGREDIENT", "O", "B-PROCESS"]
        b = ["O", "B-INGREDIENT", "I-INGREDIENT", "O", "O"]
        k = ag.cohen_kappa(a, b)
        assert 0.0 < k < 1.0

    def test_mismatched_length_raises(self):
        with pytest.raises(ValueError):
            ag.cohen_kappa(["O"], ["O", "O"])

    def test_pending_when_files_absent(self):
        res = ag.token_level_agreement("nope_a.csv", "nope_b.csv")
        assert res["status"] == "pending"

    def test_kappa_interpretation_bands(self):
        assert ag._kappa_interpretation(0.9) == "almost perfect"
        assert ag._kappa_interpretation(0.5) == "moderate"
        assert ag._kappa_interpretation(-0.1) == "poor"
