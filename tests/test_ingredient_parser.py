"""Tests for the production ingredient parser (Week 3).

Concrete cases cover the parser's contract: quantity/range/fraction handling,
unit canonicalisation, parenthetical size capture, state and note extraction,
and clean head-noun names. Hypothesis property tests assert the invariants
that must hold for ANY input string: the parser never raises, always returns
the full key set, and quantity_normalized is None or a non-negative float.
"""

import math

from hypothesis import given, settings
from hypothesis import strategies as st

from src.data.ingredient_parser import canonicalize_unit, parse_ingredient

_EXPECTED_KEYS = {
    # PDF-specified schema
    "raw", "name", "qty", "unit", "state",
    # rich fields retained for the ontology/KG
    "quantity", "quantity_normalized", "unit_surface", "unit_canonical",
    "unit_type", "size", "notes", "confidence",
}


class TestQuantity:
    def test_integer(self):
        r = parse_ingredient("2 cups flour")
        assert r["quantity"] == "2"
        assert r["quantity_normalized"] == 2.0

    def test_simple_fraction(self):
        r = parse_ingredient("1/2 cup sugar")
        assert r["quantity"] == "1/2"
        assert r["quantity_normalized"] == 0.5

    def test_mixed_number(self):
        r = parse_ingredient("2 1/2 cups flour")
        assert r["quantity"] == "2 1/2"
        assert r["quantity_normalized"] == 2.5

    def test_decimal(self):
        r = parse_ingredient("1.5 cups milk")
        assert r["quantity_normalized"] == 1.5

    def test_unicode_fraction(self):
        r = parse_ingredient("½ tsp salt")
        assert r["quantity_normalized"] == 0.5

    def test_mixed_unicode_fraction(self):
        r = parse_ingredient("1½ tsp salt")
        assert r["quantity_normalized"] == 1.5

    def test_range_dash_takes_low_end(self):
        r = parse_ingredient("2-3 cloves garlic")
        assert r["quantity_normalized"] == 2.0

    def test_range_word_to(self):
        r = parse_ingredient("2 to 3 cloves garlic")
        assert r["quantity_normalized"] == 2.0


class TestUnit:
    def test_canonicalize_abbreviations(self):
        assert canonicalize_unit("tsp") == "teaspoon"
        assert canonicalize_unit("tbsp.") == "tablespoon"
        assert canonicalize_unit("oz.") == "ounce"
        assert canonicalize_unit("lbs") == "pound"

    def test_ambiguous_single_letters_excluded(self):
        # Single-letter surfaces are intentionally not registered.
        assert canonicalize_unit("T") is None
        assert canonicalize_unit("c") is None
        assert canonicalize_unit("g") is None

    def test_unit_type(self):
        r = parse_ingredient("1 can tomatoes")
        assert r["unit_canonical"] == "can"
        assert r["unit_type"] == "container"

    def test_dotted_abbrev_in_line(self):
        r = parse_ingredient("1 c. firmly packed brown sugar")
        assert r["unit_canonical"] == "cup"
        assert r["name"] == "brown sugar"


class TestSizeAndParens:
    def test_parenthetical_size_captured(self):
        r = parse_ingredient("1 (14 oz.) can diced tomatoes")
        assert r["size"] == "14 oz"
        assert r["unit_canonical"] == "can"
        assert r["name"] == "tomatoes"

    def test_non_size_parens_not_captured_as_size(self):
        r = parse_ingredient("2 eggs (large)")
        assert r["size"] is None


class TestStateAndNotes:
    def test_state_phrase(self):
        r = parse_ingredient("1 cup finely chopped onion")
        assert "finely chopped" in (r["state"] or "")
        assert r["name"] == "onion"

    def test_trailing_note_divided(self):
        r = parse_ingredient("2 tablespoons olive oil, divided")
        assert r["notes"] == "divided"
        assert r["name"] == "olive oil"

    def test_to_taste(self):
        r = parse_ingredient("Salt and pepper to taste")
        assert r["notes"] == "to taste"
        assert r["name"] == "salt and pepper"

    def test_head_noun_before_comma(self):
        r = parse_ingredient("1 head lettuce, cut up or shredded")
        assert r["name"] == "lettuce"


class TestNameAndConfidence:
    def test_pinch_of(self):
        r = parse_ingredient("a pinch of nutmeg")
        assert r["unit_canonical"] == "pinch"
        assert r["name"] == "nutmeg"

    def test_high_confidence_with_qty_and_name(self):
        r = parse_ingredient("2 cups flour")
        assert r["confidence"] == "high"

    def test_empty_input(self):
        r = parse_ingredient("")
        assert r["confidence"] == "none"
        assert r["name"] == "UNKNOWN"
        assert r["qty"] == "UNKNOWN"
        assert r["unit"] == "UNKNOWN"

    def test_none_input(self):
        r = parse_ingredient(None)  # type: ignore[arg-type]
        assert r["confidence"] == "none"
        assert r["name"] == "UNKNOWN"


class TestPdfSchema:
    """The PDF specifies ingredients_parsed = {name, qty, unit, state}."""

    def test_pdf_example(self):
        # "2 tbsp finely chopped onion" -> {name, qty, unit, state}
        r = parse_ingredient("2 tbsp finely chopped onion")
        assert r["name"] == "onion"
        assert r["qty"] == "2"
        assert r["unit"] == "tablespoon"  # canonicalised
        assert r["state"] == "finely chopped"

    def test_unknown_when_no_qty_or_unit(self):
        r = parse_ingredient("Salt and pepper to taste")
        assert r["qty"] == "UNKNOWN"
        assert r["unit"] == "UNKNOWN"
        assert r["name"] == "salt and pepper"

    def test_unknown_name_for_nonalpha(self):
        r = parse_ingredient("???")
        assert r["name"] == "UNKNOWN"

    def test_can_edge_case(self):
        r = parse_ingredient("1 (14 oz) can tomatoes")
        assert r["name"] == "tomatoes"
        assert r["qty"] == "1"
        assert r["unit"] == "can"
        assert r["size"] == "14 oz"

    def test_range_edge_case(self):
        r = parse_ingredient("2-3 cloves garlic")
        assert r["name"] == "garlic"
        assert r["qty"] == "2-3"
        assert r["unit"] == "clove"


class TestParserProperties:
    """Invariants that must hold for any input string."""

    @settings(max_examples=300)
    @given(st.text())
    def test_never_raises_and_keys_present(self, s):
        r = parse_ingredient(s)
        assert set(r.keys()) == _EXPECTED_KEYS
        assert r["raw"] == s

    @settings(max_examples=300)
    @given(st.text())
    def test_quantity_normalized_is_none_or_nonneg_float(self, s):
        qn = parse_ingredient(s)["quantity_normalized"]
        assert qn is None or (
            isinstance(qn, float) and not math.isnan(qn) and qn >= 0
        )

    @settings(max_examples=200)
    @given(st.text())
    def test_confidence_in_enum(self, s):
        assert parse_ingredient(s)["confidence"] in {
            "high", "medium", "low", "none"
        }

    @settings(max_examples=200)
    @given(
        st.integers(min_value=1, max_value=99),
        st.sampled_from(["cup", "cups", "tsp", "tbsp", "oz.", "lb.", "can"]),
        st.sampled_from(["flour", "sugar", "salt", "butter", "milk"]),
    )
    def test_structured_lines_parse_high(self, qty, unit, name):
        line = f"{qty} {unit} {name}"
        r = parse_ingredient(line)
        assert r["quantity_normalized"] == float(qty)
        assert r["unit_canonical"] is not None
        assert r["name"] == name
        assert r["confidence"] == "high"
