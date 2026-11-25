"""Culinary corpus construction for FoodoBERT (Week 4)."""
from src.corpus.builder import (
    SPECIAL_TOKENS,
    VARIANT_DIRS,
    VARIANT_INSTRUCTIONS,
    VARIANT_RECIPE_FULL,
    VARIANT_STRUCTURED,
    VARIANTS,
    build_corpus,
    compute_cross_split_drops,
    iter_clean_recipes,
    load_bert_tokenizer,
    load_near_duplicate_pairs,
    render_instructions,
    render_recipe_full,
    render_structured,
)

__all__ = [
    "SPECIAL_TOKENS",
    "VARIANTS",
    "VARIANT_DIRS",
    "VARIANT_INSTRUCTIONS",
    "VARIANT_RECIPE_FULL",
    "VARIANT_STRUCTURED",
    "build_corpus",
    "compute_cross_split_drops",
    "iter_clean_recipes",
    "load_bert_tokenizer",
    "load_near_duplicate_pairs",
    "render_instructions",
    "render_recipe_full",
    "render_structured",
]
