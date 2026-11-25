"""Data loading and processing for RecipeNLG."""

from src.data.duplicates import (
    MinHashLSH,
    compute_exact_hash,
    duplicate_summary,
    find_cross_source_duplicates,
    find_exact_duplicates,
    find_near_duplicates_tfidf,
)
from src.data.ingredient_parser import (
    canonicalize_unit,
    parse_ingredient,
)
from src.data.loader import (
    create_splits,
    get_recipe_sample,
    get_recipe_text,
    iter_recipenlg,
    load_recipenlg,
)
from src.data.preprocessing import (
    IngredientVocabulary,
    ProcessVocabulary,
    build_unit_vocabulary,
    evaluate_parser_against_ner,
    normalize_recipe_fields,
    normalize_text,
    process_recipe,
    run_preprocessing,
    structure_instructions,
)
from src.data.splits import (
    assign_splits,
    create_and_save_splits,
    create_and_save_splits_streaming,
    load_splits,
    load_with_splits,
    save_splits,
    verify_splits,
    verify_splits_streaming,
)
from src.data.streaming import run_streaming_analysis
from src.data.vocabulary import (
    analyse_ingredient_strings,
    build_process_vocabulary,
    build_terminology_table,
    extract_cooking_verbs,
    parse_ingredient_string,
    validate_ner_against_ingredients,
)

__all__ = [
    # loader
    "load_recipenlg",
    "iter_recipenlg",
    "get_recipe_sample",
    "get_recipe_text",
    "create_splits",
    # duplicates
    "compute_exact_hash",
    "find_exact_duplicates",
    "find_cross_source_duplicates",
    "find_near_duplicates_tfidf",
    "MinHashLSH",
    "duplicate_summary",
    # vocabulary
    "parse_ingredient_string",
    "analyse_ingredient_strings",
    "extract_cooking_verbs",
    "build_process_vocabulary",
    "build_terminology_table",
    "validate_ner_against_ingredients",
    # splits
    "assign_splits",
    "verify_splits",
    "save_splits",
    "load_splits",
    "load_with_splits",
    "create_and_save_splits",
    "create_and_save_splits_streaming",
    "verify_splits_streaming",
    # streaming analysis
    "run_streaming_analysis",
    # week 3: ingredient parser
    "parse_ingredient",
    "canonicalize_unit",
    # week 3: preprocessing
    "normalize_text",
    "normalize_recipe_fields",
    "structure_instructions",
    "IngredientVocabulary",
    "ProcessVocabulary",
    "build_unit_vocabulary",
    "process_recipe",
    "run_preprocessing",
    "evaluate_parser_against_ner",
]
