"""RecipeNLG dataset loader.

Handles loading the RecipeNLG CSV dataset into a pandas DataFrame
for exploration, preprocessing, and downstream use.

The dataset (full_dataset.csv, ~2.29GB, ~2.23M recipes) is a CSV where
the ingredients, directions, and NER columns contain JSON-encoded Python lists.

Usage:
    from src.data.loader import load_recipenlg

    df = load_recipenlg()
    print(f"Loaded {len(df)} recipes")

    # Quick test with subset
    df_small = load_recipenlg(nrows=1000)
"""

import ast
import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

# Default dataset location relative to project root
DEFAULT_DATASET_DIR = "dataset"
DEFAULT_DATASET_FILE = "full_dataset.csv"


def _find_project_root() -> Path:
    """Find the project root by looking for pyproject.toml."""
    current = Path.cwd()
    for parent in [current] + list(current.parents):
        if (parent / "pyproject.toml").exists():
            return parent
    return current


def _safe_parse_list(value) -> list:
    """Safely parse a JSON-encoded list string into a Python list.

    Handles malformed entries gracefully by returning an empty list.

    Args:
        value: String representation of a list, or already a list, or NaN.

    Returns:
        Parsed Python list, or empty list on failure.
    """
    if isinstance(value, list):
        return value
    if not isinstance(value, str) or not value.strip():
        return []
    try:
        result = ast.literal_eval(value)
        if isinstance(result, list):
            return result
        return [str(result)]
    except (ValueError, SyntaxError):
        return []


def _resolve_csv_path(
    data_dir: str | Path | None, filename: str
) -> Path:
    """Resolve and validate the dataset CSV path."""
    if data_dir is None:
        data_dir = _find_project_root() / DEFAULT_DATASET_DIR
    else:
        data_dir = Path(data_dir)

    csv_path = data_dir / filename
    if not csv_path.exists():
        raise FileNotFoundError(
            f"\nRecipeNLG dataset not found at: {csv_path}\n\n"
            f"To obtain the dataset:\n"
            f"  1. Go to: https://www.kaggle.com/datasets/saldenisov/recipenlg\n"
            f"  2. Download full_dataset.csv (~2.29 GB)\n"
            f"  3. Place it in: {data_dir}/\n\n"
            f"See docs/recipenlg_acquisition_guide.md for detailed instructions."
        )
    return csv_path


def _normalize_chunk(df: pd.DataFrame, parse_lists: bool) -> pd.DataFrame:
    """Normalize column names and optionally parse list columns.

    Shared by both the in-memory loader and the streaming reader so that a
    chunk read via ``iter_recipenlg`` is identical to the same rows read via
    ``load_recipenlg``.

    Args:
        df: A raw chunk from pandas.read_csv.
        parse_lists: Whether to parse ingredients/instructions/ner JSON.

    Returns:
        The normalized chunk (modified in place and returned).
    """
    # First column is the unnamed CSV index — rename to 'id'
    first_col = df.columns[0]
    if first_col == "" or "Unnamed" in str(first_col):
        df = df.rename(columns={first_col: "id"})

    if "directions" in df.columns:
        df = df.rename(columns={"directions": "instructions"})
    if "NER" in df.columns:
        df = df.rename(columns={"NER": "ner"})

    if parse_lists:
        for col in ("ingredients", "instructions", "ner"):
            if col in df.columns:
                df[col] = df[col].apply(_safe_parse_list)

    return df


def iter_recipenlg(
    data_dir: str | Path | None = None,
    filename: str = DEFAULT_DATASET_FILE,
    parse_lists: bool = True,
    chunksize: int = 100_000,
    nrows: int | None = None,
):
    """Stream the RecipeNLG dataset in memory-bounded chunks.

    Designed for machines that cannot hold the full ~2.23M-row corpus in RAM
    (e.g. an 8 GB Mac). Each yielded chunk is column-normalized and, by
    default, has its JSON list columns parsed — identical in shape to a slice
    of ``load_recipenlg``. Only one chunk is resident at a time, so peak memory
    is proportional to ``chunksize`` rather than to the whole file.

    Args:
        data_dir: Directory containing the CSV. None = dataset/ under root.
        filename: CSV filename. Default full_dataset.csv.
        parse_lists: Parse ingredients/instructions/ner into Python lists.
        chunksize: Rows per chunk. 100k ≈ a few hundred MB parsed.
        nrows: Optional cap on total rows read across all chunks.

    Yields:
        pandas.DataFrame chunks with columns:
        id, title, ingredients, instructions, link, source, ner.

    Raises:
        FileNotFoundError: If the CSV is not found.
    """
    csv_path = _resolve_csv_path(data_dir, filename)
    cap = f" (capped at {nrows:,})" if nrows else ""
    logger.info(f"Streaming {csv_path} in chunks of {chunksize:,} rows{cap} ...")

    rows_yielded = 0
    reader = pd.read_csv(csv_path, chunksize=chunksize, nrows=nrows)
    for raw_chunk in reader:
        chunk = _normalize_chunk(raw_chunk, parse_lists=parse_lists)
        rows_yielded += len(chunk)
        yield chunk

    logger.info(f"Streaming complete: {rows_yielded:,} rows across all chunks.")


def load_recipenlg(
    data_dir: str | Path | None = None,
    filename: str = DEFAULT_DATASET_FILE,
    parse_lists: bool = True,
    nrows: int | None = None,
) -> pd.DataFrame:
    """Load RecipeNLG dataset from CSV.

    Reads the full_dataset.csv file, normalizes column names, and
    optionally parses JSON-encoded list columns into Python lists.

    Args:
        data_dir: Path to directory containing the CSV file.
                  If None, uses dataset/ relative to project root.
        filename: Name of the CSV file. Default: full_dataset.csv.
        parse_lists: If True, parse ingredients/instructions/ner from
                     JSON strings into Python lists. Set False for faster
                     loading when you only need metadata.
        nrows: Number of rows to load. None = load all (~2.23M).
               Use nrows=1000 for quick testing on limited hardware.

    Returns:
        DataFrame with columns: id, title, ingredients, instructions,
        link, source, ner.

    Raises:
        FileNotFoundError: If CSV file not found, with download instructions.
    """
    csv_path = _resolve_csv_path(data_dir, filename)

    # Load CSV
    logger.info(f"Loading {csv_path} ...")
    if nrows:
        logger.info(f"  (limited to {nrows:,} rows)")

    df = pd.read_csv(csv_path, nrows=nrows)
    df = _normalize_chunk(df, parse_lists=parse_lists)

    # Report parse failures on the fully-loaded frame
    if parse_lists:
        for col in ("ingredients", "instructions", "ner"):
            if col in df.columns:
                parse_failures = df[col].apply(lambda x: len(x) == 0).sum()
                if parse_failures > 0:
                    logger.warning(
                        f"  Column '{col}': {parse_failures:,} entries failed to parse "
                        f"({100*parse_failures/len(df):.2f}%)"
                    )

    # Log summary
    source_dist = ""
    if "source" in df.columns:
        counts = df["source"].value_counts()
        source_dist = " | ".join(f"{k}: {v:,}" for k, v in counts.items())

    logger.info(
        f"Dataset ready: {len(df):,} recipes | "
        f"Sources: {source_dist} | "
        f"Columns: {df.columns.tolist()}"
    )

    return df


def get_recipe_sample(
    df: pd.DataFrame,
    n: int = 50,
    seed: int = 42,
    source: str | None = None,
) -> pd.DataFrame:
    """Get a random sample of recipes for manual inspection.

    Args:
        df: Recipe DataFrame (output of load_recipenlg).
        n: Number of recipes to sample.
        seed: Random seed for reproducibility.
        source: If specified, sample only from this source
                ("Gathered" or "Recipes1M").

    Returns:
        DataFrame with n sampled recipes.
    """
    subset = df
    if source and "source" in df.columns:
        subset = df[df["source"] == source]

    n = min(n, len(subset))
    return subset.sample(n=n, random_state=seed).reset_index(drop=True)


def get_recipe_text(recipe: dict | pd.Series) -> str:
    """Extract all text from a single recipe as a formatted string.

    Useful for quick inspection of recipe content.

    Args:
        recipe: A single recipe (dict or Series from the DataFrame).

    Returns:
        Formatted string with title, ingredients, and instructions.
    """
    if isinstance(recipe, pd.Series):
        recipe = recipe.to_dict()

    title = recipe.get("title", "Untitled") or "Untitled"

    # Handle ingredients (may be list or still a string)
    ingredients = recipe.get("ingredients", [])
    if isinstance(ingredients, str):
        ingredients = _safe_parse_list(ingredients)

    # Handle instructions (may be list or still a string)
    instructions = recipe.get("instructions", [])
    if isinstance(instructions, str):
        instructions = _safe_parse_list(instructions)

    # Handle NER
    ner = recipe.get("ner", [])
    if isinstance(ner, str):
        ner = _safe_parse_list(ner)

    parts = [
        f"=== {title} ===",
        f"    [source: {recipe.get('source', 'unknown')}]",
        "",
        "Ingredients:",
        *[f"  - {ingr}" for ingr in ingredients],
        "",
        "Instructions:",
        *[f"  {i+1}. {step}" for i, step in enumerate(instructions)],
    ]

    if ner:
        parts.extend(["", "NER (extracted ingredients):", f"  {ner}"])

    return "\n".join(parts)


def create_splits(
    df: pd.DataFrame,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create reproducible train/val/test splits with stratification.

    Stratifies by the 'source' column to maintain the Gathered/Recipes1M
    ratio in each split. This ensures both sources are represented
    proportionally in training, validation, and test sets.

    Args:
        df: Full recipe DataFrame.
        train_ratio: Fraction for training (default 0.8).
        val_ratio: Fraction for validation (default 0.1).
        test_ratio: Fraction for test (default 0.1).
        seed: Random seed for reproducibility.

    Returns:
        Tuple of (train_df, val_df, test_df).

    Raises:
        ValueError: If ratios don't sum to 1.0 (within tolerance).
    """
    if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-6:
        raise ValueError(
            f"Split ratios must sum to 1.0, got {train_ratio + val_ratio + test_ratio}"
        )

    # Shuffle deterministically
    df_shuffled = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    if "source" not in df.columns:
        # Simple random split without stratification
        n = len(df_shuffled)
        train_end = int(n * train_ratio)
        val_end = train_end + int(n * val_ratio)

        train_df = df_shuffled.iloc[:train_end]
        val_df = df_shuffled.iloc[train_end:val_end]
        test_df = df_shuffled.iloc[val_end:]
    else:
        # Stratified split by source
        train_parts, val_parts, test_parts = [], [], []

        for source_val in df_shuffled["source"].unique():
            source_df = df_shuffled[df_shuffled["source"] == source_val].reset_index(drop=True)
            n = len(source_df)
            train_end = int(n * train_ratio)
            val_end = train_end + int(n * val_ratio)

            train_parts.append(source_df.iloc[:train_end])
            val_parts.append(source_df.iloc[train_end:val_end])
            test_parts.append(source_df.iloc[val_end:])

        train_df = pd.concat(train_parts, ignore_index=True)
        val_df = pd.concat(val_parts, ignore_index=True)
        test_df = pd.concat(test_parts, ignore_index=True)

        # Shuffle again so sources are interleaved
        train_df = train_df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
        val_df = val_df.sample(frac=1.0, random_state=seed + 1).reset_index(drop=True)
        test_df = test_df.sample(frac=1.0, random_state=seed + 2).reset_index(drop=True)

    logger.info(
        f"Splits created: train={len(train_df):,} | "
        f"val={len(val_df):,} | test={len(test_df):,}"
    )

    return train_df, val_df, test_df
