"""Leakage-aware train/val/test split creation for RecipeNLG.

The RecipeNLG corpus has no official splits, so we create our own.
The critical constraint is that no near-identical recipe should appear
on both sides of a train/test boundary — that would inflate evaluation
scores and make results untrustworthy.

Strategy
--------
1. Compute a content hash for every recipe (title + ingredients + instructions).
2. Group exact-duplicate clusters.  All recipes in a cluster are assigned
   to the **same** partition.
3. Within unique-hash recipes, apply stratified 80/10/10 splitting by
   ``source`` (Gathered / Recipes1M) so both sources are represented
   proportionally in every partition.
4. Verify: confirm zero exact-duplicate hashes cross partition boundaries.
5. Save ``data/processed/splits.csv`` — a lightweight mapping file
   (id, content_hash, partition) so the full CSV never needs to be rewritten.

The ``load_with_splits`` helper re-attaches partitions to a freshly loaded
DataFrame for downstream use.

Usage::

    from src.data.splits import create_and_save_splits, load_with_splits

    # One-time: create the split file
    create_and_save_splits(df)                # saves data/processed/splits.csv

    # Every-time: attach partitions when loading
    df = load_recipenlg()
    df = load_with_splits(df)                 # adds 'partition' column
"""

from __future__ import annotations

import csv
import hashlib
import logging
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

from src.data.duplicates import compute_exact_hash, find_exact_duplicates
from src.data.loader import iter_recipenlg

logger = logging.getLogger(__name__)

# Default output location
DEFAULT_SPLITS_PATH = "data/processed/splits.csv"


def _find_project_root() -> Path:
    current = Path.cwd()
    for parent in [current] + list(current.parents):
        if (parent / "pyproject.toml").exists():
            return parent
    return current


# ──────────────────────────────────────────────────────────────────────────────
# Core split logic
# ──────────────────────────────────────────────────────────────────────────────

def assign_splits(
    df: pd.DataFrame,
    train_ratio: float = 0.80,
    val_ratio: float = 0.10,
    test_ratio: float = 0.10,
    seed: int = 42,
) -> pd.DataFrame:
    """Assign a partition label to every recipe, honouring duplicate clusters.

    Recipes that share an exact content hash are assigned to the same
    partition so that content-identical text never leaks across splits.
    Within each source, the remaining (non-duplicate-cluster-constrained)
    recipes are split stratified by ``source``.

    Args:
        df: Recipe DataFrame. Must have 'id', 'source', and either a
            pre-computed 'content_hash' column or 'title', 'ingredients',
            'instructions' columns so the hash can be built.
        train_ratio: Fraction for training.
        val_ratio: Fraction for validation.
        test_ratio: Fraction for test.
        seed: Random seed for reproducibility.

    Returns:
        DataFrame with columns: id, content_hash, source, partition.
    """
    if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-6:
        raise ValueError(
            f"Ratios must sum to 1.0, got {train_ratio + val_ratio + test_ratio:.6f}"
        )

    work = df.copy()

    # 1. Ensure content hashes exist
    if "content_hash" not in work.columns:
        logger.info("Computing content hashes …")
        work["content_hash"] = work.apply(compute_exact_hash, axis=1)

    # 2. Find exact-duplicate groups
    is_dup, dup_groups = find_exact_duplicates(work, hash_col="content_hash")

    # 3. For each cluster, pick one representative and assign it a partition;
    #    all other members in the cluster get the same partition.
    #    We do this by working on the set of unique hashes first.

    # Unique-hash representative DataFrame (one row per unique hash, keeping first)
    unique_reps = work.drop_duplicates(subset="content_hash", keep="first").copy()

    # Shuffle deterministically before splitting
    unique_reps = unique_reps.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    # 4. Stratified split on unique representatives
    if "source" in unique_reps.columns:
        sources = unique_reps["source"].unique()
        train_parts, val_parts, test_parts = [], [], []

        for src in sources:
            src_df = unique_reps[unique_reps["source"] == src].reset_index(drop=True)
            n = len(src_df)
            train_end = int(n * train_ratio)
            val_end = train_end + int(n * val_ratio)

            train_parts.append(src_df.iloc[:train_end])
            val_parts.append(src_df.iloc[train_end:val_end])
            test_parts.append(src_df.iloc[val_end:])

        train_reps = pd.concat(train_parts, ignore_index=True)
        val_reps = pd.concat(val_parts, ignore_index=True)
        test_reps = pd.concat(test_parts, ignore_index=True)
    else:
        n = len(unique_reps)
        train_end = int(n * train_ratio)
        val_end = train_end + int(n * val_ratio)
        train_reps = unique_reps.iloc[:train_end]
        val_reps = unique_reps.iloc[train_end:val_end]
        test_reps = unique_reps.iloc[val_end:]

    # 5. Build hash → partition mapping
    hash_to_partition: dict[str, str] = {}
    for _, row in train_reps.iterrows():
        hash_to_partition[row["content_hash"]] = "train"
    for _, row in val_reps.iterrows():
        hash_to_partition[row["content_hash"]] = "val"
    for _, row in test_reps.iterrows():
        hash_to_partition[row["content_hash"]] = "test"

    # 6. Assign partition to all rows (including duplicate cluster members)
    work["partition"] = work["content_hash"].map(hash_to_partition)

    # Any rows whose hash wasn't assigned (shouldn't happen) fall to train
    unmapped = work["partition"].isna().sum()
    if unmapped:
        logger.warning("%d rows had no partition assigned; defaulting to 'train'", unmapped)
        work["partition"] = work["partition"].fillna("train")

    result = work[["id", "content_hash", "source", "partition"]].copy()

    # Log split summary
    counts = result["partition"].value_counts()
    total = len(result)
    logger.info(
        "Split assigned: train=%d (%.1f%%) | val=%d (%.1f%%) | test=%d (%.1f%%)",
        counts.get("train", 0), 100 * counts.get("train", 0) / total,
        counts.get("val", 0),   100 * counts.get("val", 0)   / total,
        counts.get("test", 0),  100 * counts.get("test", 0)  / total,
    )

    return result


# ──────────────────────────────────────────────────────────────────────────────
# Verification
# ──────────────────────────────────────────────────────────────────────────────

def verify_splits(splits: pd.DataFrame) -> dict:
    """Verify that no content hash appears in more than one partition.

    Args:
        splits: Output of ``assign_splits`` with columns
                id, content_hash, source, partition.

    Returns:
        Dict with verification results including any leaking hashes.
    """
    if "content_hash" not in splits.columns or "partition" not in splits.columns:
        raise KeyError("splits must have 'content_hash' and 'partition' columns.")

    # Count distinct partitions per hash
    partitions_per_hash = (
        splits.groupby("content_hash")["partition"]
        .nunique()
    )
    leaking_hashes = partitions_per_hash[partitions_per_hash > 1]

    # Source distribution per partition
    source_dist: dict = {}
    if "source" in splits.columns:
        for partition, group in splits.groupby("partition"):
            source_dist[partition] = group["source"].value_counts().to_dict()

    # Partition sizes
    partition_counts = splits["partition"].value_counts().to_dict()
    total = len(splits)

    result = {
        "total_records": total,
        "partition_counts": partition_counts,
        "partition_pcts": {
            p: round(100 * c / total, 3)
            for p, c in partition_counts.items()
        },
        "source_distribution_per_partition": source_dist,
        "unique_hashes": int(splits["content_hash"].nunique()),
        "leaking_hashes": int(len(leaking_hashes)),
        "leaking_hash_ids": leaking_hashes.index.tolist()[:10],
        "passed": len(leaking_hashes) == 0,
    }

    if result["passed"]:
        logger.info(
            "✓ Split verification PASSED — zero content hashes cross partition boundaries."
        )
    else:
        logger.error(
            "✗ Split verification FAILED — %d hashes appear in multiple partitions!",
            len(leaking_hashes),
        )

    return result


# ──────────────────────────────────────────────────────────────────────────────
# Save / Load
# ──────────────────────────────────────────────────────────────────────────────

def save_splits(
    splits: pd.DataFrame,
    output_path: str | Path | None = None,
) -> Path:
    """Save the splits mapping to a CSV file.

    Args:
        splits: Output of ``assign_splits``.
        output_path: Destination path. Defaults to
            ``data/processed/splits.csv`` relative to the project root.

    Returns:
        The resolved Path where the file was saved.
    """
    if output_path is None:
        root = _find_project_root()
        output_path = root / DEFAULT_SPLITS_PATH

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    splits.to_csv(output_path, index=False)
    logger.info("Splits saved to %s (%d rows)", output_path, len(splits))
    return output_path


def load_splits(
    splits_path: str | Path | None = None,
) -> pd.DataFrame:
    """Load a previously saved splits mapping.

    Args:
        splits_path: Path to splits.csv. Defaults to
            ``data/processed/splits.csv`` relative to the project root.

    Returns:
        DataFrame with columns: id, content_hash, source, partition.

    Raises:
        FileNotFoundError: If the splits file does not exist.
    """
    if splits_path is None:
        root = _find_project_root()
        splits_path = root / DEFAULT_SPLITS_PATH

    splits_path = Path(splits_path)
    if not splits_path.exists():
        raise FileNotFoundError(
            f"Splits file not found at {splits_path}. "
            "Run create_and_save_splits(df) first."
        )

    splits = pd.read_csv(splits_path)
    logger.info("Splits loaded from %s (%d rows)", splits_path, len(splits))
    return splits


def load_with_splits(
    df: pd.DataFrame,
    splits_path: str | Path | None = None,
) -> pd.DataFrame:
    """Attach partition labels to a freshly loaded recipe DataFrame.

    Args:
        df: Recipe DataFrame (output of load_recipenlg).
        splits_path: Path to splits.csv; defaults to project-root default.

    Returns:
        DataFrame with a 'partition' column added.
    """
    splits = load_splits(splits_path)
    id_col = "id" if "id" in splits.columns else splits.columns[0]
    mapping = splits.set_index(id_col)["partition"]
    df = df.copy()
    df["partition"] = df["id"].map(mapping)
    unmapped = df["partition"].isna().sum()
    if unmapped:
        logger.warning(
            "%d records in the DataFrame had no partition in splits.csv.", unmapped
        )
    return df


# ──────────────────────────────────────────────────────────────────────────────
# Convenience one-shot function
# ──────────────────────────────────────────────────────────────────────────────

def create_and_save_splits(
    df: pd.DataFrame,
    train_ratio: float = 0.80,
    val_ratio: float = 0.10,
    test_ratio: float = 0.10,
    seed: int = 42,
    output_path: str | Path | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Create, verify, and save leakage-free splits in one call.

    Args:
        df: Full recipe DataFrame.
        train_ratio: Training fraction.
        val_ratio: Validation fraction.
        test_ratio: Test fraction.
        seed: Random seed.
        output_path: Where to save splits.csv.

    Returns:
        Tuple of (splits DataFrame, verification report dict).

    Raises:
        AssertionError: If the leakage check fails.
    """
    logger.info("Creating leakage-aware splits (seed=%d) …", seed)
    splits = assign_splits(df, train_ratio, val_ratio, test_ratio, seed)
    report = verify_splits(splits)

    if not report["passed"]:
        raise AssertionError(
            f"Split leakage detected: {report['leaking_hashes']} hashes "
            "appear in multiple partitions. This should not happen — "
            "please report this as a bug."
        )

    save_splits(splits, output_path)
    return splits, report


# ──────────────────────────────────────────────────────────────────────────────
# Streaming (memory-bounded) split creation for the full corpus
# ──────────────────────────────────────────────────────────────────────────────

def _partition_for_hash(
    content_hash: str,
    train_ratio: float,
    val_ratio: float,
    seed: int,
    buckets: int = 100_000,
) -> str:
    """Deterministically map a content hash to a partition.

    Because the mapping is a pure function of the content hash, every recipe
    with the same content lands in the same partition automatically — duplicate
    clusters and cross-source duplicates can never leak across a boundary, with
    no need to remember which hashes have been seen. This is what makes the
    split creation memory-bounded.

    Args:
        content_hash: The recipe content hash.
        train_ratio: Fraction for train.
        val_ratio: Fraction for val (test gets the remainder).
        seed: Salt so the assignment is reproducible yet configurable.
        buckets: Resolution of the hash bucketing.

    Returns:
        "train", "val", or "test".
    """
    digest = hashlib.md5(f"{seed}:{content_hash}".encode()).hexdigest()
    bucket = int(digest, 16) % buckets
    frac = bucket / buckets
    if frac < train_ratio:
        return "train"
    if frac < train_ratio + val_ratio:
        return "val"
    return "test"


def create_and_save_splits_streaming(
    data_dir=None,
    train_ratio: float = 0.80,
    val_ratio: float = 0.10,
    test_ratio: float = 0.10,
    seed: int = 42,
    output_path: str | Path | None = None,
    chunksize: int = 100_000,
    nrows: int | None = None,
) -> dict:
    """Create leakage-free splits for the full corpus in bounded memory.

    Streams the corpus in chunks, assigns each recipe a partition by a
    deterministic hash of its content hash (stratification by source is exact
    in expectation because the hash is uniform), and writes
    ``id, content_hash, source, partition`` rows to the CSV incrementally.

    Because the partition is a deterministic function of the content hash,
    every content-identical recipe (a duplicate cluster) and every
    cross-source duplicate is guaranteed to receive the same partition. No
    hash set of the whole corpus is ever held in memory during assignment.

    Args:
        data_dir: Dataset directory (None = default).
        train_ratio / val_ratio / test_ratio: Split fractions (must sum to 1).
        seed: Reproducibility salt.
        output_path: Destination for splits.csv.
        chunksize: Rows per streamed chunk.
        nrows: Optional cap for testing.

    Returns:
        Verification report dict (same shape as ``verify_splits``), computed
        during a second streaming pass over the written file.

    Raises:
        ValueError: If ratios don't sum to 1.
        AssertionError: If the post-hoc leakage check fails.
    """
    if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-6:
        raise ValueError(
            f"Ratios must sum to 1.0, got {train_ratio + val_ratio + test_ratio:.6f}"
        )

    if output_path is None:
        output_path = _find_project_root() / DEFAULT_SPLITS_PATH
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    logger.info("Streaming split creation (seed=%d) → %s", seed, output_path)

    partition_counts: Counter[str] = Counter()
    source_partition: dict[str, Counter[str]] = defaultdict(Counter)
    rows_written = 0

    with open(output_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["id", "content_hash", "source", "partition"])

        for chunk in iter_recipenlg(
            data_dir=data_dir, chunksize=chunksize, nrows=nrows
        ):
            for _, row in chunk.iterrows():
                content_hash = compute_exact_hash(row)
                partition = _partition_for_hash(
                    content_hash, train_ratio, val_ratio, seed
                )
                src = row.get("source", "")
                writer.writerow([row["id"], content_hash, src, partition])
                partition_counts[partition] += 1
                source_partition[partition][src] += 1
                rows_written += 1
            logger.info("  wrote %s split rows …", f"{rows_written:,}")

    total = max(rows_written, 1)
    report = {
        "total_records": rows_written,
        "partition_counts": dict(partition_counts),
        "partition_pcts": {
            p: round(100 * c / total, 3) for p, c in partition_counts.items()
        },
        "source_distribution_per_partition": {
            p: dict(c) for p, c in source_partition.items()
        },
        "saved_to": str(output_path),
    }

    # Second pass: verify zero hash leakage without holding the corpus in RAM.
    verify = verify_splits_streaming(output_path)
    report["unique_hashes"] = verify["unique_hashes"]
    report["leaking_hashes"] = verify["leaking_hashes"]
    report["passed"] = verify["passed"]

    if not report["passed"]:
        raise AssertionError(
            f"Split leakage detected: {report['leaking_hashes']} hashes "
            "appear in multiple partitions."
        )

    logger.info(
        "Streaming split complete: train=%d val=%d test=%d | leakage=%d | PASSED=%s",
        partition_counts.get("train", 0),
        partition_counts.get("val", 0),
        partition_counts.get("test", 0),
        report["leaking_hashes"],
        report["passed"],
    )
    return report


def verify_splits_streaming(
    splits_path: str | Path | None = None,
    chunksize: int = 500_000,
) -> dict:
    """Verify a splits.csv has no content hash spanning multiple partitions.

    Streams the (small, 4-column) splits file rather than loading it whole.
    Memory is O(unique hashes) for the seen-partition map, which for this file
    is far smaller than the parsed recipe corpus.

    Args:
        splits_path: Path to splits.csv (None = default location).
        chunksize: Rows per chunk when reading the splits file.

    Returns:
        Dict with unique_hashes, leaking_hashes, passed, and partition_counts.
    """
    if splits_path is None:
        splits_path = _find_project_root() / DEFAULT_SPLITS_PATH
    splits_path = Path(splits_path)
    if not splits_path.exists():
        raise FileNotFoundError(f"Splits file not found at {splits_path}.")

    hash_to_partition: dict[str, str] = {}
    leaking: set[str] = set()
    partition_counts: Counter[str] = Counter()

    for chunk in pd.read_csv(splits_path, chunksize=chunksize):
        for content_hash, partition in zip(
            chunk["content_hash"], chunk["partition"]
        ):
            partition_counts[partition] += 1
            prev = hash_to_partition.get(content_hash)
            if prev is None:
                hash_to_partition[content_hash] = partition
            elif prev != partition:
                leaking.add(content_hash)

    return {
        "unique_hashes": len(hash_to_partition),
        "leaking_hashes": len(leaking),
        "leaking_hash_examples": list(leaking)[:10],
        "partition_counts": dict(partition_counts),
        "passed": len(leaking) == 0,
    }
