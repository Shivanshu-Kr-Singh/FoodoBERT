"""Duplicate detection for RecipeNLG.

Three levels of duplicates exist in the corpus:

1. Exact duplicates — identical content hash (title + ingredients + instructions).
   These are the only ones we will actually remove from the corpus.

2. Near duplicates — same title, different minor wording; or same content,
   different title.  Detected via TF-IDF cosine similarity (within-title groups)
   and MinHash/LSH (corpus-wide, feasible on 2.2M records).

3. Cross-source duplicates — the Recipes1M subset (~26%) may overlap with the
   Gathered subset (~74%).  Detected at the exact-hash level between sources.

Design rule (from the project plan): DO NOT auto-delete. Identify and label
so that the caller decides what to do.  ``splits.py`` uses the duplicate labels
to ensure that near-identical recipes do not appear on both sides of a
train/test boundary.

Usage::

    from src.data.duplicates import compute_exact_hash, find_exact_duplicates
    from src.data.duplicates import find_near_duplicates_tfidf, build_minlsh_index

    df["content_hash"] = df.apply(compute_exact_hash, axis=1)
    dup_mask, dup_groups = find_exact_duplicates(df)
"""

from __future__ import annotations

import hashlib
import logging
import re
from collections import defaultdict
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────────────────────
# 1.  Exact duplicate detection
# ──────────────────────────────────────────────────────────────────────────────

def _recipe_to_text(row: pd.Series) -> str:
    """Concatenate title + ingredients + instructions into one string."""
    title = str(row.get("title") or "").strip().lower()

    ingredients = row.get("ingredients") or []
    if isinstance(ingredients, list):
        ingr_str = " ".join(str(i).lower().strip() for i in ingredients)
    else:
        ingr_str = str(ingredients).lower()

    instructions = row.get("instructions") or []
    if isinstance(instructions, list):
        instr_str = " ".join(str(s).lower().strip() for s in instructions)
    else:
        instr_str = str(instructions).lower()

    return f"{title}|||{ingr_str}|||{instr_str}"


def compute_exact_hash(row: pd.Series) -> str:
    """Return a SHA-256 hex digest of the normalised recipe content.

    The hash is based on normalised (lowercased, stripped) title +
    ingredients + instructions.  Whitespace variants and trivial
    capitalisation differences produce the same hash.

    Args:
        row: A single recipe row.

    Returns:
        64-character hex string.
    """
    text = _recipe_to_text(row)
    # Collapse internal whitespace so spacing variants hash identically
    text = re.sub(r"\s+", " ", text).strip()
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def find_exact_duplicates(
    df: pd.DataFrame,
    hash_col: str = "content_hash",
) -> tuple[pd.Series, pd.DataFrame]:
    """Find recipes with identical content hashes.

    Args:
        df: DataFrame that already contains ``hash_col``.
        hash_col: Column holding the content hash.

    Returns:
        Tuple of:
        - Boolean Series ``is_exact_duplicate`` (True for every row that
          shares a hash with at least one other row).
        - DataFrame of duplicate groups with columns:
          content_hash, count, ids (list of recipe ids).
    """
    if hash_col not in df.columns:
        raise KeyError(
            f"Column '{hash_col}' not found. "
            "Run df['content_hash'] = df.apply(compute_exact_hash, axis=1) first."
        )

    counts = df[hash_col].value_counts()
    dup_hashes = counts[counts > 1].index

    is_dup = df[hash_col].isin(dup_hashes)

    groups: list[dict[str, Any]] = []
    for h, group in df[is_dup].groupby(hash_col):
        ids = group["id"].tolist() if "id" in group.columns else group.index.tolist()
        groups.append(
            {
                "content_hash": h,
                "count": len(group),
                "ids": ids,
                "sources": group["source"].tolist() if "source" in group.columns else [],
            }
        )

    dup_groups = pd.DataFrame(groups).sort_values("count", ascending=False) if groups else pd.DataFrame()

    logger.info(
        "Exact duplicates: %d unique recipes that share a hash with ≥1 other "
        "(%d total rows affected, %.3f%% of corpus)",
        len(dup_hashes),
        int(is_dup.sum()),
        100 * is_dup.mean(),
    )

    return is_dup, dup_groups


def find_cross_source_duplicates(
    df: pd.DataFrame,
    hash_col: str = "content_hash",
    source_col: str = "source",
) -> pd.DataFrame:
    """Identify exact-hash overlaps between Gathered and Recipes1M.

    Args:
        df: DataFrame with ``hash_col`` and ``source_col``.

    Returns:
        DataFrame of hashes that appear in both sources, with columns:
        content_hash, gathered_ids, recipes1m_ids, overlap_count.
    """
    if hash_col not in df.columns or source_col not in df.columns:
        raise KeyError(f"Need columns '{hash_col}' and '{source_col}'.")

    gathered_hashes = set(df[df[source_col] == "Gathered"][hash_col])
    r1m_hashes = set(df[df[source_col] == "Recipes1M"][hash_col])
    overlap_hashes = gathered_hashes & r1m_hashes

    rows: list[dict[str, Any]] = []
    for h in overlap_hashes:
        group = df[df[hash_col] == h]
        rows.append(
            {
                "content_hash": h,
                "gathered_ids": group[group[source_col] == "Gathered"]["id"].tolist()
                if "id" in group.columns
                else [],
                "recipes1m_ids": group[group[source_col] == "Recipes1M"]["id"].tolist()
                if "id" in group.columns
                else [],
                "overlap_count": len(group),
            }
        )

    result = pd.DataFrame(rows)
    logger.info(
        "Cross-source exact duplicates: %d hashes appear in both Gathered and Recipes1M",
        len(overlap_hashes),
    )
    return result


# ──────────────────────────────────────────────────────────────────────────────
# 2.  Near duplicate detection — TF-IDF cosine (within title groups)
# ──────────────────────────────────────────────────────────────────────────────

def find_near_duplicates_tfidf(
    df: pd.DataFrame,
    text_col: str = "_recipe_text",
    threshold: float = 0.90,
    min_group_size: int = 2,
    sample_size: int | None = 50_000,
    seed: int = 42,
) -> pd.DataFrame:
    """Detect near-duplicate recipes within same-title groups using TF-IDF.

    Recipes with the same normalised title are compared pairwise.  Pairs
    whose cosine similarity exceeds ``threshold`` are flagged as near-
    duplicates.  Restricting to same-title groups keeps complexity tractable
    on 2.2M records while catching the most common near-duplicate pattern
    (same recipe copied with minor rewording).

    Args:
        df: Recipe DataFrame. Must have 'title' and either a pre-built
            ``text_col`` column or 'ingredients'/'instructions' columns.
        text_col: Column of combined recipe text. Built on the fly if absent.
        threshold: Cosine similarity above which two recipes are near-dupes.
        min_group_size: Minimum title group size to bother computing.
        sample_size: Cap on total recipes analysed (random sample if corpus
                     is larger). None = analyse everything (slow on full 2.2M).
        seed: Random seed for sampling.

    Returns:
        DataFrame with columns: id_a, id_b, title, similarity, source_a, source_b.
    """
    work = df.copy()

    # Build combined text if not already present
    if text_col not in work.columns:
        work[text_col] = work.apply(_recipe_to_text, axis=1)

    if sample_size and len(work) > sample_size:
        work = work.sample(n=sample_size, random_state=seed).reset_index(drop=True)
        logger.info("TF-IDF near-dup: using sample of %d records", len(work))

    work["_title_norm"] = (
        work["title"].fillna("").str.lower().str.strip()
        .str.replace(r"\s+", " ", regex=True)
    )

    near_dup_rows: list[dict[str, Any]] = []

    # A dense NxN cosine matrix is O(N^2) in memory and time. On the full
    # corpus a handful of extremely common titles (e.g. "chicken casserole")
    # can have tens of thousands of members, which would exhaust memory.
    # For such groups we fall back to a sparse, blocked comparison that keeps
    # only pairs above the threshold, so the full corpus can be processed
    # without an out-of-memory crash while still comparing every pair.
    dense_limit = 3_000  # groups up to this size use the fast dense path

    for title_norm, group in work.groupby("_title_norm"):
        n = len(group)
        if n < min_group_size:
            continue

        texts = group[text_col].tolist()
        ids = group["id"].tolist() if "id" in group.columns else group.index.tolist()
        sources = group["source"].tolist() if "source" in group.columns else [""] * len(group)

        try:
            vec = TfidfVectorizer(max_features=1000, sublinear_tf=True)
            X = vec.fit_transform(texts)
        except ValueError:
            continue  # All-empty group

        if n <= dense_limit:
            # Fast dense path for typical group sizes.
            sims = (X @ X.T).toarray()
            for i in range(n):
                for j in range(i + 1, n):
                    sim = float(sims[i, j])
                    if sim >= threshold:
                        near_dup_rows.append(
                            {
                                "id_a": ids[i],
                                "id_b": ids[j],
                                "title": title_norm,
                                "similarity": round(sim, 4),
                                "source_a": sources[i],
                                "source_b": sources[j],
                            }
                        )
        else:
            # Sparse blocked path for very large groups: compute one row-block
            # of the cosine matrix at a time so memory stays bounded.
            logger.info(
                "TF-IDF near-dup: large title group '%s' (%d members) — "
                "using memory-safe blocked comparison",
                title_norm,
                n,
            )
            block = 500
            for start in range(0, n, block):
                end = min(start + block, n)
                sims_block = (X[start:end] @ X.T).toarray()
                for bi, i in enumerate(range(start, end)):
                    for j in range(i + 1, n):
                        sim = float(sims_block[bi, j])
                        if sim >= threshold:
                            near_dup_rows.append(
                                {
                                    "id_a": ids[i],
                                    "id_b": ids[j],
                                    "title": title_norm,
                                    "similarity": round(sim, 4),
                                    "source_a": sources[i],
                                    "source_b": sources[j],
                                }
                            )

    result = pd.DataFrame(near_dup_rows)
    if not result.empty:
        result = result.sort_values("similarity", ascending=False).reset_index(drop=True)

    logger.info(
        "TF-IDF near-duplicates: %d pairs with similarity ≥ %.2f",
        len(result),
        threshold,
    )
    return result


# ──────────────────────────────────────────────────────────────────────────────
# 3.  MinHash / LSH  (corpus-wide, scalable near-duplicate detection)
# ──────────────────────────────────────────────────────────────────────────────

class MinHashLSH:
    """Simple MinHash / band-based LSH for near-duplicate detection.

    Implemented from scratch to avoid the ``datasketch`` dependency.
    Uses a family of universal hash functions over word shingles.

    Args:
        num_perm: Number of permutations (hash functions). Higher = more
                  accurate but slower.  128 is a good default.
        bands: Number of LSH bands.  ``rows_per_band = num_perm // bands``.
               Threshold ≈ (1/bands)**(1/rows_per_band).  With bands=32 and
               num_perm=128 the threshold is ≈ 0.74.
        shingle_size: N-gram size for shingling words.
    """

    _MERSENNE = (1 << 31) - 1  # 2^31 - 1

    def __init__(
        self,
        num_perm: int = 128,
        bands: int = 32,
        shingle_size: int = 3,
    ) -> None:
        if num_perm % bands != 0:
            raise ValueError("num_perm must be divisible by bands.")
        self.num_perm = num_perm
        self.bands = bands
        self.rows = num_perm // bands
        self.shingle_size = shingle_size
        rng = np.random.default_rng(42)
        self._a = rng.integers(1, self._MERSENNE, size=num_perm, dtype=np.int64)
        self._b = rng.integers(0, self._MERSENNE, size=num_perm, dtype=np.int64)

    def _shingles(self, text: str) -> set[int]:
        words = re.findall(r"\w+", text.lower())
        hashed: set[int] = set()
        for i in range(len(words) - self.shingle_size + 1):
            gram = " ".join(words[i : i + self.shingle_size])
            hashed.add(hash(gram) & 0x7FFFFFFF)
        return hashed

    def signature(self, text: str) -> np.ndarray:
        """Compute the MinHash signature for a text string."""
        shingles = self._shingles(text)
        if not shingles:
            return np.zeros(self.num_perm, dtype=np.int64)
        shingles_arr = np.array(list(shingles), dtype=np.int64)
        sig = np.empty(self.num_perm, dtype=np.int64)
        for k in range(self.num_perm):
            hashes = (self._a[k] * shingles_arr + self._b[k]) % self._MERSENNE
            sig[k] = hashes.min()
        return sig

    def build_index(
        self, texts: list[str], ids: list[Any]
    ) -> dict[tuple, list[Any]]:
        """Build an LSH bucket mapping for a corpus.

        Args:
            texts: List of document strings.
            ids: Corresponding document identifiers.

        Returns:
            Dict mapping band-bucket key → list of ids.
        """
        buckets: dict[tuple, list[Any]] = defaultdict(list)
        for doc_id, text in zip(ids, texts):
            sig = self.signature(text)
            for band_idx in range(self.bands):
                start = band_idx * self.rows
                band_hash = tuple(
                    [band_idx] + sig[start : start + self.rows].tolist()
                )
                buckets[band_hash].append(doc_id)
        return buckets

    @staticmethod
    def jaccard_estimate(sig_a: np.ndarray, sig_b: np.ndarray) -> float:
        """Estimate Jaccard similarity from two signatures."""
        return float((sig_a == sig_b).mean())

    def find_candidates(
        self,
        df: pd.DataFrame,
        text_col: str = "_recipe_text",
        min_jaccard: float = 0.5,
        sample_size: int | None = 200_000,
        seed: int = 42,
    ) -> pd.DataFrame:
        """Find candidate near-duplicate pairs across the full corpus.

        Args:
            df: Recipe DataFrame.
            text_col: Column of combined recipe text.
            min_jaccard: Minimum estimated Jaccard to report.
            sample_size: Cap on records analysed.
            seed: Random seed for sampling.

        Returns:
            DataFrame with columns: id_a, id_b, jaccard_estimate,
            source_a, source_b.
        """
        work = df.copy()
        if text_col not in work.columns:
            work[text_col] = work.apply(_recipe_to_text, axis=1)
        if sample_size and len(work) > sample_size:
            work = work.sample(n=sample_size, random_state=seed).reset_index(drop=True)

        ids = work["id"].tolist() if "id" in work.columns else list(range(len(work)))
        texts = work[text_col].tolist()
        sources = work["source"].tolist() if "source" in work.columns else [""] * len(work)
        id_to_source = dict(zip(ids, sources))
        id_to_sig: dict[Any, np.ndarray] = {}

        logger.info("MinHash/LSH: computing %d signatures …", len(texts))
        for doc_id, text in zip(ids, texts):
            id_to_sig[doc_id] = self.signature(text)

        logger.info("MinHash/LSH: building band index …")
        buckets = self.build_index(texts, ids)

        # Collect candidate pairs from shared buckets
        seen: set[tuple] = set()
        candidate_rows: list[dict[str, Any]] = []

        for bucket_ids in buckets.values():
            if len(bucket_ids) < 2:
                continue
            for i in range(len(bucket_ids)):
                for j in range(i + 1, len(bucket_ids)):
                    a, b = bucket_ids[i], bucket_ids[j]
                    pair = (min(a, b), max(a, b))
                    if pair in seen:
                        continue
                    seen.add(pair)
                    jaccard = self.jaccard_estimate(id_to_sig[a], id_to_sig[b])
                    if jaccard >= min_jaccard:
                        candidate_rows.append(
                            {
                                "id_a": a,
                                "id_b": b,
                                "jaccard_estimate": round(jaccard, 4),
                                "source_a": id_to_source.get(a, ""),
                                "source_b": id_to_source.get(b, ""),
                            }
                        )

        result = pd.DataFrame(candidate_rows)
        if not result.empty:
            result = result.sort_values("jaccard_estimate", ascending=False).reset_index(
                drop=True
            )

        logger.info(
            "MinHash/LSH: %d candidate pairs with Jaccard ≥ %.2f",
            len(result),
            min_jaccard,
        )
        return result

    def _band_key_hashes(self, sig: np.ndarray) -> list[int]:
        """Hash each band of a signature to a single 64-bit int.

        Collapsing a band (band_idx + its row values) into one int avoids
        storing tuple keys, which is what makes the streaming index blow up in
        memory on a multi-million-row corpus.
        """
        keys: list[int] = []
        for band_idx in range(self.bands):
            start = band_idx * self.rows
            payload = band_idx.to_bytes(2, "little") + sig[
                start : start + self.rows
            ].tobytes()
            keys.append(
                int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "little")
            )
        return keys

    def find_candidates_streaming(
        self,
        data_iter,
        min_jaccard: float = 0.5,
        text_col: str = "_recipe_text",
        max_bucket_members: int = 200,
        max_candidate_ids: int = 2_000_000,
        tmp_dir: str | None = None,
    ) -> pd.DataFrame:
        """Corpus-wide near-duplicate detection with disk-backed, O(1)-RAM buckets.

        The naive in-RAM bucket index (one entry per distinct band key) grows to
        tens of millions of entries on a 2.2M-row corpus and exhausts an 8 GB
        machine. Instead we stream ``(band_key_hash, doc_id)`` pairs to a
        temporary file, sort it on disk, then scan runs of equal band keys to
        recover colliding groups. Peak RAM is therefore bounded by the OS sort
        buffer, not by the number of band keys.

        Passes:
          1. Stream recipes → write ``band_key_hash \\t doc_id`` lines to disk;
             also remember each id's source (small).
          2. ``sort`` the file on disk; scan adjacent equal keys → candidate pairs.
          3. Re-stream only the candidate ids to recompute their signatures and
             score each unique pair by estimated Jaccard.

        Args:
            data_iter: Callable returning a fresh chunk iterator each call
                (two data passes are needed). E.g. ``lambda: iter_recipenlg(...)``.
            min_jaccard: Minimum estimated Jaccard to report.
            text_col: Unused; kept for API symmetry.
            max_bucket_members: Cap members scored per colliding band group to
                avoid O(n^2) on near-generic recipes.
            max_candidate_ids: Safety cap on candidate signatures held in pass 3.
            tmp_dir: Directory for the temp/sort files (default: system temp).

        Returns:
            DataFrame: id_a, id_b, jaccard_estimate, source_a, source_b.
        """
        import os
        import subprocess
        import tempfile

        workdir = tempfile.mkdtemp(prefix="lsh_", dir=tmp_dir)
        pairs_path = os.path.join(workdir, "band_pairs.tsv")
        sorted_path = os.path.join(workdir, "band_pairs.sorted.tsv")
        id_source: dict[Any, str] = {}
        rows_seen = 0

        # ---- Pass 1: stream (band_key_hash, doc_id) pairs to disk ----
        with open(pairs_path, "w", encoding="utf-8") as out:
            for chunk in data_iter():
                has_id = "id" in chunk.columns
                lines = []
                for _, row in chunk.iterrows():
                    doc_id = row["id"] if has_id else rows_seen
                    sig = self.signature(_recipe_to_text(row))
                    for key in self._band_key_hashes(sig):
                        lines.append(f"{key}\t{doc_id}")
                    id_source[doc_id] = row.get("source", "")
                    rows_seen += 1
                out.write("\n".join(lines) + "\n")
                logger.info("  LSH pass 1: %s recipes bucketed …", f"{rows_seen:,}")

        # ---- Sort on disk (external merge sort; bounded RAM) ----
        logger.info("  LSH: sorting band-key file on disk …")
        env = {**os.environ, "LC_ALL": "C"}
        subprocess.run(
            ["sort", "-S", "512M", "-o", sorted_path, pairs_path],
            check=True,
            env=env,
        )

        # ---- Pass 2: scan equal-key runs → candidate pairs ----
        candidate_ids: set[Any] = set()
        candidate_pairs: set[tuple] = set()

        def _flush_group(members: list[str]) -> None:
            if len(members) < 2:
                return
            members = members[:max_bucket_members]
            for i in range(len(members)):
                for j in range(i + 1, len(members)):
                    a, b = members[i], members[j]
                    pair = (a, b) if a <= b else (b, a)
                    if pair not in candidate_pairs:
                        candidate_pairs.add(pair)
                        candidate_ids.add(a)
                        candidate_ids.add(b)

        current_key = None
        group: list[str] = []
        with open(sorted_path, encoding="utf-8") as fh:
            for line in fh:
                line = line.rstrip("\n")
                if not line:
                    continue
                key, doc_id = line.split("\t", 1)
                if key != current_key:
                    _flush_group(group)
                    group = [doc_id]
                    current_key = key
                else:
                    group.append(doc_id)
                if len(candidate_ids) > max_candidate_ids:
                    logger.warning(
                        "LSH: candidate id cap (%d) reached; results may be partial.",
                        max_candidate_ids,
                    )
                    break
            _flush_group(group)

        # Clean up temp files
        try:
            os.remove(pairs_path)
            os.remove(sorted_path)
            os.rmdir(workdir)
        except OSError:
            pass

        logger.info(
            "LSH: %d candidate pairs across %d candidate recipes",
            len(candidate_pairs),
            len(candidate_ids),
        )
        if not candidate_pairs:
            return pd.DataFrame(
                columns=["id_a", "id_b", "jaccard_estimate", "source_a", "source_b"]
            )

        # ---- Pass 3: recompute signatures only for candidate ids ----
        # Candidate ids are stored as strings (from the TSV); normalise ids to
        # string for matching so the comparison is consistent.
        candidate_ids_str = candidate_ids
        id_to_sig: dict[str, np.ndarray] = {}
        rows_seen = 0
        for chunk in data_iter():
            has_id = "id" in chunk.columns
            for _, row in chunk.iterrows():
                doc_id = str(row["id"] if has_id else rows_seen)
                if doc_id in candidate_ids_str:
                    id_to_sig[doc_id] = self.signature(_recipe_to_text(row))
                rows_seen += 1

        candidate_rows: list[dict[str, Any]] = []
        for a, b in candidate_pairs:
            sig_a = id_to_sig.get(str(a))
            sig_b = id_to_sig.get(str(b))
            if sig_a is None or sig_b is None:
                continue
            jaccard = self.jaccard_estimate(sig_a, sig_b)
            if jaccard >= min_jaccard:
                candidate_rows.append(
                    {
                        "id_a": a,
                        "id_b": b,
                        "jaccard_estimate": round(jaccard, 4),
                        "source_a": id_source.get(a, id_source.get(str(a), "")),
                        "source_b": id_source.get(b, id_source.get(str(b), "")),
                    }
                )

        result = pd.DataFrame(candidate_rows)
        if not result.empty:
            result = result.sort_values(
                "jaccard_estimate", ascending=False
            ).reset_index(drop=True)

        logger.info(
            "MinHash/LSH (streaming): %d pairs with Jaccard ≥ %.2f",
            len(result),
            min_jaccard,
        )
        return result


# ──────────────────────────────────────────────────────────────────────────────
# 4.  Summary helper
# ──────────────────────────────────────────────────────────────────────────────

def duplicate_summary(
    df: pd.DataFrame,
    hash_col: str = "content_hash",
    source_col: str = "source",
) -> dict:
    """Compute a compact duplicate report for a hashed DataFrame.

    Args:
        df: DataFrame with ``hash_col`` already populated.
        source_col: Column holding source labels.

    Returns:
        Dict with exact_duplicate stats and cross_source_overlap stats.
    """
    is_dup, dup_groups = find_exact_duplicates(df, hash_col)
    cross = find_cross_source_duplicates(df, hash_col, source_col)

    total = len(df)
    return {
        "total_recipes": total,
        "exact_duplicate_rows": int(is_dup.sum()),
        "exact_duplicate_pct": round(100 * is_dup.mean(), 4),
        "unique_dup_hash_groups": len(dup_groups),
        "largest_dup_group_size": int(dup_groups["count"].max()) if not dup_groups.empty else 0,
        "cross_source_overlap_hashes": len(cross),
        "cross_source_overlap_rows": int(cross["overlap_count"].sum()) if not cross.empty else 0,
        "unique_recipes_after_dedup": total - int(is_dup.sum())
        + (len(dup_groups) if not dup_groups.empty else 0),
    }
