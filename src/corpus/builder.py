"""Culinary corpus construction for FoodoBERT (Week 4).

Converts the cleaned RecipeNLG corpus (``data/processed/recipes_clean.jsonl.gz``,
produced in Week 3) into a language-model pretraining corpus in three variant
representations, each written as one document per line following the Week 2
train/val/test partition.

Variants
--------
- **A — instructions** (``corpus/instructions/``): the cooking procedure text
  only. Focuses BERT on procedural culinary language.

      Heat oil in a pan. Add onions. Saute until golden. Add tomatoes.

- **B — recipe_full** (``corpus/final/``): title, ingredient list, and
  instructions concatenated. Gives BERT explicit ingredient/instruction
  co-occurrence.

      Chicken Curry
      Ingredients: chicken, onion, tomato, garlic, garam masala
      Instructions: Heat oil... Add onions... Saute until golden...

- **C — structured** (``corpus/structured/``): a structured culinary document
  with special tokens exposing recipe structure explicitly.

      [RECIPE] Chicken Curry [INGREDIENT] chicken [INGREDIENT] onion
      [PROCESS] saute [PROCESS] simmer [INSTRUCTIONS] Heat oil in a pan...

Design
------
The whole corpus (2.23M recipes) is streamed line by line from the gzipped
JSONL; memory is bounded by the tokenizer, a small near-duplicate id set, and
fixed-size length histograms — never by the corpus size. For each recipe we
render all three variants, tokenize the primary text with a BERT tokenizer to
gather length statistics, and append the rendered documents to the matching
partition file.

Leakage prevention
------------------
- Partitions come from the Week 2 splits (already stamped on every record as
  ``partition``); train/val/test are written to separate files so no test text
  ever enters a pretraining (train/val) file.
- Cross-split near-duplicate pairs from ``week2_near_duplicates.csv`` are
  resolved so that if two near-identical recipes fall on opposite sides of the
  train/eval boundary, the eval-side member is dropped from the corpus. This
  prevents a near-copy of a validation/test recipe leaking into training.

The special-token vocabulary emitted for variant C ([RECIPE], [INGREDIENT],
[PROCESS], [INSTRUCTIONS]) is returned in the stats so it can be registered
with the tokenizer at pretraining time (Week 5+).
"""

from __future__ import annotations

import csv
import gzip
import json
import logging
import time
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────────────────────────

# Corpus variant identifiers (kept aligned with configs/default.yaml `corpus.variant`).
VARIANT_INSTRUCTIONS = "instructions_only"
VARIANT_RECIPE_FULL = "recipe_full"
VARIANT_STRUCTURED = "structured"
VARIANTS = (VARIANT_INSTRUCTIONS, VARIANT_RECIPE_FULL, VARIANT_STRUCTURED)

# Output sub-directory (under corpus/) for each variant, per the Week 4 spec:
#   corpus/instructions/  corpus/final/  corpus/structured/
VARIANT_DIRS: dict[str, str] = {
    VARIANT_INSTRUCTIONS: "instructions",
    VARIANT_RECIPE_FULL: "final",
    VARIANT_STRUCTURED: "structured",
}

# Special structural tokens for the structured variant. These are added to the
# tokenizer as additional_special_tokens at pretraining time.
TOK_RECIPE = "[RECIPE]"
TOK_INGREDIENT = "[INGREDIENT]"
TOK_PROCESS = "[PROCESS]"
TOK_INSTRUCTIONS = "[INSTRUCTIONS]"
SPECIAL_TOKENS = [TOK_RECIPE, TOK_INGREDIENT, TOK_PROCESS, TOK_INSTRUCTIONS]

# Only these partitions form the pretraining corpus files by default; test is
# held out. All three are still written to disk (in separate files) so the
# split is auditable.
PARTITIONS = ("train", "val", "test")

# Token-length buckets used for the sequence-length analysis (Week 4 §3).
LENGTH_THRESHOLDS = (128, 256, 512)

# Cap on the number of ingredient/process tokens emitted per structured doc, so
# a pathological recipe cannot blow up a single line.
MAX_STRUCT_INGREDIENTS = 60
MAX_STRUCT_PROCESSES = 40

DEFAULT_CLEAN_PATH = "data/processed/recipes_clean.jsonl.gz"
DEFAULT_NEAR_DUP_PATH = "data/processed/week2_near_duplicates.csv"
DEFAULT_CORPUS_DIR = "corpus"


# ──────────────────────────────────────────────────────────────────────────────
# Length statistics accumulator (streaming, bounded memory)
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class LengthStats:
    """Streaming accumulator for token-length statistics of one variant.

    Percentiles are computed exactly from an integer histogram (token counts
    are small integers), so memory is bounded by the max sequence length rather
    than by the number of documents.
    """

    n_docs: int = 0
    total_tokens: int = 0
    total_words: int = 0
    max_tokens: int = 0
    # histogram[length] = number of docs with exactly `length` BERT tokens
    _hist: Counter[int] = field(default_factory=Counter)
    # count of docs whose token length is <= each threshold
    _fit: dict[int, int] = field(default_factory=lambda: {t: 0 for t in LENGTH_THRESHOLDS})

    def add(self, n_tokens: int, n_words: int) -> None:
        self.n_docs += 1
        self.total_tokens += n_tokens
        self.total_words += n_words
        if n_tokens > self.max_tokens:
            self.max_tokens = n_tokens
        self._hist[n_tokens] += 1
        for t in LENGTH_THRESHOLDS:
            if n_tokens <= t:
                self._fit[t] += 1

    def _percentile(self, p: float) -> int:
        """Exact percentile from the integer histogram (nearest-rank)."""
        if self.n_docs == 0:
            return 0
        rank = max(1, int(round(p / 100.0 * self.n_docs)))
        cum = 0
        for length in sorted(self._hist):
            cum += self._hist[length]
            if cum >= rank:
                return length
        return self.max_tokens

    def _median(self) -> float:
        if self.n_docs == 0:
            return 0.0
        mid = self.n_docs // 2
        cum = 0
        lengths = sorted(self._hist)
        if self.n_docs % 2 == 1:
            for length in lengths:
                cum += self._hist[length]
                if cum > mid:
                    return float(length)
        else:
            lo = hi = None
            target_lo, target_hi = mid - 1, mid
            for length in lengths:
                cum += self._hist[length]
                if lo is None and cum > target_lo:
                    lo = length
                if cum > target_hi:
                    hi = length
                    break
            if lo is not None and hi is not None:
                return (lo + hi) / 2.0
        return float(self.max_tokens)

    def summary(self) -> dict:
        """Return a JSON-serialisable statistics summary for this variant."""
        n = max(self.n_docs, 1)
        fit = {
            str(t): {
                "count": self._fit[t],
                "pct": round(100.0 * self._fit[t] / n, 3),
            }
            for t in LENGTH_THRESHOLDS
        }
        overflow_512 = self.n_docs - self._fit[512]
        return {
            "n_docs": self.n_docs,
            "total_words": self.total_words,
            "total_tokens": self.total_tokens,
            "avg_tokens": round(self.total_tokens / n, 2),
            "median_tokens": round(self._median(), 2),
            "p95_tokens": self._percentile(95),
            "p99_tokens": self._percentile(99),
            "max_tokens": self.max_tokens,
            "avg_words": round(self.total_words / n, 2),
            "fit_within": fit,
            "overflow_512": {
                "count": overflow_512,
                "pct": round(100.0 * overflow_512 / n, 3),
            },
        }


# ──────────────────────────────────────────────────────────────────────────────
# Near-duplicate leakage handling
# ──────────────────────────────────────────────────────────────────────────────

def load_near_duplicate_pairs(path: str | Path) -> list[tuple[int, int]]:
    """Load ``(id_a, id_b)`` near-duplicate pairs from the Week 2 CSV.

    Args:
        path: Path to ``week2_near_duplicates.csv`` with columns
            ``id_a, id_b, jaccard_estimate, ...``.

    Returns:
        List of integer id pairs. Missing or malformed rows are skipped.
    """
    path = Path(path)
    pairs: list[tuple[int, int]] = []
    if not path.exists():
        logger.warning("Near-duplicate file not found at %s; skipping dedup.", path)
        return pairs
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            try:
                a = int(row["id_a"])
                b = int(row["id_b"])
            except (KeyError, TypeError, ValueError):
                continue
            pairs.append((a, b))
    logger.info("Loaded %s near-duplicate pairs from %s", f"{len(pairs):,}", path)
    return pairs


def compute_cross_split_drops(
    pairs: Iterable[tuple[int, int]],
    id_partition: dict[int, str],
) -> tuple[set[int], dict]:
    """Decide which recipe ids to drop so near-dups don't leak across splits.

    For every near-duplicate pair whose two members fall in *different*
    partitions, we drop the member on the higher-priority-to-protect side.
    Priority (never dropped): test > val > train. So a train/test pair drops
    the train member, a train/val pair drops the train member, a val/test pair
    drops the val member. Pairs within the same partition are left untouched
    (in-split near-dups are acceptable and were already limited by Week 2
    exact-dedup at split time).

    Args:
        pairs: Iterable of ``(id_a, id_b)``.
        id_partition: Mapping recipe id -> partition label.

    Returns:
        A tuple ``(drop_ids, stats)`` where ``drop_ids`` is the set of ids to
        exclude from all corpus files and ``stats`` summarises the decisions.
    """
    # Higher rank = more protected (never dropped in favour of a lower rank).
    rank = {"train": 0, "val": 1, "test": 2}
    drop_ids: set[int] = set()
    n_pairs = 0
    n_cross = 0
    n_same = 0
    n_unknown = 0
    cross_kinds: Counter[str] = Counter()

    for a, b in pairs:
        n_pairs += 1
        pa = id_partition.get(a)
        pb = id_partition.get(b)
        if pa is None or pb is None:
            n_unknown += 1
            continue
        if pa == pb:
            n_same += 1
            continue
        n_cross += 1
        kind = "/".join(sorted((pa, pb)))
        cross_kinds[kind] += 1
        # Drop the member in the lower-ranked (less protected) partition.
        if rank[pa] < rank[pb]:
            drop_ids.add(a)
        else:
            drop_ids.add(b)

    stats = {
        "n_pairs": n_pairs,
        "n_cross_split_pairs": n_cross,
        "n_same_split_pairs": n_same,
        "n_pairs_with_unknown_id": n_unknown,
        "n_ids_dropped": len(drop_ids),
        "cross_split_pair_kinds": dict(cross_kinds),
    }
    logger.info(
        "Near-dup dedup: %s cross-split pairs -> dropping %s recipes to prevent leakage.",
        f"{n_cross:,}", f"{len(drop_ids):,}",
    )
    return drop_ids, stats


def build_id_partition_map(
    clean_path: str | Path,
    nrows: int | None = None,
) -> dict[int, str]:
    """Stream the cleaned corpus once to map every recipe id -> partition.

    This is used only to classify near-duplicate ids. It stores one small
    entry per recipe (an int and a short string), which is affordable even for
    the full corpus; the heavy recipe text is never retained.
    """
    id_partition: dict[int, str] = {}
    for i, rec in enumerate(iter_clean_recipes(clean_path)):
        if nrows is not None and i >= nrows:
            break
        rid = rec.get("id")
        part = rec.get("partition")
        if rid is not None and part is not None:
            id_partition[int(rid)] = str(part)
    return id_partition


# ──────────────────────────────────────────────────────────────────────────────
# Record streaming + document rendering
# ──────────────────────────────────────────────────────────────────────────────

def iter_clean_recipes(path: str | Path) -> Iterator[dict]:
    """Yield recipe records from the gzipped (or plain) JSONL clean corpus.

    Args:
        path: Path to ``recipes_clean.jsonl.gz`` (or ``.jsonl`` if uncompressed).
    """
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def _as_str(value) -> str:
    """Coerce a possibly non-string field to a clean string.

    The cleaned corpus is generally well-typed, but a few records carry a
    missing/NaN title or a numeric token that pandas serialised as a float.
    Anything that isn't a usable string (``None``, NaN, empty) becomes ``""``.
    """
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, float):
        # Drop NaN (NaN != NaN); otherwise render the number plainly.
        if value != value:
            return ""
        return repr(value)
    return str(value)


def _clean_ws(text) -> str:
    """Collapse internal whitespace and strip; keep it one line."""
    return " ".join(_as_str(text).split())


def render_instructions(rec: dict) -> str:
    """Corpus A — instructions only (one space-joined line)."""
    steps = rec.get("instructions") or []
    return _clean_ws(" ".join(_as_str(s) for s in steps if s is not None and s == s))


def _ingredient_names(rec: dict) -> list[str]:
    """Ordered, de-duplicated ingredient names for a recipe.

    Prefers the parsed ``name`` field (dropping the ``UNKNOWN`` sentinel); if
    the recipe has no usable parsed names, falls back to the NER gazetteer
    terms. Order is preserved and duplicates removed.
    """
    seen: set[str] = set()
    names: list[str] = []
    for ing in rec.get("ingredients_parsed") or []:
        name = _clean_ws((ing or {}).get("name"))
        if not name or name == "UNKNOWN":
            continue
        key = name.lower()
        if key in seen:
            continue
        seen.add(key)
        names.append(name)
    if not names:
        for term in rec.get("ner") or []:
            term = _clean_ws(term)
            if not term:
                continue
            key = term.lower()
            if key in seen:
                continue
            seen.add(key)
            names.append(term)
    return names


def render_recipe_full(rec: dict) -> str:
    """Corpus B — title + ingredients + instructions."""
    parts: list[str] = []
    title = _clean_ws(rec.get("title") or "")
    if title:
        parts.append(title)
    names = _ingredient_names(rec)
    if names:
        parts.append("Ingredients: " + ", ".join(names))
    instr = render_instructions(rec)
    if instr:
        parts.append("Instructions: " + instr)
    return _clean_ws(" ".join(parts))


def render_structured(rec: dict) -> str:
    """Corpus C — structured culinary document with special tokens."""
    parts: list[str] = [TOK_RECIPE]
    title = _clean_ws(rec.get("title") or "")
    if title:
        parts.append(title)

    for name in _ingredient_names(rec)[:MAX_STRUCT_INGREDIENTS]:
        parts.append(TOK_INGREDIENT)
        parts.append(name)

    # Processes: canonical cooking actions extracted in Week 3, de-duplicated
    # while preserving first-seen order.
    seen_proc: set[str] = set()
    n_proc = 0
    for action in (rec.get("instruction_meta") or {}).get("actions") or []:
        action = _clean_ws(action)
        if not action:
            continue
        key = action.lower()
        if key in seen_proc:
            continue
        seen_proc.add(key)
        parts.append(TOK_PROCESS)
        parts.append(action)
        n_proc += 1
        if n_proc >= MAX_STRUCT_PROCESSES:
            break

    instr = render_instructions(rec)
    parts.append(TOK_INSTRUCTIONS)
    if instr:
        parts.append(instr)

    return _clean_ws(" ".join(parts))


RENDERERS = {
    VARIANT_INSTRUCTIONS: render_instructions,
    VARIANT_RECIPE_FULL: render_recipe_full,
    VARIANT_STRUCTURED: render_structured,
}


def _word_count(text: str) -> int:
    return len(text.split())


# ──────────────────────────────────────────────────────────────────────────────
# Tokenizer helper
# ──────────────────────────────────────────────────────────────────────────────

def load_bert_tokenizer(model_name: str = "bert-base-uncased"):
    """Load a fast BERT tokenizer, registering the structured special tokens.

    The four structural tokens are added as ``additional_special_tokens`` so
    that token-length statistics for the structured variant reflect the true
    pretraining tokenization (each marker becomes a single token instead of
    being split into word-pieces).
    """
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.add_special_tokens({"additional_special_tokens": SPECIAL_TOKENS})
    return tokenizer


def _count_tokens(tokenizer, text: str) -> int:
    """Number of BERT tokens for ``text`` including [CLS]/[SEP]."""
    if not text:
        # Empty doc still gets [CLS] [SEP].
        return 2
    return len(tokenizer.encode(text, add_special_tokens=True, truncation=False))


# ──────────────────────────────────────────────────────────────────────────────
# Main build routine
# ──────────────────────────────────────────────────────────────────────────────

def build_corpus(
    clean_path: str | Path = DEFAULT_CLEAN_PATH,
    corpus_dir: str | Path = DEFAULT_CORPUS_DIR,
    near_dup_path: str | Path | None = DEFAULT_NEAR_DUP_PATH,
    variants: Iterable[str] = VARIANTS,
    write_partitions: Iterable[str] = ("train", "val"),
    tokenizer_name: str = "bert-base-uncased",
    tokenize_sample: int | None = 200_000,
    nrows: int | None = None,
    seed: int = 42,
    log_every: int = 100_000,
) -> dict:
    """Build all corpus variants over the cleaned RecipeNLG corpus.

    Streams ``recipes_clean.jsonl.gz`` once (after a lightweight pre-pass to map
    ids to partitions for near-dup handling), renders each recipe into every
    requested variant, tokenizes a sample with the BERT tokenizer for
    sequence-length analysis, and writes one document per line into
    ``corpus/<variant_dir>/<partition>.txt`` for the requested partitions.

    Args:
        clean_path: Path to the Week 3 cleaned JSONL(.gz).
        corpus_dir: Root output directory (``corpus/``).
        near_dup_path: Path to ``week2_near_duplicates.csv``. ``None`` disables
            near-duplicate leakage handling.
        variants: Which variants to build (subset of :data:`VARIANTS`).
        write_partitions: Which partitions to write to disk. Test is excluded
            by default so no held-out text enters the pretraining corpus.
        tokenizer_name: HF tokenizer id for length analysis.
        tokenize_sample: Cap on how many *train* documents to tokenize per
            variant for length stats (``None`` = tokenize every document; the
            full-corpus tokenization is expensive). Sampling is deterministic
            (every k-th train doc) so the estimate is unbiased and reproducible.
        nrows: Optional cap on recipes processed (for quick tests).
        seed: Reproducibility seed (recorded in stats).
        log_every: Progress logging cadence in recipes.

    Returns:
        A JSON-serialisable stats dict covering every variant, the
        sequence-length analysis, the leakage/dedup summary, and output paths.
    """
    clean_path = Path(clean_path)
    corpus_dir = Path(corpus_dir)
    variants = [v for v in variants if v in VARIANTS]
    write_partitions = tuple(write_partitions)
    if not variants:
        raise ValueError(f"No valid variants requested; choose from {VARIANTS}.")

    start = time.time()

    # ── Pass 0: id -> partition map ──
    # Always run: it gives the exact per-partition counts (so the tokenize
    # sampling stride is exact) and, when near-dup handling is enabled,
    # classifies every near-duplicate id by partition. It stores only an int
    # id and a short partition string per recipe, never the heavy text.
    logger.info("Pass 0/2: mapping recipe ids to partitions …")
    id_partition = build_id_partition_map(clean_path, nrows=nrows)
    pass0_partition_counts = Counter(id_partition.values())
    n_train_total = pass0_partition_counts.get("train", 0)

    drop_ids: set[int] = set()
    dedup_stats: dict = {"enabled": False}
    if near_dup_path is not None:
        pairs = load_near_duplicate_pairs(near_dup_path)
        drop_ids, dedup_stats = compute_cross_split_drops(pairs, id_partition)
        dedup_stats["enabled"] = True
    del id_partition  # free before the heavy pass

    # Exact stride for deterministic tokenize sampling of the train side.
    if tokenize_sample is None or n_train_total == 0:
        tok_stride = 1
    else:
        tok_stride = max(1, n_train_total // tokenize_sample)

    # ── Prepare tokenizer + output files ──
    logger.info("Loading tokenizer %s …", tokenizer_name)
    tokenizer = load_bert_tokenizer(tokenizer_name)

    # Open one output file handle per (variant, partition) we intend to write.
    handles: dict[tuple[str, str], object] = {}
    out_paths: dict[str, dict[str, str]] = {v: {} for v in variants}
    for v in variants:
        vdir = corpus_dir / VARIANT_DIRS[v]
        vdir.mkdir(parents=True, exist_ok=True)
        for part in write_partitions:
            p = vdir / f"{part}.txt"
            handles[(v, part)] = open(p, "w", encoding="utf-8")
            out_paths[v][part] = str(p)

    # Per-variant, per-partition doc counters + train-side length accumulators.
    doc_counts: dict[str, Counter[str]] = {v: Counter() for v in variants}
    length_stats: dict[str, LengthStats] = {v: LengthStats() for v in variants}
    word_vocab: dict[str, set[str]] = {v: set() for v in variants}
    # True corpus word totals over *every* train document (not just the
    # tokenized sample), so "total words" is an exact full-corpus figure.
    total_words_train: dict[str, int] = {v: 0 for v in variants}

    n_seen = 0
    n_dropped = 0
    n_skipped_empty = 0
    partition_seen: Counter[str] = Counter()
    # Deterministic tokenize sampling: tokenize every `stride`-th train doc.
    tok_seen_train = 0

    logger.info("Pass 1/2: rendering + writing corpus documents …")
    try:
        for rec in iter_clean_recipes(clean_path):
            if nrows is not None and n_seen >= nrows:
                break
            n_seen += 1

            rid = rec.get("id")
            partition = rec.get("partition") or "train"
            partition_seen[partition] += 1

            if rid is not None and int(rid) in drop_ids:
                n_dropped += 1
                continue

            # Decide whether to tokenize this record for length stats.
            do_tokenize = False
            if partition == "train":
                tok_seen_train += 1
                do_tokenize = (tok_seen_train % tok_stride) == 0

            for v in variants:
                text = RENDERERS[v](rec)
                if not text:
                    n_skipped_empty += 1
                    continue

                # Write to disk only for requested partitions.
                h = handles.get((v, partition))
                if h is not None:
                    h.write(text)
                    h.write("\n")
                    doc_counts[v][partition] += 1

                # Vocabulary + word totals gathered on every train document;
                # token-length stats on the (optionally sampled) train subset.
                if partition == "train":
                    words = text.split()
                    word_vocab[v].update(words)
                    total_words_train[v] += len(words)
                    if do_tokenize:
                        n_tokens = _count_tokens(tokenizer, text)
                        length_stats[v].add(n_tokens, len(words))

            if n_seen % log_every == 0:
                logger.info(
                    "  processed %s recipes (dropped %s, wrote train/val docs) …",
                    f"{n_seen:,}", f"{n_dropped:,}",
                )
    finally:
        for h in handles.values():
            h.close()

    elapsed = time.time() - start

    # ── Assemble stats ──
    fully_tokenized = tokenize_sample is None
    per_variant: dict[str, dict] = {}
    for v in variants:
        summary = length_stats[v].summary()
        n_train_docs = doc_counts[v].get("train", 0)
        n_tokenized = length_stats[v].n_docs

        # Total words is an exact full-corpus figure (every train doc counted).
        total_words = total_words_train[v]

        # Total tokens: exact when every train doc was tokenized; otherwise the
        # accumulator holds the sample total, and we also expose an unbiased
        # scaled estimate for the full train split so the number is comparable.
        sample_tokens = summary["total_tokens"]
        if fully_tokenized:
            total_tokens_full: int | None = sample_tokens
            total_tokens_estimated = False
        elif n_tokenized > 0:
            total_tokens_full = int(round(sample_tokens * n_train_docs / n_tokenized))
            total_tokens_estimated = True
        else:
            total_tokens_full = None
            total_tokens_estimated = True

        # Overwrite the sample-scoped word total with the true corpus total and
        # record the corpus-wide token total alongside the sample total.
        summary["total_words"] = total_words
        summary["total_tokens_sample"] = sample_tokens
        summary["total_tokens"] = total_tokens_full
        summary["total_tokens_is_estimate"] = total_tokens_estimated

        per_variant[v] = {
            "variant": v,
            "output_dir": str(corpus_dir / VARIANT_DIRS[v]),
            "documents_written": dict(doc_counts[v]),
            "documents_written_total": int(sum(doc_counts[v].values())),
            "word_vocab_size": len(word_vocab[v]),
            "total_words_train": total_words,
            "n_train_docs": n_train_docs,
            "n_docs_tokenized": n_tokenized,
            "length_stats_on": "train (all documents)"
            if fully_tokenized
            else f"train ({n_tokenized:,}-doc deterministic sample)",
            "length_stats": summary,
        }

    rps = round(n_seen / elapsed, 1) if elapsed > 0 else None
    stats = {
        "seed": seed,
        "clean_path": str(clean_path),
        "corpus_dir": str(corpus_dir),
        "tokenizer": tokenizer_name,
        "special_tokens": SPECIAL_TOKENS,
        "n_recipes_seen": n_seen,
        "n_recipes_dropped_dedup": n_dropped,
        "n_empty_docs_skipped": n_skipped_empty,
        "partition_seen_counts": dict(partition_seen),
        "partition_total_counts": dict(pass0_partition_counts),
        "write_partitions": list(write_partitions),
        "tokenize_sample_cap": tokenize_sample,
        "tokenize_stride": tok_stride,
        "n_docs_tokenized_per_variant": {
            v: length_stats[v].n_docs for v in variants
        },
        "dedup": dedup_stats,
        "variants": per_variant,
        "output_paths": out_paths,
        "elapsed_seconds": round(elapsed, 1),
        "recipes_per_second": rps,
        "length_thresholds": list(LENGTH_THRESHOLDS),
    }

    logger.info(
        "Corpus build complete: %s recipes, %s dropped for leakage, %.1fs (%.0f rec/s).",
        f"{n_seen:,}", f"{n_dropped:,}", elapsed, rps or 0,
    )
    return stats
