"""Streaming silver-set generator for culinary NER (Week 6).

Runs the Week-6 labeling functions over instruction sentences from the cleaned
corpus and writes a weakly-labeled (silver) dataset in BIO2 token form.

Scale design (2.23M recipes ≈ 19.3M instruction sentences)
----------------------------------------------------------
Writing per-token BIO2 for all 19.3M sentences would be ~5-10 GB and slow to
train on. By default we therefore emit a **large but bounded, reproducible
sample** — ``silver_size`` sentences drawn from the **train** partition only
(so the held-out val/test splits never leak into the silver training data).
A ``full=True`` mode labels every train sentence.

Sampling is a deterministic reservoir over the stream (seeded), so the sample
is uniform across the corpus without loading it into memory. Output is written
as gzipped JSONL shards; each line is one sentence:

    {"recipe_id", "source", "sent_idx", "text", "tokens", "tags",
     "n_spans", "labels"}

Memory stays bounded: one recipe at a time plus the reservoir of at most
``silver_size`` lightweight sentence records.
"""

from __future__ import annotations

import gzip
import json
import logging
import random
from collections import Counter
from pathlib import Path

from src.corpus.builder import iter_clean_recipes
from src.extraction.labeling import ENTITY_LABELS, label_sentence

logger = logging.getLogger("week6.silver")

DEFAULT_CLEAN_PATH = "data/processed/recipes_clean.jsonl.gz"
DEFAULT_SILVER_DIR = "annotations/culinary_ner/silver"
SHARD_SIZE = 100_000          # sentences per output shard


def _iter_labeled_sentences(
    clean_path, *, partitions, nlp, include_cuisine, max_recipes=None,
):
    """Yield labeled sentence records streaming over the clean corpus.

    Only recipes whose ``partition`` is in ``partitions`` contribute.
    """
    n_recipes = 0
    for rec in iter_clean_recipes(clean_path):
        if partitions is not None and rec.get("partition") not in partitions:
            continue
        n_recipes += 1
        if max_recipes is not None and n_recipes > max_recipes:
            break
        ner_terms = rec.get("ner") or []
        rid = rec.get("id")
        source = rec.get("source")
        for sent_idx, sent in enumerate(rec.get("instructions") or []):
            if not isinstance(sent, str) or not sent.strip():
                continue
            labeled = label_sentence(
                sent, ner_terms, nlp=nlp, include_cuisine=include_cuisine
            )
            if not labeled["tokens"]:
                continue
            labels = sorted({t[2:] for t in labeled["tags"] if t != "O"})
            yield {
                "recipe_id": rid,
                "source": source,
                "sent_idx": sent_idx,
                "text": labeled["text"],
                "tokens": labeled["tokens"],
                "tags": labeled["tags"],
                "n_spans": len(labeled["spans"]),
                "labels": labels,
            }


def generate_silver(
    *,
    clean_path: str | Path = DEFAULT_CLEAN_PATH,
    out_dir: str | Path = DEFAULT_SILVER_DIR,
    silver_size: int = 1_000_000,
    full: bool = False,
    partitions=("train",),
    include_cuisine: bool = False,
    use_spacy: bool = False,
    seed: int = 42,
    max_recipes: int | None = None,
) -> dict:
    """Generate the silver-labeled NER dataset.

    Args:
        clean_path: cleaned corpus (``recipes_clean.jsonl.gz``).
        out_dir: output dir for gzipped JSONL shards.
        silver_size: number of sentences to keep (ignored if ``full``).
        full: label every sentence in ``partitions`` (no sampling).
        partitions: which split(s) to draw from (default train only — keeps
            val/test out of the silver training data).
        include_cuisine: include the low-priority CUISINE labeling function.
        use_spacy: use the spaCy PROCESS backend (requires spaCy + a model).
        seed: RNG seed for reproducible reservoir sampling.
        max_recipes: optional cap on recipes scanned (for smoke tests).

    Returns:
        A stats dict (sentence counts, span counts by label, LF coverage,
        output shard paths).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Clear any previous shards so re-runs are clean.
    for old in out_dir.glob("silver_*.jsonl.gz"):
        old.unlink()

    nlp = None
    if use_spacy:
        try:
            import spacy
            nlp = spacy.load("en_core_web_sm", disable=["ner", "lemmatizer"])
            # keep the parser+tagger for POS; re-enable lemmatizer lightly
            nlp = spacy.load("en_core_web_sm")
            logger.info("Using spaCy PROCESS backend (en_core_web_sm).")
        except Exception as exc:  # noqa: BLE001
            logger.warning("spaCy unavailable (%s); falling back to rules.", exc)
            nlp = None

    rng = random.Random(seed)
    sentences = _iter_labeled_sentences(
        clean_path, partitions=partitions, nlp=nlp,
        include_cuisine=include_cuisine, max_recipes=max_recipes,
    )

    # Collect the target set (full = everything; else reservoir sample).
    kept: list[dict] = []
    n_seen = 0
    if full:
        for rec in sentences:
            kept.append(rec)
            n_seen += 1
            if len(kept) % 500_000 == 0:
                logger.info("  labeled %d sentences ...", len(kept))
    else:
        for rec in sentences:
            n_seen += 1
            if len(kept) < silver_size:
                kept.append(rec)
            else:
                j = rng.randint(0, n_seen - 1)
                if j < silver_size:
                    kept[j] = rec
            if n_seen % 1_000_000 == 0:
                logger.info("  scanned %d sentences (reservoir=%d) ...",
                            n_seen, len(kept))

    # Deterministic order for shard writing (by recipe then sentence).
    kept.sort(key=lambda r: (r["recipe_id"] if r["recipe_id"] is not None else -1,
                             r["sent_idx"]))

    # Write shards + accumulate stats.
    label_span_counts: Counter[str] = Counter()
    label_token_counts: Counter[str] = Counter()
    sentences_with_label: Counter[str] = Counter()
    n_tokens = 0
    n_sentences_with_any = 0
    shard_paths: list[str] = []

    shard_idx = 0
    fh = None
    for i, rec in enumerate(kept):
        if i % SHARD_SIZE == 0:
            if fh is not None:
                fh.close()
            shard_path = out_dir / f"silver_{shard_idx:04d}.jsonl.gz"
            shard_paths.append(str(shard_path))
            fh = gzip.open(shard_path, "wt", encoding="utf-8")
            shard_idx += 1
        fh.write(json.dumps(rec, ensure_ascii=False))
        fh.write("\n")

        n_tokens += len(rec["tokens"])
        present = set()
        for tag in rec["tags"]:
            if tag == "O":
                continue
            lab = tag[2:]
            label_token_counts[lab] += 1
            if tag.startswith("B-"):
                label_span_counts[lab] += 1
            present.add(lab)
        for lab in present:
            sentences_with_label[lab] += 1
        if present:
            n_sentences_with_any += 1
    if fh is not None:
        fh.close()

    n_kept = len(kept)
    stats = {
        "mode": "full" if full else "sampled",
        "silver_size_requested": None if full else silver_size,
        "partitions": list(partitions) if partitions else None,
        "n_sentences_scanned": n_seen,
        "n_sentences_written": n_kept,
        "n_tokens": n_tokens,
        "n_sentences_with_any_entity": n_sentences_with_any,
        "pct_sentences_with_entity": round(
            100 * n_sentences_with_any / max(n_kept, 1), 2
        ),
        "span_counts_by_label": {lab: label_span_counts.get(lab, 0) for lab in ENTITY_LABELS},
        "token_counts_by_label": {lab: label_token_counts.get(lab, 0) for lab in ENTITY_LABELS},
        "sentences_with_label": {lab: sentences_with_label.get(lab, 0) for lab in ENTITY_LABELS},
        "total_spans": sum(label_span_counts.values()),
        "n_shards": len(shard_paths),
        "shards": shard_paths,
        "include_cuisine": include_cuisine,
        "use_spacy": nlp is not None,
        "seed": seed,
    }
    logger.info(
        "Silver set: %d sentences, %d spans (%s). Shards: %d",
        n_kept, stats["total_spans"], stats["span_counts_by_label"], len(shard_paths),
    )
    return stats


# ──────────────────────────────────────────────────────────────────────────────
# Per-labeling-function dev evaluation (plan task 4: "report per-LF precision
# on a 200-recipe dev sample")
# ──────────────────────────────────────────────────────────────────────────────

def evaluate_labeling_functions(
    *,
    clean_path: str | Path = DEFAULT_CLEAN_PATH,
    dev_recipes: int = 200,
    partitions=("val",),
    seed: int = 42,
    spotcheck_out: str | Path | None = None,
) -> dict:
    """Estimate per-LF coverage and a precision proxy on a dev sample.

    Precision proxies (no gold labels needed):
      * INGREDIENT (``lf_ingredient_distant``) — proxy precision = fraction of
        emitted spans whose text matches one of the recipe's NER gazetteer
        terms. Since distant supervision *comes from* the NER column, this is
        high by construction and chiefly catches tokenization/boundary errors.
      * PROCESS / STATE / UTENSIL — these are closed-vocabulary gazetteers, so
        a span is "lexically correct" by definition; the real error mode is
        word-sense (e.g. "oil" the ingredient tagged as nothing, or a verb used
        as a noun). We report coverage and export a spot-check sample so the
        human dev-check can estimate true precision on 200 recipes.

    Args:
        clean_path: cleaned corpus.
        dev_recipes: number of dev recipes to sample.
        partitions: which split to draw the dev sample from (val by default).
        seed: RNG seed.
        spotcheck_out: optional CSV path to write a per-LF spot-check sample.

    Returns:
        A dict with per-LF coverage, span counts, and the INGREDIENT precision
        proxy, plus a note that PROCESS/STATE/UTENSIL precision needs the
        human spot check.
    """
    from src.extraction.labeling import (
        apply_labeling_functions,
        normalize_ner_term,
    )

    rng = random.Random(seed)
    reservoir: list[dict] = []
    n_seen = 0
    for rec in iter_clean_recipes(clean_path):
        if partitions is not None and rec.get("partition") not in partitions:
            continue
        n_seen += 1
        if len(reservoir) < dev_recipes:
            reservoir.append(rec)
        else:
            j = rng.randint(0, n_seen - 1)
            if j < dev_recipes:
                reservoir[j] = rec

    lf_span_counts: Counter[str] = Counter()
    lf_label_counts: Counter[str] = Counter()
    ingredient_spans = 0
    ingredient_grounded = 0
    spotcheck_rows: list[dict] = []

    for rec in reservoir:
        ner_terms = rec.get("ner") or []
        ner_norm = {normalize_ner_term(t) for t in ner_terms if isinstance(t, str)}
        for sent in rec.get("instructions") or []:
            if not isinstance(sent, str) or not sent.strip():
                continue
            spans = apply_labeling_functions(sent, ner_terms)
            for sp in spans:
                lf_span_counts[sp.lf] += 1
                lf_label_counts[sp.label] += 1
                if sp.lf == "lf_ingredient_distant":
                    ingredient_spans += 1
                    if normalize_ner_term(sp.text) in ner_norm or any(
                        normalize_ner_term(sp.text) in t or t in normalize_ner_term(sp.text)
                        for t in ner_norm
                    ):
                        ingredient_grounded += 1
                if len(spotcheck_rows) < 400:
                    spotcheck_rows.append({
                        "recipe_id": rec.get("id"),
                        "label": sp.label,
                        "lf": sp.lf,
                        "span_text": sp.text,
                        "sentence": sent,
                        "correct_yes_no": "",   # human fills during dev check
                    })

    if spotcheck_out and spotcheck_rows:
        import csv as _csv
        spotcheck_out = Path(spotcheck_out)
        spotcheck_out.parent.mkdir(parents=True, exist_ok=True)
        with open(spotcheck_out, "w", newline="", encoding="utf-8") as fh:
            w = _csv.DictWriter(fh, fieldnames=list(spotcheck_rows[0].keys()))
            w.writeheader()
            w.writerows(spotcheck_rows)

    return {
        "dev_recipes": len(reservoir),
        "partitions": list(partitions) if partitions else None,
        "lf_span_counts": dict(lf_span_counts),
        "label_counts": dict(lf_label_counts),
        "ingredient_precision_proxy": round(
            ingredient_grounded / max(ingredient_spans, 1), 4
        ),
        "ingredient_spans_checked": ingredient_spans,
        "spotcheck_csv": str(spotcheck_out) if spotcheck_out else None,
        "note": (
            "INGREDIENT precision is a proxy vs the NER gazetteer. "
            "PROCESS/STATE/UTENSIL are closed-vocabulary matches; estimate "
            "their true precision from the exported spot-check sample."
        ),
    }
