"""Gold culinary-NER test set: loading and strict span-level scoring (Week 10+).

``annotations/culinary_ner/gold/gold_test_v1.jsonl`` holds 1,000 instruction
sentences from the TEST partition, tagged in BIO2 with the frozen five-label
schema (INGREDIENT, PROCESS, STATE, UTENSIL, CUISINE). It was annotated by an
LLM following ``annotations/culinary_ner/guidelines.md`` (v1.1), blind to the
weak-supervision pre-fill; see ``reports/gold_ner_annotation.md`` for the
provenance and its limits (not human-verified).

Scoring is **strict span matching** (the CoNLL / seqeval convention): a
predicted entity counts as a true positive only if its start, end and label
all equal a gold entity. Reported per label, plus

* **micro** — precision/recall/F1 from counts pooled over the chosen labels;
* **macro** — the unweighted mean of per-label precision, recall and F1 over
  the chosen labels that have at least one gold span.

CUISINE has no silver training spans (the silver labeler ran with
``include_cuisine=False``), so model comparisons trained on silver should use
``labels=SILVER_LABELS`` for the headline micro/macro and report CUISINE
separately.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

DEFAULT_GOLD_PATH = "annotations/culinary_ner/gold/gold_test_v1.jsonl"
ENTITY_LABELS = ("INGREDIENT", "PROCESS", "STATE", "UTENSIL", "CUISINE")
SILVER_LABELS = ("INGREDIENT", "PROCESS", "STATE", "UTENSIL")


# ──────────────────────────────────────────────────────────────────────────────
# BIO2 helpers
# ──────────────────────────────────────────────────────────────────────────────

def bio_to_spans(tags: Sequence[str]) -> list[tuple[str, int, int]]:
    """Convert BIO2 tags to entity spans ``(label, start, end)``, end inclusive.

    Ill-formed sequences (e.g. model output) are decoded the conlleval way: an
    ``I-X`` that does not continue an open ``X`` entity starts a new one.
    """
    spans: list[tuple[str, int, int]] = []
    label: str | None = None
    start = 0
    for i, tag in enumerate(list(tags) + ["O"]):
        if tag == "O" or tag.startswith("B-") or (
            tag.startswith("I-") and tag[2:] != label
        ):
            if label is not None:
                spans.append((label, start, i - 1))
                label = None
            if tag.startswith(("B-", "I-")):
                label, start = tag[2:], i
        elif not tag.startswith("I-"):
            raise ValueError(f"not a BIO tag: {tag!r}")
    return spans


def is_valid_bio2(tags: Sequence[str], labels: Iterable[str] = ENTITY_LABELS) -> bool:
    """True if every tag is O/B-X/I-X with X in ``labels`` and no I-X lacks a
    preceding B-X or I-X of the same label."""
    allowed = set(labels)
    prev = "O"
    for tag in tags:
        if tag != "O":
            prefix, _, lab = tag.partition("-")
            if prefix not in ("B", "I") or lab not in allowed:
                return False
            if prefix == "I" and prev[2:] != lab:
                return False
        prev = tag
    return True


# ──────────────────────────────────────────────────────────────────────────────
# Loading
# ──────────────────────────────────────────────────────────────────────────────

def load_gold_test(path: str | Path = DEFAULT_GOLD_PATH, *, validate: bool = True) -> list[dict]:
    """Load the gold test set (one dict per sentence, ordered by ``gold_id``).

    With ``validate=True`` (default) raises ``ValueError`` if any row has
    ``len(tags) != len(tokens)``, invalid BIO2 or a label outside the schema.
    """
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    rows.sort(key=lambda r: r["gold_id"])
    if validate:
        for r in rows:
            if len(r["tags"]) != len(r["tokens"]):
                raise ValueError(f"gold_id {r['gold_id']}: tags/tokens length mismatch")
            if not is_valid_bio2(r["tags"]):
                raise ValueError(f"gold_id {r['gold_id']}: invalid BIO2 tags")
    return rows


# ──────────────────────────────────────────────────────────────────────────────
# Scoring
# ──────────────────────────────────────────────────────────────────────────────

def _prf(tp: int, fp: int, fn: int) -> dict:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4),
            "tp": tp, "fp": fp, "fn": fn, "support": tp + fn}


def span_prf(
    gold: Sequence[Sequence[str]],
    pred: Sequence[Sequence[str]],
    labels: Sequence[str] = ENTITY_LABELS,
) -> dict:
    """Strict span-level P/R/F1 per label, micro and macro.

    Args:
        gold: gold BIO2 tag sequences.
        pred: predicted BIO2 tag sequences, aligned 1:1 with ``gold`` (same
            sentence order and token count).
        labels: labels to score; spans with other labels are ignored.

    Returns:
        ``{"per_label": {label: {...}}, "micro": {...}, "macro": {...},
        "n_sentences": int}``. Macro averages over labels with gold support.
    """
    if len(gold) != len(pred):
        raise ValueError(f"{len(gold)} gold vs {len(pred)} predicted sequences")
    wanted = set(labels)
    counts = {lab: [0, 0, 0] for lab in labels}   # tp, fp, fn
    for i, (g, p) in enumerate(zip(gold, pred)):
        if len(g) != len(p):
            raise ValueError(f"sentence {i}: {len(g)} gold vs {len(p)} predicted tags")
        g_spans = {s for s in bio_to_spans(g) if s[0] in wanted}
        p_spans = {s for s in bio_to_spans(p) if s[0] in wanted}
        for lab, *_ in g_spans & p_spans:
            counts[lab][0] += 1
        for lab, *_ in p_spans - g_spans:
            counts[lab][1] += 1
        for lab, *_ in g_spans - p_spans:
            counts[lab][2] += 1
    per_label = {lab: _prf(*counts[lab]) for lab in labels}
    micro = _prf(*(sum(c[k] for c in counts.values()) for k in range(3)))
    supported = [lab for lab in labels if per_label[lab]["support"] > 0]
    macro = {
        key: round(sum(per_label[lab][key] for lab in supported) / len(supported), 4)
        if supported else 0.0
        for key in ("precision", "recall", "f1")
    }
    macro["labels"] = supported
    return {"per_label": per_label, "micro": micro, "macro": macro,
            "n_sentences": len(gold)}


def token_accuracy(gold: Sequence[Sequence[str]], pred: Sequence[Sequence[str]]) -> float:
    """Fraction of tokens whose full BIO2 tag matches."""
    n = correct = 0
    for g, p in zip(gold, pred, strict=True):
        if len(g) != len(p):
            raise ValueError("tag sequences differ in length")
        n += len(g)
        correct += sum(1 for a, b in zip(g, p) if a == b)
    return round(correct / n, 4) if n else 0.0


def evaluate_predictions(
    gold_rows: Sequence[Mapping],
    predictions: Mapping[int, Sequence[str]],
    labels: Sequence[str] = ENTITY_LABELS,
) -> dict:
    """Score ``{gold_id: predicted BIO2 tags}`` against loaded gold rows.

    Every gold sentence must have a prediction. Returns :func:`span_prf`
    output plus ``token_accuracy``.
    """
    missing = [r["gold_id"] for r in gold_rows if r["gold_id"] not in predictions]
    if missing:
        raise ValueError(f"{len(missing)} gold sentences have no prediction, e.g. {missing[:5]}")
    gold = [r["tags"] for r in gold_rows]
    pred = [list(predictions[r["gold_id"]]) for r in gold_rows]
    result = span_prf(gold, pred, labels)
    result["token_accuracy"] = token_accuracy(gold, pred)
    return result
