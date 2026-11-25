"""Weak cuisine labeling for RecipeNLG (Week 6).

RecipeNLG has **no cuisine labels**. We derive *weak* ones from ingredient and
title signatures (the Week-5 ``_CUISINE_SIGNALS`` lexicon): a recipe containing
"garam masala"/"turmeric"/"paneer" leans Indian; "soy sauce"/"hoisin"/"wok"
leans Chinese; and so on.

These are **weak labels, never ground truth**. Every record is stamped
``"weakly_labeled": true``, a confidence (number of distinct signals matched),
and the runner reports a noise-rate placeholder to be filled from a verified
sample. Recipes with no signal, or a tie, are left ``None`` (unlabeled) rather
than guessed.
"""

from __future__ import annotations

import logging
import re
from collections import Counter

from src.data.vocabulary import _CUISINE_SIGNALS

logger = logging.getLogger("week6.cuisine")

CUISINES = sorted(_CUISINE_SIGNALS.keys())

# Precompile a word-boundary matcher per cuisine signal.
_SIGNAL_PATTERNS: dict[str, list[tuple[str, re.Pattern]]] = {
    cuisine: [
        (sig, re.compile(rf"(?<![A-Za-z]){re.escape(sig)}(?![A-Za-z])", re.IGNORECASE))
        for sig in signals
    ]
    for cuisine, signals in _CUISINE_SIGNALS.items()
}


def _recipe_text(recipe: dict) -> str:
    """Concatenate the signals-bearing text: title + ingredient names."""
    parts: list[str] = []
    title = recipe.get("title")
    if isinstance(title, str):
        parts.append(title)
    for p in recipe.get("ingredients_parsed") or []:
        name = p.get("name")
        if isinstance(name, str) and name != "UNKNOWN":
            parts.append(name)
    # Fall back to the NER gazetteer if parsed names are sparse.
    for t in recipe.get("ner") or []:
        if isinstance(t, str):
            parts.append(t)
    return " ".join(parts).lower()


def weak_cuisine_label(recipe: dict) -> dict:
    """Assign a weak cuisine label to one recipe.

    Returns a dict:
        {recipe_id, cuisine (str|None), confidence (int, #distinct signals),
         scores (per-cuisine signal counts), matched_signals (list),
         weakly_labeled: True}

    ``cuisine`` is ``None`` when no signal matched or the top two cuisines tie
    (ambiguous — we do not guess).
    """
    text = _recipe_text(recipe)
    scores: Counter[str] = Counter()
    matched: dict[str, list[str]] = {}
    for cuisine, patterns in _SIGNAL_PATTERNS.items():
        hits = [sig for sig, pat in patterns if pat.search(text)]
        if hits:
            scores[cuisine] = len(hits)
            matched[cuisine] = hits

    label = None
    confidence = 0
    if scores:
        ranked = scores.most_common()
        top_cuisine, top_score = ranked[0]
        # Require a clear winner (no tie for first place).
        if len(ranked) == 1 or ranked[0][1] > ranked[1][1]:
            label = top_cuisine
            confidence = top_score

    return {
        "recipe_id": recipe.get("id"),
        "cuisine": label,
        "confidence": confidence,
        "scores": dict(scores),
        "matched_signals": matched.get(label, []) if label else [],
        "weakly_labeled": True,
    }


def summarize_cuisine_labels(labels: list[dict]) -> dict:
    """Aggregate a list of weak cuisine labels for the report."""
    dist: Counter[str] = Counter()
    n_labeled = 0
    for lab in labels:
        if lab["cuisine"]:
            dist[lab["cuisine"]] += 1
            n_labeled += 1
    n_total = len(labels)
    return {
        "n_recipes": n_total,
        "n_labeled": n_labeled,
        "pct_labeled": round(100 * n_labeled / max(n_total, 1), 2),
        "n_unlabeled": n_total - n_labeled,
        "distribution": dict(dist.most_common()),
        "note": "WEAK LABELS — derived from ingredient/title signatures, not ground truth.",
    }
