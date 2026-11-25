"""Pure helpers for the Week-9 order-aware FoodoBERT (no torch).

* ingredient shuffling that yields a fresh permutation per call, and a second
  "differently shuffled" view for the invariance pair;
* order hard negatives: a permuted copy of a recipe's instructions whose
  normalised Kendall-tau distance from the original is at least ``min_kendall``
  (never a lone adjacent swap, which commutes too often) AND whose truncated
  token sequence really differs from the original's;
* partial-order classification of step pairs for the step-order loss.

Everything here is deterministic given the ``random.Random`` it is handed.
"""

from __future__ import annotations

import random
import re

# Words that point back at something produced by an earlier step. A pair where
# either step uses one is treated as dependent.
BACKREF_WORDS = frozenset({"it", "them", "mixture", "batter", "dough", "sauce"})

_WORD = re.compile(r"[a-z']+")


def _s(x) -> str:
    if x is None or (isinstance(x, float) and x != x):
        return ""
    return str(x).strip()


def clean_steps(rec: dict) -> list[str]:
    """Non-empty step strings, cleaned the same way ``view_texts`` does."""
    return [t for t in (_s(x) for x in rec.get("steps") or []) if t]


def clean_ingredients(rec: dict) -> list[str]:
    return [t for t in (_s(x) for x in rec.get("ingredients") or []) if t]


# ──────────────────────────────────────────────────────────────────────────────
# Ingredient shuffling
# ──────────────────────────────────────────────────────────────────────────────

def shuffled_copy(items: list, rng: random.Random, *, avoid: list | None = None,
                  tries: int = 8) -> list:
    """A permutation of ``items``. With ``avoid`` given, re-draw (up to
    ``tries`` times) until it differs from ``avoid``, so the second ingredient
    view is genuinely differently ordered. Lists of length < 2 are returned as is."""
    out = list(items)
    if len(out) < 2:
        return out
    for _ in range(tries):
        rng.shuffle(out)
        if avoid is None or out != list(avoid):
            break
    return out


def ingredient_text(rec: dict, rng: random.Random | None = None, *,
                    avoid: list | None = None) -> tuple[str, list[str]]:
    """``(text, ordered_list)``: the ingredient view, shuffled iff ``rng`` is given."""
    ings = clean_ingredients(rec)
    if rng is not None:
        ings = shuffled_copy(ings, rng, avoid=avoid)
    return ", ".join(ings), ings


# ──────────────────────────────────────────────────────────────────────────────
# Kendall-tau distance + order hard negatives
# ──────────────────────────────────────────────────────────────────────────────

def kendall_distance(perm: list[int]) -> float:
    """Normalised Kendall-tau distance of ``perm`` from the identity: the share
    of index pairs that appear in swapped relative order (0 = same, 1 = reversed)."""
    n = len(perm)
    if n < 2:
        return 0.0
    disc = sum(1 for i in range(n) for j in range(i + 1, n) if perm[i] > perm[j])
    return disc / (n * (n - 1) / 2)


def sample_order_permutation(n: int, rng: random.Random, min_kendall: float,
                             tries: int = 12) -> list[int] | None:
    """A permutation of ``range(n)`` with Kendall distance >= ``min_kendall``;
    random shuffles pass about half the time, then the reversal (distance 1.0) is
    the deterministic fallback. ``None`` only if ``n < 2``."""
    if n < 2:
        return None
    idx = list(range(n))
    for _ in range(tries):
        rng.shuffle(idx)
        if kendall_distance(idx) >= min_kendall:
            return list(idx)
    return list(range(n - 1, -1, -1))


def build_order_negatives(recs: list[dict], rng: random.Random, tokenizer, *,
                          min_steps: int, min_kendall: float, max_length: int,
                          rounds: int = 6) -> tuple[list[str], list[bool]]:
    """For each recipe return ``(negative_instruction_text, valid)``.

    A negative is the recipe's steps in a permuted order with Kendall distance
    >= ``min_kendall``. It is valid only if (a) the recipe has >= ``min_steps``
    steps and (b) its token sequence truncated to ``max_length`` differs from the
    original's: the instructions view is truncated, so a permutation that only
    reorders the unseen tail would be an IDENTICAL input and turn the "negative"
    into an unwinnable duplicate of the positive. Invalid entries carry the
    original text as a placeholder (the loss masks them).
    """
    orig_steps = [clean_steps(r) for r in recs]
    orig_text = [" ".join(s) for s in orig_steps]
    texts = list(orig_text)
    valid = [False] * len(recs)
    todo = [i for i, s in enumerate(orig_steps) if len(s) >= min_steps]
    if not todo:
        return texts, valid
    orig_ids = tokenizer([orig_text[i] for i in todo], truncation=True,
                         max_length=max_length)["input_ids"]
    base = dict(zip(todo, orig_ids))
    pending = list(todo)
    for attempt in range(rounds):
        if not pending:
            break
        cand: dict[int, str] = {}
        for i in pending:
            s = orig_steps[i]
            if attempt == rounds - 1:                 # last round: guaranteed-valid fallback
                perm = list(range(len(s) - 1, -1, -1))
            else:
                perm = sample_order_permutation(len(s), rng, min_kendall)
            cand[i] = " ".join(s[k] for k in perm)
        ids = tokenizer([cand[i] for i in pending], truncation=True,
                        max_length=max_length)["input_ids"]
        still = []
        for i, c_ids in zip(pending, ids):
            if c_ids != base[i]:
                texts[i], valid[i] = cand[i], True
            else:
                still.append(i)
        pending = still
    return texts, valid


# ──────────────────────────────────────────────────────────────────────────────
# Partial-order classification of step pairs
# ──────────────────────────────────────────────────────────────────────────────

def has_backref(step: str) -> bool:
    return bool(BACKREF_WORDS & set(_WORD.findall(step.lower())))


def classify_pair(step_a: str, step_b: str, names: list[str]) -> dict:
    """Is the order of this pair constrained?

    ``marker``  - either step opens with a parallel-time marker ("meanwhile",
                  "while", ...), via ``objectives._looks_order_independent``.
    ``weak``    - weakly independent: ``marker`` OR (the two steps mention no
                  common ingredient AND neither contains a back-reference word
                  such as it/them/mixture/batter/dough/sauce). Symmetric in the
                  two steps, so it does not depend on the coin-flipped order.
    Everything else is ``dependent`` and keeps a hard 0/1 order target.
    """
    from src.training import grounding as grd
    from src.training.objectives import _looks_order_independent

    marker = _looks_order_independent(step_a) or _looks_order_independent(step_b)
    mentioned_a = {i for _, _, i in grd.find_mentions(step_a, names)}
    mentioned_b = {i for _, _, i in grd.find_mentions(step_b, names)}
    shared = bool(mentioned_a & mentioned_b)
    backref = has_backref(step_a) or has_backref(step_b)
    weak = marker or (not shared and not backref)
    return {"marker": marker, "weak": weak, "shared_ingredient": shared, "backref": backref}


def sop_group(info: dict) -> str:
    """Reporting bucket: ``marker`` (subset of weak), ``weak`` (non-marker), ``dependent``."""
    if info["marker"]:
        return "marker"
    return "weak" if info["weak"] else "dependent"
