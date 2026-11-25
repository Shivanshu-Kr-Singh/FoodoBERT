"""Salience-weighted WHOLE-ENTITY span masking for MLM (Week 9, order-aware FoodoBERT).

Replaces the Week-9 scaffold ``objectives.make_entity_salience_collator``, whose
defects are listed in ``reports/novelty_research.md`` §5.0 (per-token masking
draws, curriculum stuck at 0, no 80/10/10, no budget control, a per-token Python
loop too slow for 32 docs per step).

What this module does, per document:

1. Find entity spans (the ingredient / process terms in the salience table) with
   :class:`SalienceSpanIndex`. This is a first-word-indexed longest-match lookup
   that reproduces ``entity_salience.build_term_pattern`` + ``find_entity_spans``
   exactly (verified in the tests and against the real 87k-term table) but costs
   well under a millisecond per document instead of ~110 ms (the regex has 87,381
   alternatives).
2. Group word-pieces into masking UNITS: a whole entity span, or a whole word
   outside any span. A decision is never made per word-piece.
3. Give each unit a mask probability. Entity units:
   ``p = base + c * s * (max - base)`` with ``s`` the min-max-normalised PMI and
   ``c`` the curriculum value (0 -> 1 over the first ``curriculum_fraction`` of
   training, set by the training loop each step). Non-entity words get a single
   probability rescaled PER DOCUMENT so the expected share of masked word-pieces
   stays at ``base`` (15%): this keeps the arm comparable to the plain-MLM
   control. If the entity units alone would exceed the budget they are scaled
   down and non-entity words get 0.
4. Sample one uniform per unit; masked units get ONE replacement decision for the
   whole unit (80% every piece ``[MASK]``, 10% every piece a random token, 10%
   kept) -- BERT's 80/10/10 applied per unit rather than per piece.

Known gap, logged and not fixed: ``add`` and ``cook`` have PMI 0 and are not in
the 85-verb process list, so salience does not up-weight the verbs the silver
labels miss most. The table also has 87,296 "INGREDIENT" terms of which only
~3% have PMI > 0, so most entity units get ``s = 0`` (probability ``base``);
:meth:`SalienceSpanCollator.stats` reports how much masking salience really moved.

Torch is imported lazily (only to build the output tensors).
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def _is_letter(c: str) -> bool:
    """ASCII letter test, matching the regex's ``[A-Za-z]`` (not str.isalpha,
    which also accepts accented letters)."""
    return ("a" <= c <= "z") or ("A" <= c <= "Z")


def _lower_keep_len(text: str) -> str:
    """Lower-case without ever changing the string length (a few unicode
    characters expand under ``str.lower``), so character offsets stay valid."""
    low = text.lower()
    if len(low) == len(text):
        return low
    return "".join(c.lower() if len(c.lower()) == 1 else c for c in text)


# ──────────────────────────────────────────────────────────────────────────────
# Fast longest-match span index
# ──────────────────────────────────────────────────────────────────────────────

class SalienceSpanIndex:
    """term -> normalised salience, with a first-word index for fast matching.

    Semantics match ``re.compile(r"(?<![A-Za-z])(?:t1|t2|...)(?![A-Za-z])",
    re.IGNORECASE)`` with the terms sorted longest-first: a match must start where
    the previous character is not an ASCII letter, must end where the next
    character is not an ASCII letter, and the longest term wins. The first
    letter-run of a candidate term must equal the document's whole letter-run at
    that position (the lookahead forces this), so terms are bucketed by that run
    (or by their first character when they start with a non-letter).
    """

    def __init__(self, term_salience: dict[str, float]):
        self.salience: dict[str, float] = {}
        for term, s in term_salience.items():
            t = _lower_keep_len(term)
            if t:
                self.salience[t] = max(s, self.salience.get(t, 0.0))
        self._buckets: dict[str, list[str]] = defaultdict(list)
        for t in self.salience:
            self._buckets[self._term_key(t)].append(t)
        for lst in self._buckets.values():
            lst.sort(key=len, reverse=True)

    @staticmethod
    def _term_key(term: str) -> str:
        if _is_letter(term[0]):
            j = 0
            while j < len(term) and _is_letter(term[j]):
                j += 1
            return term[:j]
        return term[0]

    def __len__(self) -> int:
        return len(self.salience)

    def find_spans(self, text: str) -> list[tuple[int, int, str]]:
        """Non-overlapping ``(start, end, term)`` spans, left to right, longest
        term first at each start. ``term`` is the lower-cased table entry."""
        low = _lower_keep_len(text)
        n = len(low)
        spans: list[tuple[int, int, str]] = []
        i = 0
        while i < n:
            if i > 0 and _is_letter(low[i - 1]):
                i += 1
                continue
            c = low[i]
            if _is_letter(c):
                j = i
                while j < n and _is_letter(low[j]):
                    j += 1
                key, nxt = low[i:j], j
            else:
                key, nxt = c, i + 1
            hit = None
            for term in self._buckets.get(key, ()):
                end = i + len(term)
                if low.startswith(term, i) and (end >= n or not _is_letter(low[end])):
                    hit = term
                    break
            if hit is not None:
                spans.append((i, i + len(hit), hit))
                i += len(hit)
            else:
                i = nxt
        return spans


def load_salience_index(path: str | Path) -> SalienceSpanIndex:
    """Build the index from ``reports/week9_entity_salience_table.json``, using
    ``objectives.normalize_salience_scores`` (min-max PMI -> [0, 1])."""
    from src.training.entity_salience import SalienceEntry
    from src.training.objectives import normalize_salience_scores

    rows = json.loads(Path(path).read_text(encoding="utf-8"))["terms"]
    entries = [SalienceEntry(term=r["term"], category=r["category"],
                             corpus_count=r["corpus_count"], corpus_freq=r["corpus_freq"],
                             general_freq=r["general_freq"], pmi_score=r["pmi_score"])
               for r in rows]
    return SalienceSpanIndex(normalize_salience_scores(entries))


# ──────────────────────────────────────────────────────────────────────────────
# Unit construction + probabilities (numpy, no torch)
# ──────────────────────────────────────────────────────────────────────────────

def build_units(word_ids, offsets: np.ndarray, special: np.ndarray,
                spans: list[tuple[int, int, str]], salience: dict[str, float]):
    """Group word-pieces into masking units.

    ``word_ids``: per-token word index (``None`` for special tokens);
    ``offsets``: ``[T, 2]`` character offsets; ``special``: ``[T]`` bool.
    Returns ``(unit_of_token, is_entity, unit_salience)`` where
    ``unit_of_token[t]`` is the unit index (-1 for special / padding) and the two
    other arrays are indexed by unit. A word that any span touches is absorbed
    whole into that entity's unit, so a unit never splits a word.
    """
    t = len(word_ids)
    wid = np.fromiter((-1 if w is None else w for w in word_ids), dtype=np.int64, count=t)
    wid[special] = -1
    n_words = int(wid.max()) + 1 if (wid >= 0).any() else 0
    unit = wid.copy()
    ent_unit_sal: dict[int, float] = {}
    next_id = n_words
    starts = offsets[:, 0]
    for (s, e, term) in spans:
        sel = (~special) & (starts >= s) & (starts < e)
        if not sel.any():
            continue
        touched = np.unique(wid[sel])
        touched = touched[touched >= 0]
        if touched.size == 0:
            continue
        members = np.isin(wid, touched)
        unit[members] = next_id
        ent_unit_sal[next_id] = salience.get(term, 0.0)
        next_id += 1
    valid = unit >= 0
    uniq, inv = np.unique(unit[valid], return_inverse=True)
    unit_of_token = np.full(t, -1, dtype=np.int64)
    unit_of_token[valid] = inv
    is_entity = np.array([int(u) in ent_unit_sal for u in uniq], dtype=bool)
    sal = np.array([ent_unit_sal.get(int(u), 0.0) for u in uniq], dtype=np.float64)
    return unit_of_token, is_entity, sal


def unit_probabilities(counts: np.ndarray, is_entity: np.ndarray, sal: np.ndarray, *,
                       base: float, p_max: float, curriculum: float) -> np.ndarray:
    """Per-unit mask probability with the per-document budget control.

    Entity units: ``base + curriculum * s * (p_max - base)``. Non-entity units get
    one shared probability chosen so ``sum(p * pieces) == base * total_pieces``.
    If the entity units alone exceed that budget they are scaled down uniformly
    and non-entity units get 0.
    """
    p = np.zeros(len(counts), dtype=np.float64)
    if len(counts) == 0:
        return p
    p_ent = base + curriculum * sal * (p_max - base)
    total = float(counts.sum())
    ent_mass = float((p_ent * counts)[is_entity].sum())
    ne_pieces = float(counts[~is_entity].sum())
    target = base * total
    if ne_pieces <= 0:
        scale = min(1.0, target / ent_mass) if ent_mass > 0 else 1.0
        p[is_entity] = np.minimum(p_ent[is_entity] * scale, 1.0)
        return p
    p0 = (target - ent_mass) / ne_pieces
    if p0 < 0.0:
        scale = target / ent_mass if ent_mass > 0 else 1.0
        p[is_entity] = np.minimum(p_ent[is_entity] * scale, 1.0)
        p0 = 0.0
    else:
        p[is_entity] = np.minimum(p_ent[is_entity], 1.0)
    p[~is_entity] = min(p0, 1.0)
    return p


# ──────────────────────────────────────────────────────────────────────────────
# The collator
# ──────────────────────────────────────────────────────────────────────────────

class SalienceSpanCollator:
    """``collator(texts) -> {input_ids, attention_mask, (token_type_ids), labels}``.

    ``collator.curriculum`` (0..1) is set by the training loop each step.
    """

    def __init__(self, tokenizer, index: SalienceSpanIndex, *, base_prob: float = 0.15,
                 max_prob: float = 0.50, mask_replace_prob: float = 0.8,
                 random_replace_prob: float = 0.1, max_length: int = 256, seed: int = 0):
        if not tokenizer.is_fast:
            raise ValueError("SalienceSpanCollator needs a fast tokenizer (offsets, word_ids)")
        self.tok = tokenizer
        self.index = index
        self.base = base_prob
        self.p_max = max_prob
        self.p_mask = mask_replace_prob
        self.p_rand = random_replace_prob
        self.max_length = max_length
        self.rng = np.random.default_rng(seed)
        self.curriculum = 0.0
        special = set(tokenizer.all_special_ids)
        self._random_pool = np.array([i for i in range(len(tokenizer)) if i not in special],
                                     dtype=np.int64)
        self._stats = dict(docs=0, pieces=0, masked=0, ent_pieces=0, ent_masked=0,
                           ent_units=0, ent_units_pos=0, ent_units_masked=0)

    def stats(self, reset: bool = True) -> dict:
        s = dict(self._stats)
        out = {
            "mask_rate": s["masked"] / max(s["pieces"], 1),
            "entity_piece_share": s["ent_pieces"] / max(s["pieces"], 1),
            "entity_mask_rate": s["ent_masked"] / max(s["ent_pieces"], 1),
            "entity_units_per_doc": s["ent_units"] / max(s["docs"], 1),
            "entity_units_with_pmi": s["ent_units_pos"] / max(s["ent_units"], 1),
        }
        if reset:
            for k in self._stats:
                self._stats[k] = 0
        return out

    def _one(self, text: str, enc, b: int):
        ids = np.asarray(enc["input_ids"][b], dtype=np.int64)
        off = np.asarray(enc["offset_mapping"][b], dtype=np.int64).reshape(-1, 2)
        special = np.asarray(enc["special_tokens_mask"][b], dtype=bool)
        spans = self.index.find_spans(text)
        unit_of_token, is_ent, sal = build_units(enc.word_ids(b), off, special, spans,
                                                 self.index.salience)
        n_units = len(is_ent)
        labels = np.full(len(ids), -100, dtype=np.int64)
        if n_units == 0:
            return ids, labels
        counts = np.bincount(unit_of_token[unit_of_token >= 0], minlength=n_units)
        p = unit_probabilities(counts, is_ent, sal, base=self.base, p_max=self.p_max,
                               curriculum=self.curriculum)
        masked_unit = self.rng.random(n_units) < p
        kind = self.rng.random(n_units)       # <p_mask -> [MASK]; <p_mask+p_rand -> random
        in_masked = (unit_of_token >= 0) & masked_unit[np.maximum(unit_of_token, 0)]
        labels[in_masked] = ids[in_masked]
        out = ids.copy()
        tok_kind = kind[np.maximum(unit_of_token, 0)]
        to_mask = in_masked & (tok_kind < self.p_mask)
        to_rand = in_masked & (tok_kind >= self.p_mask) & (tok_kind < self.p_mask + self.p_rand)
        out[to_mask] = self.tok.mask_token_id
        if to_rand.any():
            out[to_rand] = self._random_pool[self.rng.integers(0, len(self._random_pool),
                                                              int(to_rand.sum()))]
        st = self._stats
        st["docs"] += 1
        st["pieces"] += int((unit_of_token >= 0).sum())
        st["masked"] += int(in_masked.sum())
        ent_tok = (unit_of_token >= 0) & is_ent[np.maximum(unit_of_token, 0)]
        st["ent_pieces"] += int(ent_tok.sum())
        st["ent_masked"] += int((ent_tok & in_masked).sum())
        st["ent_units"] += int(is_ent.sum())
        st["ent_units_pos"] += int((is_ent & (sal > 0)).sum())
        st["ent_units_masked"] += int((is_ent & masked_unit).sum())
        return out, labels

    def __call__(self, texts: list[str]) -> dict:
        import torch

        enc = self.tok(texts, truncation=True, max_length=self.max_length,
                       return_offsets_mapping=True, return_special_tokens_mask=True)
        rows = [self._one(t, enc, b) for b, t in enumerate(texts)]
        if not any((lab != -100).any() for _, lab in rows):
            # A batch with no masked token would make the MLM loss NaN. With
            # ~150-token documents this essentially never happens; mask one
            # piece of the first document so a degenerate batch cannot poison
            # training (counted in stats as a normal masked piece).
            ids, lab = rows[0]
            real = np.flatnonzero(~np.asarray(enc["special_tokens_mask"][0], dtype=bool))
            if real.size:
                k = int(real[self.rng.integers(0, real.size)])
                lab = lab.copy()
                lab[k] = ids[k]
                ids = ids.copy()
                ids[k] = self.tok.mask_token_id
                rows[0] = (ids, lab)
        t_max = max(len(r[0]) for r in rows)
        b = len(rows)
        input_ids = np.full((b, t_max), self.tok.pad_token_id, dtype=np.int64)
        labels = np.full((b, t_max), -100, dtype=np.int64)
        attn = np.zeros((b, t_max), dtype=np.int64)
        for i, (ids, lab) in enumerate(rows):
            input_ids[i, :len(ids)] = ids
            labels[i, :len(lab)] = lab
            attn[i, :len(ids)] = 1
        batch = {"input_ids": torch.from_numpy(input_ids), "attention_mask": torch.from_numpy(attn),
                 "labels": torch.from_numpy(labels)}
        if "token_type_ids" in self.tok.model_input_names:
            batch["token_type_ids"] = torch.zeros_like(batch["input_ids"])
        return batch
