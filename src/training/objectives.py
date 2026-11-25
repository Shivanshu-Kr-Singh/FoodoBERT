"""FoodoBERT v2 multi-objective pretraining components (Week 9).

Plan deliverable: ``src/training/objectives.py`` — contrastive loss, SOP head,
entity masking. Implements the three new objectives on top of the existing
Week-8 MLM backbone:

  1. **Entity-salience masking** — a ``DataCollator`` variant that masks whole
     entity spans (from :mod:`src.training.entity_salience`) with probability
     boosted by their PMI salience score, instead of uniform random masking.
  2. **Contrastive multi-view alignment (SimCSE/InfoNCE)** — ``ContrastiveHead``
     (a pooling + projection head) and ``info_nce_loss`` using in-batch
     negatives over the title/ingredients/instructions views built in
     :mod:`src.corpus.multiview`.
  3. **Step Order Prediction (SOP)** — ``SOPHead`` (a pairwise binary
     classifier over two step embeddings) plus ``build_sop_examples`` which
     permutes a recipe's steps to build order/shuffled training pairs.

Everything that touches ``torch`` is defined as a lazily-constructed class
(constructed inside a function, not at import time) so this module still
IMPORTS cleanly without torch — the same convention as
``src/training/pretrain.py``'s ``_make_gpu_memory_logging_callback``. Call
the ``make_*`` factory functions to get real, torch-backed objects.
"""

from __future__ import annotations

import logging
import random
from dataclasses import dataclass

from src.training.entity_salience import (
    build_term_pattern,
    find_entity_spans,
)

logger = logging.getLogger("week9.objectives")


# ──────────────────────────────────────────────────────────────────────────────
# 1. Entity-salience masking
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class EntityMaskingConfig:
    """Parameters for whole-entity salience-weighted masking (plan item 1)."""

    base_mlm_probability: float = 0.15
    # Entity spans get this probability INSTEAD of base_mlm_probability,
    # scaled by their normalized PMI salience (0..1). A salience of 1.0 (the
    # most culinarily-distinctive term) gets entity_mlm_probability_max;
    # salience 0.0 (rare edge case, behaves like a function word) falls back
    # toward base_mlm_probability. This directly implements the plan's
    # "weight mask probability by term salience" and "entities masked more
    # than function words".
    entity_mlm_probability_max: float = 0.50
    # Curriculum (plan item 1, optional): fraction of entity bias applied at
    # a given point in training, 0.0 = uniform random masking (same as Week
    # 8's MLM), 1.0 = full entity bias. Callers update this across training
    # (e.g. linearly 0 -> 1 over the first half of training) to implement
    # "start near-uniform, increase entity bias over training".
    curriculum_progress: float = 1.0

    def entity_probability(self, normalized_salience: float) -> float:
        """Interpolate between base and max masking probability by salience,
        then interpolate that boost by the curriculum progress."""
        target = self.base_mlm_probability + normalized_salience * (
            self.entity_mlm_probability_max - self.base_mlm_probability
        )
        return self.base_mlm_probability + self.curriculum_progress * (
            target - self.base_mlm_probability
        )


def normalize_salience_scores(entries) -> dict[str, float]:
    """Min-max normalize PMI scores across the salience table to [0, 1].

    Pure Python; no torch. Returns {term: normalized_score}.
    """
    if not entries:
        return {}
    scores = [e.pmi_score for e in entries]
    lo, hi = min(scores), max(scores)
    span = hi - lo
    if span <= 0:
        return {e.term: 1.0 for e in entries}
    return {e.term: (e.pmi_score - lo) / span for e in entries}


def make_entity_salience_collator(
    tokenizer,
    salience_entries,
    config: EntityMaskingConfig | None = None,
):
    """Build the torch-backed entity-salience-weighted masking collator.

    Lazily imports torch; returns an object with a ``__call__(examples)``
    interface compatible with HF's ``Trainer(data_collator=...)``, mirroring
    the existing ``make_mlm_collator`` in ``src/training/data.py``.

    Masking rule applied per example, at the WORD level (not wordpiece, so
    multiword entities like "garam masala" are masked as a whole unit — plan
    item 1's core requirement):
      1. Find entity spans in the original text via the compiled gazetteer
         pattern (longest-match, word-boundary — same convention as Week 6).
      2. For tokens belonging to an entity span, draw the mask with the
         salience-weighted probability (`config.entity_probability`).
      3. For all other tokens, draw the mask with `config.base_mlm_probability`
         (uniform — same as Week 8's standard MLM), so non-entity text is
         trained identically to v1's objective and the comparison in
         Week-9-§5 (same validation set, same compute budget) stays fair on
         the "non-entity fraction" of each document.
    This requires ``offset_mapping`` from the tokenizer (``return_offsets_mapping=True``),
    the same requirement Week 8's whole-word-masking collator already has.
    """
    import torch

    normalized = normalize_salience_scores(salience_entries)
    pattern = build_term_pattern(salience_entries)
    cfg = config or EntityMaskingConfig()

    class EntitySalienceMaskingCollator:
        """Masks whole entity spans with salience-weighted probability; all
        other tokens use standard uniform MLM masking. Mirrors the batch
        tensor shapes produced by HF's DataCollatorForLanguageModeling so it
        is a drop-in replacement in the Trainer."""

        def __init__(self):
            self.tokenizer = tokenizer
            self.mask_token_id = tokenizer.mask_token_id
            self.vocab_size = len(tokenizer)
            # Tokens the masking procedure must never touch.
            self.special_ids = set(tokenizer.all_special_ids)

        def _token_entity_flags_and_salience(
            self, text: str, offsets: list[tuple[int, int]]
        ) -> tuple[list[bool], list[float]]:
            """Single pass combining the entity-membership flag and salience
            score per token (the two were previously computed by separate
            O(tokens x spans) scans re-running the SAME span search twice per
            example; merged here, and spans are now consumed in one sweep
            with a moving pointer instead of a nested loop per token, since
            both offsets and spans are already sorted left-to-right)."""
            n = len(offsets)
            flags = [False] * n
            scores = [0.0] * n
            spans = find_entity_spans(text, pattern)
            if not spans:
                return flags, scores
            span_idx = 0
            n_spans = len(spans)
            for i, (start, end) in enumerate(offsets):
                if start == end:
                    continue
                # Advance past spans that end before this token starts.
                while span_idx < n_spans and spans[span_idx][1] <= start:
                    span_idx += 1
                if span_idx < n_spans:
                    s_start, s_end, matched_text = spans[span_idx]
                    if start < s_end and end > s_start:
                        flags[i] = True
                        scores[i] = normalized.get(matched_text.lower(), 0.0)
            return flags, scores

        def __call__(self, examples: list[dict]) -> dict:
            input_ids = torch.stack([
                e["input_ids"] if torch.is_tensor(e["input_ids"])
                else torch.tensor(e["input_ids"]) for e in examples
            ])
            labels = input_ids.clone()
            batch_size, seq_len = input_ids.shape
            final_mask = torch.zeros((batch_size, seq_len), dtype=torch.bool)

            for row in range(batch_size):
                ex = examples[row]
                offsets = ex.get("offset_mapping")
                text = ex.get("text", "")
                offsets = [tuple(o) for o in offsets] if offsets is not None else [
                    (0, 0)
                ] * seq_len
                if text:
                    is_entity, salience = self._token_entity_flags_and_salience(text, offsets)
                else:
                    is_entity, salience = [False] * seq_len, [0.0] * seq_len

                for col in range(seq_len):
                    tok_id = int(input_ids[row, col].item())
                    if tok_id in self.special_ids:
                        continue
                    prob = (
                        cfg.entity_probability(salience[col])
                        if is_entity[col]
                        else cfg.base_mlm_probability
                    )
                    if random.random() < prob:
                        final_mask[row, col] = True

            labels[~final_mask] = -100
            input_ids = input_ids.clone()
            input_ids[final_mask] = self.mask_token_id
            return {"input_ids": input_ids, "labels": labels}

    return EntitySalienceMaskingCollator()


# ──────────────────────────────────────────────────────────────────────────────
# 2. Contrastive multi-view alignment (SimCSE / InfoNCE)
# ──────────────────────────────────────────────────────────────────────────────

def make_contrastive_head(hidden_size: int = 768, projection_size: int = 256):
    """Build the contrastive projection head (plan item 2).

    A small MLP projecting the backbone's pooled [CLS] representation into a
    lower-dimensional space for contrastive loss, following standard SimCSE
    practice (projection head decouples the contrastive objective's geometry
    from the MLM backbone's representation, which keeps MLM quality from
    degrading due to the contrastive loss's anisotropy pressure).
    """
    import torch.nn as nn

    class ContrastiveHead(nn.Module):
        def __init__(self):
            super().__init__()
            self.dense = nn.Linear(hidden_size, hidden_size)
            self.activation = nn.Tanh()
            self.projection = nn.Linear(hidden_size, projection_size)

        def forward(self, pooled_output):
            x = self.activation(self.dense(pooled_output))
            return self.projection(x)

    return ContrastiveHead()


def info_nce_loss(view_a, view_b, temperature: float = 0.05):
    """In-batch-negative InfoNCE loss between two aligned batches of views.

    ``view_a[i]`` and ``view_b[i]`` are a positive pair (e.g. a recipe's
    title embedding and its instructions embedding); every OTHER pair in the
    batch (``view_a[i]`` vs ``view_b[j]``, i != j) is an implicit negative —
    "in-batch negatives (no labels needed)" per the plan. Symmetric: computes
    the loss in both directions (a->b and b->a) and averages, standard SimCSE
    practice so neither view is privileged.

    Args:
        view_a, view_b: ``[batch, dim]`` L2-normalized embeddings (NOT
            normalized by this function — callers should normalize so the
            temperature scaling behaves consistently across runs).
        temperature: InfoNCE temperature; lower = sharper distribution over
            negatives. 0.05 is the standard SimCSE default.

    Returns:
        A scalar torch loss tensor.
    """
    import torch
    from torch.nn import functional as torch_functional

    logits_ab = view_a @ view_b.T / temperature
    logits_ba = view_b @ view_a.T / temperature
    targets = torch.arange(view_a.shape[0], device=view_a.device)
    loss_ab = torch_functional.cross_entropy(logits_ab, targets)
    loss_ba = torch_functional.cross_entropy(logits_ba, targets)
    return (loss_ab + loss_ba) / 2.0


# ──────────────────────────────────────────────────────────────────────────────
# 3. Step Order Prediction (SOP)
# ──────────────────────────────────────────────────────────────────────────────

def make_sop_head(hidden_size: int = 768):
    """Build the SOP classification head (plan item 3).

    A pairwise binary classifier: given two step embeddings (pooled [CLS]
    representations of two instruction steps), predict whether they appear
    in their original (correct) order or were swapped. Concatenating the two
    embeddings (not just their difference) lets the head learn an
    asymmetric, order-sensitive function rather than being forced into a
    symmetric one.
    """
    import torch.nn as nn

    class SOPHead(nn.Module):
        def __init__(self):
            super().__init__()
            self.classifier = nn.Sequential(
                nn.Linear(hidden_size * 2, hidden_size),
                nn.Tanh(),
                nn.Linear(hidden_size, 1),
            )

        def forward(self, step_a_embedding, step_b_embedding):
            combined = _cat(step_a_embedding, step_b_embedding)
            return self.classifier(combined).squeeze(-1)

    return SOPHead()


def _cat(a, b):
    import torch
    return torch.cat([a, b], dim=-1)


@dataclass
class SOPExample:
    """One pairwise Step-Order-Prediction training example."""

    recipe_id: int | None
    step_a: str
    step_b: str
    correct_order: bool   # True if step_a genuinely precedes step_b
    # True for recipe pairs flagged as order-independent (plan item 3's
    # explicit caveat: "some steps are genuinely order-independent
    # ('Meanwhile, preheat oven...') — irreducible noise, report it"). This
    # flag is NOT used to filter examples (SOP must still learn from them,
    # since the plan says to report the noise, not hide it from training) —
    # it is reported separately in the ablation/ ablation ANALYSIS so the
    # SOP accuracy ceiling can be interpreted correctly.
    order_independent_hint: bool = False


# Lightweight lexical cue for the plan's explicitly called-out noise source:
# steps that open with a parallel-time marker genuinely don't have a fixed
# order relative to their neighbor. This is a heuristic FLAG for reporting,
# not a filter — kept intentionally simple and conservative (a small, named
# set of markers) rather than a learned classifier, since its only job is to
# let the Week-9 report honestly attribute some SOP errors to irreducible
# ambiguity instead of silently blaming the model.
_PARALLEL_TIME_MARKERS = (
    "meanwhile", "while", "in the meantime", "at the same time",
    "simultaneously",
)


def _looks_order_independent(step: str) -> bool:
    lowered = step.strip().lower()
    return any(lowered.startswith(marker) for marker in _PARALLEL_TIME_MARKERS)


def build_sop_examples(
    recipe_id: int | None,
    steps: list[str],
    *,
    rng: random.Random | None = None,
) -> list[SOPExample]:
    """Build pairwise SOP examples from one recipe's ordered steps.

    For a recipe with steps [s0, s1, ..., sn], emits one example per
    CONSECUTIVE pair (s_i, s_{i+1}) — consecutive pairs carry the strongest,
    least-ambiguous procedural-order signal (plan: "teaches
    procedural/temporal reasoning about cooking"). Each example is
    independently coin-flipped to either keep the correct order (label=True)
    or swap it (label=False), giving a balanced binary classification task
    without needing negative sampling across different recipes.

    Recipes with fewer than 2 steps produce no examples (nothing to order).

    Args:
        recipe_id: for traceability back to the source recipe (may be None).
        steps: the recipe's ordered instruction steps (from
            :mod:`src.corpus.multiview`'s ``steps`` field — NOT the
            Week-4/8 single joined-string document).
        rng: optional seeded ``random.Random`` for reproducible example
            generation (tests pass a seeded instance; real training can pass
            None to use the module-level ``random`` state, already seeded by
            the Trainer's global seed).
    """
    rng = rng or random
    examples: list[SOPExample] = []
    for i in range(len(steps) - 1):
        a, b = steps[i], steps[i + 1]
        correct = rng.random() < 0.5
        order_hint = _looks_order_independent(a) or _looks_order_independent(b)
        if correct:
            examples.append(SOPExample(recipe_id, a, b, True, order_hint))
        else:
            examples.append(SOPExample(recipe_id, b, a, False, order_hint))
    return examples


def sop_dataset_summary(all_examples: list[SOPExample]) -> dict:
    """Aggregate stats for the ablation/report: how much of the SOP training
    signal is affected by the plan's explicitly flagged order-independent
    noise source."""
    n = len(all_examples)
    if n == 0:
        return {"n_examples": 0}
    n_flagged = sum(1 for e in all_examples if e.order_independent_hint)
    n_correct_label = sum(1 for e in all_examples if e.correct_order)
    return {
        "n_examples": n,
        "n_order_independent_flagged": n_flagged,
        "pct_order_independent_flagged": round(100.0 * n_flagged / n, 3),
        "label_balance_pct_correct_order": round(100.0 * n_correct_label / n, 3),
    }
