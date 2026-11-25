"""Phase 3 / P2 — ingredient-to-step grounding + replaced-ingredient detection.

The novelty claim (research report §6.2, P2): teach the encoder the links
between a recipe's ingredient LIST and its instruction STEPS, which CookBERT
(instructions only) and RecipeBERT (flat text) never see together as a task.
Two auxiliary objectives, both built from distant matches between a recipe's
own ingredient names and its steps (the same idea as ``lf_ingredient_distant``):

1. **Grounding** (multi-label, per ingredient in the list): given
   ``[CLS] ing_1 , ing_2 , ... [SEP] step [SEP]`` where EVERY ingredient mention
   in the step is replaced by ``[MASK]``, predict which list items the step uses.
   Masking the mentions removes the string-matching shortcut — the model must
   infer the ingredients from the step's context (what is being creamed, baked,
   whisked) and from the list.

2. **Replaced-ingredient detection** (binary, per mention; WKLM/ELECTRA-style
   adapted to recipes): in the same input format but with mentions VISIBLE, with
   probability ``p_swap`` one mention is replaced by a DIFFERENT ingredient from
   the SAME recipe's list; predict which mentions were replaced.

Why swaps are in-list only (a deliberate design decision): the vocabulary has no
food-category taxonomy (the KG/ontology is not built yet), so "same-category"
hard negatives cannot be sampled. Worse, an out-of-list replacement would be
detectable by string-matching the mention against the list ("this name is not in
the list, so it is fake") — a shortcut that teaches nothing about recipes. An
in-list replacement is a wrong-but-present ingredient, so list membership gives
no signal and the model must judge whether the ingredient FITS the step. The
replacement is also forbidden from duplicating another mention in the same step
(no "mix flour and flour"). Swap examples use exact-name mentions only (no
head-word aliases) so a replaced mention is not distinguishable by being the
"full name" while originals are aliases.

Known limitations (reported, not hidden): distant labels miss implicit references
("add it to the pan") and so under-count positives; some swapped mentions are
plausible ("mix flour and butter" for "flour and sugar"), so swap accuracy has a
ceiling below 100%.

Everything here up to :func:`encode_example` is torch-free (and tokenizer-light);
pooling, collation, heads and losses import torch lazily.
"""

from __future__ import annotations

import re
from collections import Counter

MAX_LIST = 16            # ingredients per example (must keep every used one)
MAX_NAME_TOKENS = 6      # word-pieces kept per ingredient name
MAX_STEP_TOKENS = 96     # word-pieces kept from the step
MAX_MENTIONS = 8         # mentions scored per swap example
MIN_NAME_LEN = 3
MIN_ALIAS_LEN = 4


# ──────────────────────────────────────────────────────────────────────────────
# Names + mention matching
# ──────────────────────────────────────────────────────────────────────────────

def clean_names(raw) -> list[str]:
    """Lower-cased, whitespace-collapsed, de-duplicated ingredient names (order
    preserved). Non-strings / NaN / names shorter than 3 chars are dropped."""
    seen: set[str] = set()
    out: list[str] = []
    for x in raw or []:
        if x is None or (isinstance(x, float) and x != x):
            continue
        n = re.sub(r"\s+", " ", str(x).strip().lower())
        if len(n) >= MIN_NAME_LEN and n not in seen:
            seen.add(n)
            out.append(n)
    return out


def _surface_map(names: list[str], allow_alias: bool) -> dict[str, int]:
    """surface form -> ingredient index. Always the full name; with
    ``allow_alias`` also the head word (last word) when it is unique among the
    list's head words, long enough, and not itself a name."""
    surf: dict[str, int] = {}
    for i, n in enumerate(names):
        surf.setdefault(n, i)
    if allow_alias:
        heads = Counter(n.split()[-1] for n in names)
        for i, n in enumerate(names):
            h = n.split()[-1]
            if h != n and heads[h] == 1 and len(h) >= MIN_ALIAS_LEN and h not in surf:
                surf[h] = i
    return surf


def find_mentions(step: str, names: list[str], *, allow_alias: bool = True
                  ) -> list[tuple[int, int, int]]:
    """Non-overlapping ``(start, end, ingredient_idx)`` mentions of the recipe's
    own ingredients in ``step``: word-boundary, case-insensitive, longest surface
    first, tolerant of a plural ``s``/``es`` suffix."""
    surf = _surface_map(names, allow_alias)
    if not surf or not step:
        return []
    alts = sorted(surf, key=len, reverse=True)
    pat = re.compile(r"\b(?:" + "|".join(re.escape(a) for a in alts) + r")(?:es|s)?\b",
                     re.IGNORECASE)
    out: list[tuple[int, int, int]] = []
    for m in pat.finditer(step):
        key = m.group(0).lower()
        idx = surf.get(key)
        if idx is None and key.endswith("es"):
            idx = surf.get(key[:-2])
        if idx is None and key.endswith("s"):
            idx = surf.get(key[:-1])
        if idx is not None:
            out.append((m.start(), m.end(), idx))
    return out


def render_pieces(step: str, mentions: list[tuple[int, int, int]], surfaces: list[str]
                  ) -> list[tuple[str, bool]]:
    """Split ``step`` into ``(text, is_mention)`` pieces, substituting
    ``surfaces[j]`` for mention ``j``. Non-mention text is kept verbatim."""
    pieces: list[tuple[str, bool]] = []
    pos = 0
    for (s, e, _), surf in zip(mentions, surfaces):
        if s > pos:
            pieces.append((step[pos:s], False))
        pieces.append((surf, True))
        pos = e
    if pos < len(step):
        pieces.append((step[pos:], False))
    return pieces


def select_list(names: list[str], used: list[int], rng, max_list: int = MAX_LIST
                ) -> tuple[list[str], dict[int, int]]:
    """Pick ≤ ``max_list`` names for the example: every USED ingredient first
    (so no positive label is lost to truncation), then random others, kept in the
    recipe's original order. Returns ``(list_names, old_idx -> new_idx)``."""
    used_u = sorted(set(used))[:max_list]
    used_set = set(used_u)
    others = [i for i in range(len(names)) if i not in used_set]
    rng.shuffle(others)
    chosen = sorted(used_u + others[:max_list - len(used_u)])
    return [names[i] for i in chosen], {old: new for new, old in enumerate(chosen)}


# ──────────────────────────────────────────────────────────────────────────────
# Example builders (one per recipe)
# ──────────────────────────────────────────────────────────────────────────────

def build_example(rec: dict, rng, kind: str, *, p_swap: float = 0.5,
                  mask_token: str = "[MASK]") -> dict | None:
    """Build one grounding (``kind="ground"``) or swap (``kind="swap"``) example
    from a multiview record ``{"ingredients": [...], "steps": [...]}``, or
    ``None`` if the recipe has no usable step.

    ground: ``{"kind","ingredients","pieces","ing_labels"}`` — every mention is
        rendered as ``mask_token``; ``ing_labels[i] = 1`` iff list item i is
        mentioned in the step.
    swap:   ``{"kind","ingredients","pieces","mention_labels","swapped"}`` —
        mentions visible; with prob ``p_swap`` one is replaced by a different,
        not-otherwise-mentioned list ingredient (label 1 for that mention).
    """
    if kind not in ("ground", "swap"):
        raise ValueError(f"kind must be ground|swap, got {kind!r}")
    names = clean_names(rec.get("ingredients"))
    steps = [s.strip() for s in (rec.get("steps") or []) if isinstance(s, str) and s.strip()]
    if len(names) < 3 or not steps:
        return None
    alias = kind == "ground"
    order = list(range(len(steps)))
    rng.shuffle(order)
    step, mentions = None, []
    for si in order:
        ms = find_mentions(steps[si], names, allow_alias=alias)
        if ms:
            step, mentions = steps[si], ms[:MAX_MENTIONS]
            break
    if step is None:
        return None

    lst, remap = select_list(names, [i for _, _, i in mentions], rng)
    mentions = [(s, e, remap[i]) for s, e, i in mentions if i in remap]
    if not mentions:
        return None

    if kind == "ground":
        labels = [0] * len(lst)
        for _, _, i in mentions:
            labels[i] = 1
        return {"kind": "ground", "ingredients": lst,
                "pieces": render_pieces(step, mentions, [mask_token] * len(mentions)),
                "ing_labels": labels}

    surfaces = [step[s:e] for s, e, _ in mentions]
    mlabels = [0] * len(mentions)
    swapped = None
    if rng.random() < p_swap:
        j = rng.randrange(len(mentions))
        mentioned = {i for _, _, i in mentions}
        cands = [n for k, n in enumerate(lst) if k not in mentioned]
        if cands:
            swapped = rng.choice(cands)
            surfaces[j] = swapped
            mlabels[j] = 1
    return {"kind": "swap", "ingredients": lst,
            "pieces": render_pieces(step, mentions, surfaces),
            "mention_labels": mlabels, "swapped": swapped}


# ──────────────────────────────────────────────────────────────────────────────
# Tokenisation: list + step with tracked spans (needs a tokenizer, no torch)
# ──────────────────────────────────────────────────────────────────────────────

def encode_example(tokenizer, ex: dict, max_length: int = 256) -> dict:
    """``[CLS] name , name , ... [SEP] step-pieces [SEP]`` with token spans.

    Pieces are tokenised separately and concatenated; mention boundaries are word
    boundaries so this equals tokenising the joined string. Spans that fall
    beyond ``max_length`` are marked invalid (``None``).
    """
    cls_id, sep_id = tokenizer.cls_token_id, tokenizer.sep_token_id
    comma_id = tokenizer.convert_tokens_to_ids(",")
    name_ids = tokenizer(ex["ingredients"], add_special_tokens=False)["input_ids"]
    ids = [cls_id]
    ing_spans: list[tuple[int, int] | None] = []
    for t in name_ids:
        t = t[:MAX_NAME_TOKENS] or [tokenizer.unk_token_id]
        ing_spans.append((len(ids), len(ids) + len(t)))
        ids += t + [comma_id]
    list_end = len(ids)
    ids.append(sep_id)
    step_start = len(ids)
    piece_ids = tokenizer([p for p, _ in ex["pieces"]], add_special_tokens=False)["input_ids"]
    mention_spans: list[tuple[int, int] | None] = []
    budget = MAX_STEP_TOKENS
    for (_, is_m), t in zip(ex["pieces"], piece_ids):
        t = t[:budget]
        if is_m:
            mention_spans.append((len(ids), len(ids) + len(t)) if t else None)
        ids += t
        budget -= len(t)
    step_end = len(ids)
    ids.append(sep_id)

    limit = max_length - 1
    if len(ids) > max_length:  # list ran long: clip the tail, keep the final [SEP]
        ids = ids[:limit] + [sep_id]

    def valid(sp):
        return sp if sp is not None and sp[1] <= limit and sp[1] > sp[0] else None

    return {
        "ids": ids,
        "ing_spans": [valid(s) for s in ing_spans],
        "list_span": (1, list_end),
        "step_span": (step_start, max(step_end, step_start + 1)),
        "mention_spans": [valid(s) for s in mention_spans],
        "ing_labels": ex.get("ing_labels"),
        "mention_labels": ex.get("mention_labels"),
    }


# ──────────────────────────────────────────────────────────────────────────────
# Torch: collation, pooling, heads, losses (lazy)
# ──────────────────────────────────────────────────────────────────────────────

def collate(encoded: list[dict], pad_id: int, *, max_ing: int = MAX_LIST,
            max_m: int = MAX_MENTIONS) -> dict:
    """Pad a list of :func:`encode_example` outputs into tensors."""
    import torch

    b = len(encoded)
    t_max = max(len(e["ids"]) for e in encoded)
    ids = torch.full((b, t_max), pad_id, dtype=torch.long)
    att = torch.zeros((b, t_max), dtype=torch.long)
    ing_sp = torch.zeros((b, max_ing, 2), dtype=torch.long)
    ing_ok = torch.zeros((b, max_ing), dtype=torch.bool)
    ing_y = torch.zeros((b, max_ing))
    m_sp = torch.zeros((b, max_m, 2), dtype=torch.long)
    m_ok = torch.zeros((b, max_m), dtype=torch.bool)
    m_y = torch.zeros((b, max_m))
    step_sp = torch.zeros((b, 2), dtype=torch.long)
    list_sp = torch.zeros((b, 2), dtype=torch.long)
    for r, e in enumerate(encoded):
        n = len(e["ids"])
        ids[r, :n] = torch.tensor(e["ids"])
        att[r, :n] = 1
        step_sp[r] = torch.tensor(e["step_span"])
        list_sp[r] = torch.tensor(e["list_span"])
        for k, sp in enumerate(e["ing_spans"][:max_ing]):
            if sp is not None:
                ing_sp[r, k] = torch.tensor(sp)
                ing_ok[r, k] = True
                if e["ing_labels"] is not None:
                    ing_y[r, k] = float(e["ing_labels"][k])
        for k, sp in enumerate(e["mention_spans"][:max_m]):
            if sp is not None:
                m_sp[r, k] = torch.tensor(sp)
                m_ok[r, k] = True
                if e["mention_labels"] is not None:
                    m_y[r, k] = float(e["mention_labels"][k])
    return {"input_ids": ids, "attention_mask": att, "ing_spans": ing_sp, "ing_valid": ing_ok,
            "ing_labels": ing_y, "mention_spans": m_sp, "mention_valid": m_ok,
            "mention_labels": m_y, "step_span": step_sp, "list_span": list_sp}


def span_pool(hidden, spans, valid):
    """Mean of ``hidden[b, start:end]`` for every span. ``hidden`` ``[B,T,H]``,
    ``spans`` ``[B,K,2]`` (start inclusive, end exclusive), ``valid`` ``[B,K]``.
    Invalid / empty spans pool to the zero vector. Returns ``[B,K,H]``."""
    import torch

    pos = torch.arange(hidden.shape[1], device=hidden.device)[None, None, :]
    sel = ((pos >= spans[..., 0:1]) & (pos < spans[..., 1:2]) & valid[..., None]).to(hidden.dtype)
    return (sel @ hidden) / sel.sum(-1, keepdim=True).clamp(min=1)


def make_heads(hidden_size: int = 768):
    """Grounding head (per ingredient: ``[h_i, s, h_i*s]``) and swap head (per
    mention: ``[m_j, m_j*l]``), both small MLPs producing one logit."""
    import torch.nn as nn

    class Heads(nn.Module):
        def __init__(self):
            super().__init__()
            self.ground = nn.Sequential(nn.Linear(3 * hidden_size, hidden_size), nn.GELU(),
                                        nn.Linear(hidden_size, 1))
            self.swap = nn.Sequential(nn.Linear(2 * hidden_size, hidden_size), nn.GELU(),
                                      nn.Linear(hidden_size, 1))

    return Heads()


def _masked_bce(logits, labels, valid):
    from torch.nn import functional as torch_f

    bce = torch_f.binary_cross_entropy_with_logits(logits, labels, reduction="none")
    v = valid.to(bce.dtype)
    return (bce * v).sum() / v.sum().clamp(min=1)


def grounding_logits(heads, hidden, batch):
    """``[B, MAX_LIST]`` logits: does the step use ingredient k?"""
    import torch

    h = span_pool(hidden, batch["ing_spans"], batch["ing_valid"])
    ones = torch.ones(hidden.shape[0], 1, dtype=torch.bool, device=hidden.device)
    s = span_pool(hidden, batch["step_span"][:, None, :], ones)
    feat = torch.cat([h, s.expand_as(h), h * s], dim=-1)
    return heads.ground(feat).squeeze(-1).float()


def swap_logits(heads, hidden, batch):
    """``[B, MAX_MENTIONS]`` logits: was mention j replaced?"""
    import torch

    m = span_pool(hidden, batch["mention_spans"], batch["mention_valid"])
    ones = torch.ones(hidden.shape[0], 1, dtype=torch.bool, device=hidden.device)
    ctx = span_pool(hidden, batch["list_span"][:, None, :], ones)
    feat = torch.cat([m, m * ctx], dim=-1)
    return heads.swap(feat).squeeze(-1).float()


def grounding_loss(heads, hidden, batch):
    return _masked_bce(grounding_logits(heads, hidden, batch), batch["ing_labels"],
                       batch["ing_valid"])


def swap_loss(heads, hidden, batch):
    return _masked_bce(swap_logits(heads, hidden, batch), batch["mention_labels"],
                       batch["mention_valid"])
