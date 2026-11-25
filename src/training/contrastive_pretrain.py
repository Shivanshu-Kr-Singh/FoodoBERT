"""Phase 3 / P1 — contrastive multi-view continuation (MLM + InfoNCE).

The research report's P1 (§6.2) and its single largest expected gain: none of
the four compared encoders was ever trained to put a recipe's title, ingredient
list and instructions close together in embedding space, and the Phase-1
retrieval probe shows MLM-only encoders are weak there (title->instructions MRR
0.106 for FoodoBERT-v1 vs 0.386 for the general contrastive all-mpnet). P1
continues an encoder with its usual MLM loss PLUS a symmetric InfoNCE loss
between the three views of each recipe.

Design (each choice is deliberate; see the session notes for the reasoning):

* **Same stage for every arm.** An arm is (init checkpoint, contrastive on/off).
  Everything else — data, data ORDER (shared seed), step budget, batch sizes,
  lr schedule, view lengths, temperature — is identical, so:
    - FoodoBERT+P1 vs FoodoBERT+MLM-only isolates the contrastive term
      (the brief's matched plain-MLM control);
    - FoodoBERT+P1 vs CookBERT+P1 vs bert-base+P1 isolates the STARTING POINT
      ("recipe DAPT + contrastive beats contrastive alone").
* **Plain-text MLM** in the variant-B format ("<title> Ingredients: a, b
  Instructions: s1 s2"), rendered from the multiview records. CookBERT's and
  bert-base's tokenizers do not know FoodoBERT's [RECIPE]-style markers, and the
  retrieval probe embeds plain text, so plain text is fair to every arm and
  aligned with the evaluation. MLM uses the P0 hygiene collator (subword
  80/10/10, dynamic padding).
* **InfoNCE on mean-pooled encoder outputs, no projection head.** The retrieval
  probe scores mean-pooled, L2-normalised encoder outputs; training that exact
  quantity means the probe measures what was optimised.
* **All three view pairs** (title-ingredients, title-steps, ingredients-steps),
  symmetric, averaged. **False negatives masked:** off-diagonal pairs whose
  normalised titles are identical (RecipeNLG has e.g. 231 "Chicken Casserole"s)
  are removed from the softmax.
* **Gradient caching** (Gao et al. 2021, GradCache) so the contrastive batch can
  hold 128 recipes (127 in-batch negatives per view pair) inside a ~6.5 GB GPU
  slice: embed all views without grad in chunks, compute the loss and its
  gradient w.r.t. the embeddings, then re-run each chunk WITH grad and
  back-propagate the cached embedding gradients. Each chunk's RNG state is saved
  and restored so dropout is identical in the two forward passes (otherwise the
  cached gradients would belong to a different network).
* **Train partition only.** The multiview corpus is built with Week 4's
  leakage-safe partition map and writes train/val only, so the retrieval
  probe's TEST recipes are never seen.

Pure helpers (config, text rendering, title normalisation, false-negative mask,
plan) import no torch. The loss / pooling / training loop import torch lazily.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import logging
import random
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml

logger = logging.getLogger("phase3.p1")

VIEWS = ("title", "ingredients", "instructions")
VIEW_PAIRS = (("title", "ingredients"), ("title", "instructions"),
              ("ingredients", "instructions"))


# ──────────────────────────────────────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class ContrastiveConfig:
    """One P1 arm. Arms of one experiment must differ ONLY in ``name``,
    ``init_from``, ``output_dir`` and ``contrastive_weight`` (asserted by
    :func:`check_arms_matched`)."""

    name: str = "p1_foodobert_contrastive"
    init_from: str = "models/foodobert_v1"
    output_dir: str = "models/foodobert_p1_contrastive"
    train_file: str = "corpus/multiview/train.jsonl.gz"
    val_file: str = "corpus/multiview/val.jsonl.gz"
    max_train_records: int | None = None   # cap records loaded (None = all)

    # Objective
    contrastive_weight: float = 1.0        # 0.0 -> MLM-only matched control
    mlm_weight: float = 1.0
    temperature: float = 0.05
    mask_same_title: bool = True

    # P2 auxiliary objectives (src/training/grounding.py); 0.0 = off. An arm with
    # contrastive_weight=0 and these on is the P2 method; the P1 MLM-only control
    # (all weights 0 except MLM) is its matched control.
    grounding_weight: float = 0.0
    swap_weight: float = 0.0
    grounding_batch_size: int = 32
    grounding_micro_batch: int = 16
    grounding_max_length: int = 192
    p_swap: float = 0.5

    # Week-9 order-aware switches (src/training/order_aware.py, span_masking.py).
    # All default OFF, which is exactly the P1 / P2 behaviour. They are method
    # switches, so check_arms_matched does not compare them (like contrastive_weight).
    salience_masking: bool = False         # whole-entity salience span masking for the MLM term
    entity_mlm_probability_max: float = 0.5
    curriculum_fraction: float = 0.5       # c ramps 0 -> 1 over this fraction of max_steps
    ingredient_shuffle: bool = False       # shuffle ingredient lists (MLM docs w.p. 0.5; contrastive view always)
    ingredient_invariance: bool = False    # 4th InfoNCE pair: (ingredients, differently-shuffled ingredients)
    order_hard_negatives: bool = False     # permuted-instructions candidate column
    hn_min_steps: int = 4
    hn_min_kendall: float = 0.5
    sop_weight: float = 0.0                # cross-encoded step-order loss
    sop_pairs: int = 32
    sop_max_length: int = 128
    sop_soft_independent: bool = True      # weakly-independent pairs get target 0.5
    salience_table: str = "reports/week9_entity_salience_table.json"

    # Budget / batching
    max_steps: int = 10_000
    mlm_batch_size: int = 32               # docs per optimizer step
    mlm_micro_batch: int = 8               # docs per forward (grad accumulation)
    mlm_max_length: int = 256
    mlm_probability: float = 0.15
    mask_replace_prob: float = 0.8
    random_replace_prob: float = 0.1
    contrastive_batch_size: int = 128      # recipes per step (in-batch negatives)
    contrastive_chunk: int = 32            # GradCache chunk
    view_max_length: dict = field(default_factory=lambda: {
        "title": 32, "ingredients": 96, "instructions": 192})

    # Optimisation
    learning_rate: float = 5e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    max_grad_norm: float = 1.0
    bf16: bool = True
    seed: int = 42                         # data order + init RNG, shared by arms

    # Monitoring (val split, never test)
    eval_every: int = 2000
    log_every: int = 100
    n_eval_mlm_docs: int = 1000
    n_eval_retrieval: int = 1000

    @classmethod
    def from_yaml(cls, path: str | Path) -> ContrastiveConfig:
        with open(path, encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}
        valid = set(cls.__dataclass_fields__)
        cfg = cls(**{k: v for k, v in raw.items() if k in valid})
        cfg.validate()
        return cfg

    def validate(self) -> None:
        e: list[str] = []
        if self.contrastive_weight < 0 or self.mlm_weight < 0:
            e.append("loss weights must be >= 0")
        if (self.contrastive_weight + self.mlm_weight + self.grounding_weight
                + self.swap_weight + self.sop_weight) == 0:
            e.append("at least one loss weight must be > 0")
        if self.grounding_weight < 0 or self.swap_weight < 0:
            e.append("loss weights must be >= 0")
        if self.grounding_batch_size % self.grounding_micro_batch:
            e.append("grounding_batch_size must be a multiple of grounding_micro_batch")
        if not (0.0 <= self.p_swap <= 1.0):
            e.append("p_swap must be in [0,1]")
        if self.temperature <= 0:
            e.append("temperature must be > 0")
        if self.max_steps <= 0:
            e.append("max_steps must be > 0")
        if self.mlm_batch_size % self.mlm_micro_batch:
            e.append("mlm_batch_size must be a multiple of mlm_micro_batch")
        if self.contrastive_batch_size % self.contrastive_chunk:
            e.append("contrastive_batch_size must be a multiple of contrastive_chunk")
        if self.contrastive_batch_size < 2:
            e.append("contrastive_batch_size must be >= 2 (needs negatives)")
        if set(self.view_max_length) != set(VIEWS):
            e.append(f"view_max_length must have exactly the keys {VIEWS}")
        if not (0 <= self.mask_replace_prob + self.random_replace_prob <= 1):
            e.append("mask_replace_prob + random_replace_prob must be in [0,1]")
        if not (0.0 <= self.warmup_ratio < 1.0):
            e.append("warmup_ratio must be in [0,1)")
        if self.sop_weight < 0:
            e.append("sop_weight must be >= 0")
        if self.sop_weight > 0 and self.sop_pairs < 1:
            e.append("sop_pairs must be >= 1 when sop_weight > 0")
        if not (0.0 <= self.hn_min_kendall <= 1.0):
            e.append("hn_min_kendall must be in [0,1]")
        if self.hn_min_steps < 2:
            e.append("hn_min_steps must be >= 2")
        if not (0.0 < self.curriculum_fraction <= 1.0):
            e.append("curriculum_fraction must be in (0,1]")
        if self.entity_mlm_probability_max < self.mlm_probability:
            e.append("entity_mlm_probability_max must be >= mlm_probability")
        if (self.ingredient_invariance or self.order_hard_negatives) and self.contrastive_weight <= 0:
            e.append("ingredient_invariance / order_hard_negatives need contrastive_weight > 0")
        if self.salience_masking and self.mlm_weight <= 0:
            e.append("salience_masking needs mlm_weight > 0")
        if self.sop_weight > 0 and self.sop_max_length < 16:
            e.append("sop_max_length is too small")
        if e:
            raise ValueError("Invalid P1 config:\n  - " + "\n  - ".join(e))

    def matched_fields(self) -> dict:
        """Every field that must be identical across the arms of one
        experiment (all except the per-arm identity + the method switch)."""
        d = asdict(self)
        for k in ("name", "init_from", "output_dir", "contrastive_weight",
                  "grounding_weight", "swap_weight",
                  # Week-9 method switches (all differ between arms by design):
                  "salience_masking", "entity_mlm_probability_max", "curriculum_fraction",
                  "ingredient_shuffle", "ingredient_invariance", "order_hard_negatives",
                  "hn_min_steps", "hn_min_kendall", "sop_weight", "sop_pairs",
                  "sop_max_length", "sop_soft_independent"):
            d.pop(k)
        return d

    def config_hash(self) -> str:
        blob = json.dumps(asdict(self), sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()[:12]


def check_arms_matched(arms: list[ContrastiveConfig]) -> dict:
    """Assert the arms differ only in identity + init + contrastive switch.
    Returns ``{"matched": bool, "mismatches": {field: [values...]}}``."""
    ref = arms[0].matched_fields()
    mismatches: dict[str, list] = {}
    for arm in arms[1:]:
        for k, v in arm.matched_fields().items():
            if v != ref[k]:
                mismatches.setdefault(k, [ref[k]]).append(v)
    return {"matched": not mismatches, "mismatches": mismatches}


def plan_p1(cfg: ContrastiveConfig) -> dict:
    """Torch-free budget summary for one arm."""
    return {
        "max_steps": cfg.max_steps,
        "warmup_steps": int(cfg.max_steps * cfg.warmup_ratio),
        "mlm_docs_seen": cfg.max_steps * cfg.mlm_batch_size,
        "contrastive_recipes_seen": (cfg.max_steps * cfg.contrastive_batch_size
                                     if cfg.contrastive_weight > 0 else 0),
        "in_batch_negatives_per_pair": cfg.contrastive_batch_size - 1,
    }


# ──────────────────────────────────────────────────────────────────────────────
# Text rendering + false negatives (torch-free)
# ──────────────────────────────────────────────────────────────────────────────

def _s(x) -> str:
    if x is None or (isinstance(x, float) and x != x):
        return ""
    return str(x).strip()


def view_texts(rec: dict, rng: random.Random | None = None) -> dict[str, str]:
    """Plain-text views, identical in form to the retrieval probe's views
    (title; ingredient names joined ', '; steps joined ' ').

    With ``rng`` given, the ingredient list is shuffled with a FRESH permutation
    on every call (the Week-9 ingredient-order augmentation); without it the
    output is exactly the P1 view.
    """
    ings = [t for t in (_s(x) for x in rec.get("ingredients") or []) if t]
    if rng is not None:
        rng.shuffle(ings)
    return {
        "title": _s(rec.get("title")),
        "ingredients": ", ".join(ings),
        "instructions": " ".join(t for t in (_s(x) for x in rec.get("steps") or []) if t),
    }


def render_mlm_text(rec: dict, rng: random.Random | None = None) -> str:
    """Variant-B plain-text document for MLM: '<title> Ingredients: ...
    Instructions: ...' (the corpus/final format, rendered from the record).
    ``rng`` shuffles the ingredient list (see :func:`view_texts`)."""
    v = view_texts(rec, rng)
    return f"{v['title']} Ingredients: {v['ingredients']} Instructions: {v['instructions']}"


def normalize_title(title: str) -> str:
    """Lowercase, collapse non-alphanumerics, so 'Chicken  Casserole!' and
    'chicken casserole' count as the same title for false-negative masking."""
    return re.sub(r"[^a-z0-9]+", " ", _s(title).lower()).strip()


def same_title_pairs(titles: list[str]) -> list[tuple[int, int]]:
    """Off-diagonal (i, j) index pairs whose normalised titles are equal and
    non-empty. These are likely false negatives and are masked out of the
    InfoNCE softmax."""
    norm = [normalize_title(t) for t in titles]
    groups: dict[str, list[int]] = {}
    for i, t in enumerate(norm):
        if t:
            groups.setdefault(t, []).append(i)
    pairs = []
    for idx in groups.values():
        if len(idx) > 1:
            pairs.extend((i, j) for i in idx for j in idx if i != j)
    return pairs


def load_multiview(path: str | Path, cap: int | None = None) -> list[dict]:
    """Load usable multiview records (all three views non-empty)."""
    out: list[dict] = []
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            v = view_texts(rec)
            if v["title"] and v["ingredients"] and v["instructions"]:
                out.append(rec)
                if cap is not None and len(out) >= cap:
                    break
    return out


# ──────────────────────────────────────────────────────────────────────────────
# Loss pieces (torch, lazily imported)
# ──────────────────────────────────────────────────────────────────────────────

def mean_pool(hidden, attention_mask):
    """Attention-mask mean pooling + L2 normalisation (the probe's embedding)."""
    import torch

    m = attention_mask.unsqueeze(-1).to(hidden.dtype)
    pooled = (hidden * m).sum(1) / m.sum(1).clamp(min=1e-9)
    return torch.nn.functional.normalize(pooled.float(), p=2, dim=-1)


def multiview_info_nce(emb: dict, *, temperature: float, fn_pairs=None):
    """Mean of symmetric InfoNCE over the three view pairs.

    ``emb[view]`` is a ``[B, H]`` L2-normalised tensor; row i of every view is
    the same recipe. ``fn_pairs`` are off-diagonal (i, j) false-negative pairs
    masked to -inf in every logits matrix.
    """
    import torch
    from torch.nn import functional as torch_f

    b = next(iter(emb.values())).shape[0]
    targets = torch.arange(b, device=next(iter(emb.values())).device)
    mask = None
    if fn_pairs:
        mask = torch.zeros(b, b, dtype=torch.bool, device=targets.device)
        ii = torch.tensor([p[0] for p in fn_pairs], device=targets.device)
        jj = torch.tensor([p[1] for p in fn_pairs], device=targets.device)
        mask[ii, jj] = True
    losses = []
    for a, c in VIEW_PAIRS:
        logits = emb[a] @ emb[c].T / temperature
        if mask is not None:
            logits = logits.masked_fill(mask, float("-inf"))
        losses.append(torch_f.cross_entropy(logits, targets))
        losses.append(torch_f.cross_entropy(logits.T, targets))
    return torch.stack(losses).mean()


def order_aware_info_nce(emb: dict, *, temperature: float, fn_pairs=None,
                         hn_emb=None, hn_valid=None, invariance: bool = False):
    """Week-9 contrastive loss: the P1 three-view InfoNCE plus

    * ``invariance``: a 4th symmetric pair (``emb["ingredients"]``,
      ``emb["ingredients2"]``) -- the same ingredients in a different order must
      embed together;
    * order hard negatives: ``hn_emb`` ``[B, H]`` is, per recipe, the embedding of
      its OWN instructions in a scrambled order. For the title->instructions and
      ingredients->instructions directions it is appended as one extra candidate
      column to that row's logits (``-inf`` where ``hn_valid`` is False), so the
      model must rank the true step order above a scrambled one. The reverse
      (instructions->query) direction has no such column.

    With both switches off this reduces exactly to :func:`multiview_info_nce`.
    """
    import torch
    from torch.nn import functional as torch_f

    first = next(iter(emb.values()))
    b = first.shape[0]
    targets = torch.arange(b, device=first.device)
    mask = None
    if fn_pairs:
        mask = torch.zeros(b, b, dtype=torch.bool, device=first.device)
        ii = torch.tensor([p[0] for p in fn_pairs], device=first.device)
        jj = torch.tensor([p[1] for p in fn_pairs], device=first.device)
        mask[ii, jj] = True

    def _logits(x, y):
        lg = x @ y.T / temperature
        return lg.masked_fill(mask, float("-inf")) if mask is not None else lg

    losses = []
    for a, c in VIEW_PAIRS:
        lg = _logits(emb[a], emb[c])
        if hn_emb is not None and c == "instructions":
            extra = (emb[a] * hn_emb).sum(-1, keepdim=True) / temperature
            if hn_valid is not None:
                extra = extra.masked_fill(~hn_valid.unsqueeze(1), float("-inf"))
            losses.append(torch_f.cross_entropy(torch.cat([lg, extra], dim=1), targets))
        else:
            losses.append(torch_f.cross_entropy(lg, targets))
        losses.append(torch_f.cross_entropy(lg.T, targets))
    if invariance:
        lg = _logits(emb["ingredients"], emb["ingredients2"])
        losses.append(torch_f.cross_entropy(lg, targets))
        losses.append(torch_f.cross_entropy(lg.T, targets))
    return torch.stack(losses).mean()


class _RandState:
    """Capture/restore CPU+CUDA RNG so a re-forward reproduces dropout."""

    def __init__(self):
        import torch

        self.cpu = torch.get_rng_state()
        self.cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        mps = getattr(torch, "mps", None)
        self.mps = (mps.get_rng_state() if mps is not None and torch.backends.mps.is_available()
                    else None)

    def restore(self):
        import torch

        torch.set_rng_state(self.cpu)
        if self.cuda is not None:
            torch.cuda.set_rng_state_all(self.cuda)
        if self.mps is not None:
            torch.mps.set_rng_state(self.mps)


def _encode(encoder, tokenizer, texts, max_length, device, autocast_ctx):
    enc = tokenizer(texts, truncation=True, max_length=max_length,
                    padding=True, return_tensors="pt").to(device)
    with autocast_ctx():
        out = encoder(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"],
                      token_type_ids=enc.get("token_type_ids"))
    return mean_pool(out.last_hidden_state, enc["attention_mask"])


def _view_len(cfg, name: str) -> int:
    """Token cap for a view name. The extra Week-9 views reuse their base view's
    cap: ``ingredients2`` -> ingredients, ``instr_neg`` -> instructions."""
    base = {"ingredients2": "ingredients", "instr_neg": "instructions"}.get(name, name)
    return cfg.view_max_length[base]


def grad_cache_contrastive_step(encoder, tokenizer, batch_views: dict, cfg,
                                device, autocast_ctx, *, weight: float,
                                hn_valid=None) -> float:
    """One GradCache contrastive step; accumulates parameter grads (scaled by
    ``weight``) and returns the (unscaled) loss value.

    1. For each view and chunk: save RNG, embed WITHOUT grad.
    2. Concatenate, enable grad on the embeddings, compute InfoNCE, backward
       -> gradient of the loss w.r.t. every embedding.
    3. For each view and chunk: restore RNG, embed WITH grad, back-propagate
       ``emb · cached_grad`` (a surrogate whose param-gradient equals the true
       one).
    """
    import torch

    titles = batch_views["title"]
    n = len(titles)
    chunk = cfg.contrastive_chunk
    names = list(batch_views)             # VIEWS, plus ingredients2 / instr_neg when used
    states: dict = {v: [] for v in names}
    cached: dict = {}
    with torch.no_grad():
        for v in names:
            parts = []
            for s in range(0, n, chunk):
                states[v].append(_RandState())
                parts.append(_encode(encoder, tokenizer, batch_views[v][s:s + chunk],
                                     _view_len(cfg, v), device, autocast_ctx))
            cached[v] = torch.cat(parts).detach().requires_grad_(True)
    fn_pairs = same_title_pairs(titles) if cfg.mask_same_title else None
    if "ingredients2" in cached or "instr_neg" in cached:
        valid_t = None
        if hn_valid is not None:
            valid_t = torch.as_tensor(list(hn_valid), dtype=torch.bool,
                                      device=cached["title"].device)
        core = {k: v for k, v in cached.items() if k not in ("instr_neg",)}
        loss = order_aware_info_nce(
            core, temperature=cfg.temperature, fn_pairs=fn_pairs,
            hn_emb=cached.get("instr_neg"), hn_valid=valid_t,
            invariance="ingredients2" in cached)
    else:
        loss = multiview_info_nce(cached, temperature=cfg.temperature, fn_pairs=fn_pairs)
    (loss * weight).backward()
    for v in names:
        grads = cached[v].grad
        for k, s in enumerate(range(0, n, chunk)):
            states[v][k].restore()
            emb = _encode(encoder, tokenizer, batch_views[v][s:s + chunk],
                          _view_len(cfg, v), device, autocast_ctx)
            emb.backward(grads[s:s + chunk])
    return float(loss.detach())


# ──────────────────────────────────────────────────────────────────────────────
# Monitoring (val split)
# ──────────────────────────────────────────────────────────────────────────────

def _val_retrieval_mrr(encoder, tokenizer, recs, cfg, device, autocast_ctx) -> float:
    """title->instructions MRR over ``recs`` (val split) with the probe's recipe."""
    import torch

    encoder.eval()
    with torch.no_grad():
        embs = {}
        for v in ("title", "instructions"):
            texts = [view_texts(r)[v] for r in recs]
            parts = [_encode(encoder, tokenizer, texts[s:s + 64], cfg.view_max_length[v],
                             device, autocast_ctx) for s in range(0, len(texts), 64)]
            embs[v] = torch.cat(parts)
        sims = embs["title"] @ embs["instructions"].T
        true = sims.diagonal().unsqueeze(1)
        ranks = 1 + (sims > true).sum(1)
        mrr = float((1.0 / ranks.float()).mean())
    encoder.train()
    return mrr


def _val_mlm_loss(model, tokenizer, docs, cfg, device, autocast_ctx) -> float:
    """MLM loss on fixed val docs with a FIXED masking seed — identical masks
    for every arm, so this number IS comparable across arms."""
    import torch
    from transformers import DataCollatorForLanguageModeling

    coll = DataCollatorForLanguageModeling(
        tokenizer=tokenizer, mlm=True, mlm_probability=cfg.mlm_probability,
        mask_replace_prob=cfg.mask_replace_prob,
        random_replace_prob=cfg.random_replace_prob, seed=1234)
    model.eval()
    tot, n = 0.0, 0
    with torch.no_grad():
        for s in range(0, len(docs), 16):
            feats = [dict(tokenizer(d, truncation=True, max_length=cfg.mlm_max_length,
                                    return_special_tokens_mask=True))
                     for d in docs[s:s + 16]]
            batch = {k: v.to(device) for k, v in coll(feats).items()}
            with autocast_ctx():
                out = model(**batch)
            tot += float(out.loss) * len(feats)
            n += len(feats)
    model.train()
    return tot / max(n, 1)


# ──────────────────────────────────────────────────────────────────────────────
# Training loop
# ──────────────────────────────────────────────────────────────────────────────

def _load_init(init_from: str):
    """(tokenizer, MaskedLM model) from a local dir (with optional tokenizer/
    subdir) or a Hub id.

    Off CUDA, attention is loaded as ``eager``: the MPS fused SDPA kernel
    cannot apply dropout under ``no_grad``, which GradCache's first pass needs
    (model in train mode, no grad). CUDA keeps the default fast SDPA, which
    supports dropout either way.
    """
    import torch
    from transformers import AutoModelForMaskedLM, AutoTokenizer

    p = Path(init_from)
    tok_src = str(p / "tokenizer") if (p / "tokenizer").exists() else init_from
    tok = AutoTokenizer.from_pretrained(tok_src)
    kwargs = {} if torch.cuda.is_available() else {"attn_implementation": "eager"}
    model = AutoModelForMaskedLM.from_pretrained(init_from, **kwargs)
    if model.get_input_embeddings().weight.shape[0] != len(tok):
        model.resize_token_embeddings(len(tok))
    return tok, model


def _build_aux_batches(tokenizer, recs, cfg, rng, device):
    """(grounding batch, swap batch) tensors from candidate records; records with
    no usable step are skipped. Either may be ``None`` if too few examples."""
    from src.training import grounding as grd

    out = {}
    for kind in ("ground", "swap"):
        enc = []
        for r in recs:
            ex = grd.build_example(r, rng, kind, p_swap=cfg.p_swap)
            if ex is not None:
                enc.append(grd.encode_example(tokenizer, ex, cfg.grounding_max_length))
            if len(enc) >= cfg.grounding_batch_size:
                break
        out[kind] = enc
    return out


def _aux_step(model, encoder, heads, tokenizer, recs, cfg, step, device, autocast_ctx):
    """One accumulating optimizer-step's worth of grounding + swap loss."""
    from src.training import grounding as grd

    rng = random.Random(cfg.seed * 1_000_003 + step)
    enc = _build_aux_batches(tokenizer, recs, cfg, rng, device)
    gval = sval = 0.0
    for kind, weight, loss_fn in (("ground", cfg.grounding_weight, grd.grounding_loss),
                                  ("swap", cfg.swap_weight, grd.swap_loss)):
        items = enc[kind]
        if weight <= 0 or not items:
            continue
        n_micro = max(1, len(items) // cfg.grounding_micro_batch)
        for m in range(n_micro):
            sub = items[m * cfg.grounding_micro_batch:(m + 1) * cfg.grounding_micro_batch]
            if not sub:
                continue
            batch = {k: v.to(device) for k, v in grd.collate(sub, tokenizer.pad_token_id).items()}
            with autocast_ctx():
                hidden = encoder(input_ids=batch["input_ids"],
                                 attention_mask=batch["attention_mask"]).last_hidden_state
                loss = loss_fn(heads, hidden, batch)
            (loss * weight / n_micro).backward()
            if kind == "ground":
                gval += float(loss.detach()) / n_micro
            else:
                sval += float(loss.detach()) / n_micro
    return gval, sval


def _val_aux(model, encoder, heads, tokenizer, val, cfg, device, autocast_ctx, n=300):
    """Grounding F1 and swap detection accuracy/recall on val records, with a
    FIXED seed (identical examples at every eval)."""
    import torch

    from src.training import grounding as grd


    model.eval()
    heads.eval()
    res = {}
    with torch.no_grad():
        for kind in ("ground", "swap"):
            rng = random.Random(777)
            enc = []
            for r in val:
                ex = grd.build_example(r, rng, kind, p_swap=0.5)
                if ex is not None:
                    enc.append(grd.encode_example(tokenizer, ex, cfg.grounding_max_length))
                if len(enc) >= n:
                    break
            tp = fp = fn = tn = 0
            for s in range(0, len(enc), 32):
                batch = {k: v.to(device) for k, v in
                         grd.collate(enc[s:s + 32], tokenizer.pad_token_id).items()}
                with autocast_ctx():
                    hidden = encoder(input_ids=batch["input_ids"],
                                     attention_mask=batch["attention_mask"]).last_hidden_state
                    if kind == "ground":
                        lg, y, ok = (grd.grounding_logits(heads, hidden, batch),
                                     batch["ing_labels"], batch["ing_valid"])
                    else:
                        lg, y, ok = (grd.swap_logits(heads, hidden, batch),
                                     batch["mention_labels"], batch["mention_valid"])
                pred, yy = (lg > 0)[ok], (y > 0.5)[ok]
                tp += int((pred & yy).sum())
                fp += int((pred & ~yy).sum())
                fn += int((~pred & yy).sum())
                tn += int((~pred & ~yy).sum())
            prec = tp / max(tp + fp, 1)
            rec_ = tp / max(tp + fn, 1)
            f1 = 2 * prec * rec_ / max(prec + rec_, 1e-9)
            if kind == "ground":
                res["val_ground_f1"] = round(f1, 4)
            else:
                res["val_swap_acc"] = round((tp + tn) / max(tp + fp + fn + tn, 1), 4)
                res["val_swap_recall"] = round(rec_, 4)
    return res


# ──────────────────────────────────────────────────────────────────────────────
# Week-9: cross-encoded, partial-order-aware step-order loss
# ──────────────────────────────────────────────────────────────────────────────

def build_sop_batch(recs: list[dict], rng: random.Random, n_pairs: int, *,
                    soft_independent: bool) -> list[dict]:
    """Up to ``n_pairs`` consecutive-step examples sampled from ``recs``.

    Each example: ``{"a","b","correct","target","group"}``. ``correct`` is the
    coin-flipped true/swapped label from ``objectives.build_sop_examples``;
    ``target`` is that label, EXCEPT for weakly-independent pairs (parallel-time
    marker, or no shared ingredient and no back-reference) where it is 0.5 when
    ``soft_independent`` -- the model is not punished either way for calling an
    order-free pair unordered. ``group`` in {marker, weak, dependent} is used for
    the noise report only.
    """
    from src.training.objectives import build_sop_examples
    from src.training.order_aware import classify_pair, clean_ingredients, sop_group

    pool: list[dict] = []
    for r in recs:
        steps = [t for t in (_s(x) for x in r.get("steps") or []) if t]
        if len(steps) < 2:
            continue
        names = [n.lower() for n in clean_ingredients(r)]
        for ex in build_sop_examples(r.get("id"), steps, rng=rng):
            info = classify_pair(ex.step_a, ex.step_b, names)
            group = sop_group(info)
            target = 0.5 if (soft_independent and info["weak"]) else float(ex.correct_order)
            pool.append({"a": ex.step_a, "b": ex.step_b, "correct": bool(ex.correct_order),
                         "target": target, "group": group})
    rng.shuffle(pool)
    return pool[:n_pairs]


def _sop_logits(encoder, head, tokenizer, batch: list[dict], max_length: int, device,
                autocast_ctx):
    """``[CLS] a [SEP] b [SEP]`` cross-encoded; logit that the pair is in order."""
    enc = tokenizer([x["a"] for x in batch], [x["b"] for x in batch], truncation=True,
                    max_length=max_length, padding=True, return_tensors="pt").to(device)
    with autocast_ctx():
        out = encoder(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"],
                      token_type_ids=enc.get("token_type_ids"))
    return head(out.last_hidden_state[:, 0].float()).squeeze(-1)


def _sop_step(encoder, head, tokenizer, recs, cfg, step, device, autocast_ctx):
    """One step of SOP loss (accumulates grads, scaled by ``sop_weight``).
    Returns ``(loss, {group: (n_correct, n)})`` for the running noise report."""
    import torch
    from torch.nn import functional as torch_f

    rng = random.Random(cfg.seed * 2_000_003 + step)
    batch = build_sop_batch(recs, rng, cfg.sop_pairs, soft_independent=cfg.sop_soft_independent)
    if not batch:
        return 0.0, {}
    logits = _sop_logits(encoder, head, tokenizer, batch, cfg.sop_max_length, device, autocast_ctx)
    target = torch.tensor([x["target"] for x in batch], device=logits.device)
    loss = torch_f.binary_cross_entropy_with_logits(logits, target)
    (loss * cfg.sop_weight).backward()
    pred = (logits.detach() > 0).cpu().tolist()
    groups: dict[str, list[int]] = {}
    for x, pr in zip(batch, pred):
        g = groups.setdefault(x["group"], [0, 0])
        g[0] += int(pr == x["correct"])
        g[1] += 1
    return float(loss.detach()), {k: (v[0], v[1]) for k, v in groups.items()}


def _val_sop(encoder, head, tokenizer, val, cfg, device, autocast_ctx, n_pairs=900) -> dict:
    """Step-order accuracy on val, split by pair type: the quantified noise report.

    Accuracy is against the (arbitrary, coin-flipped) true/swapped label for every
    group, so weakly-independent pairs are EXPECTED to sit near 0.5 if the model
    learned that they are unordered; ``sop_weak_mean_p`` is the mean predicted
    probability on them (0.5 = fully uncertain).
    """
    import torch

    rng = random.Random(4242)
    batch = build_sop_batch(val, rng, n_pairs, soft_independent=cfg.sop_soft_independent)
    head.eval()
    res: dict = {}
    probs: list[float] = []
    with torch.no_grad():
        for i in range(0, len(batch), 64):
            chunk = batch[i:i + 64]
            probs += torch.sigmoid(_sop_logits(encoder, head, tokenizer, chunk,
                                               cfg.sop_max_length, device, autocast_ctx)).cpu().tolist()
    head.train()
    for grp in ("dependent", "weak", "marker"):
        idx = [i for i, x in enumerate(batch) if x["group"] == grp]
        res[f"sop_acc_{grp}"] = (round(sum((probs[i] > 0.5) == batch[i]["correct"] for i in idx)
                                       / len(idx), 4) if idx else None)
        res[f"sop_n_{grp}"] = len(idx)
    weak = [probs[i] for i, x in enumerate(batch) if x["group"] in ("weak", "marker")]
    res["sop_weak_mean_p"] = round(sum(weak) / len(weak), 4) if weak else None
    return res


def _val_order_mrr(encoder, tokenizer, recs, cfg, device, autocast_ctx, n=300,
                   n_shuffles=4) -> float:
    """Rank the TRUE instruction order among itself + ``n_shuffles`` scrambled
    orders by cosine to the (title + ingredients) embedding; MRR on val.
    Chance with 5 candidates is (1 + 1/2 + 1/3 + 1/4 + 1/5) / 5 = 0.457. Exact
    ties (two orders that truncate to the same tokens) count as half a rank."""
    import torch

    from src.training.order_aware import clean_ingredients, clean_steps

    encoder.eval()
    rr: list[float] = []
    with torch.no_grad():
        used = 0
        for i, r in enumerate(recs):
            steps = clean_steps(r)
            if len(steps) < 3:
                continue
            rng = random.Random(555_000 + i)
            texts = [" ".join(steps)]
            seen = {tuple(range(len(steps)))}
            guard = 0
            while len(texts) < 1 + n_shuffles and guard < 50:
                guard += 1
                perm = list(range(len(steps)))
                rng.shuffle(perm)
                if tuple(perm) in seen:
                    continue
                seen.add(tuple(perm))
                texts.append(" ".join(steps[k] for k in perm))
            if len(texts) < 1 + n_shuffles:
                continue
            ctx = f"{_s(r.get('title'))} Ingredients: {', '.join(clean_ingredients(r))}"
            q = _encode(encoder, tokenizer, [ctx], 128, device, autocast_ctx)
            c = _encode(encoder, tokenizer, texts, cfg.view_max_length["instructions"],
                        device, autocast_ctx)
            sims = (q @ c.T).squeeze(0)
            true = sims[0]
            rank = 1 + int((sims[1:] > true).sum()) + 0.5 * int((sims[1:] == true).sum())
            rr.append(1.0 / rank)
            used += 1
            if used >= n:
                break
    encoder.train()
    return float(sum(rr) / max(len(rr), 1))


def run_p1(cfg: ContrastiveConfig, *, max_train_records: int | None = None,
           max_steps: int | None = None) -> dict:
    """Train one P1 arm. ``max_train_records`` / ``max_steps`` are smoke hooks."""
    import contextlib

    import torch
    from transformers import DataCollatorForLanguageModeling, get_linear_schedule_with_warmup

    from src.utils.reproducibility import set_seed

    steps = max_steps or cfg.max_steps
    set_seed(cfg.seed)
    device = (torch.device("cuda") if torch.cuda.is_available() else
              torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu"))
    use_bf16 = cfg.bf16 and device.type == "cuda"

    def autocast_ctx():
        return (torch.autocast("cuda", dtype=torch.bfloat16) if use_bf16
                else contextlib.nullcontext())

    logger.info("[%s] loading %s on %s ...", cfg.name, cfg.init_from, device)
    tokenizer, model = _load_init(cfg.init_from)
    model.to(device)
    model.train()
    encoder = model.base_model

    cap = max_train_records or cfg.max_train_records
    train = load_multiview(cfg.train_file, cap)
    val = load_multiview(cfg.val_file, max(cfg.n_eval_mlm_docs, cfg.n_eval_retrieval))
    logger.info("[%s] %d train / %d val records.", cfg.name, len(train), len(val))
    val_docs = [render_mlm_text(r) for r in val[:cfg.n_eval_mlm_docs]]
    val_retr = val[:cfg.n_eval_retrieval]

    # Shared data order: the SAME seed gives every arm identical batches.
    data_rng = random.Random(cfg.seed)
    mlm_order = list(range(len(train)))
    con_order = list(range(len(train)))
    data_rng.shuffle(mlm_order)
    data_rng.shuffle(con_order)

    def take(order, pos, k):
        idx = [order[(pos + i) % len(order)] for i in range(k)]
        return [train[i] for i in idx]

    collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer, mlm=True, mlm_probability=cfg.mlm_probability,
        mask_replace_prob=cfg.mask_replace_prob,
        random_replace_prob=cfg.random_replace_prob, seed=cfg.seed)

    no_decay = ("bias", "LayerNorm.weight", "LayerNorm.bias")
    groups = [
        {"params": [p for n, p in model.named_parameters() if not any(x in n for x in no_decay)],
         "weight_decay": cfg.weight_decay},
        {"params": [p for n, p in model.named_parameters() if any(x in n for x in no_decay)],
         "weight_decay": 0.0},
    ]

    from src.training import grounding as grd

    use_aux = cfg.grounding_weight > 0 or cfg.swap_weight > 0
    heads = None
    if use_aux:
        heads = grd.make_heads(model.config.hidden_size).to(device)
        heads.train()
        groups.append({"params": list(heads.parameters()), "weight_decay": cfg.weight_decay})
    gr_order = list(range(len(train)))
    random.Random(cfg.seed + 1).shuffle(gr_order)

    sal_collator = None
    if cfg.salience_masking:
        from src.training.span_masking import SalienceSpanCollator, load_salience_index

        index = load_salience_index(cfg.salience_table)
        sal_collator = SalienceSpanCollator(
            tokenizer, index, base_prob=cfg.mlm_probability,
            max_prob=cfg.entity_mlm_probability_max, mask_replace_prob=cfg.mask_replace_prob,
            random_replace_prob=cfg.random_replace_prob, max_length=cfg.mlm_max_length,
            seed=cfg.seed)
        logger.info("[%s] salience masking: %d entity terms indexed.", cfg.name, len(index))

    sop_head = None
    sop_order: list[int] = []
    if cfg.sop_weight > 0:
        sop_head = torch.nn.Linear(model.config.hidden_size, 1).to(device)
        sop_head.train()
        groups.append({"params": list(sop_head.parameters()), "weight_decay": cfg.weight_decay})
        sop_order = list(range(len(train)))
        random.Random(cfg.seed + 2).shuffle(sop_order)
    optim = torch.optim.AdamW(groups, lr=cfg.learning_rate)
    sched = get_linear_schedule_with_warmup(optim, int(steps * cfg.warmup_ratio), steps)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    history: list[dict] = []
    n_micro = cfg.mlm_batch_size // cfg.mlm_micro_batch
    t0 = time.time()
    run_mlm = run_con = run_gr = run_sw = run_sop = 0.0
    sop_hits: dict[str, list[int]] = {}
    for step in range(1, steps + 1):
        optim.zero_grad(set_to_none=True)
        mlm_val = 0.0
        if sal_collator is not None:
            # Curriculum: 0 -> 1 linearly over the first curriculum_fraction of the run.
            sal_collator.curriculum = min(1.0, step / max(cfg.curriculum_fraction * steps, 1.0))
        if cfg.mlm_weight > 0:
            docs = take(mlm_order, (step - 1) * cfg.mlm_batch_size, cfg.mlm_batch_size)
            shuf_rng = random.Random(cfg.seed * 104_729 + step) if cfg.ingredient_shuffle else None
            for m in range(n_micro):
                sub = docs[m * cfg.mlm_micro_batch:(m + 1) * cfg.mlm_micro_batch]
                # With ingredient_shuffle on, each MLM document's ingredient list is
                # shuffled with probability 0.5 (the other half keep the original order).
                texts = [render_mlm_text(r, shuf_rng if (shuf_rng is not None
                                                         and shuf_rng.random() < 0.5) else None)
                         for r in sub]
                if sal_collator is not None:
                    batch = {k: v.to(device) for k, v in sal_collator(texts).items()}
                else:
                    feats = [dict(tokenizer(t, truncation=True, max_length=cfg.mlm_max_length,
                                            return_special_tokens_mask=True)) for t in texts]
                    batch = {k: v.to(device) for k, v in collator(feats).items()}
                with autocast_ctx():
                    loss = model(**batch).loss
                (loss * cfg.mlm_weight / n_micro).backward()
                mlm_val += float(loss.detach()) / n_micro
        con_val = 0.0
        if cfg.contrastive_weight > 0:
            recs = take(con_order, (step - 1) * cfg.contrastive_batch_size,
                        cfg.contrastive_batch_size)
            if cfg.ingredient_shuffle or cfg.ingredient_invariance or cfg.order_hard_negatives:
                from src.training import order_aware as oa

                orng = random.Random(cfg.seed * 7_919 + step)
                views = {"title": [], "ingredients": [], "instructions": []}
                ing2: list[str] = []
                for r in recs:
                    base = view_texts(r)                      # unshuffled title / instructions
                    ing_list = oa.clean_ingredients(r)
                    if cfg.ingredient_shuffle:
                        ing_list = oa.shuffled_copy(ing_list, orng)
                    views["title"].append(base["title"])
                    views["instructions"].append(base["instructions"])
                    views["ingredients"].append(", ".join(ing_list))
                    if cfg.ingredient_invariance:
                        ing2.append(", ".join(oa.shuffled_copy(oa.clean_ingredients(r), orng,
                                                               avoid=ing_list)))
                hn_valid = None
                if cfg.ingredient_invariance:
                    views["ingredients2"] = ing2
                if cfg.order_hard_negatives:
                    neg, hn_valid = oa.build_order_negatives(
                        recs, orng, tokenizer, min_steps=cfg.hn_min_steps,
                        min_kendall=cfg.hn_min_kendall,
                        max_length=cfg.view_max_length["instructions"])
                    views["instr_neg"] = neg
                con_val = grad_cache_contrastive_step(
                    encoder, tokenizer, views, cfg, device, autocast_ctx,
                    weight=cfg.contrastive_weight, hn_valid=hn_valid)
            else:
                views = {v: [view_texts(r)[v] for r in recs] for v in VIEWS}
                con_val = grad_cache_contrastive_step(
                    encoder, tokenizer, views, cfg, device, autocast_ctx,
                    weight=cfg.contrastive_weight)
        gr_val = sw_val = 0.0
        if use_aux:
            pool = take(gr_order, (step - 1) * cfg.grounding_batch_size * 2,
                        cfg.grounding_batch_size * 2)
            gr_val, sw_val = _aux_step(model, encoder, heads, tokenizer, pool, cfg, step,
                                       device, autocast_ctx)
        sop_val = 0.0
        if sop_head is not None:
            pool = take(sop_order, (step - 1) * cfg.sop_pairs, cfg.sop_pairs)
            sop_val, hits = _sop_step(encoder, sop_head, tokenizer, pool, cfg, step, device,
                                      autocast_ctx)
            for g, (c_, n_) in hits.items():
                acc_ = sop_hits.setdefault(g, [0, 0])
                acc_[0] += c_
                acc_[1] += n_
        extra_params = ((list(heads.parameters()) if heads is not None else [])
                        + (list(sop_head.parameters()) if sop_head is not None else []))
        torch.nn.utils.clip_grad_norm_(list(model.parameters()) + extra_params, cfg.max_grad_norm)
        optim.step()
        sched.step()
        run_mlm += mlm_val
        run_con += con_val
        run_gr += gr_val
        run_sw += sw_val
        run_sop += sop_val

        if step % cfg.log_every == 0 or step == steps:
            k = cfg.log_every if step % cfg.log_every == 0 else step % cfg.log_every
            el = time.time() - t0
            logger.info("[%s] step %d/%d mlm=%.4f con=%.4f gr=%.4f sw=%.4f sop=%.4f "
                        "lr=%.2e %.2f steps/s", cfg.name, step, steps, run_mlm / k,
                        run_con / k, run_gr / k, run_sw / k, run_sop / k,
                        sched.get_last_lr()[0], step / el)
            if sal_collator is not None:
                logger.info("[%s]   salience c=%.2f %s", cfg.name, sal_collator.curriculum,
                            {a: round(b, 4) for a, b in sal_collator.stats().items()})
            if sop_hits:
                logger.info("[%s]   train SOP acc %s", cfg.name,
                            {g: f"{c_ / max(n_, 1):.3f} (n={n_})" for g, (c_, n_) in sop_hits.items()})
                sop_hits = {}
            run_mlm = run_con = run_gr = run_sw = run_sop = 0.0
        if step % cfg.eval_every == 0 or step == steps:
            rec = {"step": step,
                   "val_mlm_loss": round(_val_mlm_loss(model, tokenizer, val_docs, cfg,
                                                       device, autocast_ctx), 4),
                   "val_title_to_instr_mrr": round(_val_retrieval_mrr(
                       encoder, tokenizer, val_retr, cfg, device, autocast_ctx), 4)}
            rec["val_order_mrr"] = round(_val_order_mrr(encoder, tokenizer, val_retr, cfg,
                                                        device, autocast_ctx), 4)
            if use_aux:
                rec.update(_val_aux(model, encoder, heads, tokenizer, val, cfg, device,
                                    autocast_ctx))
                model.train()
                heads.train()
            if sop_head is not None:
                rec.update(_val_sop(encoder, sop_head, tokenizer, val, cfg, device, autocast_ctx))
            history.append(rec)
            logger.info("[%s] EVAL %s", cfg.name, rec)

    elapsed = time.time() - t0
    out = Path(cfg.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out))
    tokenizer.save_pretrained(str(out / "tokenizer"))
    if heads is not None:
        torch.save(heads.state_dict(), out / "grounding_heads.pt")
    if sop_head is not None:
        torch.save(sop_head.state_dict(), out / "sop_head.pt")
    results = {
        "arm": cfg.name, "init_from": cfg.init_from,
        "contrastive_weight": cfg.contrastive_weight,
        "grounding_weight": cfg.grounding_weight, "swap_weight": cfg.swap_weight,
        "sop_weight": cfg.sop_weight, "salience_masking": cfg.salience_masking,
        "steps": steps,
        "wall_clock_seconds": round(elapsed, 1),
        "steps_per_second": round(steps / elapsed, 3),
        "peak_gpu_memory_allocated_mb": (round(torch.cuda.max_memory_allocated() / 2**20, 1)
                                         if torch.cuda.is_available() else None),
        "final": history[-1] if history else None,
        "history": history,
        "config": asdict(cfg), "config_hash": cfg.config_hash(),
    }
    (out / "training_metadata.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    logger.info("[%s] done in %.1fs -> %s", cfg.name, elapsed, out)
    return results


__all__ = [
    "ContrastiveConfig", "VIEWS", "VIEW_PAIRS", "check_arms_matched", "load_multiview",
    "mean_pool", "multiview_info_nce", "normalize_title", "plan_p1", "render_mlm_text",
    "run_p1", "same_title_pairs", "view_texts", "grad_cache_contrastive_step",
    "order_aware_info_nce", "build_sop_batch",
]
