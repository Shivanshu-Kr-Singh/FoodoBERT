"""Frozen-encoder embedding for the label-free probes (Phase 1 / E5).

The retrieval and step-order probes both need the SAME thing: a fixed-length
vector for a piece of recipe text from a model's FROZEN encoder, with no
fine-tuning. Factoring it here guarantees both probes embed text identically
and that every model is treated the same way.

Embedding recipe (matches the research report's Appendix B.4 so the numbers
are comparable to the report's zero-shot probe results):

* load the model's base encoder with ``AutoModel.from_pretrained`` (NOT a task
  head) via the registry's approved loading path;
* mean-pool the last hidden state over the attention mask (so padding tokens
  do not dilute the vector) — mean pooling, not the ``[CLS]`` token, because
  MLM-only encoders have no sentence-level ``[CLS]`` training signal;
* L2-normalise, so a dot product is a cosine similarity.

Plain text only: the FoodoBERT structural markers (``[RECIPE]`` etc.) are NOT
added, so this is a fair cross-model comparison of the raw encoder, not a test
of one model's own input format.

Lazily imports torch/transformers inside functions, so importing this module
needs neither (same convention as the rest of ``src/evaluation``).
"""

from __future__ import annotations

import logging

logger = logging.getLogger("phase1.encode")


def pick_device():
    """Best available device: CUDA, else MPS (Mac), else CPU. Returned as a
    ``torch.device`` (torch imported lazily)."""
    import torch

    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_encoder(model_key: str):
    """Load ``(tokenizer, encoder)`` for one registered model, where
    ``encoder`` is the bare ``AutoModel`` (no task head). Reuses the registry's
    loading path so each model's own tokenizer-subdir / local-weights handling
    is identical to every other use in the harness."""
    from transformers import AutoModel

    from src.evaluation.model_registry import get_model_spec

    spec = get_model_spec(model_key)
    # load_model_and_tokenizer returns a *MaskedLM* model; we only need its
    # encoder. Re-load the encoder directly from the same source so we get a
    # plain AutoModel (base encoder) with the model's own tokenizer.
    from pathlib import Path

    from transformers import AutoTokenizer

    if spec.is_local_dir:
        path = Path(spec.source)
        if not path.exists():
            raise FileNotFoundError(
                f"{spec.label}: expected local weights at {path}. "
                + ("Run scripts/fetch_external_models.sh for CookBERT."
                   if spec.key == "cookbert"
                   else "Copy the FoodoBERT-v1 checkpoint from the GPU server.")
            )
        tok_dir = path / "tokenizer"
        tok_src = str(tok_dir) if tok_dir.exists() else str(path)
        tokenizer = AutoTokenizer.from_pretrained(tok_src)
        encoder = AutoModel.from_pretrained(str(path))
    else:
        tokenizer = AutoTokenizer.from_pretrained(spec.source)
        encoder = AutoModel.from_pretrained(spec.source)
    # An MLM checkpoint may carry more embedding rows than the tokenizer if the
    # head was resized; keep encoder and tokenizer consistent for safety.
    if encoder.get_input_embeddings().weight.shape[0] != len(tokenizer):
        encoder.resize_token_embeddings(len(tokenizer))
    return tokenizer, encoder


def embed_texts(
    tokenizer,
    encoder,
    texts: list[str],
    *,
    device=None,
    batch_size: int = 64,
    max_length: int = 256,
):
    """Mean-pooled, L2-normalised embeddings for ``texts`` (a NumPy array of
    shape ``(len(texts), hidden)``).

    Args:
        tokenizer/encoder: from :func:`load_encoder`.
        texts: plain strings (no structural markers).
        device: a ``torch.device``; defaults to :func:`pick_device`.
        batch_size: encode in batches of this many texts.
        max_length: truncate each text to this many tokens (the report used
            64 for titles, 128 for ingredient lists, 256 for instructions; the
            caller passes the per-view value).

    No gradients are computed (``torch.no_grad`` + ``encoder.eval()``).
    """
    import numpy as np
    import torch

    device = device or pick_device()
    encoder.eval()
    encoder.to(device)
    out = np.empty((len(texts), encoder.config.hidden_size), dtype=np.float32)
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            batch = texts[start:start + batch_size]
            enc = tokenizer(
                batch, truncation=True, max_length=max_length,
                padding=True, return_tensors="pt",
            )
            enc = {k: v.to(device) for k, v in enc.items()}
            hidden = encoder(**enc).last_hidden_state  # (B, T, H)
            mask = enc["attention_mask"].unsqueeze(-1).to(hidden.dtype)  # (B, T, 1)
            summed = (hidden * mask).sum(dim=1)
            counts = mask.sum(dim=1).clamp(min=1e-9)
            mean = summed / counts
            mean = torch.nn.functional.normalize(mean, p=2, dim=1)
            out[start:start + len(batch)] = mean.cpu().numpy()
    return out
