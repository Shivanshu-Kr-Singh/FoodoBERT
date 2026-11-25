"""Shared task-head construction for the Week-10 fine-tuning harness.

Both :mod:`src.evaluation.ner_finetune` (token classification) and
:mod:`src.evaluation.cuisine_finetune` (sequence classification) need the
same two things for every one of the 4 registered models
(``src.evaluation.model_registry.MODEL_SPECS``):

1. the model's pretrained ENCODER, loaded through
   ``model_registry.load_model_and_tokenizer`` — the one approved loading
   path, which already handles each model's own tokenizer-subdirectory
   convention and raises a clear error if local weights (FoodoBERT-v1,
   CookBERT) are missing;
2. a fresh task head (token- or sequence-classification) on top of that
   encoder, with its embedding matrix resized to its OWN tokenizer's vocab
   size — CookBERT (1,229-word vocabulary expansion) and FoodoBERT-v1 (4
   structural special tokens) both carry tokens beyond stock BERT. No
   tokenizer is ever swapped between models.

This module factors that out so the two task modules share one
implementation instead of duplicating it.

Lazily imports torch/transformers inside functions only, so importing this
module does not require either to be installed (same convention as
``src/training/data.py`` and ``src/evaluation/model_registry.py``).
"""

from __future__ import annotations

import copy
import logging

logger = logging.getLogger("week10.head_models")

# BertModel built with add_pooling_layer=False (as inside BertForMaskedLM,
# which is what model_registry.load_model_and_tokenizer always loads) has no
# pooler submodule at all, so its state_dict() never carries pooler weights.
# A *SequenceClassification head's inner encoder DOES have a pooler (used on
# the [CLS] token), so loading the MLM encoder's state dict into it always
# reports exactly these two keys missing. That is expected and benign — the
# pooler simply keeps its fresh random init. Any OTHER missing/unexpected key
# is a real bug (e.g. a genuine architecture mismatch) and must not be
# swallowed silently.
_EXPECTED_MISSING_KEYS = frozenset({"pooler.dense.weight", "pooler.dense.bias"})


def build_head_model(spec, auto_cls, *, num_labels: int, id2label: dict, label2id: dict):
    """Load ``spec``'s encoder (via the registry) and attach a fresh head.

    Args:
        spec: a ``model_registry.ModelSpec``.
        auto_cls: the HF Auto class for the head, e.g.
            ``transformers.AutoModelForTokenClassification`` or
            ``transformers.AutoModelForSequenceClassification``.
        num_labels / id2label / label2id: the task's label schema.

    Returns:
        ``(tokenizer, model)``. ``model`` is a real ``PreTrainedModel`` of
        ``auto_cls``'s resolved type (e.g. ``BertForTokenClassification``),
        its encoder weights copied from the registry's loaded checkpoint and
        a newly (randomly initialised) task head on top.
    """
    from src.evaluation.model_registry import load_model_and_tokenizer

    tokenizer, mlm_model = load_model_and_tokenizer(spec)
    encoder = mlm_model.base_model  # generic PreTrainedModel accessor -> e.g. BertModel

    config = copy.deepcopy(encoder.config)
    config.num_labels = num_labels
    config.id2label = {int(k): v for k, v in id2label.items()}
    config.label2id = dict(label2id)

    model = auto_cls.from_config(config)
    load_result = model.base_model.load_state_dict(encoder.state_dict(), strict=False)
    unexpected_missing = set(load_result.missing_keys) - _EXPECTED_MISSING_KEYS
    if unexpected_missing or load_result.unexpected_keys:
        raise RuntimeError(
            f"{spec.key}: encoder state_dict did not transplant cleanly into "
            f"{auto_cls.__name__}. Unexpected missing keys: {unexpected_missing}; "
            f"unexpected extra keys: {load_result.unexpected_keys}"
        )

    if model.get_input_embeddings().weight.shape[0] != len(tokenizer):
        logger.info(
            "%s: resizing embeddings %d -> %d to match its own tokenizer.",
            spec.key, model.get_input_embeddings().weight.shape[0], len(tokenizer),
        )
        model.resize_token_embeddings(len(tokenizer))

    del mlm_model
    return tokenizer, model


def gpu_memory_logging_callback():
    """Same ``TrainerCallback`` pattern as ``src/training/pretrain.py``'s
    ``GpuMemoryLoggingCallback`` (logs peak GPU/MPS memory alongside the
    Trainer's own log entries). Defined lazily since it needs
    torch/transformers; built fresh per call so each run starts clean."""
    import torch
    from transformers import TrainerCallback

    class GpuMemoryLoggingCallback(TrainerCallback):
        def __init__(self):
            self._torch = torch

        def on_log(self, args, state, control, logs=None, **kwargs):  # noqa: ARG002
            torch = self._torch
            if logs is None:
                return
            if torch.cuda.is_available():
                logs["gpu_mem_allocated_mb"] = round(
                    torch.cuda.max_memory_allocated() / (1024 ** 2), 1
                )
            elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                logs["gpu_mem_allocated_mb"] = round(
                    torch.mps.current_allocated_memory() / (1024 ** 2), 1
                )

    return GpuMemoryLoggingCallback()


def peak_gpu_memory_mb() -> float | None:
    """Peak CUDA memory in MB since the last ``reset_peak_memory_stats()``,
    or ``None`` off-CUDA (mirrors ``src/training/pretrain.py::run_dapt``'s
    final-results computation — MPS has no equivalent peak-memory counter)."""
    import torch

    if torch.cuda.is_available():
        return round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)
    return None


def reset_peak_memory_stats() -> None:
    """Reset CUDA peak-memory tracking if CUDA is available; no-op otherwise."""
    import torch

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
