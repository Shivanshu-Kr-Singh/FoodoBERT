"""FoodoBERT v1 domain-adaptive pretraining (Week 8).

Straight Masked-Language-Modeling continued-pretraining of ``bert-base-uncased``
on the Week-4 culinary corpus. The architecture is unchanged; only the weights
are updated to specialise in culinary language.

Two entry points:

* :func:`plan_dapt` — assembles the full training **plan** (step/token budget,
  effective batch, ETA, metadata template) WITHOUT importing torch or touching
  the model. Safe to run on the Mac; used by the dry-run CLI.
* :func:`run_dapt` — the actual trainer (lazy-imports torch/transformers
  Trainer). Resizes embeddings for the special tokens, builds TrainingArguments
  from the config, trains with dynamic masking + early stopping, saves the
  checkpoint + tokenizer + ``training_metadata.json``. **Run on the GPU server.**

The GATE (FoodoBERT-v1 val loss < BERT-base) is evaluated after training.
"""

from __future__ import annotations

import json
import logging
import math
import time
from pathlib import Path

from src.training.config import DaptConfig
from src.training.data import count_corpus_lines

logger = logging.getLogger("week8.pretrain")

# Rough sustained MLM throughput for BERT-base on the lab GPU (RTX PRO 5000
# Blackwell, bf16), used only for ETA estimation in the plan. See
# docs/week8_time_estimate.md.
_TOKENS_PER_SEC_FREE = 18_000.0      # scenario A (GPU free)
_TOKENS_PER_SEC_SHARED = 8_000.0     # scenario B (GPU shared with vLLM)


def plan_dapt(config: DaptConfig, *, avg_tokens_per_doc: float | None = None) -> dict:
    """Compute the training plan (budget + ETA) without importing torch.

    Args:
        config: the DAPT config.
        avg_tokens_per_doc: optional measured average tokens per training
            document (from Week 4 stats). If None, uses a conservative estimate
            derived from max_length.

    Returns:
        A plan dict: corpus sizes, steps, token budget, effective batch, and
        wall-clock ETA for the free vs shared GPU scenarios.
    """
    n_train = count_corpus_lines(config.data.train_file)
    n_val = count_corpus_lines(config.data.val_file)

    t = config.training
    eff_batch = t.effective_batch_size
    steps_per_epoch = math.ceil(n_train / eff_batch) if n_train else 0
    # A fixed-step continuation (Phase-3 max_steps) governs the budget when set;
    # otherwise the epoch-based count applies (Week-8 behaviour).
    if t.max_steps is not None:
        total_steps = t.max_steps
    else:
        total_steps = steps_per_epoch * t.num_train_epochs
    warmup_steps = int(total_steps * t.warmup_ratio)

    # Token budget. Week 4 measured ~172 avg tokens/doc for the structured
    # variant; cap by max_length. For a fixed-step continuation the budget is
    # steps x effective_batch x avg_tokens_per_doc (docs seen = steps x batch),
    # not epochs over the whole corpus.
    if avg_tokens_per_doc is None:
        avg_tokens_per_doc = min(172.0, float(config.data.max_length))
    tokens_per_epoch = n_train * avg_tokens_per_doc
    if t.max_steps is not None:
        total_tokens = total_steps * eff_batch * avg_tokens_per_doc
    else:
        total_tokens = tokens_per_epoch * t.num_train_epochs

    def _eta_hours(tps: float) -> float:
        return round(total_tokens / tps / 3600.0, 1) if total_tokens else 0.0

    return {
        "n_train_docs": n_train,
        "n_val_docs": n_val,
        "max_length": config.data.max_length,
        "avg_tokens_per_doc": avg_tokens_per_doc,
        "effective_batch_size": eff_batch,
        "per_device_batch_size": t.per_device_train_batch_size,
        "gradient_accumulation_steps": t.gradient_accumulation_steps,
        "epochs": t.num_train_epochs,
        "steps_per_epoch": steps_per_epoch,
        "total_steps": total_steps,
        "warmup_steps": warmup_steps,
        "tokens_per_epoch": int(tokens_per_epoch),
        "total_tokens": int(total_tokens),
        "precision": "bf16" if t.bf16 else ("fp16" if t.fp16 else "fp32"),
        "eta_hours_gpu_free": _eta_hours(_TOKENS_PER_SEC_FREE),
        "eta_hours_gpu_shared": _eta_hours(_TOKENS_PER_SEC_SHARED),
    }


def check_compute_matched(config_a: DaptConfig, config_b: DaptConfig) -> dict:
    """Verify two training arms are compute-matched (Week 7 task 5).

    Two arms (e.g. baseline vs FoodoBERT) are comparable only if they see the
    same token budget: same corpus, max_length, effective batch, and epochs ⇒
    the same total steps and tokens. This returns a report listing each
    compute-relevant field and whether the two configs agree. If they match,
    any downstream difference is attributable to the model/objectives, not to
    extra data or training.
    """
    plan_a = plan_dapt(config_a)
    plan_b = plan_dapt(config_b)
    fields = {
        "train_file": (config_a.data.train_file, config_b.data.train_file),
        "max_length": (config_a.data.max_length, config_b.data.max_length),
        "effective_batch_size": (
            config_a.training.effective_batch_size,
            config_b.training.effective_batch_size,
        ),
        "num_train_epochs": (
            config_a.training.num_train_epochs,
            config_b.training.num_train_epochs,
        ),
        "total_steps": (plan_a["total_steps"], plan_b["total_steps"]),
        "total_tokens": (plan_a["total_tokens"], plan_b["total_tokens"]),
        "precision": (plan_a["precision"], plan_b["precision"]),
    }
    comparison = {
        k: {"arm_a": a, "arm_b": b, "match": a == b}
        for k, (a, b) in fields.items()
    }
    return {
        "arm_a": config_a.name,
        "arm_b": config_b.name,
        "compute_matched": all(v["match"] for v in comparison.values()),
        "fields": comparison,
    }


def build_metadata(config: DaptConfig, plan: dict, *, status: str) -> dict:
    """Assemble the training_metadata.json contents."""
    return {
        "status": status,                    # NOT_TRAINED | TRAINED
        "model_name": config.name,
        "config_hash": config.config_hash(),
        "base_model": config.model.base_model,
        "objective": "masked_language_modeling",
        "corpus": {
            "variant": config.data.variant,
            "train_file": config.data.train_file,
            "val_file": config.data.val_file,
            "max_length": config.data.max_length,
        },
        "special_tokens": config.model.special_tokens,
        "mlm": {
            "mlm_probability": config.mlm.mlm_probability,
            "whole_word_masking": config.mlm.whole_word_masking,
            "dynamic_masking": True,
        },
        "hyperparameters": {
            "learning_rate": config.training.learning_rate,
            "warmup_ratio": config.training.warmup_ratio,
            "weight_decay": config.training.weight_decay,
            "num_train_epochs": config.training.num_train_epochs,
            "effective_batch_size": config.training.effective_batch_size,
            "precision": plan["precision"],
            "seed": config.training.seed,
        },
        "plan": plan,
        "gate": {
            "criterion": "FoodoBERT-v1 validation loss < bert-base-uncased validation loss on held-out culinary text",
            "status": "PENDING_TRAINING",
        },
    }


def write_metadata(metadata: dict, output_dir: str | Path) -> Path:
    """Write training_metadata.json into the model output directory."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "training_metadata.json"
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(metadata, fh, ensure_ascii=False, indent=1)
    return path


def preprocess_logits_for_metrics(logits, labels):
    """Reduce logits to argmax predictions before they reach ``compute_metrics``.

    The Trainer accumulates every eval batch's logits in memory before calling
    ``compute_metrics``; for MLM that's [batch, seq_len, vocab_size] (~30K-wide
    vocab), which can exhaust GPU/host memory over a full validation pass.
    Taking the argmax here keeps only [batch, seq_len] per batch.
    """
    import torch

    if isinstance(logits, tuple):
        logits = logits[0]
    return torch.argmax(logits, dim=-1)


def compute_mlm_metrics(eval_pred):
    """Compute masked-token accuracy from Trainer eval predictions.

    Lazily imports numpy. The HF Trainer already reports ``eval_loss``; MLM
    perplexity is ``exp(eval_loss)`` and is added in :func:`run_dapt`'s
    post-eval. Here we add top-1 masked-token accuracy over the masked
    positions (label != -100) — this is the "MLM accuracy" the plan asks to
    track during training (plan item 5).

    Expects ``eval_pred.predictions`` to already be argmax'd token ids (see
    :func:`preprocess_logits_for_metrics`, which the Trainer applies before
    predictions are accumulated).
    """
    import numpy as np

    preds, labels = eval_pred
    preds = np.asarray(preds)
    labels = np.asarray(labels)
    mask = labels != -100
    if mask.sum() == 0:
        return {"mlm_accuracy": 0.0}
    correct = (preds[mask] == labels[mask]).sum()
    return {"mlm_accuracy": float(correct) / float(mask.sum())}


def _make_gpu_memory_logging_callback():
    """Build a GPU-memory-logging TrainerCallback.

    The Trainer's callback handler invokes every lifecycle hook
    (``on_train_begin``, ``on_step_end``, etc.) unconditionally on each
    registered callback, so the callback must subclass transformers'
    ``TrainerCallback`` (which provides no-op defaults for every hook) rather
    than being a plain duck-typed class. Built lazily inside :func:`run_dapt`
    where torch/transformers are guaranteed to be available.
    """
    import torch
    from transformers import TrainerCallback

    class GpuMemoryLoggingCallback(TrainerCallback):
        """Logs peak GPU memory usage alongside the Trainer's own log entries.

        The plan explicitly asks to track GPU memory during training (item 5).
        """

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
            logs["gpu_mem_reserved_mb"] = round(
                torch.cuda.max_memory_reserved() / (1024 ** 2), 1
            )
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            logs["gpu_mem_allocated_mb"] = round(
                torch.mps.current_allocated_memory() / (1024 ** 2), 1
            )

    return GpuMemoryLoggingCallback()


def run_dapt(
    config: DaptConfig,
    *,
    resume_from_checkpoint: str | None = None,
    max_train_docs: int | None = None,
    max_val_docs: int | None = None,
) -> dict:
    """Run the actual DAPT training. Requires torch + transformers Trainer.

    This is intended to run on the GPU server. It:
      1. loads bert-base-uncased + tokenizer, registers special tokens,
         resizes the embedding matrix,
      2. builds the tokenized MLM dataset + dynamic-masking collator,
      3. configures TrainingArguments from the config (bf16, grad-accum,
         save/eval cadence, load_best_model_at_end, early stopping),
      4. trains, saves the best checkpoint + tokenizer + metadata,
      5. records final train/val loss and perplexity.

    Args:
        config: the DAPT config (full run or a small-scale smoke config).
        resume_from_checkpoint: resume an interrupted run.
        max_train_docs / max_val_docs: cap the corpus size (Week 7's
            small-scale 1000-recipe end-to-end test uses
            ``max_train_docs=1000``); ``None`` trains on the full corpus.

    Returns the final metrics dict (also written to training_metadata.json).
    """
    import torch  # noqa: F401  (ensures a clear error if torch is missing)
    from transformers import (
        AutoModelForMaskedLM,
        EarlyStoppingCallback,
        Trainer,
        TrainingArguments,
    )

    from src.training.data import (
        build_mlm_dataset,
        load_tokenizer,
        make_mlm_collator,
    )

    t = config.training
    # Phase-3 continuation: start from an existing checkpoint (FoodoBERT-v1)
    # and its tokenizer, instead of re-DAPT'ing bert-base. The checkpoint
    # already has the 4 structural tokens + resized embeddings baked in, so no
    # token-adding/resize is needed on this path.
    init_from = config.model.init_from
    if init_from:
        from pathlib import Path as _Path

        tok_dir = _Path(init_from) / "tokenizer"
        tok_src = str(tok_dir) if tok_dir.exists() else init_from
        logger.info("Continuing from checkpoint %s (tokenizer: %s) ...", init_from, tok_src)
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(tok_src)
        model = AutoModelForMaskedLM.from_pretrained(init_from)
        if model.get_input_embeddings().weight.shape[0] != len(tokenizer):
            model.resize_token_embeddings(len(tokenizer))
    else:
        logger.info("Loading tokenizer + model (%s) ...", config.model.base_model)
        tokenizer = load_tokenizer(config.model.base_model, config.model.special_tokens)
        model = AutoModelForMaskedLM.from_pretrained(config.model.base_model)
        # Make room for the 4 structural tokens added to the tokenizer.
        model.resize_token_embeddings(len(tokenizer))

    logger.info("Building MLM dataset (dynamic_padding=%s) ...", config.data.dynamic_padding)
    if max_train_docs is not None or max_val_docs is not None:
        logger.info("Smoke-test cap: max_train_docs=%s, max_val_docs=%s",
                    max_train_docs, max_val_docs)
    dataset = build_mlm_dataset(
        config.data.train_file, config.data.val_file, tokenizer,
        max_length=config.data.max_length,
        # datasets rejects num_proc=0; 0 dataloader workers means "tokenize
        # in-process" here.
        num_proc=t.dataloader_num_workers or None,
        max_train_docs=max_train_docs,
        max_val_docs=max_val_docs,
        dynamic_padding=config.data.dynamic_padding,
    )
    collator = make_mlm_collator(
        tokenizer, config.mlm.mlm_probability, config.mlm.whole_word_masking,
        mask_replace_prob=config.mlm.mask_replace_prob,
        random_replace_prob=config.mlm.random_replace_prob,
    )

    # The installed transformers version's TrainingArguments has no
    # `warmup_ratio` kwarg (only `warmup_steps`), so convert the plan's
    # "10% of steps" warmup ratio into an absolute step count ourselves. This
    # uses the actual document count that will be trained on (respecting
    # max_train_docs), not the full-corpus plan, so a smoke-test-sized run
    # still gets a sensible (if tiny) warmup.
    n_train_docs = (
        max_train_docs if max_train_docs is not None
        else count_corpus_lines(config.data.train_file)
    )
    steps_per_epoch = math.ceil(n_train_docs / t.effective_batch_size) if n_train_docs else 0
    # A fixed-step continuation (Phase-3) overrides the epoch budget; warmup is
    # taken relative to whichever total governs the run.
    if t.max_steps is not None:
        total_steps = t.max_steps
    else:
        total_steps = steps_per_epoch * t.num_train_epochs
    warmup_steps = max(int(total_steps * t.warmup_ratio), 0)

    args = TrainingArguments(
        output_dir=t.output_dir,
        learning_rate=t.learning_rate,
        warmup_steps=warmup_steps,
        weight_decay=t.weight_decay,
        num_train_epochs=t.num_train_epochs,
        max_steps=t.max_steps if t.max_steps is not None else -1,
        lr_scheduler_type=t.lr_scheduler_type,
        per_device_train_batch_size=t.per_device_train_batch_size,
        per_device_eval_batch_size=t.per_device_eval_batch_size,
        gradient_accumulation_steps=t.gradient_accumulation_steps,
        bf16=t.bf16,
        fp16=t.fp16,
        gradient_checkpointing=t.gradient_checkpointing,
        save_steps=t.save_steps,
        eval_steps=t.eval_steps,
        logging_steps=t.logging_steps,
        save_total_limit=t.save_total_limit,
        eval_strategy=t.evaluation_strategy,
        save_strategy="steps",
        load_best_model_at_end=t.load_best_model_at_end,
        metric_for_best_model=t.metric_for_best_model,
        greater_is_better=t.greater_is_better,
        dataloader_num_workers=t.dataloader_num_workers,
        report_to=t.report_to,
        seed=t.seed,
        # BertForMaskedLM.forward() doesn't accept `offset_mapping`, so the
        # Trainer's default column-pruning would silently drop it before it
        # reaches the whole-word-masking collator (which needs it to know
        # which subword tokens belong to the same original word). Keep all
        # dataset columns; the collator pops offset_mapping/
        # special_tokens_mask before the forward pass, so the model never
        # actually sees them.
        remove_unused_columns=False,
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        data_collator=collator,
        compute_metrics=compute_mlm_metrics,
        preprocess_logits_for_metrics=preprocess_logits_for_metrics,
        callbacks=[EarlyStoppingCallback(
            early_stopping_patience=t.early_stopping_patience,
            early_stopping_threshold=t.early_stopping_threshold,
        )],
    )
    trainer.add_callback(_make_gpu_memory_logging_callback())

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    start = time.time()
    logger.info("Starting DAPT training ...")
    trainer.train(resume_from_checkpoint=resume_from_checkpoint)
    elapsed = time.time() - start

    # Plan deliverable: models/foodobert_v1/{config.json, tokenizer/,
    # model.safetensors, training_metadata.json}. save_model() writes
    # config.json + model.safetensors directly into output_dir; the tokenizer
    # goes into its own tokenizer/ subdirectory rather than mixed in flat.
    trainer.save_model(t.output_dir)
    tokenizer_dir = Path(t.output_dir) / "tokenizer"
    tokenizer.save_pretrained(str(tokenizer_dir))

    eval_metrics = trainer.evaluate()
    eval_loss = eval_metrics.get("eval_loss")
    plan = plan_dapt(config)
    metadata = build_metadata(config, plan, status="TRAINED")
    metadata["results"] = {
        "final_eval_loss": eval_loss,
        "final_perplexity": math.exp(eval_loss) if eval_loss is not None else None,
        "final_mlm_accuracy": eval_metrics.get("eval_mlm_accuracy"),
        "wall_clock_seconds": round(elapsed, 1),
        "peak_gpu_memory_allocated_mb": (
            round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)
            if torch.cuda.is_available() else None
        ),
        "eval_metrics": {k: float(v) for k, v in eval_metrics.items()
                         if isinstance(v, (int, float))},
    }
    # The GATE comparison needs BERT-base's own val loss on the same held-out
    # corpus; comparison happens in notebooks/08_week8_pretrain.py (--gate)
    # once both the baseline and v1 have trained_metadata.json results.
    write_metadata(metadata, t.output_dir)
    logger.info("DAPT complete in %.1fs. eval_loss=%s mlm_accuracy=%s", elapsed,
                eval_loss, eval_metrics.get("eval_mlm_accuracy"))
    return metadata["results"]
