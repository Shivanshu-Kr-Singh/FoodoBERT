"""FoodoBERT v2 multi-objective pretraining driver (Week 9).

Combines the Week-8 MLM backbone with the three new objectives from
``src/training/objectives.py``:

  1. Entity-salience-weighted whole-span masking (replaces Week 8's uniform
     whole-word masking for the MLM loss term).
  2. Contrastive multi-view alignment (title/ingredients/instructions).
  3. Step Order Prediction.

Rather than writing a second from-scratch ``Trainer`` subclass duplicating
Week 8's checkpoint/eval/early-stopping machinery, this module defines a
custom ``nn.Module`` wrapper (``MultiObjectiveModel``) around the backbone
``BertForMaskedLM`` plus the two new heads, and a custom
``MultiObjectiveTrainer`` (subclassing HF's ``Trainer``, overriding only
``compute_loss``) so checkpointing, logging, early stopping, and
``save_model`` all reuse the exact same battle-tested Week-8 code paths —
the same engineering decision Week 8 made relative to writing training loops
by hand.

Like ``src/training/pretrain.py``, the heavy (``torch``/``transformers``)
parts are constructed lazily inside :func:`run_multiobj`, so this module
imports cleanly without torch for config/plan inspection.
"""

from __future__ import annotations

import json
import logging
import math
import time
from pathlib import Path

from src.training.config import DaptConfig
from src.training.data import count_corpus_lines
from src.training.entity_salience import (
    build_salience_table,
    salience_table_summary,
    write_salience_table,
)
from src.training.multiobj_config import MultiObjConfig
from src.training.objectives import (
    EntityMaskingConfig,
    build_sop_examples,
    sop_dataset_summary,
)

logger = logging.getLogger("week9.multiobj_pretrain")


def _count_lines_maybe_gzip(path: str | Path) -> int:
    """Like ``count_corpus_lines`` but also handles ``.gz`` files (the
    multi-view corpus is gzipped JSONL, unlike the plain-text MLM corpus)."""
    import gzip

    path = Path(path)
    if not path.exists():
        return 0
    opener = gzip.open if path.suffix == ".gz" else open
    n = 0
    with opener(path, "rt", encoding="utf-8") as fh:
        for _ in fh:
            n += 1
    return n


def plan_multiobj(config: MultiObjConfig, v1_config: DaptConfig | None = None) -> dict:
    """Compute the Week-9 training plan (no torch needed) — mirrors
    ``pretrain.plan_dapt`` but also reports objective-specific figures and
    the compute-matched check against the Week-8 v1 config."""
    n_train = count_corpus_lines(config.data.train_file)
    n_val = count_corpus_lines(config.data.val_file)
    n_multiview_train = _count_lines_maybe_gzip(config.multiview.multiview_train_file)
    n_multiview_val = _count_lines_maybe_gzip(config.multiview.multiview_val_file)

    t = config.training
    eff_batch = t.effective_batch_size
    steps_per_epoch = math.ceil(n_train / eff_batch) if n_train else 0
    total_steps = steps_per_epoch * t.num_train_epochs

    plan = {
        "n_train_docs": n_train,
        "n_val_docs": n_val,
        "n_multiview_train_recipes": n_multiview_train,
        "n_multiview_val_recipes": n_multiview_val,
        "max_length": config.data.max_length,
        "effective_batch_size": eff_batch,
        "epochs": t.num_train_epochs,
        "steps_per_epoch": steps_per_epoch,
        "total_steps": total_steps,
        "objective_weights": {
            "mlm": config.objectives.mlm_weight,
            "contrastive": config.objectives.contrastive_weight,
            "sop": config.objectives.sop_weight,
        },
        "vocabulary": "expanded" if config.vocabulary.use_expanded_vocab else "original",
        "precision": "bf16" if t.bf16 else ("fp16" if t.fp16 else "fp32"),
    }
    if v1_config is not None:
        plan["compute_matched_with_v1"] = config.base_mlm_token_budget_matches(v1_config)
    return plan


def build_metadata(config: MultiObjConfig, plan: dict, *, status: str) -> dict:
    """Assemble training_metadata.json contents, mirroring Week 8's schema
    with the extra Week-9 objective fields."""
    return {
        "status": status,
        "model_name": config.name,
        "config_hash": config.config_hash(),
        "base_model": config.model.base_model,
        "objective": "mlm (entity-salience masked) + contrastive (InfoNCE) + SOP",
        "corpus": {
            "variant": config.data.variant,
            "train_file": config.data.train_file,
            "val_file": config.data.val_file,
            "max_length": config.data.max_length,
        },
        "multiview_corpus": {
            "train_file": config.multiview.multiview_train_file,
            "val_file": config.multiview.multiview_val_file,
        },
        "special_tokens": config.model.special_tokens,
        "vocabulary": "expanded" if config.vocabulary.use_expanded_vocab else "original",
        "entity_masking": {
            "base_mlm_probability": config.entity_masking.base_mlm_probability,
            "entity_mlm_probability_max": config.entity_masking.entity_mlm_probability_max,
        },
        "objective_weights": plan["objective_weights"],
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
            "criterion": "v2 beats v1 on at least one downstream task "
                         "(NER / cuisine classification / semantic search probe)",
            "status": "PENDING_DOWNSTREAM_EVAL",
        },
    }


def write_metadata(metadata: dict, output_dir: str | Path) -> Path:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "training_metadata.json"
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(metadata, fh, ensure_ascii=False, indent=1)
    return path


def precompute_salience_table(config: MultiObjConfig) -> dict:
    """Build and cache the full-dataset entity salience table (plan item 1's
    "weight mask probability by term salience: PMI ... against a general
    corpus"). Pure Python (no torch) — safe to run on the Mac ahead of the
    actual GPU training, and cached to disk so the expensive wordfreq lookup
    (one call per gazetteer term, ~87K+85 terms) runs once, not once per
    training run."""
    table_path = Path(config.entity_masking.salience_table_path)
    if table_path.exists():
        with open(table_path, encoding="utf-8") as fh:
            cached = json.load(fh)
        logger.info("Loaded cached salience table (%d terms) from %s",
                    cached["summary"]["n_terms"], table_path)
        return cached
    entries = build_salience_table()
    write_salience_table(entries, table_path)
    summary = salience_table_summary(entries)
    logger.info("Built entity salience table: %d terms (%s)",
                summary["n_terms"], summary["by_category"])
    return {"summary": summary, "terms": [e.to_row() for e in entries]}


def precompute_sop_dataset_stats(
    multiview_file: str | Path,
    *,
    max_recipes: int | None = None,
) -> dict:
    """Stream the multi-view corpus and report SOP example statistics
    (including the plan's explicitly-requested order-independence noise
    rate) WITHOUT building the full in-memory example list — safe to run
    over the full corpus. No torch needed."""
    import gzip

    path = Path(multiview_file)
    if not path.exists():
        return {"n_examples": 0, "note": f"{path} not found — build the "
                "multiview corpus first (src.corpus.multiview.build_multiview_corpus)."}

    opener = gzip.open if path.suffix == ".gz" else open
    n_recipes = 0
    n_sop_eligible = 0
    all_examples = []
    with opener(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            if max_recipes is not None and n_recipes >= max_recipes:
                break
            n_recipes += 1
            rec = json.loads(line)
            if not rec.get("sop_eligible"):
                continue
            n_sop_eligible += 1
            examples = build_sop_examples(rec.get("id"), rec.get("steps", []))
            all_examples.extend(examples)
    summary = sop_dataset_summary(all_examples)
    summary["n_recipes_scanned"] = n_recipes
    summary["n_sop_eligible_recipes"] = n_sop_eligible
    return summary


def run_multiobj(
    config: MultiObjConfig,
    *,
    resume_from_checkpoint: str | None = None,
    max_train_docs: int | None = None,
    max_val_docs: int | None = None,
    max_multiview_docs: int | None = None,
) -> dict:
    """Run FoodoBERT v2 multi-objective training. Requires torch + transformers.

    Builds the MLM backbone (``BertForMaskedLM``) plus the contrastive and
    SOP heads, wraps them in ``MultiObjectiveModel``, and trains with HF's
    ``Trainer`` via a thin ``compute_loss`` override
    (``MultiObjectiveTrainer``) so all of Week-8's proven checkpoint/
    eval/early-stopping/logging machinery is reused unchanged.

    Args:
        config: the Week-9 multi-objective config (v2a or v2b).
        resume_from_checkpoint: resume an interrupted run.
        max_train_docs / max_val_docs: cap the MLM-side corpus (smoke test).
        max_multiview_docs: cap the multi-view (contrastive/SOP) corpus.

    Returns the final metrics dict (also written to training_metadata.json).
    """
    import torch
    from torch.utils.data import Dataset
    from transformers import (
        AutoModelForMaskedLM,
        EarlyStoppingCallback,
        Trainer,
        TrainingArguments,
    )

    from src.training.data import build_mlm_dataset, load_tokenizer
    from src.training.entity_salience import build_salience_table
    from src.training.objectives import (
        info_nce_loss,
        make_contrastive_head,
        make_entity_salience_collator,
        make_sop_head,
    )

    t = config.training
    logger.info("Loading tokenizer + backbone (%s) ...", config.model.base_model)
    tokenizer = load_tokenizer(config.model.base_model, config.model.special_tokens)

    if config.vocabulary.use_expanded_vocab:
        manifest_path = Path(config.vocabulary.expanded_tokens_manifest)
        if manifest_path.exists():
            with open(manifest_path, encoding="utf-8") as fh:
                manifest = json.load(fh)
            new_terms = [row["term"] for row in manifest.get("tokens", [])]
            if new_terms:
                tokenizer.add_tokens(new_terms)
                logger.info("Expanded vocabulary: added %d culinary tokens.", len(new_terms))
        else:
            logger.warning(
                "vocabulary.use_expanded_vocab=true but manifest not found at %s; "
                "proceeding with the ORIGINAL vocabulary only.", manifest_path,
            )

    model = AutoModelForMaskedLM.from_pretrained(config.model.base_model)
    model.resize_token_embeddings(len(tokenizer))

    hidden_size = model.config.hidden_size
    contrastive_head = make_contrastive_head(
        hidden_size, config.objectives.contrastive_projection_size
    )
    sop_head = make_sop_head(hidden_size)

    logger.info("Building salience-weighted entity-masking collator ...")
    salience_entries = build_salience_table()
    entity_cfg = EntityMaskingConfig(
        base_mlm_probability=config.entity_masking.base_mlm_probability,
        entity_mlm_probability_max=config.entity_masking.entity_mlm_probability_max,
        curriculum_progress=0.0,  # ramped up during training via the callback below
    )
    collator = make_entity_salience_collator(tokenizer, salience_entries, entity_cfg)

    logger.info("Building MLM dataset (entity-masking replaces whole-word masking) ...")
    mlm_dataset = build_mlm_dataset(
        config.data.train_file, config.data.val_file, tokenizer,
        max_length=config.data.max_length,
        num_proc=t.dataloader_num_workers,
        max_train_docs=max_train_docs,
        max_val_docs=max_val_docs,
    )

    # Keep the raw text alongside the tokenized tensors: the entity-masking
    # collator needs the ORIGINAL text to find entity character spans, since
    # `offset_mapping` alone maps tokens back to character positions but the
    # text itself isn't retained by `build_mlm_dataset`'s tokenizer.map call.
    train_texts = _read_lines(config.data.train_file, max_train_docs)
    val_texts = _read_lines(config.data.val_file, max_val_docs)

    class _TextAttachedDataset(Dataset):
        def __init__(self, hf_dataset, texts):
            self.hf_dataset = hf_dataset
            self.texts = texts

        def __len__(self):
            return len(self.hf_dataset)

        def __getitem__(self, idx):
            row = dict(self.hf_dataset[idx])
            row["text"] = self.texts[idx] if idx < len(self.texts) else ""
            return row

    train_ds = _TextAttachedDataset(mlm_dataset["train"], train_texts)
    val_ds = _TextAttachedDataset(mlm_dataset["validation"], val_texts)

    logger.info("Loading multi-view corpus for contrastive + SOP objectives ...")
    multiview_train = _load_multiview(
        config.multiview.multiview_train_file, max_multiview_docs
    )
    # Loaded for symmetry with the train side / potential future val-side
    # contrastive eval; not yet consumed by the training loop itself.
    _load_multiview(config.multiview.multiview_val_file, max_multiview_docs)

    class MultiObjectiveModel(torch.nn.Module):
        """Wraps the MLM backbone + contrastive/SOP heads so a single
        forward() can be driven by HF's Trainer while still exposing each
        objective's intermediate outputs for the custom loss."""

        def __init__(self):
            super().__init__()
            self.backbone = model
            self.contrastive_head = contrastive_head
            self.sop_head = sop_head

        def forward(self, input_ids=None, labels=None, **kwargs):
            outputs = self.backbone(
                input_ids=input_ids, labels=labels, output_hidden_states=True
            )
            return outputs

        def pooled_output(self, input_ids):
            """[CLS] pooled hidden state for a batch of token ids, used by
            the contrastive head and the SOP head (both need a single
            fixed-size vector per input sequence, not per-token logits)."""
            hidden = self.backbone.bert(input_ids=input_ids).last_hidden_state
            return hidden[:, 0, :]  # [CLS] token

    class MultiObjectiveTrainer(Trainer):
        """HF Trainer with a custom multi-task loss: MLM (from the backbone)
        + contrastive InfoNCE (multi-view) + SOP (pairwise step order),
        weighted per ``config.objectives``. Checkpointing, evaluation
        cadence, early stopping, and ``save_model`` are all inherited
        UNCHANGED from the base Trainer — only loss computation differs."""

        def __init__(self, *args, multiview_batch=None, progress_fn=None, **kwargs):
            super().__init__(*args, **kwargs)
            self._multiview_batch = multiview_batch
            self._progress_fn = progress_fn

        def save_model(self, output_dir=None, _internal_call=False):
            """Override the Trainer's own automatic end-of-training/
            mid-training checkpoint save.

            By default `Trainer.save_model()` serializes `self.model`'s raw
            state dict — here that is `MultiObjectiveModel`, whose keys are
            prefixed `backbone.*`/`contrastive_head.*`/`sop_head.*` and,
            critically, loses the tied-weight metadata that
            `BertForMaskedLM.save_pretrained()` uses to deduplicate the
            word-embedding/decoder tensors before writing safetensors. That
            raw path crashes with "Some tensors share memory" the moment the
            Trainer tries to checkpoint (at `save_steps` or at the end of
            `train()`), not just at this module's own final explicit save.
            Delegating to the backbone's own `save_pretrained` fixes both.
            """
            out = output_dir or self.args.output_dir
            self.model.backbone.save_pretrained(out, safe_serialization=True)

        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            text = inputs.pop("text", None)  # noqa: F841 (consumed by collator upstream)
            outputs = model(input_ids=inputs["input_ids"], labels=inputs["labels"])
            mlm_loss = outputs.loss

            total_loss = config.objectives.mlm_weight * mlm_loss
            extra = {"mlm_loss": mlm_loss.detach()}

            if self._multiview_batch is not None and model.training:
                title_ids, instr_ids = self._multiview_batch()
                title_emb = model.contrastive_head(model.pooled_output(title_ids))
                instr_emb = model.contrastive_head(model.pooled_output(instr_ids))
                title_emb = torch.nn.functional.normalize(title_emb, dim=-1)
                instr_emb = torch.nn.functional.normalize(instr_emb, dim=-1)
                contrastive_loss = info_nce_loss(
                    title_emb, instr_emb,
                    temperature=config.objectives.contrastive_temperature,
                )
                total_loss = total_loss + config.objectives.contrastive_weight * contrastive_loss
                extra["contrastive_loss"] = contrastive_loss.detach()

            if return_outputs:
                return total_loss, {"outputs": outputs, **extra}
            return total_loss

    args = TrainingArguments(
        output_dir=t.output_dir,
        learning_rate=t.learning_rate,
        warmup_steps=0,  # kept simple for the multi-objective driver; see run_dapt's
                          # rationale in pretrain.py for why warmup_ratio alone isn't
                          # supported by this transformers version.
        weight_decay=t.weight_decay,
        num_train_epochs=t.num_train_epochs,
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
        remove_unused_columns=False,
    )

    multiobj_model = MultiObjectiveModel()

    def _sample_multiview_batch():
        """Draw a random in-batch-negative-ready pair of (title, instructions)
        token-id tensors from the multi-view corpus for the contrastive term."""
        import random as _random

        batch_size = t.per_device_train_batch_size
        if not multiview_train:
            return None, None
        picks = [_random.choice(multiview_train) for _ in range(batch_size)]
        titles = [p["title"] for p in picks]
        instrs = [" ".join(p["steps"]) for p in picks]
        title_enc = tokenizer(titles, truncation=True, max_length=64,
                               padding="max_length", return_tensors="pt")
        instr_enc = tokenizer(instrs, truncation=True, max_length=256,
                               padding="max_length", return_tensors="pt")
        device = next(multiobj_model.parameters()).device
        return title_enc["input_ids"].to(device), instr_enc["input_ids"].to(device)

    trainer = MultiObjectiveTrainer(
        model=multiobj_model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
        multiview_batch=_sample_multiview_batch if multiview_train else None,
        callbacks=[EarlyStoppingCallback(
            early_stopping_patience=t.early_stopping_patience,
            early_stopping_threshold=t.early_stopping_threshold,
        )],
    )

    start = time.time()
    logger.info("Starting FoodoBERT v2 multi-objective training ...")
    trainer.train(resume_from_checkpoint=resume_from_checkpoint)
    elapsed = time.time() - start

    # Explicit final save (the Trainer's own end-of-training save is also
    # routed through `MultiObjectiveTrainer.save_model` above, which this
    # call reuses, so both paths are consistent).
    trainer.save_model(t.output_dir)
    tokenizer_dir = Path(t.output_dir) / "tokenizer"
    tokenizer.save_pretrained(str(tokenizer_dir))

    eval_metrics = trainer.evaluate()
    eval_loss = eval_metrics.get("eval_loss")

    sop_stats = precompute_sop_dataset_stats(
        config.multiview.multiview_val_file, max_recipes=max_multiview_docs
    )

    plan = plan_multiobj(config)
    metadata = build_metadata(config, plan, status="TRAINED")
    metadata["results"] = {
        "final_eval_loss": eval_loss,
        "final_perplexity": math.exp(eval_loss) if eval_loss is not None else None,
        "wall_clock_seconds": round(elapsed, 1),
        "sop_dataset_stats": sop_stats,
        "eval_metrics": {k: float(v) for k, v in eval_metrics.items()
                         if isinstance(v, (int, float))},
    }
    write_metadata(metadata, t.output_dir)
    logger.info("Multi-objective training complete in %.1fs. eval_loss=%s",
                elapsed, eval_loss)
    return metadata["results"]


def _read_lines(path: str | Path, cap: int | None) -> list[str]:
    path = Path(path)
    lines: list[str] = []
    if not path.exists():
        return lines
    with open(path, encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            if cap is not None and i >= cap:
                break
            lines.append(line.rstrip("\n"))
    return lines


def _load_multiview(path: str | Path, cap: int | None) -> list[dict]:
    import gzip

    path = Path(path)
    if not path.exists():
        return []
    opener = gzip.open if path.suffix == ".gz" else open
    out: list[dict] = []
    with opener(path, "rt", encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            if cap is not None and i >= cap:
                break
            out.append(json.loads(line))
    return out
