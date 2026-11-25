"""Culinary NER fine-tuning + gold evaluation, compute-matched across all 4
registered models (Week 10).

Each model (``bert_base``, ``foodobert_v1``, ``recipebert``, ``cookbert``) is
fine-tuned with an identical token-classification head
(:data:`src.evaluation.gold_ner.SILVER_LABELS` BIO2 tags: O + B-/I- x 4 = 9
label ids) on an IDENTICAL, deterministically-sampled subset of the silver
corpus (``annotations/culinary_ner/silver/silver_0000..0009.jsonl.gz``, 10
shards x 100,000 sentences). "Identical" is the compute-matched requirement
for this task: every model/seed sees the same sentence ids, the same number
of epochs, the same batch size and learning rate — the only thing that
differs between runs is the model/tokenizer itself.

Predictions are always made on the FIXED gold tokens
(``src.evaluation.gold_ner.load_gold_test``'s ``row["tokens"]``), one BIO2 tag
per token, using the standard first-subword convention: the first subword of
an original token carries its label (for training) or receives the model's
prediction (for decoding); remaining subwords are ignored (label -100) /
discarded. CUISINE has no silver training spans and no gold spans — it is
never predicted or scored here (``SILVER_LABELS`` already excludes it).

Mirrors ``src/training/pretrain.py``'s conventions: lazy torch/transformers
imports (this module imports cleanly without either installed), HF
``Trainer`` + ``TrainingArguments`` for the actual fine-tune loop (device
selection left to the Trainer, exactly like ``run_dapt``), and the same
wall-clock + peak-GPU-memory bookkeeping as ``run_dapt``'s final results dict.
"""

from __future__ import annotations

import gzip
import json
import logging
import random
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from src.evaluation.gold_ner import SILVER_LABELS

logger = logging.getLogger("week10.ner_finetune")

# The silver corpus is finalized (Week 6): 10 shards, each exactly 100,000
# sentences, 1,000,000 total, train-partition only. Verified by `wc -l` on
# every shard (see reports/week10_harness_progress.md); hardcoded rather than
# counted at import time so this module stays fast and I/O-free to import.
N_SILVER_SHARDS = 10
SILVER_SHARD_SIZE = 100_000
SILVER_SHARD_PATTERN = "annotations/culinary_ner/silver/silver_{:04d}.jsonl.gz"


# ──────────────────────────────────────────────────────────────────────────────
# Label schema
# ──────────────────────────────────────────────────────────────────────────────

def build_label_maps(labels: tuple[str, ...] = SILVER_LABELS) -> tuple[dict[str, int], dict[int, str]]:
    """BIO2 tag <-> id maps: ``O`` + ``B-X``/``I-X`` for every label in
    ``labels`` (9 ids for the 4 silver labels)."""
    tags = ["O"] + [f"{prefix}-{lab}" for lab in labels for prefix in ("B", "I")]
    label2id = {tag: i for i, tag in enumerate(tags)}
    id2label = {i: tag for tag, i in label2id.items()}
    return label2id, id2label


# ──────────────────────────────────────────────────────────────────────────────
# Deterministic silver sampling
# ──────────────────────────────────────────────────────────────────────────────

def sample_silver_sentence_ids(
    n: int,
    seed: int,
    *,
    n_shards: int = N_SILVER_SHARDS,
    shard_size: int = SILVER_SHARD_SIZE,
) -> list[tuple[int, int]]:
    """Deterministically sample ``n`` unique sentence ids across all
    ``n_shards`` silver shards.

    Returns ``(shard_idx, local_line_idx)`` pairs, sorted by shard then line
    so the caller can stream each touched shard exactly once in increasing
    line order. ``random.Random(seed).sample`` draws without replacement from
    the full ``n_shards * shard_size`` index space, so the same seed always
    yields the same set of sentence ids and duplicates are impossible by
    construction — this is the cross-model compute-matched guarantee: every
    model/seed combination that calls this with the same ``(n, seed)`` trains
    on the IDENTICAL sentence set.
    """
    total = n_shards * shard_size
    if n < 0:
        raise ValueError(f"n must be >= 0, got {n}")
    if n > total:
        raise ValueError(f"n_train_sentences={n} exceeds the silver corpus size {total}")
    rng = random.Random(seed)
    global_ids = rng.sample(range(total), n)
    return sorted(divmod(gid, shard_size) for gid in global_ids)


def load_silver_sentences(pairs: list[tuple[int, int]]) -> list[dict]:
    """Stream only the needed lines out of each touched silver shard.

    ``pairs`` is the output of :func:`sample_silver_sentence_ids`. Each shard
    that appears in ``pairs`` is opened and streamed exactly once; streaming
    stops early once every requested line in that shard has been found.
    """
    by_shard: dict[int, set[int]] = defaultdict(set)
    for shard_idx, local_idx in pairs:
        by_shard[shard_idx].add(local_idx)

    rows: list[dict] = []
    for shard_idx in sorted(by_shard):
        wanted = set(by_shard[shard_idx])
        path = SILVER_SHARD_PATTERN.format(shard_idx)
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            for i, line in enumerate(fh):
                if i in wanted:
                    rows.append(json.loads(line))
                    wanted.discard(i)
                    if not wanted:
                        break
    return rows


# ──────────────────────────────────────────────────────────────────────────────
# Subword alignment (standard first-subword convention)
# ──────────────────────────────────────────────────────────────────────────────

def align_tags_to_subwords(
    word_ids: list[int | None],
    tags: list[str],
    label2id: dict[str, int],
) -> list[int]:
    """Label the FIRST subword of each original token with its BIO2 id;
    every other position (later subwords of the same token, special tokens
    like [CLS]/[SEP]/padding where ``word_id is None``) gets -100, which both
    the loss and argmax decoding must ignore.

    ``word_ids`` is a fast tokenizer's ``BatchEncoding.word_ids()`` for one
    example tokenized with ``is_split_into_words=True``; ``tags`` is the
    BIO2 tag for each ORIGINAL token (``tags[word_id]``).
    """
    aligned: list[int] = []
    seen: set[int] = set()
    for wid in word_ids:
        if wid is None or wid in seen:
            aligned.append(-100)
        else:
            aligned.append(label2id[tags[wid]])
            seen.add(wid)
    return aligned


def decode_predictions_to_tokens(
    word_ids: list[int | None],
    predicted_ids: list[int],
    id2label: dict[int, str],
    n_tokens: int,
) -> list[str]:
    """Propagate the first subword's predicted label back to the whole
    original token, producing exactly one BIO2 tag per original token (what
    :func:`src.evaluation.gold_ner.evaluate_predictions` requires).

    Original tokens never visited by any subword (truncated away) default to
    ``"O"``. Subsequent subwords of an already-labeled token are ignored —
    only the FIRST subword's prediction is kept, mirroring
    :func:`align_tags_to_subwords`'s training-time convention.
    """
    result = ["O"] * n_tokens
    seen: set[int] = set()
    for wid, pred_id in zip(word_ids, predicted_ids):
        if wid is None or wid in seen:
            continue
        result[wid] = id2label[pred_id]
        seen.add(wid)
    return result


# ──────────────────────────────────────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class NerFinetuneConfig:
    """Week-10 NER fine-tuning config. IDENTICAL values apply to every one of
    the 4 models — only the model/tokenizer differs between runs. Plain
    dataclass + YAML loader, no torch import at module level (matches
    ``src/training/config.py``'s convention)."""

    n_train_sentences: int = 100_000
    silver_seed: int = 42
    num_train_epochs: int = 3
    learning_rate: float = 3e-5
    per_device_train_batch_size: int = 16
    max_length: int = 128
    seeds: list[int] = field(default_factory=lambda: [42, 43, 44])
    eval_batch_size: int = 32

    @classmethod
    def from_yaml(cls, path: str | Path) -> NerFinetuneConfig:
        with open(path, encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}
        valid = {f for f in cls.__dataclass_fields__}
        cfg = cls(**{k: v for k, v in raw.items() if k in valid})
        cfg.validate()
        return cfg

    def validate(self) -> None:
        errors: list[str] = []
        max_silver = N_SILVER_SHARDS * SILVER_SHARD_SIZE
        if not (0 < self.n_train_sentences <= max_silver):
            errors.append(f"n_train_sentences must be in (0, {max_silver}]")
        if self.num_train_epochs <= 0:
            errors.append("num_train_epochs must be > 0")
        if self.learning_rate <= 0:
            errors.append("learning_rate must be > 0")
        if self.per_device_train_batch_size <= 0:
            errors.append("per_device_train_batch_size must be > 0")
        if self.max_length <= 0:
            errors.append("max_length must be > 0")
        if not self.seeds:
            errors.append("seeds must be a non-empty list")
        if self.eval_batch_size <= 0:
            errors.append("eval_batch_size must be > 0")
        if errors:
            raise ValueError("Invalid NER fine-tune config:\n  - " + "\n  - ".join(errors))


# ──────────────────────────────────────────────────────────────────────────────
# Dataset + prediction
# ──────────────────────────────────────────────────────────────────────────────

def build_ner_dataset(rows: list[dict], tokenizer, label2id: dict[str, int], *, max_length: int = 128):
    """Tokenize silver rows + align BIO2 labels to subwords. Lazily imports
    ``datasets``. Returns a ``datasets.Dataset`` with
    ``input_ids``/``attention_mask``/(``token_type_ids``)/``labels``."""
    from datasets import Dataset

    def _process(example):
        enc = tokenizer(
            example["tokens"], is_split_into_words=True,
            truncation=True, max_length=max_length,
        )
        enc["labels"] = align_tags_to_subwords(enc.word_ids(), example["tags"], label2id)
        return enc

    ds = Dataset.from_list([{"tokens": r["tokens"], "tags": r["tags"]} for r in rows])
    return ds.map(_process, remove_columns=["tokens", "tags"])


def predict_bio_tags(
    model,
    tokenizer,
    gold_rows: list[dict],
    id2label: dict[int, str],
    *,
    device,
    batch_size: int = 32,
    max_length: int = 128,
) -> dict[int, list[str]]:
    """Run the fine-tuned model over every gold sentence's FIXED tokens and
    decode back to one BIO2 tag per original token. Never re-tokenizes gold
    text — always consumes ``row["tokens"]`` directly via
    ``is_split_into_words=True``."""
    import torch

    model.eval()
    model.to(device)
    predictions: dict[int, list[str]] = {}
    with torch.no_grad():
        for start in range(0, len(gold_rows), batch_size):
            batch = gold_rows[start:start + batch_size]
            token_lists = [r["tokens"] for r in batch]
            enc = tokenizer(
                token_lists, is_split_into_words=True, truncation=True,
                max_length=max_length, padding=True, return_tensors="pt",
            )
            model_inputs = {k: v.to(device) for k, v in enc.items()}
            logits = model(**model_inputs).logits
            pred_ids = logits.argmax(-1).cpu().tolist()
            for i, row in enumerate(batch):
                word_ids = enc.word_ids(batch_index=i)
                tags = decode_predictions_to_tokens(
                    word_ids, pred_ids[i], id2label, len(row["tokens"])
                )
                predictions[row["gold_id"]] = tags
    return predictions


# ──────────────────────────────────────────────────────────────────────────────
# Runner
# ──────────────────────────────────────────────────────────────────────────────

def run_ner_finetune(
    model_key: str,
    seed: int,
    config: NerFinetuneConfig,
    *,
    max_train_sentences: int | None = None,
    experiments_dir: str | Path | None = None,
) -> dict:
    """Fine-tune ``model_key`` on a fixed silver NER sample and score it on
    all 1000 gold sentences. Needs torch + transformers + datasets (lazy
    imports); run on the GPU server for the full-size config, or on CPU/MPS
    for the smoke test via ``max_train_sentences``.

    Args:
        model_key: one of ``model_registry.MODEL_SPECS``' keys.
        seed: this run's random seed (model init + Trainer data shuffling).
            The sampled sentence SET is controlled separately by
            ``config.silver_seed`` so it stays identical across seeds/models.
        config: the (identical-across-models) fine-tune config.
        max_train_sentences: overrides ``config.n_train_sentences`` — the
            smoke test's hook to shrink the run without touching the config.
        experiments_dir: if given, the per-sentence predictions are written to
            ``<experiments_dir>/ner/<model_key>/seed<seed>.jsonl`` (E1:
            significance is recomputed from these files offline, never by
            re-running the GPU). ``None`` disables writing; the predictions are
            returned regardless.

    Returns a dict: ``model_key``, ``seed``, ``n_train_sentences``,
    ``wall_clock_seconds``, ``peak_gpu_memory_allocated_mb`` (``None`` off
    CUDA), ``metrics`` (the full :func:`evaluate_predictions` output:
    per-label/micro/macro P/R/F1 + token_accuracy), ``predictions``
    (``{gold_id: [BIO2 tag, ...]}``, every gold sentence), and
    ``predictions_path`` (where they were written, or ``None``).
    """
    import torch
    from transformers import (
        AutoModelForTokenClassification,
        DataCollatorForTokenClassification,
        Trainer,
        TrainingArguments,
    )

    from src.evaluation.gold_ner import evaluate_predictions, load_gold_test
    from src.evaluation.head_models import (
        build_head_model,
        gpu_memory_logging_callback,
        peak_gpu_memory_mb,
        reset_peak_memory_stats,
    )
    from src.evaluation.model_registry import get_model_spec
    from src.utils.reproducibility import set_seed

    set_seed(seed)
    label2id, id2label = build_label_maps(SILVER_LABELS)

    spec = get_model_spec(model_key)
    logger.info("[%s seed=%d] loading encoder + attaching token-classification head ...",
                model_key, seed)
    tokenizer, model = build_head_model(
        spec, AutoModelForTokenClassification,
        num_labels=len(label2id), id2label=id2label, label2id=label2id,
    )

    n_train = max_train_sentences if max_train_sentences is not None else config.n_train_sentences
    sentence_ids = sample_silver_sentence_ids(n_train, config.silver_seed)
    logger.info("[%s seed=%d] sampled %d silver sentences across %d shards (silver_seed=%d) ...",
                model_key, seed, n_train, len({s for s, _ in sentence_ids}), config.silver_seed)
    silver_rows = load_silver_sentences(sentence_ids)
    train_dataset = build_ner_dataset(silver_rows, tokenizer, label2id, max_length=config.max_length)

    collator = DataCollatorForTokenClassification(tokenizer, label_pad_token_id=-100)

    import tempfile
    with tempfile.TemporaryDirectory(prefix="week10_ner_") as tmp_dir:
        args = TrainingArguments(
            output_dir=tmp_dir,
            num_train_epochs=config.num_train_epochs,
            learning_rate=config.learning_rate,
            per_device_train_batch_size=config.per_device_train_batch_size,
            per_device_eval_batch_size=config.eval_batch_size,
            save_strategy="no",
            eval_strategy="no",
            logging_steps=50,
            report_to="none",
            seed=seed,
            remove_unused_columns=False,
            disable_tqdm=True,
        )
        trainer = Trainer(
            model=model, args=args, train_dataset=train_dataset, data_collator=collator,
        )
        trainer.add_callback(gpu_memory_logging_callback())

        reset_peak_memory_stats()
        start = time.time()
        logger.info("[%s seed=%d] training on %d silver sentences for %d epoch(s) ...",
                    model_key, seed, len(train_dataset), config.num_train_epochs)
        trainer.train()
        elapsed = time.time() - start

        gold_rows = load_gold_test()
        predictions = predict_bio_tags(
            trainer.model, tokenizer, gold_rows, id2label,
            device=trainer.args.device, batch_size=config.eval_batch_size,
            max_length=config.max_length,
        )

    metrics = evaluate_predictions(gold_rows, predictions, labels=SILVER_LABELS)

    predictions_path = None
    if experiments_dir is not None:
        from src.evaluation.predictions import ner_predictions_path, save_ner_predictions

        out_path = ner_predictions_path(model_key, seed, experiments_dir=experiments_dir)
        save_ner_predictions(out_path, gold_rows, predictions)
        predictions_path = str(out_path)
        logger.info("[%s seed=%d] saved %d per-sentence predictions to %s",
                    model_key, seed, len(predictions), out_path)

    result = {
        "model_key": model_key,
        "seed": seed,
        "n_train_sentences": n_train,
        "wall_clock_seconds": round(elapsed, 1),
        "peak_gpu_memory_allocated_mb": peak_gpu_memory_mb(),
        "metrics": metrics,
        "predictions": predictions,
        "predictions_path": predictions_path,
    }
    logger.info("[%s seed=%d] done in %.1fs. micro F1=%.4f",
                model_key, seed, elapsed, metrics["micro"]["f1"])
    del model, trainer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result
