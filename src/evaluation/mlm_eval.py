"""Masked-LM perplexity/accuracy evaluation, no fine-tuning (Week 10).

Evaluates each of the 4 registered models exactly AS-IS (its own published
or trained weights, its own tokenizer/vocab — no shared-vocab assumption, no
fine-tuning) on a fixed deterministic sample of held-out VAL-partition
documents from ``corpus/structured/val.txt``. Reports masked-LM
``eval_loss``, perplexity (``exp(eval_loss)``) and top-1 masked-token
accuracy.

This is a single deterministic pass per model (a fixed masking seed, not
averaged over the 3 training seeds the two fine-tuning tasks use — there is
no training here, so "seed" only ever means "which tokens got masked").

``max_length=256`` is used for every model so the comparison is fair at a
common context window. FoodoBERT-v1 itself was DAPT-trained at
``max_length=512`` (see ``models/foodobert_v1/training_metadata.json``), and
CookBERT's own paper reports an even shorter native training length, so these
numbers are a fair CROSS-MODEL comparison at 256 tokens, not any model's own
best achievable score — this caveat must be carried into the report.

Reuses ``src/training/data.py``'s ``build_mlm_dataset`` / ``make_mlm_collator``
(the exact Week-8 DAPT tokenization + whole-word-masking pipeline) rather
than re-deriving masking logic: the deterministically-sampled val lines are
written to a small temp file and handed to ``build_mlm_dataset`` like any
other corpus file.
"""

from __future__ import annotations

import logging
import random
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import yaml

logger = logging.getLogger("week10.mlm_eval")

DEFAULT_VAL_PATH = "corpus/structured/val.txt"


# ──────────────────────────────────────────────────────────────────────────────
# Deterministic document sampling
# ──────────────────────────────────────────────────────────────────────────────

def sample_val_doc_ids(n: int, seed: int, *, val_path: str | Path = DEFAULT_VAL_PATH) -> list[int]:
    """Deterministically sample ``n`` unique line indices from ``val_path``
    (no replacement -> impossible to duplicate a document; same seed always
    yields the same set, shared by every model for a fair comparison)."""
    from src.training.data import count_corpus_lines

    total = count_corpus_lines(val_path)
    if n < 0:
        raise ValueError(f"n must be >= 0, got {n}")
    if n > total:
        raise ValueError(f"n_eval_docs={n} exceeds {val_path}'s {total} documents")
    rng = random.Random(seed)
    return sorted(rng.sample(range(total), n))


def load_val_documents(doc_ids: list[int], *, val_path: str | Path = DEFAULT_VAL_PATH) -> list[str]:
    """Stream ``val_path`` once, returning the lines at ``doc_ids`` (sorted
    ascending) in that order. Stops early once every requested line is read.
    """
    wanted = set(doc_ids)
    found: dict[int, str] = {}
    if not wanted:
        return []
    with open(val_path, encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            if i in wanted:
                found[i] = line.rstrip("\n")
                wanted.discard(i)
                if not wanted:
                    break
    return [found[i] for i in sorted(found)]


# ──────────────────────────────────────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class MlmEvalConfig:
    """Week-10 MLM eval config. IDENTICAL values apply to every one of the 4
    models — only the model/tokenizer differs between runs. Plain dataclass
    + YAML loader, no torch import at module level (matches
    ``src/training/config.py``'s convention)."""

    n_eval_docs: int = 2_000
    max_length: int = 256
    mask_seed: int = 42
    mlm_probability: float = 0.15
    whole_word_masking: bool = True
    eval_batch_size: int = 16

    @classmethod
    def from_yaml(cls, path: str | Path) -> MlmEvalConfig:
        with open(path, encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}
        valid = {f for f in cls.__dataclass_fields__}
        cfg = cls(**{k: v for k, v in raw.items() if k in valid})
        cfg.validate()
        return cfg

    def validate(self) -> None:
        errors: list[str] = []
        if self.n_eval_docs <= 0:
            errors.append("n_eval_docs must be > 0")
        if self.max_length <= 0:
            errors.append("max_length must be > 0")
        if not (0.0 < self.mlm_probability < 1.0):
            errors.append("mlm_probability must be in (0,1)")
        if self.eval_batch_size <= 0:
            errors.append("eval_batch_size must be > 0")
        if errors:
            raise ValueError("Invalid MLM eval config:\n  - " + "\n  - ".join(errors))


# ──────────────────────────────────────────────────────────────────────────────
# Perplexity arithmetic
# ──────────────────────────────────────────────────────────────────────────────

def perplexity_from_loss(loss: float) -> float:
    """``exp(loss)`` — undefined (``None``) for a non-finite loss (e.g. no
    masked tokens at all)."""
    import math

    if loss is None or not math.isfinite(loss):
        return None
    return math.exp(loss)


# ──────────────────────────────────────────────────────────────────────────────
# Runner
# ──────────────────────────────────────────────────────────────────────────────

def run_mlm_eval(
    model_key: str,
    config: MlmEvalConfig,
    *,
    max_eval_docs: int | None = None,
) -> dict:
    """Evaluate ``model_key`` AS-IS (no fine-tuning) for masked-LM eval_loss,
    perplexity and top-1 masked-token accuracy on a fixed deterministic
    sample of ``corpus/structured/val.txt``. Needs torch + transformers +
    datasets (lazy imports).

    Args:
        model_key: one of ``model_registry.MODEL_SPECS``' keys.
        config: the (identical-across-models) eval config.
        max_eval_docs: overrides ``config.n_eval_docs`` — the smoke test's
            hook to shrink the run without touching the config.

    Returns a dict: ``model_key``, ``eval_loss``, ``perplexity``,
    ``top1_accuracy``, ``n_docs``, ``n_tokens_masked``, ``max_length``,
    ``wall_clock_seconds``, ``peak_gpu_memory_allocated_mb``.
    """
    import torch

    from src.evaluation.head_models import peak_gpu_memory_mb, reset_peak_memory_stats
    from src.evaluation.model_registry import get_model_spec, load_model_and_tokenizer
    from src.training.data import build_mlm_dataset, make_mlm_collator
    from src.utils.reproducibility import set_seed

    n_docs = max_eval_docs if max_eval_docs is not None else config.n_eval_docs
    spec = get_model_spec(model_key)
    logger.info("[%s] loading model + tokenizer for MLM eval ...", model_key)
    tokenizer, model = load_model_and_tokenizer(spec)

    doc_ids = sample_val_doc_ids(n_docs, config.mask_seed)
    texts = load_val_documents(doc_ids)
    logger.info("[%s] sampled %d held-out val documents (mask_seed=%d) ...",
                model_key, len(texts), config.mask_seed)

    with tempfile.TemporaryDirectory(prefix="week10_mlm_eval_") as tmp_dir:
        sample_path = Path(tmp_dir) / "mlm_eval_sample.txt"
        sample_path.write_text("\n".join(texts) + "\n", encoding="utf-8")
        # build_mlm_dataset always wants a train+val file pair; we only ever
        # consume the "train" split of the result (pointed at the SAME
        # sampled file) rather than re-deriving the tokenization logic.
        dataset = build_mlm_dataset(
            sample_path, sample_path, tokenizer,
            max_length=config.max_length, num_proc=1,
        )
        eval_dataset = dataset["train"]

    collator = make_mlm_collator(tokenizer, config.mlm_probability, config.whole_word_masking)

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )
    model.eval()
    model.to(device)

    set_seed(config.mask_seed)  # deterministic masking: one seeded pass, no training.
    reset_peak_memory_stats()
    start = time.time()

    total_loss = 0.0
    total_masked = 0
    total_correct = 0
    with torch.no_grad():
        for batch_start in range(0, len(eval_dataset), config.eval_batch_size):
            batch_end = min(batch_start + config.eval_batch_size, len(eval_dataset))
            examples = list(eval_dataset.select(range(batch_start, batch_end)))
            inputs = collator(examples)
            inputs = {k: v.to(device) for k, v in inputs.items()}
            outputs = model(**inputs)
            labels = inputs["labels"]
            mask = labels != -100
            n_masked = int(mask.sum().item())
            if n_masked == 0:
                continue
            total_loss += float(outputs.loss.item()) * n_masked  # outputs.loss is a per-batch mean
            total_masked += n_masked
            preds = outputs.logits.argmax(-1)
            total_correct += int((preds[mask] == labels[mask]).sum().item())

    elapsed = time.time() - start
    eval_loss = total_loss / total_masked if total_masked else None
    result = {
        "model_key": model_key,
        "eval_loss": round(eval_loss, 4) if eval_loss is not None else None,
        "perplexity": round(perplexity_from_loss(eval_loss), 4) if eval_loss is not None else None,
        "top1_accuracy": round(total_correct / total_masked, 4) if total_masked else None,
        "n_docs": len(texts),
        "n_tokens_masked": total_masked,
        "max_length": config.max_length,
        "wall_clock_seconds": round(elapsed, 1),
        "peak_gpu_memory_allocated_mb": peak_gpu_memory_mb(),
    }
    logger.info("[%s] done in %.1fs. eval_loss=%s perplexity=%s top1_accuracy=%s",
                model_key, elapsed, result["eval_loss"], result["perplexity"],
                result["top1_accuracy"])
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result
