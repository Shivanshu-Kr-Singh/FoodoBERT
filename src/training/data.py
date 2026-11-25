"""MLM data pipeline for FoodoBERT domain-adaptive pretraining (Week 8).

The Week-4 corpus is one document per line (``corpus/structured/{train,val}.txt``,
each line ending in ``[SEP]``). This module turns it into a tokenized MLM
dataset with dynamic masking.

Heavy dependencies (``torch``, ``datasets``, the HF ``Trainer`` stack) are
imported **lazily inside functions**, so the module imports cleanly on the Mac
(which has ``transformers`` for the tokenizer but no ``torch``) and the dataset
builders run on the GPU server. Only :func:`count_corpus_lines` and
:func:`load_tokenizer` are usable without torch.
"""

from __future__ import annotations

import os
from pathlib import Path

# bert-base-uncased is cached locally; stay offline + reproducible.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

DEFAULT_SPECIAL_TOKENS = ["[RECIPE]", "[INGREDIENT]", "[PROCESS]", "[INSTRUCTIONS]"]


def load_tokenizer(
    base_model: str = "bert-base-uncased",
    special_tokens: list[str] | None = None,
):
    """Load the BERT tokenizer and register the Week-4 structural tokens.

    Needs ``transformers`` (present on both machines) but not ``torch``.
    Returns the tokenizer; the number of added tokens is
    ``len(tokenizer) - original_vocab_size`` and the model embedding matrix
    must be resized to ``len(tokenizer)`` before training.
    """
    from transformers import AutoTokenizer

    special_tokens = special_tokens if special_tokens is not None else DEFAULT_SPECIAL_TOKENS
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    if special_tokens:
        tokenizer.add_special_tokens({"additional_special_tokens": special_tokens})
    return tokenizer


def count_corpus_lines(path: str | Path) -> int:
    """Count documents (lines) in a corpus text file. No torch needed."""
    path = Path(path)
    if not path.exists():
        return 0
    n = 0
    with open(path, encoding="utf-8") as fh:
        for _ in fh:
            n += 1
    return n


def build_mlm_dataset(
    train_file: str | Path,
    val_file: str | Path,
    tokenizer,
    max_length: int = 512,
    *,
    num_proc: int = 4,
    streaming: bool = False,
    max_train_docs: int | None = None,
    max_val_docs: int | None = None,
    dynamic_padding: bool = False,
):
    """Build a tokenized MLM dataset from the line-per-document corpus.

    Lazily imports ``datasets``. Each line is one document; we tokenize with
    truncation to ``max_length`` and drop the raw text column. Returns a
    ``DatasetDict`` with ``train`` and ``validation`` splits.

    Args:
        train_file / val_file: corpus text files (one doc per line).
        tokenizer: a loaded tokenizer (see :func:`load_tokenizer`).
        max_length: truncation length (512 for the primary variant).
        num_proc: processes for the tokenization map (ignored if streaming).
        streaming: if True, return an IterableDatasetDict (for huge corpora /
            low RAM); otherwise a mapped in-memory DatasetDict.
        max_train_docs / max_val_docs: cap the number of documents loaded from
            each split (e.g. 1000 for the Week-7 small-scale end-to-end smoke
            test). ``None`` (default) loads the full file. Ignored if
            ``streaming`` is True (use ``.take(n)`` on the returned iterable
            dataset instead).
        dynamic_padding: Phase-3 (P0) hygiene mode. When True, tokenize WITHOUT
            fixed-length padding and WITHOUT ``offset_mapping`` — each sequence
            keeps its true length and the collator pads each batch to its own
            longest member (``tokenizer.pad()``). This is the ~3x compute saving
            the research report's P0 asks for (Week-8 padded every doc to 512,
            avg ~172 tokens). It is ONLY valid with the subword-level 80/10/10
            collator (``whole_word_masking=False``); the whole-word-masking
            collator needs ``offset_mapping`` padded to ``input_ids`` length,
            which forces fixed-length padding. The default (False) preserves the
            exact Week-8 behaviour (pad-to-max_length + offset_mapping) so the
            plain-MLM control arm reproduces v1's training faithfully.
    """
    from datasets import load_dataset

    def _split_spec(name: str, cap: int | None) -> str:
        return f"{name}[:{cap}]" if cap is not None else name

    data_files = {"train": str(train_file), "validation": str(val_file)}
    if streaming:
        raw = load_dataset("text", data_files=data_files, streaming=True)
    else:
        raw = load_dataset(
            "text",
            data_files=data_files,
            split={
                "train": _split_spec("train", max_train_docs),
                "validation": _split_spec("validation", max_val_docs),
            },
        )
        # When a dict of splits is requested, `datasets` returns a DatasetDict
        # keyed the same way — normalise just in case an older version returns
        # a plain dict.
        if not hasattr(raw, "map"):
            from datasets import DatasetDict
            raw = DatasetDict(raw)

    def _tokenize(batch):
        if dynamic_padding:
            # P0 hygiene path: no fixed-length padding, no offset_mapping.
            # Each sequence keeps its true length; the collator pads each batch
            # to its own longest member. ~3x less compute than pad-to-512.
            return tokenizer(
                batch["text"],
                truncation=True,
                max_length=max_length,
                return_special_tokens_mask=True,
            )
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=max_length,
            # Pad every example to a fixed length at tokenization time. This
            # is required because the whole-word-masking collator
            # (DataCollatorForLanguageModeling(whole_word_mask=True)) needs
            # offset_mapping padded to the SAME length as input_ids, and
            # tokenizer.pad() (called inside the collator for dynamic padding)
            # has no generic rule for padding a nested field like
            # offset_mapping — only fixed-length padding here keeps the two
            # fields aligned. The tradeoff is some wasted compute on padding
            # tokens relative to true dynamic/bucketed batching; sequence
            # packing (listed as an optional efficiency technique in the plan)
            # would avoid this but is not required.
            padding="max_length",
            return_offsets_mapping=True,
        )

    if streaming:
        return raw.map(_tokenize, batched=True, remove_columns=["text"])
    return raw.map(
        _tokenize, batched=True, num_proc=num_proc, remove_columns=["text"]
    )


def make_mlm_collator(
    tokenizer,
    mlm_probability: float = 0.15,
    whole_word_masking: bool = True,
    *,
    mask_replace_prob: float | None = None,
    random_replace_prob: float | None = None,
):
    """Build the dynamic-masking MLM data collator.

    Dynamic masking (RoBERTa-style) is the default behaviour of the HF MLM
    collators: a fresh random mask is drawn for every batch, so the model sees
    different masks across epochs.

    ``whole_word_masking=True`` masks entire words (not word-pieces), but in
    Transformers 5.x it FORCES 100% ``[MASK]`` replacement (``mask_replace_prob``
    is pinned to 1.0 and random replacement is unsupported — verified on the
    5.20.2 server: it warns "Random token replacement is not supported with
    whole word masking"). That is exactly the Week-8 behaviour the research
    report (§3.6) flagged as a defect.

    To get the proper BERT 80/10/10 split (80% ``[MASK]``, 10% random, 10%
    kept) the collator must run at the SUBWORD level (``whole_word_masking=
    False``) with ``mask_replace_prob`` / ``random_replace_prob`` set. Phase-3
    P0 does this: pass ``whole_word_masking=False, mask_replace_prob=0.8,
    random_replace_prob=0.1``. Leaving the two probs as ``None`` preserves the
    library defaults (and, with ``whole_word_masking=True``, the Week-8 100%-
    ``[MASK]`` behaviour) so the plain-MLM control arm reproduces v1 faithfully.

    Lazily imports the collator from ``transformers``.
    """
    from transformers import DataCollatorForLanguageModeling

    kwargs = dict(
        tokenizer=tokenizer,
        mlm=True,
        mlm_probability=mlm_probability,
        whole_word_mask=whole_word_masking,
    )
    if mask_replace_prob is not None:
        kwargs["mask_replace_prob"] = mask_replace_prob
    if random_replace_prob is not None:
        kwargs["random_replace_prob"] = random_replace_prob
    return DataCollatorForLanguageModeling(**kwargs)
