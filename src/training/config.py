"""Typed configuration for FoodoBERT domain-adaptive pretraining (Week 8).

Loads ``configs/week8_dapt.yaml`` into validated dataclasses. Pure Python +
PyYAML — **no torch/transformers imports**, so the config can be inspected and
validated on the Mac (where training does not run) and on the GPU server alike.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml

VALID_MAX_LENGTHS = {128, 256, 512}


@dataclass
class ModelConfig:
    base_model: str = "bert-base-uncased"
    special_tokens: list[str] = field(
        default_factory=lambda: ["[RECIPE]", "[INGREDIENT]", "[PROCESS]", "[INSTRUCTIONS]"]
    )
    # Phase-3 continuation: when set, training starts from this checkpoint
    # directory (e.g. "models/foodobert_v1") instead of ``base_model`` and its
    # tokenizer, so P0/P1/P2 continue from FoodoBERT-v1 rather than re-DAPT'ing
    # bert-base. ``None`` = the Week-8 behaviour (from ``base_model``).
    init_from: str | None = None


@dataclass
class DataConfig:
    corpus_dir: str = "corpus/structured"
    train_file: str = "corpus/structured/train.txt"
    val_file: str = "corpus/structured/val.txt"
    variant: str = "structured"
    max_length: int = 512
    # Phase-3 (P0) hygiene: dynamic batch padding instead of pad-to-max_length
    # (~3x less compute; see build_mlm_dataset). Requires subword 80/10/10
    # masking (whole_word_masking=False).
    dynamic_padding: bool = False


@dataclass
class MlmConfig:
    mlm_probability: float = 0.15
    whole_word_masking: bool = True
    # Phase-3 (P0): the BERT 80/10/10 split. ``None`` keeps library defaults
    # (with whole_word_masking=True that is the Week-8 100%-[MASK] behaviour).
    # Set mask_replace_prob=0.8, random_replace_prob=0.1 (with
    # whole_word_masking=False) for proper 80/10/10.
    mask_replace_prob: float | None = None
    random_replace_prob: float | None = None


@dataclass
class TrainingConfig:
    output_dir: str = "models/foodobert_v1"
    learning_rate: float = 5.0e-5
    warmup_ratio: float = 0.1
    weight_decay: float = 0.01
    num_train_epochs: int = 2
    # Phase-3 continuation arms run for a FIXED number of optimizer steps
    # (the research report's ~25k-step matched continuation) rather than whole
    # epochs, so every arm and its control see an identical, short step budget.
    # ``None`` (default) = epoch-based (Week-8 behaviour); a positive int
    # overrides num_train_epochs via TrainingArguments(max_steps=...).
    max_steps: int | None = None
    lr_scheduler_type: str = "linear"
    per_device_train_batch_size: int = 8
    per_device_eval_batch_size: int = 8
    gradient_accumulation_steps: int = 4
    bf16: bool = True
    fp16: bool = False
    gradient_checkpointing: bool = False
    save_steps: int = 2000
    eval_steps: int = 2000
    logging_steps: int = 100
    save_total_limit: int = 3
    evaluation_strategy: str = "steps"
    load_best_model_at_end: bool = True
    metric_for_best_model: str = "eval_loss"
    greater_is_better: bool = False
    early_stopping_patience: int = 3
    early_stopping_threshold: float = 0.0
    dataloader_num_workers: int = 4
    report_to: str = "none"
    seed: int = 42

    @property
    def effective_batch_size(self) -> int:
        return self.per_device_train_batch_size * self.gradient_accumulation_steps


@dataclass
class DaptConfig:
    """Top-level Week-8 config."""

    name: str = "foodobert_v1_dapt"
    seed: int = 42
    version: str = "1.0.0"
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    mlm: MlmConfig = field(default_factory=MlmConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    sanity_prompts: list[str] = field(default_factory=list)
    reports_dir: str = "reports"
    figures_dir: str = "reports/figures"

    # ── loading ────────────────────────────────────────────────────────────

    @classmethod
    def from_yaml(cls, path: str | Path) -> DaptConfig:
        """Load and validate a DAPT config from a YAML file."""
        with open(path, encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}

        project = raw.get("project", {})
        cfg = cls(
            name=project.get("name", cls.name),
            seed=project.get("seed", 42),
            version=project.get("version", "1.0.0"),
            model=ModelConfig(**_subset(raw.get("model", {}), ModelConfig)),
            data=DataConfig(**_subset(raw.get("data", {}), DataConfig)),
            mlm=MlmConfig(**_subset(raw.get("mlm", {}), MlmConfig)),
            training=TrainingConfig(**_subset(raw.get("training", {}), TrainingConfig)),
            sanity_prompts=(raw.get("eval", {}) or {}).get("sanity_prompts", []),
            reports_dir=(raw.get("paths", {}) or {}).get("reports_dir", "reports"),
            figures_dir=(raw.get("paths", {}) or {}).get("figures_dir", "reports/figures"),
        )
        cfg.validate()
        return cfg

    def validate(self) -> None:
        """Raise ValueError on an obviously-wrong config."""
        errors: list[str] = []
        if self.data.max_length not in VALID_MAX_LENGTHS:
            errors.append(f"max_length {self.data.max_length} not in {VALID_MAX_LENGTHS}")
        if not (0.0 < self.mlm.mlm_probability < 1.0):
            errors.append(f"mlm_probability {self.mlm.mlm_probability} must be in (0,1)")
        if self.training.num_train_epochs <= 0:
            errors.append("num_train_epochs must be > 0")
        if self.training.learning_rate <= 0:
            errors.append("learning_rate must be > 0")
        if not (0.0 <= self.training.warmup_ratio < 1.0):
            errors.append("warmup_ratio must be in [0,1)")
        if self.training.per_device_train_batch_size <= 0:
            errors.append("per_device_train_batch_size must be > 0")
        if self.training.gradient_accumulation_steps <= 0:
            errors.append("gradient_accumulation_steps must be > 0")
        if self.training.bf16 and self.training.fp16:
            errors.append("bf16 and fp16 cannot both be true")
        if self.training.max_steps is not None and self.training.max_steps <= 0:
            errors.append("max_steps, if set, must be > 0")
        for name, p in (("mask_replace_prob", self.mlm.mask_replace_prob),
                        ("random_replace_prob", self.mlm.random_replace_prob)):
            if p is not None and not (0.0 <= p <= 1.0):
                errors.append(f"{name} must be in [0,1]")
        mrp, rrp = self.mlm.mask_replace_prob, self.mlm.random_replace_prob
        if mrp is not None and rrp is not None and mrp + rrp > 1.0:
            errors.append(
                f"mask_replace_prob + random_replace_prob must be <= 1 "
                f"(got {mrp} + {rrp}); the remainder is the 'keep' fraction"
            )
        # The 80/10/10 split needs the subword collator — WWM forces 100% MASK.
        if (mrp is not None or rrp is not None) and self.mlm.whole_word_masking:
            errors.append(
                "mask_replace_prob/random_replace_prob require "
                "whole_word_masking=false (whole-word masking forces 100% [MASK] "
                "in Transformers 5.x)"
            )
        # Dynamic padding is only safe without the WWM collator's offset_mapping.
        if self.data.dynamic_padding and self.mlm.whole_word_masking:
            errors.append(
                "dynamic_padding requires whole_word_masking=false (the WWM "
                "collator needs offset_mapping padded to a fixed length)"
            )
        if errors:
            raise ValueError("Invalid DAPT config:\n  - " + "\n  - ".join(errors))

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "seed": self.seed,
            "version": self.version,
            "model": asdict(self.model),
            "data": asdict(self.data),
            "mlm": asdict(self.mlm),
            "training": asdict(self.training),
            "sanity_prompts": self.sanity_prompts,
        }

    def config_hash(self) -> str:
        """Deterministic short hash of the config (for per-run provenance).

        Week 7 reproducibility requirement: every run logs a ``config hash`` so
        two runs can be proven to share (or differ in) their configuration.
        Excludes ``sanity_prompts`` (cosmetic) so the hash tracks only things
        that affect the trained model.
        """
        payload = {
            "name": self.name,
            "seed": self.seed,
            "model": asdict(self.model),
            "data": asdict(self.data),
            "mlm": asdict(self.mlm),
            "training": asdict(self.training),
        }
        blob = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:12]


def _subset(raw: dict, dc_type) -> dict:
    """Keep only keys that are fields of the dataclass (ignore extras)."""
    valid = {f.name for f in dc_type.__dataclass_fields__.values()}
    return {k: v for k, v in (raw or {}).items() if k in valid}
