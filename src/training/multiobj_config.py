"""Typed configuration for FoodoBERT v2 multi-objective pretraining (Week 9).

Mirrors ``src/training/config.py``'s structure/conventions exactly (pure
Python + PyYAML, no torch import, validated dataclasses), extended with the
Week-9-specific objective weights and the multi-view corpus paths. Loads
``configs/week9_v2a.yaml`` / ``configs/week9_v2b.yaml``.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml

from src.training.config import DataConfig, MlmConfig, ModelConfig, TrainingConfig, _subset

VALID_MAX_LENGTHS = {128, 256, 512}


@dataclass
class MultiviewDataConfig:
    """Paths to the Week-9 multi-view corpus (title/ingredients/steps)."""

    multiview_train_file: str = "corpus/multiview/train.jsonl.gz"
    multiview_val_file: str = "corpus/multiview/val.jsonl.gz"
    max_steps_per_sop_batch: int = 2


@dataclass
class ObjectiveWeights:
    """Multi-task loss weights (plan item 2: "alternate batches or
    multi-task loss" — this config implements the multi-task-loss form, a
    single weighted sum per step, which is simpler to make compute-matched
    against Week 8's MLM-only loss than alternating batches)."""

    mlm_weight: float = 1.0
    contrastive_weight: float = 0.5
    sop_weight: float = 0.3
    contrastive_temperature: float = 0.05
    contrastive_projection_size: int = 256


@dataclass
class EntityMaskingSettings:
    """Mirrors ``src.training.entity_salience.EntityMaskingConfig`` fields,
    kept as plain YAML-loadable floats here (the torch-free config layer);
    translated into the real ``EntityMaskingConfig`` at train time."""

    base_mlm_probability: float = 0.15
    entity_mlm_probability_max: float = 0.50
    # Curriculum end-of-training progress target; progress is linearly
    # ramped from 0.0 to this value over `curriculum_warmup_fraction` of
    # total steps (plan item 1's "optional curriculum").
    curriculum_final_progress: float = 1.0
    curriculum_warmup_fraction: float = 0.5
    salience_table_path: str = "reports/week9_entity_salience_table.json"


@dataclass
class VocabularyConfig:
    """Which tokenizer vocabulary this v2 variant uses (plan item 4:
    v2a = original vocabulary, v2b = expanded culinary vocabulary)."""

    use_expanded_vocab: bool = False
    expanded_tokens_manifest: str = "tokenizer/culinary_vocab/expanded/added_tokens.json"
    expanded_init_embeddings: str = "tokenizer/culinary_vocab/expanded/init_embeddings.npy"


@dataclass
class MultiObjConfig:
    """Top-level Week-9 config."""

    name: str = "foodobert_v2a"
    seed: int = 42
    version: str = "1.0.0"
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    multiview: MultiviewDataConfig = field(default_factory=MultiviewDataConfig)
    mlm: MlmConfig = field(default_factory=MlmConfig)
    entity_masking: EntityMaskingSettings = field(default_factory=EntityMaskingSettings)
    objectives: ObjectiveWeights = field(default_factory=ObjectiveWeights)
    vocabulary: VocabularyConfig = field(default_factory=VocabularyConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    sanity_prompts: list[str] = field(default_factory=list)
    reports_dir: str = "reports"
    figures_dir: str = "reports/figures"

    @classmethod
    def from_yaml(cls, path: str | Path) -> MultiObjConfig:
        with open(path, encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}

        project = raw.get("project", {})
        cfg = cls(
            name=project.get("name", cls.name),
            seed=project.get("seed", 42),
            version=project.get("version", "1.0.0"),
            model=ModelConfig(**_subset(raw.get("model", {}), ModelConfig)),
            data=DataConfig(**_subset(raw.get("data", {}), DataConfig)),
            multiview=MultiviewDataConfig(
                **_subset(raw.get("multiview", {}), MultiviewDataConfig)
            ),
            mlm=MlmConfig(**_subset(raw.get("mlm", {}), MlmConfig)),
            entity_masking=EntityMaskingSettings(
                **_subset(raw.get("entity_masking", {}), EntityMaskingSettings)
            ),
            objectives=ObjectiveWeights(
                **_subset(raw.get("objectives", {}), ObjectiveWeights)
            ),
            vocabulary=VocabularyConfig(
                **_subset(raw.get("vocabulary", {}), VocabularyConfig)
            ),
            training=TrainingConfig(**_subset(raw.get("training", {}), TrainingConfig)),
            sanity_prompts=(raw.get("eval", {}) or {}).get("sanity_prompts", []),
            reports_dir=(raw.get("paths", {}) or {}).get("reports_dir", "reports"),
            figures_dir=(raw.get("paths", {}) or {}).get("figures_dir", "reports/figures"),
        )
        cfg.validate()
        return cfg

    def validate(self) -> None:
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
        if not (0.0 < self.entity_masking.base_mlm_probability < 1.0):
            errors.append("entity_masking.base_mlm_probability must be in (0,1)")
        if not (
            self.entity_masking.base_mlm_probability
            <= self.entity_masking.entity_mlm_probability_max
            <= 1.0
        ):
            errors.append(
                "entity_masking.entity_mlm_probability_max must be >= base and <= 1.0"
            )
        if self.objectives.mlm_weight < 0 or self.objectives.contrastive_weight < 0 \
                or self.objectives.sop_weight < 0:
            errors.append("objective weights must be >= 0")
        if self.objectives.contrastive_temperature <= 0:
            errors.append("contrastive_temperature must be > 0")
        if errors:
            raise ValueError("Invalid MultiObj config:\n  - " + "\n  - ".join(errors))

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "seed": self.seed,
            "version": self.version,
            "model": asdict(self.model),
            "data": asdict(self.data),
            "multiview": asdict(self.multiview),
            "mlm": asdict(self.mlm),
            "entity_masking": asdict(self.entity_masking),
            "objectives": asdict(self.objectives),
            "vocabulary": asdict(self.vocabulary),
            "training": asdict(self.training),
            "sanity_prompts": self.sanity_prompts,
        }

    def config_hash(self) -> str:
        """Deterministic short hash, same convention as Week 7/8's
        ``DaptConfig.config_hash`` (excludes sanity_prompts)."""
        payload = {
            "name": self.name,
            "seed": self.seed,
            "model": asdict(self.model),
            "data": asdict(self.data),
            "multiview": asdict(self.multiview),
            "mlm": asdict(self.mlm),
            "entity_masking": asdict(self.entity_masking),
            "objectives": asdict(self.objectives),
            "vocabulary": asdict(self.vocabulary),
            "training": asdict(self.training),
        }
        blob = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:12]

    def base_mlm_token_budget_matches(self, v1_config) -> bool:
        """Week 9 §5 / compute-matched protocol extension: verify the base
        MLM token budget (corpus, max_length, effective batch, epochs) is
        identical to the Week-8 FoodoBERT-v1 config, so a v1-vs-v2 MLM
        perplexity comparison isolates the effect of the EXTRA objectives,
        not a different token budget (per ``docs/compute_matched_protocol.md``'s
        explicit carve-out for Week 9: "Week 9's report must still show the
        same base MLM token count as v1 for a fair MLM-perplexity
        comparison").
        """
        return (
            self.data.train_file == v1_config.data.train_file
            and self.data.max_length == v1_config.data.max_length
            and self.training.effective_batch_size == v1_config.training.effective_batch_size
            and self.training.num_train_epochs == v1_config.training.num_train_epochs
        )
