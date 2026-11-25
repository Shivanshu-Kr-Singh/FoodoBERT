"""Registry of the models compared in the FoodoBERT benchmark (Week 10+).

Four models, loaded uniformly for every downstream comparison (qualitative
fill-mask, NER fine-tuning, cuisine classification, etc.):

  * ``bert-base-uncased``   — stock BERT, zero domain exposure (control).
  * ``foodobert_v1``        — this project's own DAPT model (Week 8), trained
                              on the full RecipeNLG structured corpus with
                              standard whole-word MLM.
  * ``recipebert``          — ``alexdseo/RecipeBERT`` on the HF Hub, an
                              independently published BERT fine-tuned on
                              Recipe1M+. External baseline from the literature.
  * ``cookbert``            — ``paschistrobel/CookBERT``, domain-adapted on
                              RecipeNLG instructions (the SAME source corpus
                              family as FoodoBERT) plus a 1,229-word vocabulary
                              expansion. Weights are not on the HF Hub; this
                              project downloads them once via ``gdown`` from
                              the author's public Google Drive folder (see
                              ``scripts/fetch_external_models.sh``) and loads
                              them from the local cache thereafter.

All four are loaded through the same ``ModelSpec`` interface so every
downstream script (fill-mask sanity check, NER fine-tuning, classification
fine-tuning) iterates over one list instead of hand-wiring four different
loading paths.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "0")  # these are ad-hoc comparisons,
                                               # not the offline training path

COOKBERT_LOCAL_DIR = "models/external/cookbert/CookBERT-checkpoint"
COOKBERT_GDRIVE_FOLDER = (
    "https://drive.google.com/drive/folders/1l1izk2hQp2AvLe0uFywoP0z3ZccMFng-"
)
RECIPEBERT_HUB_ID = "alexdseo/RecipeBERT"
FOODOBERT_V1_LOCAL_DIR = "models/foodobert_v1"


@dataclass(frozen=True)
class ModelSpec:
    """One comparable model: a stable key, a display label, where its
    weights/tokenizer come from, and whether it's this project's own model
    (vs. an external baseline from the literature)."""

    key: str
    label: str
    source: str          # HF Hub id, or a local directory path
    is_local_dir: bool    # True if `source` is a filesystem path
    is_own_model: bool    # True only for foodobert_v1
    citation: str = ""


MODEL_SPECS: list[ModelSpec] = [
    ModelSpec(
        key="bert_base",
        label="BERT-base (uncased, stock)",
        source="bert-base-uncased",
        is_local_dir=False,
        is_own_model=False,
        citation="Devlin et al. 2019",
    ),
    ModelSpec(
        key="foodobert_v1",
        label="FoodoBERT-v1 (ours, Week 8 DAPT)",
        source=FOODOBERT_V1_LOCAL_DIR,
        is_local_dir=True,
        is_own_model=True,
    ),
    ModelSpec(
        key="recipebert",
        label="RecipeBERT (alexdseo, Recipe1M+)",
        source=RECIPEBERT_HUB_ID,
        is_local_dir=False,
        is_own_model=False,
        citation="alexdseo/RecipeBERT, HF Hub",
    ),
    ModelSpec(
        key="cookbert",
        label="CookBERT (Strobelt, RecipeNLG)",
        source=COOKBERT_LOCAL_DIR,
        is_local_dir=True,
        is_own_model=False,
        citation="paschistrobel/CookBERT",
    ),
]


def _local(key: str, label: str, path: str, *, own: bool = True) -> ModelSpec:
    return ModelSpec(key=key, label=label, source=path, is_local_dir=True, is_own_model=own)


# Phase-3 checkpoints (trained on the GPU server; weights are not on the Mac).
# Kept in a SEPARATE list so MODEL_SPECS — the four-model comparison every
# Phase-1 runner and report defaults to — is unchanged. Each checkpoint dir has
# its tokenizer under ``tokenizer/`` (the loaders already look there).
PHASE3_MODEL_SPECS: list[ModelSpec] = [
    _local("foodobert_p0_control", "FoodoBERT-v1 + 25k MLM, Week-8 style (P0 control)",
           "models/foodobert_p0_control"),
    _local("foodobert_p0_hygiene", "FoodoBERT-v1 + 25k MLM, hygiene (P0)",
           "models/foodobert_p0_hygiene"),
    _local("foodobert_p1_mlm_control", "FoodoBERT-v1 + 10k MLM only (P1 control)",
           "models/foodobert_p1_mlm_control"),
    _local("foodobert_p1_contrastive", "FoodoBERT-v1 + MLM + contrastive (P1)",
           "models/foodobert_p1_contrastive"),
    _local("foodobert_p2_grounding", "FoodoBERT-v1 + MLM + grounding/swap (P2)",
           "models/foodobert_p2_grounding"),
    _local("cookbert_p1_contrastive", "CookBERT + MLM + contrastive (P1 baseline)",
           "models/cookbert_p1_contrastive", own=False),
    _local("bertbase_p1_contrastive", "bert-base + MLM + contrastive (P1 baseline)",
           "models/bertbase_p1_contrastive", own=False),
]

# Week 9 order-aware arms (see configs/week9_*.yaml, notebooks/21_week9_oa.py).
WEEK9_OA_MODEL_SPECS: list[ModelSpec] = [
    _local("foodobert_oa_a1", "Order-aware FoodoBERT (A1, the method)",
           "models/foodobert_oa_a1"),
    _local("foodobert_oa_a2_cookbert", "Order-aware method on CookBERT (A2)",
           "models/foodobert_oa_a2_cookbert", own=False),
    _local("foodobert_oa_a3_nosalience", "Order-aware without salience masking (A3)",
           "models/foodobert_oa_a3_nosalience"),
    _local("foodobert_oa_a4_salience_mlm", "Salience MLM + ingredient shuffle only (A4)",
           "models/foodobert_oa_a4_salience_mlm"),
]

ALL_MODEL_SPECS: list[ModelSpec] = MODEL_SPECS + PHASE3_MODEL_SPECS + WEEK9_OA_MODEL_SPECS


def get_model_spec(key: str) -> ModelSpec:
    for spec in ALL_MODEL_SPECS:
        if spec.key == key:
            return spec
    raise KeyError(f"Unknown model key {key!r}; choices: "
                   f"{[s.key for s in ALL_MODEL_SPECS]}")


def load_model_and_tokenizer(spec: ModelSpec):
    """Load a ``(tokenizer, model)`` pair for one registered model. Lazily
    imports torch/transformers so this module itself stays importable
    without them (same convention as the rest of ``src/training``)."""
    from transformers import AutoModelForMaskedLM, AutoTokenizer

    if spec.is_local_dir:
        path = Path(spec.source)
        if not path.exists():
            raise FileNotFoundError(
                f"{spec.label}: expected local weights at {path}, but they "
                f"don't exist. "
                + (
                    "Run `bash scripts/fetch_external_models.sh` to download "
                    "CookBERT first."
                    if spec.key == "cookbert"
                    else "Copy the trained FoodoBERT-v1 checkpoint from the "
                    "GPU server first."
                )
            )
        tokenizer_dir = path / "tokenizer"
        tokenizer_source = str(tokenizer_dir) if tokenizer_dir.exists() else str(path)
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_source)
        model = AutoModelForMaskedLM.from_pretrained(str(path))
    else:
        tokenizer = AutoTokenizer.from_pretrained(spec.source)
        model = AutoModelForMaskedLM.from_pretrained(spec.source)
    return tokenizer, model
