"""CookBERT's FoodBase 5-scheme NER benchmark, run under CookBERT's EXACT
protocol (Phase 1 / E3).

Unlike this project's silver NER test (which caps every model at the rule
labeller's own F1) and unlike the Mereddy similarity benchmark (whose test set
leaks into training, see the research report section 1.4), CookBERT's FoodBase
evaluation is a fully reproducible, published head-to-head: the folds, the
hyperparameters, and even CookBERT's own per-fold predictions are public
(research report section 3.2). Running FoodoBERT-v1 and bert-base under the
same protocol turns CookBERT's published numbers into a direct, paired target.

**Exact protocol replicated** (from CookBERT's ``run_ner.py`` + its
``run_ner.ipynb`` invocation, both read from the public repo):

* Data: ``datasets/foodBase/foodbase_with_tags_for_5_tasks.json``, 1,000
  pre-shuffled recipes, one JSON object per line, token column ``words`` and
  five tag columns ``ner-<scheme>`` for scheme in {food-classification,
  foodon, hansard-closest, hansard-parent, snomedct}.
* 10-fold CV by CONTIGUOUS 10% slices of the (already shuffled) file: fold k's
  test set is rows ``[k*n/10 : (k+1)*n/10]`` and its train set is everything
  else. CookBERT used HF ``datasets`` percentage splits (``train[k%:k+10%]``);
  on exactly 1,000 rows those are the clean 100-row contiguous slices this
  module reproduces (:func:`make_contiguous_folds`), with the same floor
  rounding for any other row count.
* Label set: the SORTED union of the labels seen in the fold's train rows plus
  any extra labels appearing only in its test rows (CookBERT's ``get_label_list``
  behaviour), so test-only labels never crash decoding.
* Tokenisation/alignment: first sub-word of each word carries its label, the
  rest get -100 (``label_all_tokens=False``). Dynamic padding, no max-length
  cap (``max_seq_length=None``).
* Fine-tune: 15 epochs, lr 2e-5, per-device batch 16, gradient accumulation 2
  (effective batch 32), seed 42, ``do_train``+``do_predict`` (no eval split).
* Metric: seqeval overall precision/recall/F1/accuracy — the SAME metric and
  library CookBERT reported.
* Predictions saved per fold in CookBERT's own ``predictions_fold_<k>.txt``
  format (one space-joined tag sequence per test recipe), so they can be
  compared recipe-by-recipe against CookBERT's released predictions.

**Published CookBERT FoodBase F1** (the numbers to beat / tie), from the
thesis via the research report: food-classification 94.47, foodon 73.42,
hansard-parent 85.83, hansard-closest 76.08, snomedct 71.87. bert-base-uncased
is also run here as a calibration check that the environment reproduces
CookBERT's published BERT row before any FoodoBERT win/loss is trusted.

**Contamination caveat:** FoodBase recipes are from Allrecipes, and
allrecipes.com contributes tens of thousands of recipes to RecipeNLG, so some
FoodBase recipes may be in FoodoBERT's / CookBERT's unlabelled pretraining
text. :func:`src.evaluation.foodbase_dedup.near_dup_check` quantifies the
overlap and must be reported alongside any result here.

The data file is NOT committed to this repo (CookBERT's repo carries no data
licence; use the copy for research only). ``scripts/fetch_external_models.sh``
downloads it; :func:`load_foodbase` raises a clear error if it is missing.
Everything that does not need a GPU — loading, folds, label lists — is
torch-free and unit-tested; only :func:`run_fold` imports torch.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

import yaml

logger = logging.getLogger("phase1.cookbert_suite")

FOODBASE_PATH = "datasets/foodBase/foodbase_with_tags_for_5_tasks.json"
WORDS_COLUMN = "words"

# The five FoodBase tagging schemes, in the research-report order, each paired
# with its JSON tag column and CookBERT's published overall F1 (the target).
SCHEMES: dict[str, dict] = {
    "food-classification": {"column": "ner-food-classification", "cookbert_f1": 94.47},
    "foodon": {"column": "ner-foodon", "cookbert_f1": 73.42},
    "hansard-parent": {"column": "ner-hansard-parent", "cookbert_f1": 85.83},
    "hansard-closest": {"column": "ner-hansard-closest", "cookbert_f1": 76.08},
    "snomedct": {"column": "ner-snomedct", "cookbert_f1": 71.87},
}

# CookBERT's released per-fold predictions live under this subtree of its repo
# checkout (not committed here); used for the paired recipe-by-recipe compare.
COOKBERT_PRED_SUBDIR = (
    "CookBERT/finetune_for_downstream_tasks/named_entity_recognition/model_output/CookBERT"
)


# ──────────────────────────────────────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class CookbertSuiteConfig:
    """FoodBase NER config — the exact CookBERT hyperparameters. Identical
    across all models; only the model/tokenizer differs."""

    k_folds: int = 10
    schemes: list[str] = field(default_factory=lambda: list(SCHEMES))
    num_train_epochs: int = 15
    learning_rate: float = 2e-5
    per_device_train_batch_size: int = 16
    gradient_accumulation_steps: int = 2
    seed: int = 42
    max_seq_length: int | None = None
    eval_batch_size: int = 32

    @classmethod
    def from_yaml(cls, path: str | Path) -> CookbertSuiteConfig:
        with open(path, encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}
        valid = {f for f in cls.__dataclass_fields__}
        cfg = cls(**{k: v for k, v in raw.items() if k in valid})
        cfg.validate()
        return cfg

    def validate(self) -> None:
        errors: list[str] = []
        if self.k_folds < 2:
            errors.append("k_folds must be >= 2")
        unknown = [s for s in self.schemes if s not in SCHEMES]
        if unknown:
            errors.append(f"unknown scheme(s) {unknown}; choices {list(SCHEMES)}")
        if not self.schemes:
            errors.append("schemes must be non-empty")
        if self.num_train_epochs <= 0:
            errors.append("num_train_epochs must be > 0")
        if self.learning_rate <= 0:
            errors.append("learning_rate must be > 0")
        if self.per_device_train_batch_size <= 0:
            errors.append("per_device_train_batch_size must be > 0")
        if self.gradient_accumulation_steps <= 0:
            errors.append("gradient_accumulation_steps must be > 0")
        if self.eval_batch_size <= 0:
            errors.append("eval_batch_size must be > 0")
        if errors:
            raise ValueError("Invalid CookBERT-suite config:\n  - " + "\n  - ".join(errors))


# ──────────────────────────────────────────────────────────────────────────────
# Data loading
# ──────────────────────────────────────────────────────────────────────────────

def load_foodbase(path: str | Path = FOODBASE_PATH) -> list[dict]:
    """Load FoodBase as a list of per-recipe dicts, preserving FILE ORDER
    (the folds depend on it — the file is already shuffled and the order is
    the published fold order). Each dict keeps ``words`` + every ``ner-*``
    column. Raises a clear error if the file is not present."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(
            f"FoodBase data not found at {p}. It is not committed to this repo "
            f"(CookBERT's repo carries no data licence). Download it first with "
            f"`bash scripts/fetch_external_models.sh` (or copy CookBERT's "
            f"{FOODBASE_PATH})."
        )
    rows: list[dict] = []
    with open(p, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def recipe_text(row: dict) -> str:
    """The recipe's instruction text (``words`` joined with spaces) — used by
    the near-dup check and to key the paired comparison with CookBERT."""
    return " ".join(row.get(WORDS_COLUMN) or [])


# ──────────────────────────────────────────────────────────────────────────────
# Folds (contiguous 10% slices, reproducing HF percentage splits)
# ──────────────────────────────────────────────────────────────────────────────

def make_contiguous_folds(n: int, k: int = 10) -> list[tuple[list[int], list[int]]]:
    """Return ``k`` ``(train_indices, test_indices)`` pairs over ``range(n)``.

    Fold j's test set is the contiguous slice ``[floor(j*n/k) :
    floor((j+1)*n/k)]`` and its train set is every other index, exactly
    matching CookBERT's HF ``train[j*10%:(j+1)*10%]`` split (floor rounding at
    each boundary). On n=1000, k=10 these are the clean 100-row slices.
    """
    if k < 2:
        raise ValueError(f"k must be >= 2, got {k}")
    if n < k:
        raise ValueError(f"n={n} must be >= k={k}")
    bounds = [(j * n) // k for j in range(k + 1)]
    folds: list[tuple[list[int], list[int]]] = []
    for j in range(k):
        lo, hi = bounds[j], bounds[j + 1]
        test_idx = list(range(lo, hi))
        train_idx = list(range(0, lo)) + list(range(hi, n))
        folds.append((train_idx, test_idx))
    return folds


def build_label_list(train_tag_seqs: list[list[str]], test_tag_seqs: list[list[str]]) -> list[str]:
    """Sorted union of all labels in the train rows, then any test-only labels
    appended — CookBERT's ``get_label_list`` behaviour (train labels sorted;
    test-only labels added so decoding never hits an unknown label)."""
    def _unique_sorted(seqs: list[list[str]]) -> list[str]:
        s: set[str] = set()
        for seq in seqs:
            s |= set(seq)
        return sorted(s)

    label_list = _unique_sorted(train_tag_seqs)
    for lab in _unique_sorted(test_tag_seqs):
        if lab not in label_list:
            label_list.append(lab)
    return label_list


def build_fold_plan(rows: list[dict], cfg: CookbertSuiteConfig) -> dict:
    """Torch-free run plan: per scheme, the fold sizes and label-set size for
    each fold, and the total run count. Lets the dry-run show the exact budget
    and label schema before any GPU time."""
    n = len(rows)
    folds = make_contiguous_folds(n, cfg.k_folds)
    per_scheme = {}
    for scheme in cfg.schemes:
        col = SCHEMES[scheme]["column"]
        fold_info = []
        for f_idx, (train_idx, test_idx) in enumerate(folds):
            train_tags = [rows[i][col] for i in train_idx]
            test_tags = [rows[i][col] for i in test_idx]
            labels = build_label_list(train_tags, test_tags)
            fold_info.append({
                "fold": f_idx, "n_train": len(train_idx), "n_test": len(test_idx),
                "n_labels": len(labels),
            })
        per_scheme[scheme] = {
            "column": col,
            "cookbert_f1": SCHEMES[scheme]["cookbert_f1"],
            "folds": fold_info,
            "n_runs": cfg.k_folds,
        }
    return {
        "n_recipes": n,
        "k_folds": cfg.k_folds,
        "schemes": list(cfg.schemes),
        "per_scheme": per_scheme,
        "total_runs_per_model": len(cfg.schemes) * cfg.k_folds,
    }


# ──────────────────────────────────────────────────────────────────────────────
# One fold: fine-tune + predict (needs torch)
# ──────────────────────────────────────────────────────────────────────────────

def run_fold(
    model_key: str,
    scheme: str,
    fold: int,
    rows: list[dict],
    cfg: CookbertSuiteConfig,
    *,
    experiments_dir: str | Path | None = None,
    max_train: int | None = None,
) -> dict:
    """Fine-tune ``model_key`` on fold ``fold``'s 90% train split for
    ``scheme`` and predict its 10% test split, returning seqeval overall
    metrics. Reproduces CookBERT's ``run_ner.py`` exactly (fold slicing, label
    list, first-subword alignment, 15 epochs / lr 2e-5 / batch 16 x accum 2 /
    seed 42, dynamic padding, seqeval). Needs torch + transformers + datasets
    + seqeval (lazy imports). If ``experiments_dir`` is given, writes
    ``predictions_fold_<fold>.txt`` (CookBERT's format) under
    ``<experiments_dir>/cookbert_suite/<model>/<scheme>/``.
    """
    import tempfile

    import torch
    from seqeval.metrics import (
        accuracy_score,
        f1_score,
        precision_score,
        recall_score,
    )
    from transformers import (
        AutoModelForTokenClassification,
        DataCollatorForTokenClassification,
        Trainer,
        TrainingArguments,
    )

    from src.evaluation.head_models import build_head_model
    from src.evaluation.model_registry import get_model_spec
    from src.utils.reproducibility import set_seed

    if scheme not in SCHEMES:
        raise ValueError(f"unknown scheme {scheme!r}")
    col = SCHEMES[scheme]["column"]
    folds = make_contiguous_folds(len(rows), cfg.k_folds)
    train_idx, test_idx = folds[fold]
    train_rows = [rows[i] for i in train_idx]
    test_rows = [rows[i] for i in test_idx]
    # Smoke-test hook ONLY: shrink the train split without touching the fold
    # definition or the test split (never set in a real run).
    if max_train is not None:
        train_rows = train_rows[:max_train]

    train_tags = [r[col] for r in train_rows]
    test_tags = [r[col] for r in test_rows]
    label_list = build_label_list(train_tags, test_tags)
    label2id = {lab: i for i, lab in enumerate(label_list)}
    id2label = {i: lab for lab, i in label2id.items()}

    set_seed(cfg.seed)
    spec = get_model_spec(model_key)
    tokenizer, model = build_head_model(
        spec, AutoModelForTokenClassification,
        num_labels=len(label_list), id2label=id2label, label2id=label2id,
    )

    from datasets import Dataset

    def _tok(example):
        enc = tokenizer(
            example[WORDS_COLUMN], is_split_into_words=True, truncation=True,
            max_length=cfg.max_seq_length,
        )
        word_ids = enc.word_ids()
        labels, prev = [], None
        for wid in word_ids:
            if wid is None:
                labels.append(-100)
            elif wid != prev:
                labels.append(label2id[example[col][wid]])
            else:
                labels.append(-100)  # label_all_tokens=False
            prev = wid
        enc["labels"] = labels
        return enc

    train_ds = Dataset.from_list(
        [{WORDS_COLUMN: r[WORDS_COLUMN], col: r[col]} for r in train_rows]
    ).map(_tok, remove_columns=[WORDS_COLUMN, col])
    collator = DataCollatorForTokenClassification(tokenizer)

    with tempfile.TemporaryDirectory(prefix="cookbert_suite_") as tmp_dir:
        args = TrainingArguments(
            output_dir=tmp_dir,
            num_train_epochs=cfg.num_train_epochs,
            learning_rate=cfg.learning_rate,
            per_device_train_batch_size=cfg.per_device_train_batch_size,
            per_device_eval_batch_size=cfg.eval_batch_size,
            gradient_accumulation_steps=cfg.gradient_accumulation_steps,
            save_strategy="no",
            eval_strategy="no",
            logging_steps=50,
            report_to="none",
            seed=cfg.seed,
            remove_unused_columns=False,
            disable_tqdm=True,
        )
        trainer = Trainer(model=model, args=args, train_dataset=train_ds, data_collator=collator)
        trainer.train()

        # Predict on the test fold, decode first-subword tags per recipe.
        device = trainer.args.device
        model.eval()
        model.to(device)
        true_predictions: list[list[str]] = []
        true_labels: list[list[str]] = []
        with torch.no_grad():
            for start in range(0, len(test_rows), cfg.eval_batch_size):
                batch = test_rows[start:start + cfg.eval_batch_size]
                enc = tokenizer(
                    [r[WORDS_COLUMN] for r in batch], is_split_into_words=True,
                    truncation=True, max_length=cfg.max_seq_length,
                    padding=True, return_tensors="pt",
                )
                logits = model(**{k: v.to(device) for k, v in enc.items()}).logits
                pred_ids = logits.argmax(-1).cpu().numpy()
                for i, r in enumerate(batch):
                    word_ids = enc.word_ids(batch_index=i)
                    gold = r[col]
                    pred_seq, gold_seq, prev = [], [], None
                    for j, wid in enumerate(word_ids):
                        if wid is None or wid == prev:
                            prev = wid
                            continue
                        pred_seq.append(id2label[int(pred_ids[i, j])])
                        gold_seq.append(gold[wid])
                        prev = wid
                    true_predictions.append(pred_seq)
                    true_labels.append(gold_seq)

    metrics = {
        "precision": round(float(precision_score(true_labels, true_predictions)), 4),
        "recall": round(float(recall_score(true_labels, true_predictions)), 4),
        "f1": round(float(f1_score(true_labels, true_predictions)), 4),
        "accuracy": round(float(accuracy_score(true_labels, true_predictions)), 4),
    }

    pred_path = None
    if experiments_dir is not None:
        out_dir = Path(experiments_dir) / "cookbert_suite" / model_key / scheme
        out_dir.mkdir(parents=True, exist_ok=True)
        pred_path = out_dir / f"predictions_fold_{fold}.txt"
        with open(pred_path, "w", encoding="utf-8") as fh:
            for seq in true_predictions:
                fh.write(" ".join(seq) + "\n")
        pred_path = str(pred_path)

    del model, trainer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {
        "model_key": model_key, "scheme": scheme, "fold": fold,
        "n_train": len(train_rows), "n_test": len(test_rows),
        "n_labels": len(label_list), "metrics": metrics,
        "predictions_path": pred_path,
    }


def aggregate_scheme(fold_results: list[dict]) -> dict:
    """Mean±std of precision/recall/F1/accuracy over a scheme's folds."""
    import statistics

    def _ms(vals: list[float]) -> dict:
        vals = [v for v in vals if v is not None]
        if not vals:
            return {"mean": None, "std": None, "n": 0}
        return {
            "mean": round(statistics.mean(vals), 4),
            "std": round(statistics.pstdev(vals), 4) if len(vals) > 1 else 0.0,
            "n": len(vals),
        }

    return {
        key: _ms([r["metrics"][key] for r in fold_results])
        for key in ("precision", "recall", "f1", "accuracy")
    }
