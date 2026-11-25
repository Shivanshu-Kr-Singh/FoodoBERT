#!/usr/bin/env bash
# =============================================================================
# Fetch the external comparison models (RecipeBERT, CookBERT) for the
# FoodoBERT benchmark. Run once on the GPU server (or any machine with
# internet + the .venv-gpu environment).
#
# RecipeBERT lives on the HF Hub and downloads lazily via `from_pretrained`
# the first time any script loads it (cached under ~/.cache/huggingface) —
# no explicit fetch step needed, listed here for completeness.
#
# CookBERT's weights are NOT on the HF Hub; the author publishes them as a
# public Google Drive folder. `gdown` handles the folder-download + Google
# Drive "large file" confirmation flow.
# =============================================================================
set -euo pipefail
VENV="${VENV:-.venv-gpu}"
PY="$VENV/bin/python"
PIP="$VENV/bin/pip"

COOKBERT_DIR="models/external/cookbert"
COOKBERT_GDRIVE_FOLDER="https://drive.google.com/drive/folders/1l1izk2hQp2AvLe0uFywoP0z3ZccMFng-?usp=sharing"

echo "[fetch] installing gdown ..."
$PIP install gdown -q

if [ -d "$COOKBERT_DIR/CookBERT-checkpoint" ] && [ -f "$COOKBERT_DIR/CookBERT-checkpoint/pytorch_model.bin" ]; then
  echo "[fetch] CookBERT already present at $COOKBERT_DIR/CookBERT-checkpoint — skipping."
else
  echo "[fetch] downloading CookBERT from the author's Google Drive folder ..."
  mkdir -p "$COOKBERT_DIR"
  "$VENV/bin/gdown" --folder "$COOKBERT_GDRIVE_FOLDER" -O "$COOKBERT_DIR"
fi

# -----------------------------------------------------------------------------
# FoodBase NER benchmark data (Phase 1 / E3). Lives in CookBERT's public GitHub
# repo, not on the HF Hub. CookBERT's repo carries no data licence, so this is
# a research-only copy and is gitignored (datasets/ in .gitignore) — never
# committed/redistributed. Cite the original FoodBase dataset (Popovski et al.,
# Database 2019) in the thesis.
# -----------------------------------------------------------------------------
FOODBASE_PATH="datasets/foodBase/foodbase_with_tags_for_5_tasks.json"
FOODBASE_URL="https://raw.githubusercontent.com/paschistrobel/CookBERT/main/datasets/foodBase/foodbase_with_tags_for_5_tasks.json"
if [ -f "$FOODBASE_PATH" ]; then
  echo "[fetch] FoodBase already present at $FOODBASE_PATH — skipping."
else
  echo "[fetch] downloading FoodBase NER data (CookBERT repo, research-only copy) ..."
  mkdir -p "$(dirname "$FOODBASE_PATH")"
  curl -fsSL "$FOODBASE_URL" -o "$FOODBASE_PATH"
  echo "[fetch] FoodBase: $(wc -l < "$FOODBASE_PATH") recipes."
fi

echo "[fetch] verifying RecipeBERT + CookBERT both load ..."
$PY -c "
from src.evaluation.model_registry import MODEL_SPECS, load_model_and_tokenizer
for spec in MODEL_SPECS:
    if spec.key == 'foodobert_v1':
        continue  # verified separately once the real checkpoint is in place
    tok, model = load_model_and_tokenizer(spec)
    print(f'{spec.label}: OK, vocab size {len(tok)}')
"
echo "[fetch] done."
