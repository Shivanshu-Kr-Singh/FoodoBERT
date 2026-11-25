#!/usr/bin/env bash
# =============================================================================
# FoodoBERT — Week 10 4-model comparison — GPU server launch script
# =============================================================================
# Target: lab GPU server (NVIDIA RTX PRO 5000 Blackwell, 48 GB, CUDA 13).
# Mirrors scripts/run_week8_gpu.sh's structure: a CUDA-enabled venv, then
# launching inside tmux so the (multi-hour, possibly interrupted) run
# survives SSH drops.
#
# Usage (on the server, from the project root):
#   bash scripts/run_week10_gpu.sh setup    # one-time: venv + external models
#   bash scripts/run_week10_gpu.sh plan     # dry-run: validate + print plan (no GPU)
#   bash scripts/run_week10_gpu.sh smoke    # tiny real run, all 4 models x 3 tasks
#   bash scripts/run_week10_gpu.sh full     # the real 4-model x 3-seed comparison
#   bash scripts/run_week10_gpu.sh monitor  # tmux + nvidia-smi + tail the log
# =============================================================================
set -euo pipefail

VENV="${VENV:-.venv-gpu}"
PY="$VENV/bin/python"
PIP="$VENV/bin/pip"
TMUX_SESSION="foodobert_comparison"
LOG="reports/week10_comparison.log"
SMOKE_LOG="reports/week10_smoke_test.log"

setup() {
  echo "[setup] creating venv $VENV and installing GPU dependencies ..."
  python3 -m venv "$VENV"
  $PIP install --upgrade pip
  # Same cu128 reasoning as scripts/run_week8_gpu.sh: the RTX PRO 5000 is
  # Blackwell (sm_120), which needs a PyTorch build against CUDA>=12.8.
  $PIP install torch --index-url https://download.pytorch.org/whl/cu128
  $PIP install "transformers>=4.44" "datasets>=2.19" "accelerate>=0.33" \
               "tokenizers>=0.15" scikit-learn numpy pyyaml matplotlib
  echo "[setup] verifying CUDA ..."
  $PY -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO GPU')"
  echo "[setup] fetching external models (RecipeBERT lazy, CookBERT via gdown) ..."
  VENV="$VENV" bash scripts/fetch_external_models.sh
  echo "[setup] confirming FoodoBERT-v1's trained checkpoint is in place ..."
  if [ -f "models/foodobert_v1/model.safetensors" ]; then
    echo "[setup] OK: models/foodobert_v1/model.safetensors present."
  else
    echo "[setup] WARNING: models/foodobert_v1/model.safetensors missing." \
         "The real trained checkpoint should already live on this server at" \
         "models/foodobert_v1/ (Week 8's own training run writes it there" \
         "directly) -- nothing to fetch; if it's genuinely missing, Week 8's" \
         "training run has not completed on this server yet."
  fi
}

plan() {
  echo "[plan] dry-run: validate all 3 configs + print the run plan (no GPU needed) ..."
  $PY notebooks/10_model_comparison.py
}

smoke() {
  echo "[smoke] tiny real run across all 4 models x 3 tasks ..."
  echo "        (300 silver sentences / 300 train recipes / 100 eval recipes /"
  echo "         100 MLM docs / 1 epoch / 1 seed -- proves the full pipeline"
  echo "         runs end-to-end on the real GPU before committing hours to it)"
  nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv || true
  mkdir -p reports
  $PY notebooks/10b_week10_smoke_test.py \
      --n-silver-sentences 300 --n-train-recipes 300 --n-eval-recipes 100 \
      --n-mlm-docs 100 2>&1 | tee "$SMOKE_LOG"
  echo "[smoke] result written to reports/week10_smoke_test.{json,md}"
}

full() {
  echo "[full] checking GPU occupancy first ..."
  nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv || true
  echo "[full] NOTE: this is the real 4-model x 3-seed comparison (NER + cuisine"
  echo "       fine-tuning + MLM eval) -- a multi-hour run. Run 'smoke' first."
  echo "[full] launching in tmux session '$TMUX_SESSION' (detach: Ctrl-b d) ..."
  mkdir -p reports
  tmux new-session -d -s "$TMUX_SESSION" \
    "$PY notebooks/10_model_comparison.py --run 2>&1 | tee $LOG"
  echo "[full] started. Monitor with: bash scripts/run_week10_gpu.sh monitor"
}

monitor() {
  echo "=== nvidia-smi ==="; nvidia-smi || true
  echo "=== tmux sessions ==="; tmux ls || true
  echo "=== last 30 log lines ==="; tail -n 30 "$LOG" 2>/dev/null || echo "no log yet"
  echo "attach with: tmux attach -t $TMUX_SESSION"
}

cmd="${1:-plan}"
case "$cmd" in
  setup)   setup ;;
  plan)    plan ;;
  smoke)   smoke ;;
  full)    full ;;
  monitor) monitor ;;
  *) echo "usage: $0 {setup|plan|smoke|full|monitor}"; exit 1 ;;
esac
