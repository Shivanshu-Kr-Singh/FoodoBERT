#!/usr/bin/env bash
# =============================================================================
# FoodoBERT v1 — Week 8 Domain-Adaptive Pretraining — GPU server launch script
# =============================================================================
# Target: lab GPU server (NVIDIA RTX PRO 5000 Blackwell, 48 GB, CUDA 13).
# This script sets up a CUDA-enabled Python env, then launches DAPT inside tmux
# so the (multi-hour, possibly interrupted) run survives SSH drops.
#
# See docs/week8_time_estimate.md for the shared-GPU time analysis and
# docs/week8/README (below) for the full walkthrough.
#
# Usage (on the server, from the project root):
#   bash scripts/run_week8_gpu.sh setup     # one-time: create venv + install torch
#   bash scripts/run_week8_gpu.sh smoke     # Week 7 GATE: 1000-recipe end-to-end test
#   bash scripts/run_week8_gpu.sh baseline  # Week 7: train the compute-matched baseline
#   bash scripts/run_week8_gpu.sh plan      # dry-run: validate + print plan (no GPU)
#   bash scripts/run_week8_gpu.sh train     # launch FoodoBERT-v1 training in a tmux session
#   bash scripts/run_week8_gpu.sh resume <checkpoint_dir>
#   bash scripts/run_week8_gpu.sh monitor   # tail the log / nvidia-smi
# =============================================================================
set -euo pipefail

VENV="${VENV:-.venv-gpu}"
PY="$VENV/bin/python"
PIP="$VENV/bin/pip"
CONFIG="configs/week8_dapt.yaml"
BASELINE_CONFIG="configs/week7_baseline.yaml"
TMUX_SESSION="foodobert_v1"
BASELINE_SESSION="foodobert_baseline"
LOG="reports/week8_train.log"
BASELINE_LOG="reports/week7_baseline_train.log"

setup() {
  echo "[setup] creating venv $VENV and installing GPU dependencies ..."
  python3 -m venv "$VENV"
  $PIP install --upgrade pip
  # Install a CUDA-enabled PyTorch build matching the server's CUDA runtime.
  # The RTX PRO 5000 is Blackwell (compute capability sm_120), which PyTorch
  # only supports starting from the 2.7.0 release built against CUDA>=12.8 —
  # cu124 wheels predate Blackwell support and will fail with
  # "CUDA capability sm_120 is not compatible with the current PyTorch
  # installation". Use the cu128 index instead.
  $PIP install torch --index-url https://download.pytorch.org/whl/cu128
  $PIP install "transformers>=4.44" "datasets>=2.19" "accelerate>=0.33" \
               "tokenizers>=0.15" scikit-learn numpy pyyaml matplotlib
  echo "[setup] verifying CUDA ..."
  $PY -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO GPU')"
}

plan() {
  echo "[plan] dry-run: validate config + print training plan (no GPU needed) ..."
  $PY notebooks/08_week8_pretrain.py --config "$CONFIG"
}

smoke() {
  echo "[smoke] Week 7 GATE: small-scale 1000-recipe end-to-end test ..."
  echo "        model loads -> tokenizer -> masking -> training -> checkpoint -> eval"
  $PY notebooks/07b_week7_smoke_test.py --n-recipes 1000 --max-steps 20
  echo "[smoke] result written to reports/week7_smoke_test.json"
}

baseline() {
  echo "[baseline] checking GPU occupancy first ..."
  nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv || true
  echo "[baseline] training the compute-matched baseline (same corpus/steps/tokens as v1) ..."
  echo "[baseline] launching in tmux session '$BASELINE_SESSION' (detach: Ctrl-b d) ..."
  mkdir -p reports
  tmux new-session -d -s "$BASELINE_SESSION" \
    "$PY notebooks/08_week8_pretrain.py --config $BASELINE_CONFIG --train --sanity-check --plot 2>&1 | tee $BASELINE_LOG"
  echo "[baseline] started. Monitor with: tmux attach -t $BASELINE_SESSION"
}

train() {
  echo "[train] checking GPU occupancy first ..."
  nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv || true
  echo "[train] NOTE: GPU is shared. If a vLLM server holds ~38 GB, only ~10 GB is free."
  echo "        The config defaults to per_device_batch=8 + grad-accum=4 (fits ~10 GB)."
  echo "        If the GPU is free, raise per_device_train_batch_size to 32 in $CONFIG."
  echo "[train] launching in tmux session '$TMUX_SESSION' (detach: Ctrl-b d) ..."
  mkdir -p reports
  tmux new-session -d -s "$TMUX_SESSION" \
    "$PY notebooks/08_week8_pretrain.py --config $CONFIG --train --sanity-check --plot 2>&1 | tee $LOG"
  echo "[train] started. Monitor with: bash scripts/run_week8_gpu.sh monitor"
}

resume() {
  local ckpt="${1:?usage: resume <checkpoint_dir>}"
  echo "[resume] resuming from $ckpt in tmux session '$TMUX_SESSION' ..."
  tmux new-session -d -s "$TMUX_SESSION" \
    "$PY notebooks/08_week8_pretrain.py --config $CONFIG --train --resume $ckpt --sanity-check --plot 2>&1 | tee -a $LOG"
}

monitor() {
  echo "=== nvidia-smi ==="; nvidia-smi || true
  echo "=== tmux sessions ==="; tmux ls || true
  echo "=== last 30 log lines ==="; tail -n 30 "$LOG" 2>/dev/null || echo "no log yet"
  echo "attach with: tmux attach -t $TMUX_SESSION"
}

cmd="${1:-plan}"
case "$cmd" in
  setup)    setup ;;
  smoke)    smoke ;;
  baseline) baseline ;;
  plan)     plan ;;
  train)    train ;;
  resume)   resume "${2:-}" ;;
  monitor)  monitor ;;
  *) echo "usage: $0 {setup|smoke|baseline|plan|train|resume <ckpt>|monitor}"; exit 1 ;;
esac
