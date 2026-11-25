#!/usr/bin/env bash
# =============================================================================
# FoodoBERT — Phase 1 evaluation runs (E1/E2/E3/E5) — GPU server launch script
# =============================================================================
# Target: lab GPU server (NVIDIA RTX PRO 5000 Blackwell, 48 GB, CUDA 13, shared
# — ~10 GB free in practice). Mirrors scripts/run_week{8,10}_gpu.sh: a
# CUDA-enabled venv, then launching inside tmux so the multi-hour runs survive
# SSH drops.
#
# Phase 1 produces every per-example prediction + significance input the
# Phase-2 "comparison v1" report consumes. The four runs are INDEPENDENT of
# each other but share the ~10 GB GPU, so `full` runs them SEQUENTIALLY in one
# tmux session (no contention), then regenerates the comparison report. Each
# run can also be launched on its own via the per-step targets.
#
# Dependency order baked into `full`:
#   0. (setup) venv + external models (CookBERT weights) + FoodBase data
#   1. significance  — re-run NER+cuisine fine-tunes SAVING predictions (E1); the
#                      long pole (~10 GPU h: 12 NER + 12 cuisine runs)
#   2. gold_kfold    — few-shot gold-NER learning curves (E2, ~4-6 h)
#   3. cookbert      — FoodBase 5-scheme NER, CookBERT's protocol (E3, ~3 h/model)
#                      preceded by the CPU near-dup check (contamination caveat)
#   4. probes        — retrieval + step-order (E5, frozen encoder, minutes)
#   5. report        — regenerate reports/comparison_v1.md from the above
#
# Usage (on the server, from the project root):
#   bash scripts/run_phase1_gpu.sh setup       # one-time: venv + models + FoodBase
#   bash scripts/run_phase1_gpu.sh plan        # dry-run every runner's plan (no GPU)
#   bash scripts/run_phase1_gpu.sh smoke       # tiny real run of every runner
#   bash scripts/run_phase1_gpu.sh full        # ALL Phase-1 runs, in order, in tmux
#   bash scripts/run_phase1_gpu.sh significance # just E1 (in tmux)
#   bash scripts/run_phase1_gpu.sh gold_kfold   # just E2 (in tmux)
#   bash scripts/run_phase1_gpu.sh neardup      # just the FoodBase near-dup check (CPU)
#   bash scripts/run_phase1_gpu.sh cookbert     # just E3 (in tmux)
#   bash scripts/run_phase1_gpu.sh probes       # just E5 (in tmux)
#   bash scripts/run_phase1_gpu.sh report       # regenerate comparison_v1.md (no GPU)
#   bash scripts/run_phase1_gpu.sh monitor      # tmux + nvidia-smi + tail logs
# =============================================================================
set -euo pipefail

VENV="${VENV:-.venv-gpu}"
PY="$VENV/bin/python"
PIP="$VENV/bin/pip"
TMUX_SESSION="foodobert_phase1"

# Per-run model selection. All four for the metrics that compare all four;
# E3 (FoodBase) defaults to FoodoBERT-v1 + bert_base (bert_base is the
# calibration row vs CookBERT's published BERT numbers) — override with
# COOKBERT_MODELS="foodobert_v1,bert_base,recipebert" if you want RecipeBERT too.
ALL_MODELS="${ALL_MODELS:-bert_base,foodobert_v1,recipebert,cookbert}"
COOKBERT_MODELS="${COOKBERT_MODELS:-foodobert_v1,bert_base}"

mkdir -p reports logs

SIG_LOG="logs/phase1_significance.log"
KFOLD_LOG="logs/phase1_gold_kfold.log"
COOKBERT_LOG="logs/phase1_cookbert_suite.log"
PROBES_LOG="logs/phase1_probes.log"
FULL_LOG="logs/phase1_full.log"

# -----------------------------------------------------------------------------
setup() {
  echo "[setup] reusing/creating venv $VENV with GPU deps (same as Week 10) ..."
  if [ ! -x "$PY" ]; then
    python3 -m venv "$VENV"
    $PIP install --upgrade pip
    # RTX PRO 5000 is Blackwell (sm_120) -> needs torch built against CUDA>=12.8.
    $PIP install torch --index-url https://download.pytorch.org/whl/cu128
    $PIP install "transformers>=4.44" "datasets>=2.19" "accelerate>=0.33" \
                 "tokenizers>=0.15" scikit-learn numpy scipy pyyaml matplotlib
  else
    echo "[setup] $VENV already exists — skipping torch install."
  fi
  # seqeval is required by the FoodBase (E3) metric; install if missing.
  $PY -c "import seqeval" 2>/dev/null || { echo "[setup] installing seqeval ..."; $PIP install "seqeval>=1.2.2"; }
  echo "[setup] verifying CUDA ..."
  $PY -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO GPU')"
  echo "[setup] fetching external models + FoodBase data ..."
  VENV="$VENV" bash scripts/fetch_external_models.sh
  echo "[setup] confirming FoodoBERT-v1 checkpoint ..."
  [ -f "models/foodobert_v1/model.safetensors" ] \
    && echo "[setup] OK: models/foodobert_v1/model.safetensors present." \
    || echo "[setup] WARNING: models/foodobert_v1/model.safetensors missing — Week 8 training must have produced it on this server."
}

# -----------------------------------------------------------------------------
plan() {
  echo "[plan] dry-run every Phase-1 runner (no GPU) ..."
  echo "--- E1 significance (analysis-only on whatever predictions exist) ---"
  $PY notebooks/11_significance.py || true
  echo "--- E2 gold k-fold plan ---"
  $PY notebooks/12_gold_kfold.py || true
  echo "--- E3 cookbert suite plan ---"
  $PY notebooks/13_cookbert_suite.py || true
  echo "--- E5 probes plan ---"
  $PY notebooks/14_probes.py || true
}

# -----------------------------------------------------------------------------
smoke() {
  echo "[smoke] tiny real run of every runner (proves each path on the GPU) ..."
  nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv || true
  $PY notebooks/11_significance.py --finetune --smoke
  $PY notebooks/12_gold_kfold.py --run --smoke
  $PY notebooks/13_cookbert_suite.py --run --smoke
  $PY notebooks/14_probes.py --run --smoke
  echo "[smoke] all four runners completed their smoke paths."
}

# -----------------------------------------------------------------------------
# The individual real runs. Each is the command string; run_in_tmux wraps one
# in a detached tmux session, run_now runs it inline (used by `full`).
# -----------------------------------------------------------------------------
cmd_significance() { echo "$PY notebooks/11_significance.py --finetune --models $ALL_MODELS 2>&1 | tee $SIG_LOG"; }
cmd_gold_kfold()   { echo "$PY notebooks/12_gold_kfold.py --run --models $ALL_MODELS 2>&1 | tee $KFOLD_LOG"; }
cmd_neardup()      { echo "$PY notebooks/13_cookbert_suite.py --near-dup --models $COOKBERT_MODELS 2>&1 | tee -a $COOKBERT_LOG"; }
cmd_cookbert()     { echo "$PY notebooks/13_cookbert_suite.py --run --near-dup --models $COOKBERT_MODELS 2>&1 | tee $COOKBERT_LOG"; }
cmd_probes()       { echo "$PY notebooks/14_probes.py --run --models $ALL_MODELS 2>&1 | tee $PROBES_LOG"; }
cmd_report()       { echo "$PY notebooks/15_comparison_report.py 2>&1 | tee -a $FULL_LOG"; }

run_in_tmux() {
  local session="$1"; local command="$2"
  if tmux has-session -t "$session" 2>/dev/null; then
    echo "[tmux] session '$session' already exists — attach with: tmux attach -t $session"
    return 0
  fi
  echo "[tmux] launching '$session' (detach: Ctrl-b d) ..."
  tmux new-session -d -s "$session" "$command"
  echo "[tmux] started. Monitor: bash scripts/run_phase1_gpu.sh monitor"
}

# -----------------------------------------------------------------------------
full() {
  echo "[full] GPU occupancy before launch:"
  nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv || true
  echo "[full] running ALL Phase-1 runs sequentially in tmux '$TMUX_SESSION'"
  echo "       (significance ~10h -> gold_kfold ~4-6h -> cookbert ~6h -> probes"
  echo "        ~minutes -> regenerate comparison_v1.md). Run 'smoke' first."
  echo "[full] detach with Ctrl-b d; the run continues after SSH drops."
  local script="
set -e
echo '=== [1/5] E1 significance (predictions + CIs) ==='; $(cmd_significance)
echo '=== [2/5] E2 few-shot gold NER curves ==='; $(cmd_gold_kfold)
echo '=== [3/5] E3 FoodBase NER + near-dup ==='; $(cmd_cookbert)
echo '=== [4/5] E5 retrieval + step-order probes ==='; $(cmd_probes)
echo '=== [5/5] Phase 2 comparison_v1 report ==='; $(cmd_report)
echo '=== Phase 1 complete. reports/comparison_v1.md regenerated. ==='
"
  if tmux has-session -t "$TMUX_SESSION" 2>/dev/null; then
    echo "[full] session '$TMUX_SESSION' already running — attach with: tmux attach -t $TMUX_SESSION"
    exit 0
  fi
  tmux new-session -d -s "$TMUX_SESSION" "bash -lc \"$script\" 2>&1 | tee $FULL_LOG"
  echo "[full] started. Monitor: bash scripts/run_phase1_gpu.sh monitor"
}

# -----------------------------------------------------------------------------
monitor() {
  echo "=== nvidia-smi ==="; nvidia-smi || true
  echo "=== tmux sessions ==="; tmux ls || true
  for log in "$FULL_LOG" "$SIG_LOG" "$KFOLD_LOG" "$COOKBERT_LOG" "$PROBES_LOG"; do
    if [ -f "$log" ]; then
      echo "=== last 15 lines of $log ==="; tail -n 15 "$log"
    fi
  done
  echo "attach with: tmux attach -t $TMUX_SESSION"
}

# -----------------------------------------------------------------------------
cmd="${1:-plan}"
case "$cmd" in
  setup)        setup ;;
  plan)         plan ;;
  smoke)        smoke ;;
  full)         full ;;
  significance) run_in_tmux "${TMUX_SESSION}_sig"     "$(cmd_significance)" ;;
  gold_kfold)   run_in_tmux "${TMUX_SESSION}_kfold"   "$(cmd_gold_kfold)" ;;
  neardup)      eval "$(cmd_neardup)" ;;
  cookbert)     run_in_tmux "${TMUX_SESSION}_cookbert" "$(cmd_cookbert)" ;;
  probes)       run_in_tmux "${TMUX_SESSION}_probes"  "$(cmd_probes)" ;;
  report)       eval "$(cmd_report)" ;;
  monitor)      monitor ;;
  *) echo "usage: $0 {setup|plan|smoke|full|significance|gold_kfold|neardup|cookbert|probes|report|monitor}"; exit 1 ;;
esac
