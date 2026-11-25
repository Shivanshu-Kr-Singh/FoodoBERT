#!/usr/bin/env bash
# Waits for the training session (oa_full) to end, then runs the Week 9 evaluations
# sequentially. Launch inside tmux:  tmux new -d -s oa_eval 'bash scripts/run_week9_oa_eval_gpu.sh'
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv-gpu/bin/python
NEW=foodobert_oa_a1,foodobert_oa_a2_cookbert,foodobert_oa_a3_nosalience,foodobert_oa_a4_salience_mlm
CTRL=foodobert_p1_mlm_control,foodobert_p1_contrastive,cookbert_p1_contrastive
mkdir -p logs
while tmux has-session -t oa_full 2>/dev/null; do sleep 120; done
for m in ${NEW//,/ }; do [ -f models/$m/config.json ] || echo "WARNING: $m missing"; done
step() { echo "=== $1 $(date +%T)"; shift; "$@" || echo "FAILED: $*"; }
step order_probe $PY notebooks/22_order_probe.py --models foodobert_v1,cookbert,$CTRL,$NEW --baseline foodobert_p1_contrastive
step probes      $PY notebooks/14_probes.py --run --models $NEW --tag week9_oa_probes
step mlm_eval    $PY notebooks/18_phase3_mlm_eval.py --models $NEW --tag week9_oa_mlm
step gold_kfold  $PY notebooks/12_gold_kfold.py --run --models $NEW --tag week9_oa_gold_kfold
step catbench    $PY notebooks/23_catbench.py --run --models foodobert_v1,cookbert,$CTRL,$NEW
echo "=== ALL DONE $(date +%T)"
