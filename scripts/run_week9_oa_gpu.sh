#!/usr/bin/env bash
# Week 9 order-aware arms on the lab GPU server (shared; ~6.5 GB free).
# Usage (project root): bash scripts/run_week9_oa_gpu.sh {check|dryrun [ARM] [N]|full|a4|monitor}
set -euo pipefail
PY="${VENV:-.venv-gpu}/bin/python"
mkdir -p logs reports
occupancy() { nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv; }
case "${1:-check}" in
  check)  $PY notebooks/21_week9_oa.py ;;
  dryrun) occupancy; $PY notebooks/21_week9_oa.py --arm "${2:-a4}" --dry-run "${3:-300}" ;;
  a4|full)
    occupancy
    arm=all; [ "$1" = a4 ] && arm=a4
    s="oa_$1"
    tmux has-session -t "$s" 2>/dev/null && { echo "session $s exists"; exit 0; }
    tmux new-session -d -s "$s" "cd $PWD && $PY notebooks/21_week9_oa.py --run --arm $arm 2>&1 | tee logs/week9_oa_$1.log"
    echo "started tmux $s (logs/week9_oa_$1.log)";;
  monitor) tmux ls || true; occupancy; tail -n 5 logs/week9_oa_*.log;;
esac
