# Week 13b GPU todo (DONE: results in reports/week13_gpu_rerun.md)
Local run used the 2000-sentence fallback model. To repeat with the real GPU NER model and a few seeds, on the GPU server (repo at `~/BTP`):

```
cd ~/BTP && .venv-gpu/bin/python -m src.pipeline.loop --model models/foodobert_v1_ner --n 2000 --iters 2 --device cuda --out experiments/loop/results_gpu.json > logs/loop_gpu.log 2>&1
```
Needs `src/pipeline/loop.py`, `src/pipeline/forward.py` and `data/processed/*vocabulary.json` on the server (sync the repo first). Larger pools need editing `MAX_N` in `loop.py`; it is capped at 2000 on purpose. Then copy back: `scp -r <USER>@<GPU_HOST>:~/BTP/experiments/loop ./experiments/loop_gpu`.
