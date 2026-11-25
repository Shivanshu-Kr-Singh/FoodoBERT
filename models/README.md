# FoodoBERT models — training on the GPU server

Model checkpoints are produced on the lab GPU server (NVIDIA RTX PRO 5000
Blackwell, 48 GB). They are **not** trained on the Mac (no CUDA / torch). The
Week-8 pipeline is fully built and validated locally in dry-run mode; this doc
is the walkthrough for the actual training run.

## Directories

| Dir | Model | Produced in |
|---|---|---|
| `baseline_bert/` | `bert-base-uncased` fine-tuned on the culinary corpus (control) | Week 7 |
| `foodobert_v1/` | DAPT (MLM) — this week | **Week 8** |
| `foodobert_v2a/`, `foodobert_v2b/` | multi-objective | Week 9 |
| `foodobert_final/` | best model | Week 14 |

Each trained model dir contains: `config.json`, `tokenizer/` files,
`model.safetensors`, and `training_metadata.json`.

## Week 8 — one-time setup on the server

```bash
# from the project root on <GPU_HOST>
bash scripts/run_week8_gpu.sh setup      # creates .venv-gpu, installs CUDA torch + HF stack
bash scripts/run_week8_gpu.sh plan       # dry-run: validate config + print the plan (no GPU)
```

Confirm CUDA is visible (`torch.cuda.is_available() == True`) and note the GPU
name printed by `setup`.

## Week 8 — launch training

```bash
bash scripts/run_week8_gpu.sh train      # runs in tmux session 'foodobert_v1'
bash scripts/run_week8_gpu.sh monitor    # nvidia-smi + tail the log
tmux attach -t foodobert_v1              # watch live; detach with Ctrl-b d
```

### Shared-GPU note (important)

`nvidia-smi` previously showed a vLLM server holding ~38 of 48 GB (only ~10 GB
free). The config defaults to the **shared** profile:
`per_device_train_batch_size: 8` + `gradient_accumulation_steps: 4`
(effective batch 32), which fits ~10 GB.

- **If the GPU is free**, raise `per_device_train_batch_size` to `32` in
  `configs/week8_dapt.yaml` for ~1.5–2× faster training.
- **If you hit OOM**, set `gradient_checkpointing: true` (slower, ~40% less
  VRAM) and/or drop `per_device_train_batch_size` to `4`.

Expected wall-clock (2 epochs, 613M tokens): **~8–12 h** if the GPU is free,
**~15–30 h** (over ~2–4 calendar days) if shared. See
`docs/week8_time_estimate.md`.

## Resume after an interruption

Checkpoints are written every 2000 steps to `models/foodobert_v1/checkpoint-*`.
If the run is interrupted (SSH drop, GPU reclaimed):

```bash
bash scripts/run_week8_gpu.sh resume models/foodobert_v1/checkpoint-<latest>
```

## After training — the GATE

Training writes `models/foodobert_v1/training_metadata.json` with
`results.final_eval_loss`. The **GATE** is: FoodoBERT-v1 validation loss must be
**lower than bert-base-uncased** on held-out culinary text. The `--sanity-check`
and `--plot` flags also produce `reports/week8_sanity_check.md` and
`reports/figures/week8_loss_curve.png`. Copy the finished `foodobert_v1/` dir
back to the Mac (or keep on the server) for Week-9/10.
