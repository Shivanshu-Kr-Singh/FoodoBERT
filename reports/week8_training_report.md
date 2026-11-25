# FoodoBERT v1 — Domain-Adaptive Pretraining

**Week 8 — FoodoBERT**

> **SETUP COMPLETE — TRAINING PENDING.** The full DAPT pipeline is built, validated, and planned. Training runs on the lab GPU server (see `scripts/run_week8_gpu.sh`). The GATE (FoodoBERT-v1 val loss < BERT-base) is evaluated after that run.

## 1. Training setup

| Item | Value |
| --- | --- |
| Base model | `bert-base-uncased` |
| Objective | Masked Language Modeling (MLM), dynamic masking |
| Special tokens | `[RECIPE]`, `[INGREDIENT]`, `[PROCESS]`, `[INSTRUCTIONS]` |
| Corpus | `corpus/structured/train.txt` (structured) |
| Max length | 512 |
| MLM probability | 0.15 |
| Whole-word masking | True |
| Learning rate | 5e-05 (warmup 0.1) |
| Epochs | 2 |
| Precision | bf16 |
| Per-device batch | 8 |
| Gradient accumulation | 4 |
| Effective batch | 32 |
| Early stopping patience | 3 |

## 2. Training budget + ETA

| Metric | Value |
| --- | --- |
| Train documents | 1,782,865 |
| Val documents | 222,728 |
| Avg tokens/doc | 172.0 |
| Steps/epoch | 55,715 |
| Total steps | 111,430 |
| Warmup steps | 11,143 |
| Total tokens | 613,305,560 |
| **ETA (GPU free)** | **~9.5 h** |
| **ETA (GPU shared)** | **~21.3 h** |

ETA assumes BERT-base MLM throughput on the lab RTX PRO 5000 Blackwell; confirm with a 500-step timing probe at the start of the real run. See `docs/week8_time_estimate.md` for the shared-GPU analysis.

## 3. GATE

- **Criterion:** FoodoBERT-v1 validation loss < bert-base-uncased validation loss on held-out culinary text
- **Status:** PENDING_TRAINING

## 4. Deliverables

- `configs/week8_dapt.yaml` — DAPT hyperparameters
- `src/training/{config,data,pretrain,sanity_check,plots}.py` — pipeline
- `models/foodobert_v1/training_metadata.json` — plan + metadata
- `scripts/run_week8_gpu.sh` — GPU-server launch instructions
- `reports/week8_training_report.md` — this report
