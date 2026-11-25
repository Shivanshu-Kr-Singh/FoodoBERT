# Week 8 (DAPT) — Realistic Time Estimate on the Lab GPU

**GPU:** NVIDIA RTX PRO 5000 Blackwell · 48 GB VRAM · CUDA 13 (server `<GPU_HOST>`)
**Job:** FoodoBERT-v1 domain-adaptive pretraining — BERT-base MLM on the Week-4 primary corpus
(**1,782,865 docs · 306M tokens · max_length 512 · 2–3 epochs · bf16**).

---

## The real-world catch: the GPU is shared

`nvidia-smi` showed a **vLLM server already holding ~38 GB of the 48 GB** (only ~10 GB free, GPU-util 0% — idle but resident). This is the dominant constraint, so the estimate has two scenarios.

| Scenario | Free VRAM | Feasible batch (seq 512, bf16) | Status |
|---|---|---|---|
| **A. GPU mostly free** (vLLM stopped/evicted) | ~44 GB | 32–64 | ideal |
| **B. GPU shared** (vLLM keeps ~38 GB) | ~10 GB | 4–8 + grad-accum | realistic default |

---

## Pure compute time (if the card were yours)

BERT-base ≈ 110M params. On a Blackwell RTX PRO 5000 (bf16), DAPT throughput is roughly
**3,000–4,500 tokens/sec/… no —** measured in sequences: ~**40–70 steps/sec** at small batch,
i.e. effective **~15k–25k tokens/sec** sustained for MLM on this class of card.

- Tokens per epoch ≈ **306M**; 2 epochs ≈ **612M tokens**.
- At ~18k tokens/sec sustained → **≈ 9.5 hours** of pure GPU time for 2 epochs.
- Range: **8–14 h** for 2 epochs (bf16, seq 512), **12–20 h** for 3 epochs.

This matches the compute-budget figure (A100-class ~35–45 h was conservative; this Blackwell card
is faster per-dollar for BERT-base and lands lower).

---

## Realistic wall-clock, accounting for sharing

### Scenario A — GPU free (best case)
- Batch 32–64, no gradient-accumulation stalls.
- **2 epochs: ~8–12 h. 3 epochs: ~12–18 h.** Single overnight run.

### Scenario B — GPU shared with the vLLM server (likely default)
Two compounding penalties:
1. **Smaller batch** (10 GB free → batch 4–8 + gradient accumulation) ≈ **1.4–1.8× slower**.
2. **Contention** when vLLM actually serves requests (compute + memory-bandwidth sharing) ≈ **1.2–2× slower**, intermittently.

- Effective slowdown: **~1.5–3×** over Scenario A.
- **2 epochs: ~15–30 h of GPU time**, but spread across availability windows.
- With real-world interruptions (you pause during others' heavy use, requeue, checkpoint/resume),
  expect **~2–4 calendar days** to land a finished 2-epoch v1 checkpoint.

### Risk: Out-of-memory
At ~10 GB free, batch 8 × seq 512 is tight. If OOM occurs, drop to **batch 4 + grad-accum 8**
(same effective batch 32) and/or enable **gradient checkpointing** (~30% slower, ~40% less VRAM).

---

## Recommended plan (fits the shared reality)

| Lever | Choice | Effect |
|---|---|---|
| Epochs | **2** first (not 3) | validate gate (val loss < BERT-base) sooner |
| Precision | **bf16** (Blackwell native) | 2× speed, half memory |
| Batch | 8 × grad-accum 4 (eff. 32) in Scenario B | fits ~10 GB |
| Checkpointing | every ~2k steps + on exit | survive interruptions / requeue |
| `tmux` + resume | mandatory | run survives SSH drops; resume after vLLM bursts |
| Coordinate | ask if vLLM can pause, or claim a window | turns Scenario B → A |

---

## Bottom line

| Condition | 2-epoch v1 (GPU hours) | Calendar time |
|---|---|---|
| **GPU free** | ~8–12 h | ~1 day (overnight) |
| **GPU shared (default)** | ~15–30 h | **~2–4 days** with interruptions |

**Plan for ~2–4 days** to a finished, gate-passing FoodoBERT-v1 under the shared GPU, or **~1 day**
if you can get an exclusive window. Checkpoint often and run in `tmux` so interruptions cost minutes,
not restarts. If time is tight, the corpus-reduction contingency (500K docs ≈ 65% faster) still
produces a meaningful domain-adapted model.

> Estimates are for BERT-base MLM only (Week 8). Week 9 multi-objective training is ~1.5–2× heavier;
> budget it separately. Numbers are order-of-magnitude for this card — confirm with a 500-step
> timing probe (`steps/sec × total steps`) at the start of the real run.
