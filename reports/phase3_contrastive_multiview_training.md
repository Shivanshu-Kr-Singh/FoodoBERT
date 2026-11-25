# Phase 3 / P1 — contrastive multi-view continuation (four matched arms)

Shared stage: 10000 steps, warmup 1000, MLM 32 docs/step (plain text, 80/10/10, dynamic padding, <= 256 tok), contrastive 128 recipes/step via GradCache (chunk 32; 127 in-batch negatives per view pair), temperature 0.05, lr 5e-05, seed 42. **Arms matched:** True.

| arm | init | contrastive weight |
| --- | --- | --- |
| foodobert_contrastive | models/foodobert_v1 | 1.0 |
| foodobert_mlm_control | models/foodobert_v1 | 0.0 |
| cookbert_contrastive | models/external/cookbert/CookBERT-checkpoint | 1.0 |
| bertbase_contrastive | bert-base-uncased | 1.0 |

## Results (monitoring on the VAL split; the comparison-v2 test-split probes are the claim)

| arm | val MLM loss (fixed masks) | val title->instr MRR | steps/s | wall (h) | peak GPU (MB) |
| --- | --- | --- | --- | --- | --- |
| foodobert_contrastive | 0.5046 | 0.6073 | 1.435 | 1.94 | 4342.8 |
| foodobert_mlm_control | 0.4992 | 0.1452 | 8.031 | 0.35 | 3381.8 |
| cookbert_contrastive | 0.6991 | 0.599 | 1.435 | 1.94 | 4361.1 |
| bertbase_contrastive | 0.7095 | 0.583 | 1.431 | 1.94 | 4345.2 |

The val MLM loss uses one fixed collator + mask seed for every arm, so unlike the in-training losses it IS comparable across arms.
