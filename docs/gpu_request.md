# GPU Access Request — FoodoBERT Project

**Project:** FoodoBERT: Domain-Adapted BERT and Ontology-Based Knowledge Graph using RecipeNLG  
**Requested by:** Shivansh Kumar Singh  
**Required from:** Start of Week 7

---

## Project Context

We are building a domain-adapted BERT model (FoodoBERT) trained on the RecipeNLG corpus
(2,231,142 recipes, 306 million tokens). Weeks 1–6 (data processing, corpus construction,
annotation) are complete on local hardware. GPU access is required from Week 7 onwards for
model training, fine-tuning, and evaluation.

---

## GPU Requirement Summary

> **Note:** Hours below are estimates based on an **A100 80 GB** reference GPU (bf16 precision,
> batch size 32, max_length=512). Actual hours will vary depending on the GPU server specs
> provided — see the scaling table at the bottom of this section.

| Week | Task | GPU Hours Required | Cannot Run Locally? |
|---|---|---|---|
| **7** | Training infrastructure + full BERT baseline (1.78M docs, max_len=512) | **4–8 h** | ✅ Yes |
| **8** | FoodoBERT-v1 Domain-Adaptive Pretraining (MLM, 2 epochs) | **35–45 h** | ✅ Yes |
| **9** | FoodoBERT-v2 Multi-Objective Pretraining (MLM + contrastive + SOP) | **55–80 h** | ✅ Yes |
| **10** | Fine-tuning × 3 tasks × 3 seeds + embedding generation | **8–10 h** | ✅ Yes |
| **14** | Ablation reruns + final evaluation (9 ablations, 3 seeds) | **8–12 h** | ✅ Yes |
| | **Total (A100 80 GB estimate)** | **~110–155 h** | |

Weeks 11–13 (ontology, knowledge graph, demo) run on local hardware and require no GPU.

**Approximate scaling to other GPU models:**

| GPU | Multiplier vs A100 80 GB | Estimated total |
|---|---|---|
| A100 80 GB | 1× | ~110–155 h |
| A100 40 GB | ~1.2× | ~132–186 h |
| RTX 4090 24 GB | ~1.5× | ~165–232 h |
| V100 32 GB | ~2.5–3× | ~275–465 h |

---

## Timeline

```
End of Week 6   →  Access requested (this request)
Week 7 start    →  Access needed: baseline BERT run          (~4–8 h)
Week 8          →  FoodoBERT-v1 DAPT                         (~35–45 h)
Week 9          →  FoodoBERT-v2 multi-objective              (~55–80 h)
Week 10         →  Fine-tuning + embeddings                  (~8–10 h)
Week 14         →  Final ablations + evaluation              (~8–12 h)
```

Continuous access is not required — Weeks 11–13 (≈ 3 weeks) need no GPU at all, so the
allocation can be scheduled in two blocks: **Weeks 7–10** and **Week 14**.

---

*Full compute budget with week-by-week breakdown: `docs/compute_budget.md`*
