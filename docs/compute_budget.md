# Compute Budget — FoodoBERT (14-Week Plan)

**Hardware:** Apple Mac Air M3 · 8 GB unified RAM · **~49 GB free storage** (measured at Week 5)  
**GPU server:** University lab (request access at end of Week 6, must be ready for Week 7 start)  
**Last updated:** Week 5 complete (all numbers from Weeks 1–5 are exact measured values)

---

## ⚠️ Bottlenecks — Read First

The two real constraints on the M3 are **RAM** (8 GB) and **no GPU**. Disk was a concern in the
earlier estimate (~10 GB free) but the machine now reports **~49 GB free**, so disk is comfortable
through Phase II. One cleanup item remains outstanding.

### 1. Disk — comfortable now, one cleanup pending

| Directory | Current size | Status |
|---|---|---|
| `dataset/full_dataset.csv` | 2.1 GB | Raw corpus — keep |
| `data/processed/recipes_clean.jsonl` | **8.0 GB** | ❌ **REDUNDANT, still present** — the `.gz` is sufficient; safe to delete |
| `data/processed/recipes_clean.jsonl.gz` | 1.1 GB | Primary — all pipelines read this |
| `data/processed/` vocab + splits + stats | ~0.4 GB | Keep |
| `corpus/` (3 variants, train+val) | 3.7 GB | A/B ablation + C primary |
| `tokenizer/culinary_vocab/` (Week 5) | 22 MB | Keep |
| `.venv/` | ~461 MB | Python environment (new in Week 5) |
| **Free disk** | **~49 GB** | measured at Week 5 |

**Optional cleanup (recovers 8 GB, not urgent):**
> `data/processed/recipes_clean.jsonl` (8 GB, uncompressed) is still on disk and still redundant —
> every pipeline reads the gzip version. Deleting it is safe and frees 8 GB, but with 49 GB free it
> is no longer the blocker it was in the Week-4 estimate.

```bash
rm data/processed/recipes_clean.jsonl   # optional: recovers 8 GB
```

With 49 GB free, there is ample headroom for the rest of Phase II (Week 6 silver labels), model
checkpoints (Weeks 7–9), fine-tuned models (Week 10), and the KG (Week 12).

### 2. RAM is tight for inference and embedding generation

8 GB unified RAM is shared between macOS, Python process, and model weights. With BERT-base
loaded in fp32, the model itself takes ~440 MB. A batch of 32 sequences × 512 tokens needs
another ~200–400 MB. Including the tokenized dataset in Arrow format, peak RAM during
inference is ~4–5 GB. The system becomes slow when RAM pressure causes swapping. Stay at
batch_size ≤ 16 on M3 for all inference steps. Training at max_length=512 is not feasible on M3.

### 3. Full training cannot run on M3

BERT-base fine-tuning and DAPT require a GPU. The MPS backend supports inference and small
tests (brief inference tests during development), but not multi-hour training runs. Weeks 7, 8, 9, 10, and 14
**require the university GPU server** to complete in reasonable time.

---

## Hardware Summary

| Machine | Role | RAM | Storage | GPU | Always available? |
|---|---|---|---|---|---|
| **Mac Air M3** | Dev, EDA, preprocessing, annotation, ontology, demo | 8 GB unified | ~49 GB free (measured at Week 5) | MPS (Apple Silicon GPU, no CUDA) | ✅ Yes |
| **University GPU Server** | DAPT, fine-tuning, embedding generation, eval | TBD | TBD | Request end of Week 6 — needed from Week 7 | On request |

---

## Week-by-Week Compute and Storage

### PHASE I — Data Foundation (Weeks 1–3) · *COMPLETE*

#### Week 1 — Dataset Acquisition and Understanding ✅ DONE

| Resource | Actual |
|---|---|
| GPU | None |
| Peak RAM | ~2 GB (loading 2.29 GB CSV into pandas once) |
| Wall time | < 1 hour |
| Disk produced | `dataset/full_dataset.csv` 2.1 GB; reports ~10 KB |
| Can run on M3? | ✅ Yes — uses streaming in the final implementation |

**Notes:** No GPU needed at any point. The initial `load_recipenlg` call was the only moment the
full CSV was in RAM; all subsequent tasks use `iter_recipenlg` (chunked, never more than one
100K-row chunk in memory).

---

#### Week 2 — EDA, Quality Analysis, Split Creation ✅ DONE

| Resource | Actual |
|---|---|
| GPU | None |
| Peak RAM | ~3–4 GB (MinHash/LSH signature computation before switching to streaming) |
| Wall time | ~45 min (full-corpus streaming LSH pass) |
| Disk produced | `splits.csv` 188 MB; `week2_near_duplicates.csv` 267 KB; reports ~200 KB |
| Can run on M3? | ✅ Yes — all tasks reimplemented as streaming accumulators |

**Notes:** The near-duplicate detection was capped at a 500K sample due to memory constraints in
the MinHash pair collection phase. Full-corpus LSH scanning was completed using an external-sort
approach. No GPU needed.

---

#### Week 3 — Data Cleaning, Structuring, Normalization ✅ DONE

| Resource | Actual |
|---|---|
| GPU | None |
| Peak RAM | ~2 GB (partition map in memory + streaming chunk + vocab accumulators) |
| Wall time | ~26.5 min (full 2.23M recipe pass at ~1400 rec/s) |
| Disk produced | `recipes_clean.jsonl.gz` 1.1 GB; vocab JSONs ~57 MB; `.jsonl` 8 GB (REDUNDANT — DELETE) |
| Can run on M3? | ✅ Yes — fully streaming |

**Notes:** Parser gate passed at **96.40%** accuracy (required ≥80%). The uncompressed
`recipes_clean.jsonl` (8 GB) was produced by a later step and should be deleted. The canonical
output is the `.gz`. The `--plain` flag exists for machines with more disk.

---

#### Week 4 — Culinary Corpus Construction ✅ DONE

| Resource | Actual |
|---|---|
| GPU | None |
| Peak RAM | ~1.5 GB (BERT tokenizer loaded + streaming chunk; tokenization uses no GPU) |
| Wall time | ~18 min (2.23M recipes × 3 variants at 2046 rec/s) |
| Disk produced | 6 corpus files: 3.7 GB total (A: 926 MB, B: 1.24 GB, C: 1.58 GB) |
| Can run on M3? | ✅ Yes — fully streaming |

**Key decisions made in Week 4 (no longer TBD):**
- `max_length = 512` (smallest standard BERT length covering ≥95% of primary variant)
- Primary corpus: **Variant C (structured)** — 1,782,865 train docs, 306 M tokens
- Near-duplicate deduplication: 3,618 recipes dropped (0.16%), zero leakage verified
- 97.86% of primary corpus documents fit within 512 tokens; long-context backbone not needed

---

### PHASE II — Corpus & Labels (Weeks 5–6)

#### Week 5 — Tokenizer Analysis, Vocabulary, Ontology Concept Inventory ✅ DONE

| Resource | Actual |
|---|---|
| GPU | None |
| Peak RAM | ~1 GB (BERT tokenizer + the 87K-term vocabulary in memory) |
| Wall time | **~10 seconds** (not hours — see note) |
| Disk produced | `tokenizer/culinary_vocab/` **22 MB** (vocab CSV 5.2 MB + JSON 15 MB + expansion manifest 0.55 MB); ontology inventory + CQs ~16 KB |
| Can run on M3? | ✅ Yes — tokenizer-only, no model weights, no GPU |

**Notes:** Much faster than the original estimate. The key reason: Week 5 does **not** re-scan the
2.23M-recipe corpus. The Week-3 vocabularies already hold exact full-corpus frequencies for every
distinct term (87,296 ingredients + 85 processes), so Week 5 just loads those JSONs and tokenizes
each distinct term once with `bert-base-uncased`. Analyzing **all 87,464 terms** (not a 1000-term
sample) takes ~10 s. No model inference anywhere.

**Results (for reference):** culinary probe terms average 3.33 BERT pieces vs 1.06 for English;
full vocabulary averages 4.95 pieces/term unweighted, 1.93 frequency-weighted. The optional
expansion experiment proposes 2,000 tokens that would save 25.7 M subword tokens corpus-wide
(mean-subword init stored as a manifest, applied model-side in Week 8). **GATE met — entity type
schema frozen** (`ontology/concept_inventory_v0.md`).

**New dependency installed:** this week required a project virtualenv (`.venv`, ~461 MB) with
`transformers`, `tokenizers`, `scikit-learn`, `numpy`, `pytest`, `hypothesis` — all already
declared in `requirements.txt`/`pyproject.toml`, just not previously installed. `torch` is **not**
needed for Week 5 (tokenizer-only). `bert-base-uncased` is cached locally and `HF_HUB_OFFLINE=1`
is set so the pipeline runs air-gapped.

**Storage risk:** Low. 22 MB of outputs + the one-time 461 MB venv.

---

#### Week 6 — Weak Supervision and Gold Annotation

| Resource | Estimate |
|---|---|
| GPU | None |
| Peak RAM | ~3 GB (spaCy + Snorkel label model + partial corpus; no full load at once) |
| Wall time | ~2–4 h (silver labeling over full corpus; gold annotation is manual) |
| Disk produced | Silver annotation set: ~0.5–2 GB (millions of labeled spans in JSONL/IOB2); gold set: ~5–20 MB (500–1000 sentences) |
| Can run on M3? | ✅ Yes for all automated parts |

**Notes:** The silver labeling pipeline uses string matching (fast) + spaCy rules (light). Snorkel's
label model runs entirely in RAM and is small. **Gold annotation (500–1000 sentences by hand) is
the bottleneck** — it's human time, not compute time. Use Label Studio (runs locally, no GPU).
Export gold data in CONLL-2003 / IOB2 format.

**Storage risk:** Silver set can be large if emitting every span character-by-character. Use
token-level IOB2 format to keep it compact. Target <2 GB for the full silver set.

⚠️ **GATE:** If usable labels do not exist at the end of Week 6, **stop** — do not proceed to
GPU training (Week 8) before this is fixed. Everything in Weeks 10–14 depends on the gold set.

---

### PHASE III — Model Development (Weeks 7–10)

#### Week 7 — Training Infrastructure, Baselines, CI

| Resource | Estimate |
|---|---|
| GPU | ✅ **Required** — full baseline run on university GPU server |
| Corpus | Variant C (structured), 1,782,865 train docs, 306M tokens, max_length=512 |
| Peak RAM (GPU server) | Proportional to batch size (see table below) |
| Wall time (A100 80GB) | **~4–8 h** — full baseline BERT-base run on entire training corpus |
| Wall time (A100 40GB) | **~6–10 h** |
| Wall time (RTX 4090) | **~8–14 h** |
| Disk produced | `models/baseline_bert/` ~440 MB (bf16) + config YAMLs ~10 KB + CI workflow ~5 KB |
| Can run on M3? | ❌ No — full-corpus training is not feasible on M3 |

**What Week 7 actually does on the full dataset:**

The training infrastructure, CI pipeline, and config system all get validated against the real
1,782,865-document corpus — not a toy sample. This is intentional: you get a true baseline
checkpoint (BERT-base fine-tuned on the culinary corpus) that Week 8 FoodoBERT-v1 must beat,
and you catch any real-world pipeline bugs (tokenization edge cases, checkpoint writing, memory
profile) before burning the larger Week 8 GPU allocation.

**Full-corpus baseline training time (1 run, 2 epochs, max_length=512):**

| GPU | VRAM | Batch | Grad accum | Est. time (2 epochs) |
|---|---|---|---|---|
| A100 (80 GB) | 80 GB | 32 | 1× | **~4–8 h** |
| A100 (40 GB) | 40 GB | 16 | 2× | **~6–10 h** |
| V100 (32 GB) | 32 GB | 8 | 4× | **~15–20 h** |
| RTX 4090 (24 GB) | 24 GB | 8 | 4× | **~8–14 h** |
| **M3 MPS** | 8 GB shared | — | — | ❌ Not feasible |

**Why not a smoke test?** Running Week 7 on only 1000 recipes produces a meaningless baseline
checkpoint. The baseline is the control arm for every ablation in Weeks 10 and 14 — it must be
trained on the same data (full 1.78M docs) and same compute budget as FoodoBERT-v1. Any
deviation in training data or steps contaminates every comparison downstream.

**Baseline checkpoint:** `bert-base-uncased` fine-tuned on the full culinary corpus via straight
MLM (no domain-specific objectives). This is the fairest possible baseline — same architecture,
same data, same number of tokens seen as FoodoBERT-v1.

**Experiment tracking:** Log seed, GPU type, training tokens, loss curve, and val MLM perplexity.
All Week 10 / 14 comparisons reference this exact checkpoint.

**⚠️ Action item: GPU server access must already be secured before Week 7 begins.** Submit the
request at the end of Week 6. Approval can take several days — if you wait until mid-Week 7,
Week 7 cannot start on the GPU.

**Storage risk:** Medium. `bert-base-uncased` download ~440 MB. Baseline checkpoint ~440 MB (bf16).
Keep the best checkpoint only; delete all intermediate ones after training completes.

---

#### Week 8 — FoodoBERT v1: Domain-Adaptive Pretraining (DAPT)

| Resource | Estimate (GPU server required) |
|---|---|
| GPU | ✅ **Required** — cannot complete on M3 |
| Corpus | Variant C (structured), 1,782,865 docs, 306M tokens, max_length=512 |
| Effective batch size | 32 (use gradient accumulation if VRAM < 80 GB) |
| Precision | bf16 (Ampere+) · fp16 (V100) · fp32 (M3 only, smoke test) |
| Epochs | 2–3 |
| Checkpoint size | ~440 MB per checkpoint (bf16); save every 50K steps + final |

**Training time estimates — full 1.78M doc corpus at max_length=512:**

| GPU | VRAM | Batch size | Grad accum | Est. time (2 epochs) |
|---|---|---|---|---|
| A100 (80 GB) | 80 GB | 32 | 1× | **~35–45 h** |
| A100 (40 GB) | 40 GB | 16 | 2× | **~40–55 h** |
| V100 (32 GB) | 32 GB | 8 | 4× | **~100–130 h** |
| RTX 3090 (24 GB) | 24 GB | 4–8 | 4–8× | **~80–100 h** |
| RTX 4090 (24 GB) | 24 GB | 8 | 4× | **~50–65 h** |
| **M3 MPS (smoke test)** | 8 GB shared | 2 | 16× | ⛔ Not feasible at scale |

**If GPU time is limited, use the corpus reduction contingency:**

| Reduction | Corpus size | A100 time (2 epochs, 512 tok) | Trade-off |
|---|---|---|---|
| Full corpus | 1.78M docs | ~35–45 h | Best domain adaptation |
| 500K docs | 500K docs | ~10–14 h | Good, slight quality drop |
| 200K docs | 200K docs | ~4–6 h | Acceptable for demo |
| 100K docs | 100K docs | ~2–3 h | Minimum viable |

**Disk produced:**
- `models/foodobert_v1/` — final checkpoint + tokenizer: ~440–880 MB (bf16 or fp32)
- Training curves + metadata JSON: ~1 MB

**Storage risk:** Medium-low. One checkpoint at ~440 MB (bf16). Keep only latest + best.

**⚠️ GATE:** FoodoBERT-v1 validation loss must be **lower than BERT-base** on held-out culinary text.

---

#### Week 9 — FoodoBERT v2: Multi-Objective Culinary Pretraining

| Resource | Estimate (GPU server required) |
|---|---|
| GPU | ✅ **Required** — cannot run on M3 |
| Objectives | MLM + entity-salience masking + contrastive (SimCSE/InfoNCE) + Step Order Prediction (SOP) |
| Corpus | Same as v1 (Variant C, 1.78M docs) |
| Training time | **Roughly 1.5–2× Week 8 time** (additional heads + contrastive forward pass) |

**Training time estimates (Week 9, 2 objectives × overhead):**

| GPU | Est. time (v2a: 2 epochs) | vs. v1 |
|---|---|---|
| A100 (80 GB) | ~55–80 h | +~40–80% overhead |
| A100 (40 GB) | ~70–100 h | +~40–80% overhead |
| V100 (32 GB) | **Not recommended** (>150 h) | Consider 200K corpus instead |
| RTX 4090 (24 GB) | ~80–100 h | Feasible if run overnight |

**Two models produced:**
- `models/foodobert_v2a/` — entity masking + contrastive + SOP, original vocabulary (~440 MB)
- `models/foodobert_v2b/` — same objectives + expanded culinary vocabulary (~450–460 MB)

**Disk produced:** ~900 MB for both v2 checkpoints.

**Total disk for models so far (end of Week 9):**  
`baseline_bert` + `v1` + `v2a` + `v2b` ≈ **~1.8 GB**

⚠️ **GATE:** v2 must beat v1 on at least one downstream task. If not, investigate before Week 10.

---

#### Week 10 — Downstream Tasks, Probes, Evaluation

| Resource | Estimate |
|---|---|
| GPU | ✅ Required for fine-tuning; partial M3 for inference only |
| Tasks | NER fine-tune, cuisine classification, FAISS semantic search, substitution, probes |

**Fine-tuning time per task (per arm, 3 seeds):**

| Task | Dataset | Epochs | A100 | V100 | RTX 4090 | M3 MPS |
|---|---|---|---|---|---|---|
| NER (culinary) | 50K sentences | 5 | ~20 min | ~1 h | ~30 min | ~3 h (feasible) |
| Cuisine classification | 100K recipes | 3 | ~30 min | ~1.5 h | ~45 min | ~4 h (slow) |
| Embedding generation | 100K recipes | 1 (inference) | ~15 min | ~45 min | ~20 min | ~1 h |

**3 arms × 3 seeds = 9 fine-tuning runs per task. Total fine-tuning budget:**

| GPU | NER (9 runs) | Class. (9 runs) | Embed. (3 models) | Total Week 10 |
|---|---|---|---|---|
| A100 | ~3 h | ~4.5 h | ~45 min | **~8–10 h** |
| V100 | ~9 h | ~13.5 h | ~2 h | **~25–30 h** |
| RTX 4090 | ~4.5 h | ~6 h | ~1 h | **~12–15 h** |

**Disk produced:**
- 9 NER fine-tuned models × ~440 MB = ~4 GB (prune to best checkpoint per arm)
- 9 classification models × ~440 MB = ~4 GB (prune similarly)
- FAISS indices for 3 models × 100K recipes: ~200 MB each = ~600 MB
- Evaluation results, metrics JSONs: ~10 MB

**Storage risk:** High — fine-tuned models accumulate fast. Keep only the best checkpoint
per arm per task; delete intermediate checkpoints immediately. Budget ~3–4 GB total.

---

### PHASE IV — Ontology & KG (Weeks 11–12)

#### Week 11 — Ontology Formalization

| Resource | Estimate |
|---|---|
| GPU | None |
| Peak RAM | ~1–2 GB (Protégé or RDFLib + OWL reasoner) |
| Wall time | ~3–8 h (manual ontology authoring, mostly human time) |
| Disk produced | `ontology/ontology.owl` ~100–500 KB; SHACL shapes ~50 KB; mappings ~20 KB |
| Can run on M3? | ✅ Yes — OWL reasoning is CPU-only |

**Notes:** HermiT/Pellet OWL reasoners run in Java or Python (RDFLib + OWL-RL). Entirely
CPU-bound. The ontology OWL file is tiny (<1 MB). CI consistency check adds <1 min to test suite.
This week is dominated by intellectual work (modeling decisions), not compute.

**Storage risk:** Negligible. All ontology artifacts are small text/XML files.

---

#### Week 12 — Knowledge Graph Construction and KG Embeddings

| Resource | Estimate |
|---|---|
| GPU | Minimal (~2–4 h for KG embedding training with PyKEEN) |
| Peak RAM | ~3–4 GB (RDFLib loading 100K–1M triples + PyKEEN training) |
| Wall time | ~2–4 h (triple generation from 2.23M recipes via streaming); ~2–4 h KG embedding |
| Disk produced | Triples (RDF/Turtle): 100K triples ~20 MB; 1M triples ~200 MB; Neo4j dump (optional) ~500 MB |
| Can run on M3? | ✅ Mostly (triple generation + SPARQL); ⚠️ KG embedding training: M3 MPS feasible |

**Notes:** Triple generation is a streaming pass over `recipes_clean.jsonl.gz` — same pattern as
preprocessing, same memory profile. Targeting ≥100K triples (gate minimum). With 2.23M recipes,
even conservative extraction (5 triples/recipe on a sample) hits this trivially.

PyKEEN KG embedding training (RotatE/ComplEx) on ≤1M triples is feasible on M3 MPS for
small embedding dimensions (dim=128, batch=1024). For dim=512, use the GPU server.

**Storage risk:** Low-medium. 1M triples in compressed Turtle ≈ 150–300 MB. Target ≥100K triples.

---

### PHASE V — Integration & Evaluation (Weeks 13–14)

#### Week 13 — Integration, Neuro-Symbolic Loop, Demo

| Resource | Estimate |
|---|---|
| GPU | Minimal — inference only (embedding lookup, NER prediction) |
| Peak RAM | ~4–6 GB (FoodoBERT loaded + FAISS index + RDFLib ontology + demo server) |
| Wall time | ~1–2 h (pipeline assembly); ~30 min (loop test on 1000 unseen recipes) |
| Disk produced | `src/pipeline/`, `src/serving/`: ~100 KB code; demo container: ~1–2 GB (includes model) |
| Can run on M3? | ✅ Yes — inference only at batch_size=1–4 |

**Notes:** The inference-time pipeline loads FoodoBERT once (~440 MB) and runs NER prediction
per recipe. On M3, expect ~0.1–0.5 s/recipe for NER inference at batch_size=1. For the demo
(Streamlit + FastAPI), this is perfectly acceptable. The neuro-symbolic loop (SHACL validation +
OWL reasoning) adds negligible compute per recipe.

**Storage risk:** Low. The demo bundles the model but it's the same checkpoint already on disk.

---

#### Week 14 — Evaluation, Ablations, Final Presentation

| Resource | Estimate |
|---|---|
| GPU | ✅ Required — re-running all evaluation arms, ablation training runs |
| Total evaluation GPU budget | ~5–10 GPU hours |

**Ablation re-runs:**

| Ablation | What to train | A100 time | RTX 4090 time |
|---|---|---|---|
| A: BERT vs FoodoBERT | Already done (W10) | — | — |
| B: Standard MLM vs entity masking | 1× fine-tuning run | ~30 min | ~45 min |
| C: With vs without contrastive | 1× fine-tuning run | ~30 min | ~45 min |
| D: With vs without SOP | 1× fine-tuning run | ~30 min | ~45 min |
| E: Original vs expanded vocab | Already done (v2a vs v2b) | — | — |
| F: Corpus A vs B vs C | 3× fine-tuning runs | ~1.5 h | ~2.5 h |
| G: With vs without dedup | 1× corpus build + fine-tune | ~1 h | ~1.5 h |
| H: FoodoBERT alone vs + KG | Inference only | ~15 min | ~15 min |
| I: Full vs Recipes1M subset | 1× DAPT + fine-tune | ~4–6 h | ~6–8 h |

**Total ablation GPU time: ~8–12 h on A100; ~13–20 h on RTX 4090**

**Disk produced:**
- Ablation model checkpoints: ~4–6 GB (keep best only, delete others after eval)
- Evaluation results, ablation tables, figures: ~50 MB
- Final presentation slides: ~20 MB

---

## Summary: Total Estimated GPU Hours

| Phase | Weeks | GPU Hours (A100) | GPU Hours (V100) | GPU Hours (RTX 4090) |
|---|---|---|---|---|
| Phase I (Data) | 1–4 | 0 | 0 | 0 |
| Phase II (Corpus/Labels) | 5–6 | 0 | 0 | 0 |
| Phase III (Models) | 7–10 | **54–95 h** | **155–215 h** | **83–129 h** |
| Phase IV (Ontology/KG) | 11–12 | ~3–5 h | ~5–10 h | ~4–7 h |
| Phase V (Integration/Eval) | 13–14 | ~10–15 h | ~25–35 h | ~15–22 h |
| **Total** | **All** | **~67–115 h** | **~185–260 h** | **~102–158 h** |

> **Bottom line:** A single A100 80GB GPU running continuously would complete all GPU work in
> 3–5 days (Week 7 baseline ~4–8 h, Week 8 DAPT ~35–45 h, Week 9 multi-obj ~55–80 h, plus
> fine-tuning and ablations). A V100 32GB requires ~8–11 days. An RTX 4090 (24GB) requires
> ~4–7 days. Week 7 now requires the GPU server — request access before Week 7 starts.

---

## Disk Budget — Full Project

Estimated disk usage across the entire 14 weeks, starting from the current state.

| Item | Now (W5 done) | After W6 | After W7 | After W9 | After W12 | After W14 |
|---|---|---|---|---|---|---|
| `dataset/full_dataset.csv` | 2.1 GB | 2.1 GB | 2.1 GB | 2.1 GB | 2.1 GB | 2.1 GB |
| `data/processed/` | 9.4 GB* | 9.4 GB | 9.4 GB | 9.4 GB | 9.4 GB | 9.4 GB |
| `corpus/` | 3.7 GB | 3.7 GB | 3.7 GB | 3.7 GB | 3.7 GB | 3.7 GB |
| `tokenizer/` | 22 MB | 22 MB | 22 MB | 22 MB | 22 MB | 22 MB |
| `.venv/` | 0.46 GB | 0.5 GB | ~2.5 GB† | ~2.5 GB | ~2.5 GB | ~2.5 GB |
| `annotations/` | 0 | ~1–2 GB | ~1–2 GB | ~1–2 GB | ~1–2 GB | ~1–2 GB |
| `models/` | 0 | 0 | ~0.5 GB | ~2 GB | ~2 GB | ~5–6 GB |
| `knowledge_graph/` | 0 | 0 | 0 | 0 | ~0.5 GB | ~0.5 GB |
| `experiments/` | 0 | 0 | 0 | ~0.5 GB | ~1.5 GB | ~3 GB |
| **Total on disk** | **~16 GB** | **~18 GB** | **~20 GB** | **~22 GB** | **~24 GB** | **~29 GB** |
| **Free on disk** | **~49 GB** | **~47 GB** | **~45 GB** | **~43 GB** | **~41 GB** | **~36 GB** |

\* Includes the 8 GB redundant `recipes_clean.jsonl` — still present; delete to recover 8 GB.
† Weeks 7+ add `torch` to the venv (~2 GB) if any training/inference is attempted locally; on the
GPU server this lives in the server's environment instead.

With ~49 GB free, disk is **not a binding constraint** for the remaining weeks (worst case ~36 GB
free at Week 14). The RAM (8 GB) and GPU-availability constraints dominate instead.

### Week-by-week disk actions

| Week | Action | Disk impact |
|---|---|---|
| Optional, anytime | `rm data/processed/recipes_clean.jsonl` | +8 GB freed (no longer urgent) |
| 6 | Keep silver labels in compact IOB2, not char-span JSON | Keeps silver set <2 GB |
| 7 | `bert-base-uncased` already cached locally | No download needed |
| 8–9 | Keep only best + final checkpoint per model | Save ~2–3 GB |
| 10 | Delete all but best NER/classification fine-tunes | Save ~4–6 GB |
| 12 | Compress triple files after generation | Save ~30% |
| 14 | Delete intermediate ablation checkpoints after eval | Save ~3–4 GB |

---

## Training Hyperparameters (Fixed — Week 4 Decisions Reflected)

These are **no longer TBD** — Week 4 sequence-length analysis resolved them.

| Parameter | Value | Basis |
|---|---|---|
| `max_length` | **512** | 97.86% of primary corpus fits; long-context backbone not needed |
| Primary corpus variant | **C (structured)** | Weighted score 0.9891; explicit semantic markup for ontology alignment |
| Primary corpus train tokens | **306M** | Exact measured value from full tokenization |
| Primary corpus train docs | **1,782,865** | After 3,618 near-dup drops |
| Precision | bf16 (Ampere+) / fp16 (V100) / fp32 (M3) | Standard rule |
| Epochs (DAPT) | **2–3** | Monitor val loss; early stop if plateau |
| Epochs (fine-tuning) | **5** (NER) / **3** (classification) | Standard values |
| Learning rate (DAPT) | **5e-5** with 10% linear warmup | Standard BERT DAPT |
| Masking rate | **15%** dynamic (RoBERTa-style) | Standard |
| Effective batch size | 32 (use grad accum to reach this on any GPU) | Memory-matched protocol |

---

## M3 MPS — What Actually Works

| Task | Works on M3? | Notes |
|---|---|---|
| Streaming preprocessing | ✅ | All Weeks 1–4, proven |
| Tokenization (Hugging Face) | ✅ | Fast CPU-only |
| BERT inference (batch_size ≤ 8, max_len ≤ 256) | ✅ | ~1–2 s/batch on MPS |
| BERT inference (batch_size ≤ 4, max_len = 512) | ⚠️ Slow | ~3–5 s/batch; works, not fast |
| BERT fine-tuning (smoke test, 1000 recipes) | ❌ Not useful | Week 7 runs on full corpus — M3 not feasible for this |
| BERT full training (1.78M docs, Week 7 baseline) | ❌ Not feasible | GPU server required |
| spaCy NER rules | ✅ | Fast CPU |
| Snorkel label model | ✅ | CPU, small RAM |
| OWL reasoning (HermiT/Pellet/OWL-RL) | ✅ | Java or Python, CPU-only |
| PyKEEN KG embeddings (dim=128, ≤1M triples) | ✅ | MPS backend supported |
| FAISS index (100K recipes, dim=768) | ✅ | ~200 MB, CPU |
| FastAPI + Streamlit demo server | ✅ | Inference at batch_size=1 |

---

## Efficiency Techniques

These techniques apply to all GPU training runs.

| Technique | Status | Benefit |
|---|---|---|
| Mixed precision (bf16/fp16) | ✅ Plan to use | 2× speedup, 2× memory reduction |
| Gradient accumulation | ✅ Plan to use | Simulate large batch on any GPU |
| Sequence packing (no padding waste) | ✅ Plan to use | ~20–30% speedup |
| Memory-mapped datasets (Arrow/HF Datasets) | ✅ Plan to use | No RAM bottleneck from dataset |
| Tokenize-once-and-cache | ✅ Plan to use | Avoid retokenizing each epoch |
| Dynamic masking (RoBERTa-style) | ✅ Plan to use | Fresh masks each epoch |
| Gradient checkpointing | Plan if OOM | Trades ~30% extra compute for 40% RAM reduction |
| FSDP / DeepSpeed ZeRO | Only if multi-GPU | No benefit on single GPU |
| LoRA / Adapters | Contingency only | Far fewer trainable params — useful if GPU is V100 |

---

## Contingency Plan (GPU-Limited Scenario)

If the university GPU server is unavailable or time is short, apply these reductions in order:

| Priority | Reduction | Time saved | Quality impact |
|---|---|---|---|
| 1 | Reduce corpus to 500K recipes | ~65% faster DAPT | Minor — domain adaptation still meaningful |
| 2 | Reduce corpus to 200K recipes | ~85% faster | Acceptable — enough for domain shift |
| 3 | Use `max_length=256` instead of 512 | 2× faster | Truncates 17% of primary corpus |
| 4 | LoRA adapters instead of full DAPT | 10–20× fewer params trained | Valid research choice if documented |
| 5 | 1 epoch only | 2–3× faster | Report it honestly; include in limitations |
| 6 | 100K recipes, max_len=128 | ~20× faster than full | Proof-of-concept only |

Any of these is a valid research choice. Document, justify, and include in the ablation table (Week 14 ablation I: data scaling study).

---

## Request Timeline

| When | Action |
|---|---|
| ~~End of Week 5~~ ✅ done | Entity type schema frozen (gate met) — see `ontology/concept_inventory_v0.md` |
| **End of Week 6** | Verify gold annotations exist and are usable (gate) |
| **End of Week 6** | **Submit GPU server access request** — approval takes days; must be ready before Week 7 starts |
| **Week 7 start** | GPU server must be confirmed and accessible — full baseline run begins immediately |
| **Week 8 start** | Begin FoodoBERT-v1 DAPT — GPU server must still be available |
| Anytime (optional) | `rm data/processed/recipes_clean.jsonl` to free 8 GB (not urgent — 49 GB free) |

---

## Current Status and Bottleneck Summary

```
Weeks 1–5: COMPLETE ✅
  All work ran on the M3. No GPU needed or used.
  All statistics in this document are exact measured values.
  Week 5 was ~10 s wall time (tokenizer-only, reused Week-3 frequencies).
  GATE met: entity type schema frozen.

Week 6: No GPU needed.
  Automated silver labeling runs on M3 (~2–4 h). Gold annotation is HUMAN time
  (500–1000 sentences), the real bottleneck — not compute.
  RAM: comfortable (<4 GB peak). Disk: ~1–2 GB for the silver set.

Week 7: ⛔ HARD GPU REQUIREMENT.
  Full baseline run on entire 1,782,865-doc corpus. GPU server must be ready at
  Week 7 start — submit access request at end of Week 6.
  A100 80GB: ~4–8 h. RTX 4090: ~8–14 h. V100: ~15–20 h.
  M3 MPS is NOT used for Week 7 training.

Weeks 8–9: ⛔ HARD GPU REQUIREMENT.
  Cannot train on M3. GPU server MUST remain available.
  Full corpus DAPT on A100: ~35–45 h (v1) + ~55–80 h (v2) = ~90–125 h total.
  If V100 only: ~200+ h — consider 500K corpus reduction.

Disk: COMFORTABLE (~49 GB free, measured at Week 5).
  Worst-case ~36 GB free at Week 14. Not a binding constraint.
  Optional: delete the 8 GB redundant recipes_clean.jsonl anytime.

The two real constraints for the rest of the project are RAM (8 GB) and
GPU availability (Weeks 7–10, 14). Disk and Phase I–II compute are solved.
```
