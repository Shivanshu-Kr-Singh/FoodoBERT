# Week 9 research: an order-aware FoodoBERT (ingredient-order invariant, instruction-order sensitive)

Read-only investigation with small inference-only probes. No repo file was changed except this report. No training, no fine-tuning, no ssh, no git writes. Weights were loaded only with `from_pretrained`.

Evidence labels: (V) verified in a file or web page (path or link given); (C) computed by me in this session (method in Appendix B); (J) my judgment. "Not found" means I searched (Appendix C) and did not find it. It does not mean "proved new".

---

## Plain-language summary

- The goal has two halves. Half one, "same embedding when the ingredient list is shuffled", is already almost met by every model we have. Half two, "different embedding when the steps are shuffled", is barely met by any of them.
- On 500 held-out test recipes, shuffling the ingredients moves a recipe's embedding by only 1 to 2% of the distance to its closest other recipe. Shuffling the steps moves it by only 5 to 13%. A shuffled recipe still finds itself as the top match 100% of the time. (C)
- So today's embeddings treat a recipe roughly as a bag of words. They hardly notice if "bake" comes before "mix".
- The general-purpose contrastive model all-mpnet is the most bag-like: it reacts the same small amount to ingredient shuffles and step shuffles. Plain contrastive training (what Phase 3 P1 did) is therefore not expected to add order sensitivity. (C, J)
- The masked-word part of the models does know step order. Asked "which of two orders is the real one?", CookBERT picks the real order 95% of the time, RecipeBERT 86 to 91%, FoodoBERT-v1 79 to 81%, plain BERT about 60%. This holds on 150 recipes CookBERT never trained on. (C)
- So FoodoBERT-v1 is behind CookBERT on order knowledge. One likely reason: FoodoBERT's training format lists the cooking actions in first-seen order before the instructions, so the model gets the order for free and never has to learn it. (J)
- Ingredient lists are not in random order. In 95% of recipes the list follows the order of use in the steps (average Kendall tau 0.73). Making the model fully blind to list order throws that cue away. That is a real trade-off to report. (C)
- I checked a zero-cost trick on the real FoodoBERT-v1 weights: give every ingredient the same position numbers and stop ingredients from looking at each other. The embedding then becomes exactly order-invariant (difference about 0.00000001) and step sensitivity is unchanged. (C)
- Prior art: ingredient-set encoders exist (Reciptor, KDD 2020, uses a Set Transformer for ingredients). Ingredient shuffling as augmentation exists (RecipeGPT). Step-order pretraining for recipes exists (NAACL 2024). I did not find one BERT-style recipe text encoder that is trained for both properties at once and measured on both. (V, not found)
- Recommended design: keep FoodoBERT a normal BERT. Add three things to the Phase-3 contrastive training. (1) Shuffle the ingredient list every time it is used. (2) Add the recipe's own instructions in a scrambled order as a "wrong answer" in the contrastive loss. (3) Add a step-order loss that does not punish the model on step pairs that can happen in either order.
- Add the user's whole-entity salience masking to the same run, but keep the total masking rate at 15% so it stays comparable.
- Cost: about 3 to 3.5 GPU hours per training arm on the shared ~10 GB GPU, about 11 hours for the four arms (J, scaled from the measured P1 times).
- The best new test is CaT-Bench (MIT licence): 300 cooking recipes with human dependency labels, asking "must step A happen before step B?". The best large language model gets only 0.59 F1 without help, and 0.73 at best. A small encoder that does well here would be a strong, recipe-specific result. (V)
- RecipeQA has no text-only step-ordering task (its ordering task uses images). The brief's "RecipeQA textual ordering" does not exist. (V)
- Honest limits: the Phase-3 checkpoints are only on the GPU server, so I could not probe them. Probes used one sample of 500 recipes. All gains in sections 4 and 5 are expectations, not measurements.

---

## 1. What Phase 3 already covered, and what it showed

(V) `reports/phase3_p0.md`, `reports/phase3_p1.md`, `reports/comparison_v2.md`, `reports/comparison_v2_notes.md`.

| Week-9 idea | Done in Phase 3? | Result | What is still open |
|---|---|---|---|
| Whole-entity salience span masking | No. Only the Week-9 scaffold exists (`src/training/objectives.py::make_entity_salience_collator`). P0 used plain 80/10/10 subword masking | n/a | Defects from `reports/novelty_research.md` §5.0 remain in the scaffold: per-token masking draws, curriculum stuck at 0 (`multiobj_pretrain.py` line 291), no 80/10/10, no budget control (V, code read) |
| Contrastive multi-view (title / ingredients / instructions, in-batch negatives) | Yes, P1 (`src/training/contrastive_pretrain.py`, GradCache, 128 recipes per step, 127 negatives, temperature 0.05, 10k steps) | Retrieval MRR +0.50 to +0.64 over the matched MLM control. FoodoBERT+contrastive ties CookBERT+contrastive (−0.003 / +0.010 / +0.007). Few-shot NER −0.054 F1 at 100 sentences. Step-order probe 0.614 vs 0.635 | Contrastive does not separate FoodoBERT from CookBERT. Its order sensitivity was not measured |
| Step-order prediction | Only as a frozen probe (`src/evaluation/step_order_probe.py`). Never a training loss (`multiobj_pretrain.py` builds `sop_head` but never adds its loss, V) | Probe accuracy: all models 0.60 to 0.64 | Training signal, partial-order handling, noise reporting |
| Ingredient-to-step grounding + replaced-ingredient detection | Yes, P2 (`src/training/grounding.py`) | Objective learned (probe AUC 0.961 / 0.980). No transfer: few-shot INGREDIENT F1 −0.016 at 100 sentences; retrieval MRR −0.09 to −0.17 | Comparison notes name the likely causes: an input format unlike every evaluation input (list + masked step), loss weights 1.0/1.0, no ablation |
| Ingredient-order invariance / instruction-order sensitivity | No | n/a | This report |

Two lessons from Phase 3 shape the design below (J):

1. Objectives trained on a special input format did not transfer (P2). New objectives should run on the same plain-text views the evaluations use.
2. Contrastive training already produces the large retrieval gain for any starting model. FoodoBERT can only stand out through something the others lack. Order structure is a good candidate: section 3 shows nobody has it in the embedding.

Time anchors for cost estimates (V, `reports/phase3_p1.md`, `reports/phase3_p0.md`): P1 contrastive arm 10k steps at 1.435 steps/s, 1.94 h, peak 4.3 GB. MLM-only control 8.03 steps/s, 0.35 h, peak 3.4 GB. P0 25k MLM steps 55 to 69 min, peak 5.0 GB. P2 wall time is not recorded in the local reports (not found).

---

## 2. Literature map

### 2.1 Set-invariant encoding

| Method | Source | Mechanism | Used on recipes? | Fit for FoodoBERT |
|---|---|---|---|---|
| Deep Sets | Zaheer et al. 2017, summarised in the Set Transformer ICML slides ([slides](https://icml.cc/media/icml-2019/Slides/4842.pdf)) (V) | Pool per-element vectors with a sum, then apply a function to the sum. Invariant by construction | Indirectly, via set-based recipe models below | Mean pooling already does this. Section 3 shows it works for ingredients |
| Set Transformer | Lee et al. ICML 2019 ([arXiv 1810.00825](https://arxiv.org/abs/1810.00825)) (V) | Self-attention without positions is permutation-equivariant. Attention pooling then makes it invariant | Yes: Reciptor (next row) | Needs a separate set encoder on top of BERT. More parameters, and a non-standard model |
| Reciptor | Li & Zaki, KDD 2020 ([ACM](https://dl.acm.org/doi/abs/10.1145/3394486.3403223), [code](https://github.com/DiyaLI916/Reciptor)) (V) | Set Transformer for the ingredient set, joint with instructions, trained with knowledge-graph-derived triplets. Evaluated on recipe category classification | Yes | Closest prior art for "ingredients as a set". The instruction encoder builds on im2recipe skip-instruction vectors (V, repo README). It is not a BERT-style text encoder, and it does not measure order sensitivity |
| Inverse Cooking | Salvador et al. CVPR 2019 ([arXiv 1812.06164](https://arxiv.org/abs/1812.06164)) (V) | Predicts ingredients as a set, without imposing an order | Yes (image to recipe) | Prior art for "ingredients are a set" in food AI |
| Shared position ids per segment, attention limited to the segment | Parallel Context Windows ([arXiv 2212.10947](https://arxiv.org/abs/2212.10947)) re-use position embeddings across windows and limit attention to each window (V). Set-Encoder, ECIR 2025 ([arXiv 2404.06912](https://arxiv.org/abs/2404.06912)) builds permutation-invariant inter-passage attention (V; exact position scheme not verified). InvariRank ([arXiv 2604.27599](https://arxiv.org/abs/2604.27599)) uses shared positional framing plus an attention mask (V) | Every element gets the same position numbers. Elements cannot attend to each other's tokens, so the model cannot tell them apart by position | Not found on recipes | Works with unmodified BERT weights, exactly invariant (section 3.4) |
| Table encoders | TAPAS ([arXiv 2004.02349](https://arxiv.org/abs/2004.02349)): extra row/column token types and relative positions for table structure (V, [HF docs](https://huggingface.co/docs/transformers/v4.55.4/en/model_doc/tapas)) | Structure carried by type embeddings | No | Inspiration only. New embedding types need far more pretraining than we can afford |
| Fusion-in-Decoder (passages encoded independently) | Izacard & Grave 2021 | Each passage encoded alone, so cross-passage order does not matter | No | Not verified this session; mentioned for completeness |
| Shuffle augmentation | RecipeGPT ([arXiv 2003.02498](https://arxiv.org/abs/2003.02498)) shuffles field order and ingredient order when fine-tuning GPT-2 on Recipe1M (V). PI-FT ([arXiv 2606.30473](https://arxiv.org/abs/2606.30473)) samples a new field order per record to make embedding models field-order invariant (V) | Data augmentation, soft invariance | Yes (RecipeGPT, a generator) | Cheapest. Keeps a drop-in BERT |
| Consistency loss (shuffled copy should embed like the original) | SimCSE-style positives ([arXiv 2104.08821](https://arxiv.org/abs/2104.08821)) (V). R-Drop: not verified | Explicit invariance term | Not found on recipes | Cheap when added as an extra positive view |

### 2.2 Order-sensitive objectives

| Method | Source | Recipes / procedures? | Reported effect |
|---|---|---|---|
| Sentence-order prediction (swap two consecutive segments) | ALBERT ([arXiv 1909.11942](https://arxiv.org/abs/1909.11942)) (V) | No | Inter-sentence coherence loss helps multi-sentence tasks (V, abstract) |
| Order-as-supervision: permutation classification, Lehmer/Hamming embedding regression, Skip-Clip | Nandy et al. NAACL 2024 ([arXiv 2404.04676](https://arxiv.org/abs/2404.04676), [code](https://github.com/abhi1nandy2/Order_As_Supervision)) (V) | Yes: 2.5M+ recipes (Recipe1M+, RecipeNLG and others), RoBERTa-base start, 1 epoch | +1.6% on NPN-Cooking test accuracy (Skip-Clip best), +7 to 9% on ProPara. Combining strategies sequentially was worse than any single one. Permutation classification needs a fixed step count and overfits with 100 classes (V) |
| Skip-Clip | El-Nouby et al. 2019, cited by NAACL 2024 (V) | Video originally | See above |
| Shuffle and Learn | Misra et al. ([arXiv 1603.08561](https://arxiv.org/abs/1603.08561)) (V) | Video | Order verification as a self-supervised signal |
| Time-contrastive networks | Sermanet et al. ([arXiv 1704.06888](https://arxiv.org/abs/1704.06888)) (V) | Video/robotics | Temporal neighbours as hard negatives |
| Sentence ordering with BERT (BERSON) | Cui et al. EMNLP 2020 ([ACL](https://aclanthology.org/2020.emnlp-main.511/)) (V) | No (general text) | Pointer network with BERT pair relations |
| Permutation language modelling | XLNet | No | Not verified this session |
| Self-supervised instruction unshuffling for dependency structure | "Learning Procedural Dependencies from Self-Supervised Instruction Unshuffling" ([OpenReview](https://openreview.net/forum?id=-GAH8iqNV6B)) (V: title and abstract only) | Yes (procedural texts, flow-graph dependencies) | Results and venue not verified (page behind a browser check) |
| LLM step reordering on recipes | arXiv 2511.04688 ([link](https://arxiv.org/abs/2511.04688)) (V) | Yes | Uses Kendall tau, normalised LCS and normalised edit distance. Accuracy drops with longer recipes and stronger shuffles |
| Word-order shuffled pretraining | Sinha et al. ([arXiv 2104.06644](https://arxiv.org/abs/2104.06644)) (V) | No | MLMs pretrained on shuffled word order still fine-tune well. Supports the finding that pooled BERT vectors barely use order |

### 2.3 Hierarchical recipe encoders and recipe structure

| Work | What it does with order | Source |
|---|---|---|
| Salvador et al. CVPR 2021, hierarchical recipe transformer | Each sentence is encoded by a 2-layer transformer with learned positions in the first layer. A second transformer "with the same architecture" encodes the list of sentence vectors, for both ingredients and instructions. A self-supervised loss aligns title, ingredient and instruction embeddings (V, [arXiv 2103.13061](https://arxiv.org/abs/2103.13061) §3.2 to 3.4) | So the ingredient list is treated as a sequence, like the steps (J, from the text) |
| Kiddon et al. EMNLP 2015, Mise en Place | Unsupervised mapping of recipes to action graphs that say which actions apply to which objects and in what order (V, [ACL D15-1114](https://aclanthology.org/D15-1114/)) | Partial-order structure without labels |
| English Recipe Flow Graph corpus | 300 Allrecipes UK/Ireland recipes with recipe-NE tags and flow-graph edges (V, [LREC 2020](https://aclanthology.org/2020.lrec-1.638/), [data](https://github.com/yamakata/recipe_dataset)). Baseline systems 71.1 to 87.5 F1 (V, paper abstract). A later framework reaches 92.2 overall F1 with edge labels (V, [Findings ACL 2023](https://aclanthology.org/2023.findings-acl.261/)) | No licence is stated on the GitHub page (V) |
| SIMMR | Ingredient-instruction dependency trees, supervised parser (V, cited in `reports/novelty_research.md` §2) | Supervised |
| Neural Process Networks / NPN-Cooking | Entity state tracking in recipes (V, [arXiv 1711.05313](https://arxiv.org/abs/1711.05313)). NPN-Cooking split: 65,816 train, 175 dev, 700 test recipes (V, as stated in NAACL 2024) | Standard benchmark for order-based pretraining |
| CaT-Bench | Step-dependency questions ("must step i happen before/after step j?") built from the flow-graph corpus: 300 plans, 9,162 questions, MIT licence (V, [HF card](https://huggingface.co/datasets/vanyacohen/CaT-Bench)). Best zero-shot LLM F1 0.59; best with explanations 0.73; models are biased toward predicting "dependent" (V, [arXiv 2406.15823](https://arxiv.org/abs/2406.15823), EMNLP 2024). The authors had to undersample non-dependent pairs to balance the set, so step pairs that can happen in either order are common (V, v1 §3) | The partial-order benchmark this project needs |

### 2.4 Prior-art verdict per idea

| Idea | Verdict |
|---|---|
| Ingredient list as a set (invariant) | Published for recipe embeddings (Reciptor 2020, Set Transformer) and for ingredient prediction (Inverse Cooking 2019). Not new |
| Ingredient shuffle augmentation | Published for a recipe generator (RecipeGPT 2020). Not found for a recipe BERT encoder |
| Step-order pretraining on recipes | Published (NAACL 2024). Not new on its own |
| Order-sensitive contrastive with shuffled-step hard negatives in a recipe encoder | Not found. Hard negatives in contrastive learning are standard (SimCSE uses contradiction pairs), so this is a new combination, not a new principle |
| Partial-order-aware step-order loss (no penalty on pairs that can commute) | Not found as a pretraining loss. CaT-Bench evaluates dependency but does not train an encoder; the 2023 OpenReview "instruction unshuffling" work is the closest and its details are not verified |
| One recipe text encoder that is ingredient-order invariant and instruction-order sensitive, trained and measured for both | Not found (searches in Appendix C). The parts exist; this combination, its measurement protocol, and the CaT-Bench evaluation of a small encoder are the defensible gap (J) |

---

## 3. Probe results (inference only)

Setup (C, details in Appendix B): 500 test-partition recipes from `data/processed/recipes_clean.jsonl.gz`, reservoir seed 42, at least 3 ingredients and 3 steps (203,505 eligible). Median 8 steps and 8 ingredients. Text: `"<title> Ingredients: a, b, ... Instructions: s1 s2 ..."` (the P1 plain format, `contrastive_pretrain.render_mlm_text`). FoodoBERT-v1 was also run in its own structured format. Mean pooling, max 512 tokens (all-mpnet 384). For each recipe: 3 ingredient shuffles, 3 full step shuffles, 3 single adjacent swaps, the same for every model. fp16 on Apple MPS.

The Phase-3 checkpoints (`models/foodobert_p0_*`, `p1_*`, `p2_*` in `src/evaluation/model_registry.py::PHASE3_MODEL_SPECS`) are not on this Mac (the `models/foodobert_p0_hygiene` folder is empty), so they were skipped. all-mpnet-base-v2 (HF cache) stands in for "a model trained only with contrastive loss".

### 3.1 Whole-recipe embedding: how far does a shuffle move it?

"1 − cos" is the drop in cosine to the unshuffled recipe. "Drift" is that drop divided by the gap to the recipe's nearest other recipe (median). Drift 1.0 means the shuffled recipe is as far away as a different dish. 95% bootstrap CIs over recipes are in Appendix B.

| Model | cos to other recipes (mean) | 1−cos, ingredient shuffle | 1−cos, step shuffle | 1−cos, adjacent swap | step / ingredient | drift, ingredient | drift, step | drift, adjacent |
|---|---|---|---|---|---|---|---|---|
| BERT-base | 0.904 | 0.00088 | 0.00250 | 0.00064 | 2.8 | 0.018 | 0.055 | 0.012 |
| FoodoBERT-v1 (plain text) | 0.688 | 0.00186 | 0.00870 | 0.00142 | 4.7 | 0.015 | 0.068 | 0.008 |
| FoodoBERT-v1 (own structured format) | 0.683 | 0.00156 | 0.01577 | 0.00202 | 10.1 | 0.013 | 0.134 | 0.008 |
| CookBERT | 0.772 | 0.00098 | 0.00581 | 0.00120 | 5.9 | 0.010 | 0.061 | 0.009 |
| RecipeBERT | 0.827 | 0.00132 | 0.00613 | 0.00137 | 4.7 | 0.015 | 0.071 | 0.012 |
| all-mpnet-base-v2 (contrastive) | 0.366 | 0.00367 | 0.00311 | 0.00054 | 0.85 | 0.010 | 0.010 | 0.001 |

A shuffled recipe's nearest neighbour among the 500 originals was the recipe itself in 100% of cases for every model and every shuffle type (one exception: 0.999 for FoodoBERT structured, step shuffle).

Reading (J):

- Ingredient-order invariance is already close to perfect at the whole-recipe level (drift 1 to 2%).
- Instruction-order sensitivity is weak: a fully scrambled method moves the recipe only 5 to 13% of the way to the nearest different dish. An adjacent swap moves it about 1%, the same as an ingredient shuffle.
- The contrastive-only model (mpnet) is equally insensitive to both kinds of shuffle (ratio 0.85). This is the expected effect of InfoNCE on mean-pooled views, and P1 used exactly that loss. P1's own order sensitivity is unmeasured (checkpoint not local).
- FoodoBERT in its structured format is the most step-sensitive (drift 0.134). That is likely because the `[PROCESS]` list is in first-seen action order and was kept fixed while the steps moved, so part of the change is a mismatch between the two (J).

### 3.2 Single views (the inputs used by the retrieval probe)

| Model | ingredients-only view, shuffle: 1−cos / drift | instructions-only view, step shuffle: 1−cos / drift | instructions-only view, adjacent swap: 1−cos / drift |
|---|---|---|---|
| BERT-base | 0.0124 / 0.174 | 0.0042 / 0.066 | 0.0011 / 0.015 |
| FoodoBERT-v1 | 0.0131 / 0.123 | 0.0141 / 0.085 | 0.0025 / 0.011 |
| CookBERT | 0.0110 / 0.115 | 0.0119 / 0.101 | 0.0024 / 0.012 |
| RecipeBERT | 0.0254 / 0.267 | 0.0129 / 0.131 | 0.0032 / 0.020 |
| all-mpnet | 0.0371 / 0.220 | 0.0263 / 0.085 | 0.0037 / 0.008 |

The ingredients-only view is where invariance is weakest: a shuffle moves it 12 to 27% of the way to the nearest other ingredient list. That view is the query side of ingredients→instructions retrieval, so this is where shuffle augmentation can matter (J).

### 3.3 Zero-shot "which order is the original?"

Two scorers, chosen before seeing results:

- MLM pseudo-likelihood (my main scorer): mask the same 15% of instruction word-pieces (same tokens, wherever they moved) in the original and the shuffled order, 10 mask draws, sum the log-probability of the hidden tokens, pick the order with the higher total. Instructions only, recipes up to 254 word-pieces.
- Embedding scorer: cosine between the embedding of "title + ingredients" and the embedding of the instructions in each order; pick the higher.

| Model | MLM: original vs full shuffle | MLM: original vs adjacent swap | Embedding: full shuffle | Embedding: adjacent swap |
|---|---|---|---|---|
| BERT-base | 0.612 | 0.538 | 0.566 | 0.527 |
| FoodoBERT-v1 | 0.790 | 0.636 | 0.196 | 0.319 |
| CookBERT | 0.952 | 0.760 | 0.106 | 0.273 |
| RecipeBERT | 0.913 | 0.712 | 0.230 | 0.333 |
| all-mpnet | n/a | n/a | 0.654 | 0.539 |

n = 448 recipes (459 for CookBERT, whose tokenizer splits fewer pieces). Chance = 0.5.

Contamination check (C): CookBERT trained on about 95% of RecipeNLG rows, including most of these test recipes. I re-ran the MLM scorer on 150 test recipes that neither CookBERT (row id below 111,557, its held-out first 5%) nor RecipeBERT (source "Gathered", not Recipe1M) trained on:

| Model | MLM: full shuffle | MLM: adjacent swap |
|---|---|---|
| BERT-base | 0.593 | 0.620 |
| FoodoBERT-v1 | 0.807 | 0.647 |
| CookBERT | 0.947 | 0.800 |
| RecipeBERT | 0.860 | 0.747 |

With n = 150 the 95% margin is about ±0.06 to ±0.08 per number (binomial). The ranking holds.

Reading (J):

- The masked-word heads of the recipe models know step order well. CookBERT is best on held-out recipes too, so this is not memorisation. FoodoBERT-v1 is clearly behind CookBERT and RecipeBERT. This is a measurable weakness of FoodoBERT-v1, and fixing it is a concrete target.
- Two confounds favour CookBERT: it was trained on instructions-only plain text, which is exactly this test's input, and FoodoBERT's training format gave it the action order for free in the `[PROCESS]` list.
- The embedding scorer is not a usable order detector. For the three recipe MLMs it picks the shuffled order 70 to 90% of the time, so the pooled vector does change in a consistent direction under shuffles, but "closer to title + ingredients" is not a sign of the right order. The order knowledge sits in the token-level predictions and does not reach the pooled embedding. That is the gap an order-aware objective has to close.

### 3.4 Exact invariance trick, tested on real weights

(C) `/tmp/w9probe/setpos.py`, 60 recipes, FoodoBERT-v1 weights unchanged, eager attention, transformers 5.19.0. Every ingredient segment gets the same position ids (starting at the same base). Instruction positions start after the longest ingredient segment, so they do not depend on list order. A 4-D attention mask lets an ingredient token see only its own ingredient and all non-ingredient tokens; title and instruction tokens see everything.

| Input scheme | 1−cos, ingredient shuffle (mean / max) | 1−cos, step shuffle (mean) |
|---|---|---|
| Standard positions | 0.0016 / 0.0084 | 0.0090 |
| Shared positions + segment-isolated attention | 0.00000001 / 0.0000004 (float noise) | 0.0085 |

The invariance is exact, by construction: self-attention is permutation-equivariant, and every token's position and mask depend only on its place inside its own ingredient. Step sensitivity is unchanged. Not measured: whether this input scheme lowers retrieval or MLM quality without retraining.

### 3.5 Ingredient list order and the step-order noise

(C, `/tmp/w9probe/stats.py`, same 500 recipes):

- List order vs first mention in the steps: Kendall tau mean 0.728, median 0.867, positive in 94.9% of 429 recipes with at least 3 matched ingredients. A shuffled-list control gives 0.005. Ingredient lists are mostly written in order of use.
- Parallel-time markers ("meanwhile", "while", ...) at the start of either step: 63 of 4,129 consecutive pairs (1.53%). Week 9's full count: 1.80% (V, `reports/week9_sop_dataset_stats.json`).
- These lexical flags undercount steps that can commute. CaT-Bench's construction shows non-dependent step pairs are common in human flow graphs (V, §2.3). The real irreducible noise for consecutive-pair step-order prediction is therefore larger than 1.5 to 1.8%. It can be measured exactly from the flow-graph corpus: the share of consecutive step pairs with no directed path between them (not done; data not local).

### 3.6 What the probes mean for the goal

- (a) Ingredient-order invariance: already about 98% achieved at the whole-recipe level, weaker for the ingredients-only view. It needs a cheap regulariser, not a new architecture.
- (b) Instruction-order sensitivity: absent from the embeddings of all models, present in the MLM heads (best in CookBERT). This is where training effort should go, and it is where FoodoBERT can become measurably different from CookBERT and RecipeBERT.

---

## 4. Design: order-aware FoodoBERT (OA-FoodoBERT)

### 4.1 Choices and reasons

| Decision | Choice | Reason |
|---|---|---|
| How to get ingredient invariance | Augmentation plus an invariance positive (soft). The model stays a standard BERT with standard position ids | Section 3 shows invariance is about 98% there already. A drop-in BERT keeps every existing harness (`encode.py`, `retrieval_probe.py`, `gold_kfold.py`, CookBERT suite) unchanged and treats all arms identically. The exact trick from 3.4 needs a custom input path in every downstream task and removes the order-of-use cue completely (tau 0.73). Keep it as a reported evaluation-time option, not the training scheme |
| How to get step sensitivity | Order-hard-negative InfoNCE plus a partial-order-aware pairwise step-order loss | Plain InfoNCE makes embeddings order-blind (mpnet, 3.1). Hard negatives put the order signal into the pooled vector that retrieval and probes use |
| Which training code | Extend `src/training/contrastive_pretrain.py` (P1/P2 driver). Do not use `src/training/multiobj_pretrain.py` | P1's driver has GradCache, dynamic padding, attention masks, warmup, matched-arm checks and fixed-mask val loss, and it already ran on the GPU. `multiobj_pretrain.py` still has defects 1, 2, 4, 5, 6 and 7 from `novelty_research.md` §5.0 (V: `compute_loss` has no SOP term, `curriculum_progress=0.0`, `warmup_steps=0`) |
| Input format | P1 plain text (`render_mlm_text`, `view_texts`) | P2 failed partly because of a special format. All arms (FoodoBERT, CookBERT, bert-base) read the same text |
| Stage | Same as P1: 10k steps, seed 42, same data order, MLM 32 docs/step, contrastive 128 recipes/step, lr 5e-5, warmup 10% | The existing P1 arms then serve as controls with no retraining |

### 4.2 Losses

Total loss: `L = L_mlm + 1.0 · L_view + 0.3 · L_sop`

1. `L_mlm`: salience-weighted whole-entity span masking.
   - Find entity spans with `entity_salience.build_term_pattern` / `find_entity_spans` over the table in `reports/week9_entity_salience_table.json`.
   - One masking decision per span (and per whole word outside spans), never per word-piece.
   - Span probability `p = 0.15 + c · s · (0.50 − 0.15)`, where `s` is the min-max normalised PMI (`objectives.normalize_salience_scores`) and `c` is the curriculum value, rising linearly from 0 to 1 over the first 50% of steps. Set `c` directly in the training loop, so no callback is needed.
   - Budget control: rescale non-entity word probabilities per document so the expected share of masked word-pieces stays at 15%. This keeps the arm comparable to the 15% MLM control.
   - 80/10/10 replacement, as in the P0 hygiene collator.
   - With probability 0.5, the MLM document's ingredient list is shuffled.
   - Write it vectorised: the existing per-token Python loop in `make_entity_salience_collator` is too slow for 32 docs per step (J).
   - Known gap to report (V, `novelty_research.md` §5.0): `add` and `cook` have PMI 0 and are missing from the process list, so salience will not up-weight the verbs the silver labels miss.
2. `L_view`: the P1 three-view InfoNCE (`multiview_info_nce`), changed in three ways.
   - Ingredient view: shuffled with a fresh permutation each time (`view_texts` gets an `rng`).
   - Invariance positive: a second, differently shuffled ingredient view `ing'` is embedded, and the pair (`ing`, `ing'`) is added as a fourth symmetric InfoNCE pair.
   - Order hard negative: for recipes with at least 4 steps, embed one permuted copy of the instructions. Use a permutation whose normalised Kendall distance from the original is at least 0.5, never an adjacent swap, because adjacent swaps often commute. Append these as extra candidate columns in the title→instructions and ingredients→instructions logits; recipes without a hard negative get −inf there. A truly shuffled 4+ step method is almost always invalid, so false negatives should be rare (J).
   - Keep same-title masking (`same_title_pairs`).
3. `L_sop`: pairwise step order, ALBERT-style cross-encoding.
   - Input `[CLS] step_i [SEP] step_j [SEP]`, linear head on `[CLS]`, label "in order" or "swapped". 32 consecutive pairs per step, max 128 tokens, built with `objectives.build_sop_examples`.
   - Partial-order awareness: a pair is "weakly independent" if either step starts with a parallel marker (`_looks_order_independent`) or the two steps share no ingredient mention and no back-reference word (e.g. it, them, mixture, batter, dough, sauce). Use `grounding.find_mentions` against the recipe's ingredient names. Weakly independent pairs get the soft target 0.5, so the model is not punished for calling them unordered. All others get hard targets.
   - Log accuracy separately on dependent, weakly independent and marker-flagged pairs. This is the noise report the user asked for.

Why cross-encode SOP instead of using separately embedded steps (J): ALBERT showed the cross-encoded version teaches inter-sentence coherence. A head on separately pooled steps would optimise the frozen step-order probe directly, which is teaching to the test. The probe then measures transfer.

### 4.3 Arms and fairness controls

All arms use the P1 stage. `check_arms_matched` must exclude the new method switches (`salience_masking`, `order_hard_negatives`, `ingredient_invariance`, `sop_weight`) from `matched_fields`, as it already excludes `contrastive_weight`.

| Arm | Init | Adds | Compare with | Isolates |
|---|---|---|---|---|
| Existing: P1 MLM control | FoodoBERT-v1 | MLM only | n/a | n/a |
| Existing: P1 contrastive | FoodoBERT-v1 | + 3-view InfoNCE | n/a | n/a |
| A1 OA-FoodoBERT (method) | FoodoBERT-v1 | all of 4.2 | P1 contrastive | Order + invariance + salience |
| A2 OA-CookBERT | CookBERT | all of 4.2 | A1 and `cookbert_p1_contrastive` | Whether the starting model matters once order losses are on |
| A3 OA-FoodoBERT without salience masking | FoodoBERT-v1 | 4.2 with uniform 80/10/10 | A1 | Salience masking |
| A4 salience-MLM only | FoodoBERT-v1 | salience masking, no contrastive, no SOP | P1 MLM control | The user's item 1 alone (few-shot NER) |

This is the matched plain-MLM-continuation rule from the Phase-3 brief: same steps, data, order and seed for every arm. One training seed per arm, as in Phase 3. If GPU time allows, add a second seed for A1 only (+3 h) so a result does not rest on one run.

### 4.4 Code and configs

- `src/training/contrastive_pretrain.py`
  - `ContrastiveConfig`: new fields `salience_masking: bool`, `entity_mlm_probability_max: 0.5`, `curriculum_fraction: 0.5`, `ingredient_shuffle: bool`, `ingredient_invariance: bool`, `order_hard_negatives: bool`, `hn_min_steps: 4`, `hn_min_kendall: 0.5`, `sop_weight: 0.3`, `sop_pairs: 32`, `sop_max_length: 128`, `sop_soft_independent: true`.
  - `view_texts(rec, rng=None)`: optional ingredient shuffle.
  - `grad_cache_contrastive_step`: embed the extra views (`ing'`, `instr_neg`) in the same GradCache passes.
  - A new `order_aware_info_nce(emb, hn_emb, hn_valid, ...)` next to `multiview_info_nce`.
  - An `_sop_step(...)` modelled on `_aux_step`.
- New collator, either in `src/training/objectives.py` or a new module: a vectorised salience span collator. Reuse `EntityMaskingConfig.entity_probability` and `normalize_salience_scores`. Leave the old collator for the Week-9 tests.
- Configs: `configs/week9_oa_foodobert.yaml`, `configs/week9_oa_cookbert.yaml`, `configs/week9_oa_foodobert_nosalience.yaml`, `configs/week9_salience_mlm.yaml`. Copy every shared field from `configs/phase3_p1_foodobert_contrastive.yaml`.
- Evaluation code: `src/evaluation/order_probe.py`, a port of `/tmp/w9probe/probe.py` (sections 3.1 to 3.3, recipe-level bootstrap via `significance.py`), plus `src/evaluation/catbench.py` (section 6). Add the new checkpoints to `model_registry.PHASE3_MODEL_SPECS` (or a new list).
- Also log `val_order_mrr` in `_val_retrieval_mrr`'s loop: rank the original instructions among 4 shuffles given title + ingredients, on the val split.

### 4.5 GPU cost (J, scaled from measured P1 times)

- P1 contrastive arm: 1.94 h for 10k steps. Of that, about 0.35 h is MLM (the control's whole run) and about 1.6 h is the 3-view contrastive step.
- View tokens per recipe (max lengths): P1 uses 32 + 96 + 192 = 320. OA adds `ing'` (96) and `instr_neg` (192, about 85% of recipes), about 260 more, so roughly 1.8× contrastive compute. Real lengths are shorter than the maxima, so this is an upper-bound scaling.
- SOP: 32 pairs × 128 tokens with backward, under 0.1 h. Salience collator: CPU only if vectorised.
- Per OA arm: 0.35 + 1.6 × 1.8 + 0.1 ≈ 3.3 h. A4 (MLM only) ≈ 0.4 h.
- Total training: A1 + A2 + A3 + A4 ≈ 10.5 h, or about 13.5 h with a second A1 seed.
- Memory: GradCache chunks stay at 32 sequences of at most 192 tokens, so peak memory should stay near P1's 4.3 GB (J). That fits a shared 10 GB GPU.
- Evaluation: the order probe takes about 10 min per model on the Mac (C) and a few minutes on the GPU. CaT-Bench fine-tuning takes about 1 GPU h for 5 models × 5 folds (J). Re-running the comparison-v2 retrieval and few-shot NER for 4 new arms takes about 2 to 3 h (J, Phase-1 E2 timings).

---

## 5. Ranked additions that would make FoodoBERT distinctive

| Rank | Addition | Why it is distinctive | Expected effect (J) | Benchmark | Risk |
|---|---|---|---|---|---|
| 1 | Order-hard-negative contrastive + ingredient invariance positive (4.2, `L_view`) | No found recipe encoder trains both properties together. It directly targets the measured gap (step drift 5 to 13%) and turns P1's order-blind embeddings into order-aware ones without giving up retrieval | Step drift rises well above the ingredient drift; the order-retrieval MRR (section 6) rises from near chance; cross-view retrieval MRR roughly unchanged (±0.02) | Order probe (3.1 to 3.3), retrieval probe, step-order probe | Shortcut cues, e.g. "preheat" must come first. Partly real knowledge; check with adjacent-swap results |
| 2 | Partial-order-aware step-order loss (4.2, `L_sop`) | Solves the "Meanwhile, preheat" caveat by modelling "unordered" instead of calling it noise | Better CaT-Bench macro-F1 and temporal consistency than the MLM and P1 controls; better accuracy on dependent pairs; near 0.5 on independent pairs | CaT-Bench; frozen step-order probe split by flag | The weak dependency rule is crude; measure it against the flow-graph DAGs before trusting it |
| 3 | CaT-Bench and flow-graph evaluation for encoders | A recipe-specific benchmark with human labels where frontier LLMs score 0.59 zero-shot. Small encoders have not been reported on it (not found) | A fine-tuned 110M encoder may well beat 0.59. Compare encoders with each other; LLM numbers are context only, because zero-shot vs fine-tuned is not like for like | CaT-Bench (MIT), English Recipe Flow Graph (licence not stated) | 300 recipes is small; use recipe-grouped CV and paired bootstrap |
| 4 | Salience whole-entity span masking (A4) | Low novelty (ERNIE, PMI-masking), but it is the user's item 1 and may offset contrastive's few-shot NER cost | Small: a few-shot NER change at 100 sentences inside about ±0.02 | `gold_kfold.py` learning curves | Masking more entities can hurt fluency; the budget control keeps total masking at 15% |
| 5 | Close the MLM order gap to CookBERT | FoodoBERT-v1's zero-shot order accuracy is 0.81 vs CookBERT 0.95 on held-out recipes. The plain-text MLM in the P1 stage, without the order-giving `[PROCESS]` list, plus SOP, should close part of it | MLM order accuracy toward 0.9 | Section 3.3 scorer | The P1 MLM control may already close part of it; it is the reference |
| 6 | State-change objective (NPN-style) from `instruction_meta.actions` and parsed states | Procedural knowledge, published in other forms (NPN, NAACL 2024) | Moderate on NPN-Cooking; uncertain | NPN-Cooking (licence not verified) | Weak labels; P2 showed auxiliary objectives may not transfer |
| 7 | Grounding retry (P2) in plain-text format with weight 0.1 to 0.3, combined with A1 | Reuses built code | Unknown; P2 hurt retrieval | Grounding probe, retrieval | Same failure as P2 |

Not recommended now (J): Set Transformer heads (non-standard model, the gain is already covered by mean pooling), permutation classification (fixed step counts, overfits per NAACL 2024), and the exact-invariance input scheme as the training scheme (needs a custom input path everywhere and removes the order-of-use cue).

---

## 6. How to evaluate, and what each result would support

| Measure | How | Target for A1 | Claim it supports |
|---|---|---|---|
| Ingredient invariance | 1−cos and drift under ingredient shuffles, whole recipe and ingredients-only view (3.1, 3.2) | Drift ≤ the P1 contrastive arm and ≤ 0.05 for the whole recipe | "Invariant to ingredient order" |
| Instruction sensitivity | Drift under full step shuffles and under adjacent swaps | Full-shuffle drift clearly above the controls (paired bootstrap over recipes); adjacent-swap drift above ingredient drift | "Sensitive to instruction order" |
| Order retrieval | Given title + ingredients, rank the true instructions among the true order plus 4 shuffles by cosine; MRR, with chance = 0.457 | Clearly above chance and above P1 | Order knowledge lives in the embedding, not only in the MLM head |
| Zero-shot MLM order test | 3.3 scorer, on the CookBERT/RecipeBERT-unseen 150 recipes and the 500 | ≥ CookBERT's 0.95 / 0.80 | FoodoBERT's order knowledge matches or beats the strongest culinary MLM |
| Step-order probe (existing) | `step_order_probe.py`, accuracy split by marker flag | Above 0.635 (P1 control) | Transfer of the SOP training to pooled step vectors |
| CaT-Bench | Fine-tune each encoder on a recipe-grouped 5-fold split: `[CLS] plan-context [SEP] step i [SEP] step j`, before/after question as input. Report macro F1 and temporal consistency, paired bootstrap | Above the MLM and P1 controls and above CookBERT | Partial-order understanding, human-labelled |
| No-regression checks | Cross-view retrieval MRR (2,000 test recipes), few-shot gold NER 100/300/800, common-protocol MLM | Retrieval within −0.02 of P1; NER no worse than P1 | The new losses do not cost the old gains |
| Noise report | SOP accuracy on marker-flagged, weakly independent and dependent pairs; on the flow-graph corpus, the share of consecutive pairs with no DAG path | n/a | The SOP caveat, quantified instead of assumed |

What would and would not count (J):

- "FoodoBERT is uniquely order-aware" needs A1 to beat A2 (OA-CookBERT) on the order measures.
- If A2 ties A1, the honest claim is "the order-aware training method", not "the FoodoBERT starting model". That is still a method contribution, the same way P1 turned out.
- A gain only on the order probes, with no CaT-Bench gain, would support "the embedding encodes order" but not "the model understands step dependencies".

---

## 7. Appendices

### Appendix A. Not verified in this session

- Phase-3 checkpoints were not probed: their weights are only on the GPU server. P1's order sensitivity is inferred from mpnet, not measured.
- Set-Encoder's exact position-id scheme, the Fusion-in-Decoder details, XLNet, R-Drop: not fetched.
- Reciptor's instruction encoder details and its reported numbers: the PDF could not be read by the fetch tool. The repo README only shows that it uses im2recipe skip-instruction encodings and a Set Transformer.
- NAACL 2024 absolute NPN-Cooking and ProPara numbers (only the relative gains were read). NPN-Cooking and ProPara licences.
- The "instruction unshuffling" OpenReview paper: venue and results (browser check blocked the page).
- English Recipe Flow Graph licence (none shown on GitHub). RecipeQA licence.
- CaT-Bench per-model numbers in the final (v3) version: only the abstract figures (0.59 / 0.73), which match v3's abstract, and the v1 table were read.
- That `transformers` 5.19 BERT accepts a 4-D float mask with SDPA attention: tested only with `attn_implementation="eager"`.
- All GPU-hour figures in 4.5 are scaled estimates, not measurements.
- Compute used: about 70 minutes in total, including a 12-minute run I stopped and restarted in fp16. That is slightly over the ~60-minute budget.

### Appendix B. How each (C) number was produced

All scripts are in `/tmp/w9probe/` (scratch, not in the repo). Python: `.venv/bin/python`, torch 2.14.1, transformers 5.19.0, Apple M3 MPS, fp16, `HF_HUB_OFFLINE=1`.

- Sample (`sample.py`): streams `data/processed/recipes_clean.jsonl.gz`, keeps `partition == "test"` rows with a non-empty title, at least 3 ingredient names (`src.corpus.builder._ingredient_names`) and at least 3 steps; reservoir size 500 with `random.Random(42)`, the same scheme as `retrieval_probe.sample_test_recipes`. 203,505 eligible rows; 362 "Gathered" and 138 "Recipes1M" by `splits.csv` source.
- Perturbations (`probe.py`): per recipe `random.Random(42000 + i)`. 3 ingredient permutations and 3 step permutations (non-identity), 3 adjacent swaps (random position). Identical across models.
- Embedding: base encoder of each model, mean pooling over the attention mask, L2 normalisation, max 512 tokens (mpnet 384). Metrics in 3.1 use only recipes whose original fits (n_fit 472 to 494). Drift = (1 − cos(orig, shuffled)) / (1 − max cos(orig, other recipe)), median over pairs. Self-NN = argmax over the 500 originals equals the owner. Paired per-recipe 95% bootstrap CIs (2,000 resamples) for 1−cos: BERT ingredient 0.00087 [0.00082, 0.00093], step 0.00255 [0.00244, 0.00268]; FoodoBERT plain 0.00184 [0.00172, 0.00197] / 0.00881 [0.00809, 0.00958]; FoodoBERT structured 0.00156 [0.00144, 0.00167] / 0.01601 [0.01495, 0.01718]; CookBERT 0.00097 [0.00090, 0.00104] / 0.00585 [0.00545, 0.00629]; RecipeBERT 0.00130 [0.00121, 0.00139] / 0.00619 [0.00564, 0.00682]; mpnet 0.00356 [0.00326, 0.00387] / 0.00366 [0.00334, 0.00404].
- Structured format: `[RECIPE] title [INGREDIENT] a ... [PROCESS] actions ... [INSTRUCTIONS] steps`, mirroring `builder.render_structured`. The action list was kept in its original order under step shuffles.
- MLM scorer: each step tokenised alone (no special tokens) and concatenated, `[CLS] … [SEP]`. 10 masks per recipe, each choosing 15% of (step, offset) units with `random.Random(7_000_000 + 100·i + k)`. The same units are masked in both orders, replaced by `[MASK]`, and the summed log-probability of the true tokens is compared. Only the first permutation of each kind is used. Recipes over 254 word-pieces are skipped.
- Unseen subset (`sample2.py`, `pll_unseen.py`): test partition, source "Gathered", id < 111,557 (CookBERT's held-out first 5% of rows, per `reports/novelty_research.md` §1.1). 9,708 eligible, reservoir 150 with seed 43.
- Exact invariance (`setpos.py`): first 60 recipes, CPU fp32, eager attention. Additive 4-D mask with `finfo.min` on disallowed pairs; position ids as described in 3.4. Ingredient segments are capped at 12 word-pieces.
- List-order statistic (`stats.py`): for each ingredient, the first match of its last word of 3+ letters (head-noun heuristic) in the lower-cased instructions. Kendall tau (scipy) between list index and first-match position, for recipes with at least 3 matches. Control: the same with match positions shuffled per recipe.
- Order-retrieval chance level in section 6: the expected reciprocal rank of a random rank among 5, (1 + 1/2 + 1/3 + 1/4 + 1/5) / 5 = 0.457.

### Appendix C. Search log

Web searches (this session): Reciptor set transformer ingredients KDD 2020; Order-Based Pre-training NAACL 2024 NPN ProPara; CaT-Bench causal temporal dependencies recipes; Set-Encoder permutation-invariant inter-passage attention; RecipeQA textual ordering; BERSON; "recipe encoder invariant to ingredient order sensitive to instruction order transformer"; "shuffle ingredient list data augmentation recipe language model pretraining permutation"; RecipeGPT data permutation; contrastive hard negatives shuffled order sentence embedding; Kiddon 2015 Mise en Place; Parallel Context Windows position ids; NPN-Cooking results; English Recipe Flow Graph licence and F1; "Learning Procedural Dependencies" self-supervision; Shuffle and Learn and Time-Contrastive Networks; Set Transformer 1810.00825; TAPAS 2004.02349; ALBERT sentence-order prediction; partial-order step ordering procedural text; Inverse Cooking sets; "ingredient order" invariance recipe embedding BERT.

Pages fetched: CaT-Bench HF card and arXiv v1 HTML + abstract page; Reciptor GitHub; Salvador et al. 2021 arXiv HTML (§2 to 3.4); NAACL 2024 arXiv HTML; RecipeGPT arXiv HTML; RecipeQA arXiv HTML (task list); yamakata/recipe_dataset GitHub. Failed: Reciptor PDF (unsupported type); Semantic Scholar API (HTTP 429, twice); OpenReview forum (browser check).

Repo files read: `reports/novelty_research.md`, `reports/comparison_v2.md`, `reports/comparison_v2_notes.md`, `reports/phase3_p0.md`, `reports/phase3_p1.md`, `reports/phase3_grounding_probe.md`, `reports/week9_sop_dataset_stats.json`; `src/training/contrastive_pretrain.py`, `objectives.py`, `entity_salience.py`, `grounding.py` (header), `multiobj_pretrain.py` (grep); `src/corpus/multiview.py`, `src/corpus/builder.py` (renderers); `src/evaluation/encode.py`, `step_order_probe.py`, `retrieval_probe.py`, `model_registry.py`; `configs/phase3_p1_foodobert_contrastive.yaml`, `configs/phase3_p2_foodobert_grounding.yaml`.
