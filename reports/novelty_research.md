# FoodoBERT novelty research: RecipeBERT, CookBERT, and what to do next

Read-only investigation. Inputs: this repo, the local CookBERT checkpoint
(`models/external/cookbert/CookBERT-checkpoint/`), the local RecipeBERT cache
(`~/.cache/huggingface/hub/models--alexdseo--RecipeBERT/`), the CookBERT GitHub
repo and thesis, the RecipeBERT Hugging Face card, API and TensorBoard logs, the
14-week plan PDFs, and the web sources linked inline. No model was trained or
fine-tuned, no repo file other than this report was changed, and no third-party
pickle was opened (CookBERT's and RecipeBERT's `training_args.bin` were not read).

Evidence labels:

- (V) verified: read directly in a file, log, paper or web page (path or link given).
- (C) computed by me in this investigation from local files (method given).
- (J) my judgment or recommendation.
- "not verified" means I could not confirm it in this session; "not published"
  means the authors never released it.

The user asked for the report before research was finished. Items I did not get
to are marked "not verified" and collected in Appendix A.

---

## Plain-language summary (2-minute read)

- The idea "RecipeBERT and CookBERT did as well because they had seen the
  dataset" does not fit your own numbers. Plain BERT, which never saw a single
  recipe, got the best NER score (0.617). If having seen the recipes were the
  advantage, plain BERT would be last. It is first.
- The real reason all four models tie on NER: they were all taught by the same
  automatic (silver) labels, and each one learned to copy those labeling rules.
  Every model's score per entity type is within about 0 to 3 points of the
  labeling rules' own score against gold. Example: PROCESS, labeling rules
  0.561, all four models 0.566. The test is measuring the labels, not the models.
- CookBERT was built the same way as FoodoBERT-v1: start from
  bert-base-uncased and keep training with plain masked-word prediction on
  RecipeNLG. Two models built the same way should score the same, and they do.
  That is a sign your pipeline works, not a failure.
- CookBERT did read the text of 97% of your gold NER recipes during its own
  training (computed from its published data split). It saw them without labels,
  and it still did not beat plain BERT. So this overlap is real, but it does not
  decide the scores.
- The cuisine test is too small and too rough to separate the models. Its
  labels come from keyword rules (a recipe with "lemon" or "oregano" can become
  "Greek"), and it has only 1,000 recipes, including 13 French and 15 Thai.
  FoodoBERT and CookBERT differ by about 2 recipes out of 1,000, which is a tie.
  FoodoBERT beats plain BERT by 1.6 points; that might be real, but proving it
  needs per-recipe predictions, which were not saved.
- FoodoBERT's huge perplexity win (2.3 against 14 to 17) is mostly home-ground
  advantage: the test text is written in FoodoBERT's own format with its own
  special markers. For the other models, about 29% of the tokens in that text
  are pieces of those markers. Perplexity across different tokenizers is not a
  fair comparison anyway.
- Fix the test before you change the training. Train NER on small amounts of
  gold data (50 to 500 sentences, cross-validated), test on recipes no model was
  trained on (for example the human-annotated English Recipe Flow Graph corpus,
  300 Allrecipes UK recipes), add retrieval and step-order tests that need no
  labels, and use paired bootstrap significance tests.
- The Week-9 "multi-objective" code is not yet what it says it is. Step-order
  prediction is never added to the training loss, the entity-masking boost is
  stuck at zero (so masking is plain random), masking is per word-piece instead
  of per entity, padding is not masked out, the contrastive part only compares
  4 recipes at a time, and the v2b "mean-subword" initialization is never
  applied. Fix these before spending about 19 GPU hours on it.
- The most promising new training ideas: (1) teach the model which ingredient is
  used in which step, using the ingredient list and the steps you already have,
  plus a "spot the swapped ingredient" task; (2) the repaired Week-9 package
  (contrastive title/ingredients/instructions + step order + whole-entity
  masking); (3) use your ontology and knowledge graph (Weeks 11 to 13) to repair
  the silver NER labels and retrain, which attacks the real ceiling.
- Honest prior-art check: entity masking, span masking, contrastive alignment of
  recipe parts, and step-order pretraining on recipes are already published,
  some in the food domain. What you can defend as new is the combination, a
  structure-grounding objective tied to your own knowledge graph, the
  label-repair loop, and a benchmark that can actually tell encoders apart.
- Foodoscope is confirmed: it is the platform that serves Prof. Ganesh Bagler's
  CoSyLab databases (RecipeDB, FlavorDB) at IIIT-Delhi. RecipeDB has real region
  labels (26 regions) but it was built from Food.com and AllRecipes, and both
  sites are already in RecipeNLG, so it is only a clean test after removing
  overlaps. RecipeDB is CC BY-NC-SA 3.0; the Foodoscope API terms are not
  verified.
- Small fixes for your write-up: CookBERT's author is Pascal Strobel (the repo
  says "Strobelt"), its source is his 2022 Bachelor thesis, and RecipeBERT has no
  paper, only a Hugging Face card. The README's references for both do not match
  these sources (see 1.6).

---

## 0. Diagnosis: why FoodoBERT-v1 did not separate from RecipeBERT and CookBERT

The student's conclusion was: "FoodoBERT-v1 was not significant compared to
RecipeBERT and CookBERT because they have seen the dataset itself." The evidence
does not support that as the cause.

| Observation | Evidence | What it implies |
|---|---|---|
| Stock BERT never saw recipes, yet has the highest NER micro F1 | (V) `reports/week10_model_comparison.json`: BERT 0.6169, CookBERT 0.6153, RecipeBERT 0.6145, FoodoBERT-v1 0.6121 (3 seeds, std 0.0006 to 0.0012) | Recipe exposure is not what drives NER scores here |
| All models reproduce the silver labeler | (V) silver vs gold F1 (`reports/gold_ner_annotation.md` §7) vs fine-tuned models: INGREDIENT 0.606 vs 0.622 to 0.634; PROCESS 0.561 vs 0.5656 to 0.5665; STATE 0.418 vs 0.418 to 0.422; UTENSIL 0.760 vs 0.760 to 0.762; micro 0.603 vs 0.612 to 0.617 | The labels set the ceiling; the encoder barely matters |
| The silver labels teach systematic errors | (V) silver tags none of the gold `add` (146), `cook` (56), `pour` (36), `cut` (27), `heat` (25)...; misses `oil`, `water`, `pepper` as INGREDIENT (§7) | Every model learns these words are O, so all are capped the same way |
| CookBERT used the same method as FoodoBERT-v1 | (V) CookBERT: bert-base-uncased + plain MLM DAPT on RecipeNLG text (thesis §3.5, `run_mlm.ipynb`) | Same recipe, same outcome is expected |
| CookBERT saw most eval text, unlabeled | (C) 968 of 997 gold NER recipes (97.1%) and 95.0% of FoodoBERT's test partition are in CookBERT's pretraining rows (method in 4.4) | Contamination exists and favours CookBERT, yet CookBERT does not beat stock BERT |
| Cuisine differences are inside the noise | (C) FoodoBERT vs CookBERT +0.23 accuracy points (about 2 of 1,000 recipes), seed ranges overlap | A tie; FoodoBERT vs BERT (+1.56) needs a paired test |
| MLM perplexity is not comparable | (C) different tokenizers mask different token sets (39,266 vs 48,018 to 51,027), and about 29% of the external models' tokens in this format are marker pieces | The 2.3 vs 14 to 17 gap says little about understanding |

Correct diagnosis (J): FoodoBERT-v1 is methodologically almost the same model as
CookBERT (plain MLM continued pretraining of bert-base-uncased on RecipeNLG), so
a tie is the expected result; and the Week-10 benchmark cannot detect encoder
differences in the first place, because (a) NER fine-tuning on 100k silver
sentences converges every encoder to the silver labeling functions, (b) the
cuisine task uses keyword-derived labels on a 1,000-recipe test set, and (c) the
MLM comparison is run in FoodoBERT's own format across different tokenizers.
Contamination is real (especially for CookBERT) but it is not what produced the
tie.

---

## 1. Dossier: CookBERT and RecipeBERT

### 1.1 CookBERT

Primary sources: GitHub repo [paschistrobel/CookBERT](https://github.com/paschistrobel/CookBERT);
the "official CookBERT paper" linked from its README is a Bachelor thesis,
[docs/BachelorThesis.pdf](https://github.com/paschistrobel/CookBERT/blob/main/docs/BachelorThesis.pdf);
training notebook [run_mlm.ipynb](https://github.com/paschistrobel/CookBERT/blob/main/CookBERT/further_pretraining/run_mlm.ipynb)
and modified [run_mlm.py](https://github.com/paschistrobel/CookBERT/blob/main/CookBERT/further_pretraining/run_mlm.py);
vocabulary notebook [extract_vocab_to_add.ipynb](https://github.com/paschistrobel/CookBERT/blob/main/CookBERT/further_pretraining/extract_vocab_to_add.ipynb);
data extraction notebook [extract_recipe_instructions.ipynb](https://github.com/paschistrobel/CookBERT/blob/main/datasets/extract_recipe_instructions.ipynb);
and the local checkpoint files.

| Field | CookBERT |
|---|---|
| Author, venue | (V) Pascal Strobel, Bachelor thesis in Media Informatics, University of Regensburg, submitted 28.03.2022; reviewers Prof. Udo Kruschwitz and PD David Elsweiler, supervisor Alexander Frummet (thesis title page). Not a peer-reviewed paper. |
| Base model | (V) bert-base-uncased (thesis §3.5; `run_mlm.ipynb`: `--model_name_or_path=bert-base-uncased`) |
| Corpus and fields | (V) RecipeNLG `directions` (instructions) only. Per recipe, the JSON-quoted step list is turned into one line by `row['directions'].replace('", "', " ")[2:-2]`; one recipe per line, about 1 GB of text (thesis §3.1; extraction notebook). No title, no ingredients. |
| Train/validation split | (V) `--validation_split_percentage=5` with one train file, and the script loads `train[:5%]` as validation and `train[5%:]` as train (`run_mlm.py` lines 286 to 296). That is the first 5% of lines, not a random 5%. Logged: 111,557 eval and 2,119,585 train samples (`all_results.json`), which sum to exactly 2,231,142, all of RecipeNLG. |
| Objective | (V) HF `run_mlm.py` with `DataCollatorForLanguageModeling`, `mlm_probability` default 0.15, token-level (word-piece) masking, not whole-word (`run_mlm.py` lines 145 and 488 to 491; Transformers 4.16.2). |
| Sequence handling | (V) `--line_by_line`, `--max_seq_length=256`: one recipe per sequence, truncated at 256 tokens (notebook; thesis §3.5). |
| Vocabulary | (V) 1,229 words added to the 30,522-token vocab, giving 31,751 (`config.json`, `added_tokens.json`). Rule: words from the top-10,000 RecipeNLG instruction unigrams (NLTK tokenized, stop words and punctuation removed) that occur at least 1,000 times and are not in the BERT vocab (`extract_vocab_to_add.ipynb`, thesis §3.3). Added with `tokenizer.add_tokens(...)`; new embedding rows come from `resize_token_embeddings`, i.e. random init (the thesis says they are learned from scratch). |
| Epochs, steps | (V) 3 epochs, 198,711 optimizer steps (`trainer_state.json`). |
| Learning rate | (V) 2e-5, linear decay. (C) No warmup: the logged LR at step 500 is 1.99497e-5 = 2e-5 x (1 - 500/198,711). |
| Batch | (V) 16 per device x 2 gradient accumulation = 32 effective (README in checkpoint, thesis). |
| Precision, other settings | (V) No fp16 flag in the published command, so fp32 by HF default; the thesis says BERT's default parameters were used otherwise. Weight decay therefore 0 by HF default (not read from `training_args.bin`). |
| Hardware, time | (V) One NVIDIA Tesla P100 on Google Colab Pro, about five full days (thesis §3.5, README). The run was resumed in sessions; the published checkpoint is "fine-tuned" from `checkpoint-183000` (checkpoint README, `tokenizer_config.json`). |
| Final MLM metrics | (V) eval loss 0.7584, perplexity 2.135 on its own instruction-only validation lines (`eval_results.json`). (C) The logged `train_loss` 0.0667 is a resume artifact: HF divides the last session's summed loss by the global step count; 0.845 x 15,711 / 198,711 = 0.0668. |
| Evaluation tasks | (V) Three tasks, each with 10-fold CV, against BERT-base-uncased and FoodBERT (thesis §3.6, §4): information-need classification on Cookversational Search (2,675 utterances, level-1, 11 classes); food entity tagging on the curated FoodBase corpus (1,000 Allrecipes recipes) with 5 tagging schemes from Stojanov et al. (2021); answer-span QA on the cooking subset of DoQA (5,266 answerable pairs). |
| Released artifacts | (V) Code and notebooks, copies of the evaluation datasets, `vocab_to_add.txt`, domain-vocabulary JSONs on GitHub; MLM checkpoint (`pytorch_model.bin`, tokenizer, `trainer_state.json`, `training_args.bin`) on [Google Drive](https://drive.google.com/drive/folders/1l1izk2hQp2AvLe0uFywoP0z3ZccMFng-). Not on the HF Hub. No fine-tuned task models. |
| License | (V) None: the GitHub API reports no license for the repo. Treat as "all rights reserved" for redistribution; research use with citation is the usual practice (J). |
| Known limitations (author's own) | (V) Instruction-only data is "unnatural" (imperative, dropped articles, abbreviations) and may have hurt QA; few evaluation tasks; only BERT-base; the separate effects of DAPT and vocabulary expansion were not tested (thesis §5 to §6). |
| Intended use | (V) Tasks for kitchen conversational assistants (thesis abstract and §1). |
| Framework | (V) Transformers 4.16.2, PyTorch 1.10.0+cu111, Datasets 1.18.3. |

CookBERT's reported results (V, thesis Tables 5 to 7; macro P/R/F, 10-fold CV):

| Task | BERT-base-uncased | CookBERT | FoodBERT | Significance (thesis) |
|---|---|---|---|---|
| Info-need classification, no context (F) | 46.15 | 50.72 | 44.32 | no significant difference in this condition |
| Info-need classification, 1 previous turn (F) | 45.38 | 54.05 | 38.09 | CookBERT > FoodBERT; vs BERT p = .062 |
| Info-need, both conditions pooled | 45.77 | 52.38 | 41.21 | CookBERT > BERT (p = .034) |
| FoodBase food-classification (F) | 93.29 | 94.47 | 89.53 | CookBERT > BERT (p < .001) |
| FoodBase FoodOn tags (F) | 68.94 | 73.42 | 59.85 | CookBERT > BERT (p = .002) |
| FoodBase Hansard-parent (F) | 84.31 | 85.83 | 74.01 | not significant vs BERT (p = .067) |
| FoodBase Hansard-closest (F) | 75.10 | 76.08 | 63.28 | no significant differences |
| FoodBase SNOMED CT (F) | 66.62 | 71.87 | 52.67 | CookBERT > BERT (p = .002) |
| DoQA cooking QA (EM / F) | 14.06 / 32.39 | 12.51 / 30.64 | 10.81 / 27.51 | CookBERT vs BERT not significant (p = .072) |

Note (J): CookBERT's gains appear on human-labeled tasks with smaller training
sets (FoodBase, Cookversational), not on a silver-trained task. That is
consistent with the diagnosis in section 0.

### 1.2 CookBERT's 1,229 added tokens vs FoodoBERT's Week-5 list

(C) From `models/external/cookbert/CookBERT-checkpoint/added_tokens.json` and
`tokenizer/culinary_vocab/expanded/added_tokens.json`:

| Property | CookBERT (1,229) | FoodoBERT Week-5 list (2,000) |
|---|---|---|
| Selection rule | frequency >= 1,000 in RecipeNLG instructions, not in BERT vocab | value score over the project gazetteers (Week 5) |
| Categories | mixed: ingredients, verbs, utensils, plus artifacts | 1,965 INGREDIENT, 35 PROCESS |
| Multiword entries | 0 | 1,771 (88.6%), e.g. `olive oil`, `garlic powder` |
| Single-word entries | 1,229 | 229, of which 208 (90.8%) are also in CookBERT's list |
| Artifacts | 40 entries contain digits or escape remnants: units and pan sizes (`350f`, `220c`, `9x13`, `20cm`) and unicode-escape leftovers (`u00b0c`, `u00b0`, `u00b0f`); escaped-tab or newline remnants such as `tadd`, `nadd`, `tbake` | none of these seen |
| Plural duplicates | 212 entries are plurals whose singular is already in BERT's vocab or CookBERT's list | n/a |
| Init method | random (resize) | intended mean-subword, but see 5.0 |

The add-token pitfall (C, tokenizers loaded from the local JSON files):
`tokenizer.add_tokens(...)` registers the words as "added tokens" that are
matched inside longer words, and the leftover piece becomes a separate word
without the `##` continuation mark.

| Input | bert-base-uncased | CookBERT | BERT + Week-5 list via plain `add_tokens` |
|---|---|---|---|
| baguettes | `bag ##uet ##tes` | `baguette` + `s` | |
| whisks | `w ##his ##ks` | `whisk` + `s` | `whisk` + `s` |
| shiitakes | `shi ##ita ##kes` | `shiitake` + `s` | |
| baked | `baked` (one in-vocab token) | `baked` | `bake` + `d` |
| bakery | `bakery` | | `bake` + `ry` |
| simmering | `sim ##mering` | | `simmer` + `ing` |
| preheated | `pre ##hea ##ted` | `preheated` | `preheat` + `ed` |

Adding the Week-5 list the CookBERT way would therefore break in-vocab words such
as `baked` and `bakery` and destroy their pretrained embeddings. Passing
`AddedToken(term, single_word=True)` avoids the breakage but then gives no help
for inflected forms. The clean option is to extend the WordPiece vocabulary
itself (new entries in `vocab.txt`, plus `##` continuation pieces where needed),
so greedy longest-match keeps working (J).

### 1.3 RecipeBERT

Primary sources: [model card](https://huggingface.co/alexdseo/RecipeBERT),
[HF API](https://huggingface.co/api/models/alexdseo/RecipeBERT) and
[file tree](https://huggingface.co/api/models/alexdseo/RecipeBERT/tree/main?recursive=true),
the TensorBoard event files in the repo's `runs/` folder (parsed by me as
protobuf; no pickle), and the local HF cache.

| Field | RecipeBERT |
|---|---|
| Author, paper | (V) HF user `alexdseo`; the card links no paper and no GitHub repo. Author identity, affiliation and paper: not published. Training host name in the logs: `mindsgpu04`. |
| Created | (V) 2023-11-17, last modified 2023-11-21 (HF API); 84 downloads and 3 likes at the time of checking. |
| Base model | (V) bert-base-uncased |
| Corpus and fields | (V) The card says the whole Recipe1M+ dataset, 1,029,720 records, each "food name, followed by its ingredients and recipes", with 10% held out for evaluation. How the fields were joined, any filtering, and how the 10% was drawn: not published. |
| Objective | (V) MLM (`BertForMaskedLM`, pipeline `fill-mask`). Masking probability and whole-word vs token masking: not published. |
| Vocabulary | (V) Unchanged: `vocab.txt` is byte-identical to bert-base-uncased (same SHA-1 `c3b41053...`), `vocab_size` 30,522. |
| Sequence length | not published |
| Epochs, steps | (V) 3 epochs, 39,858 steps (13,286 per epoch) (card table, TensorBoard). |
| Learning rate | (V) 1e-4, linear, no warmup (`warmup_ratio` 0, `warmup_steps` 0), weight decay 0.01, AdamW (TensorBoard `args`). |
| Batch | (V) The card says train and eval batch 128; the TensorBoard args of the same run say 32 per device, no accumulation. Number of devices: not published, so the two statements cannot be reconciled from public data. |
| Precision | (V) fp16 mixed precision (card: "Native AMP"; args `fp16: true`). |
| Time | (V) train runtime 30,874 s, about 8.6 h (TensorBoard). |
| Results | (V) eval loss per epoch 0.738, 0.657, 0.622; final 0.6230 (card). No downstream evaluation published. |
| Training history | (V) Three runs are logged on Nov 17; an earlier full run with 16 per device and fp16 full evaluation logged NaN eval losses; the published model is the third run. |
| Sequences (C) | From the logged throughput x runtime: about 850k training sequences per epoch and about 94.5k eval sequences (10.0%), i.e. roughly one sequence per record for about 945k of the 1,029,720 records. Why fewer: not published. |
| Artifacts | (V) `model.safetensors`, tokenizer files, `training_args.bin`, TensorBoard logs, `generation_config.json`. |
| License | (V) Apache-2.0 (HF tags). |
| Limitations | not published |
| Intended use | (V) Feature extraction: mean-pooled embeddings of food text for downstream tasks (card usage example). |
| Framework | (V) Transformers 4.35.0, PyTorch 2.1.0+cu121. |

(J) Because RecipeBERT is advertised as an embedding model, a retrieval
benchmark (section 4.5) is its home turf, and including it there keeps the
comparison fair.

### 1.4 Side by side with FoodoBERT-v1

| | FoodoBERT-v1 | CookBERT | RecipeBERT |
|---|---|---|---|
| Text | RecipeNLG train split, structured: title + `[INGREDIENT]` list + `[PROCESS]` list + `[INSTRUCTIONS]` | RecipeNLG instructions only, 95% of all rows | Recipe1M+ title + ingredients + instructions, 90% |
| Saw FoodoBERT's test recipes | no (by construction) | (C) 95.0% of them | (C) only possible for the 26.4% that are Recipes1M-sourced; split not published |
| Masking | whole-word, 15%, dynamic | word-piece, 15%, dynamic | not published |
| Vocab | +4 structural special tokens | +1,229 words, random init | unchanged |
| Max length | 512 | 256 | not published |
| Steps x batch | 111,430 x 32 (2 epochs) | 198,711 x 32 (3 epochs) | 39,858 x 64 to 128 (3 epochs) |
| LR, warmup | 5e-5, 10% warmup | 2e-5, none | 1e-4, none |
| Hardware, time | RTX PRO 5000 (shared), 11h08m | P100, about 5 days | not published, 8.6 h |
| Objective type | plain MLM | plain MLM | plain MLM |

Sources: (V) `models/foodobert_v1/training_metadata.json`, `reports/week8.md`, plus 1.1 and 1.3.
All three are plain MLM domain-adaptive pretraining of bert-base-uncased; none
uses an auxiliary objective, knowledge, or structure-aware training.

### 1.5 Other food-domain encoders

- FoodBERT (V): Pellegrini et al., "Exploiting Food Embeddings for Ingredient
  Substitution", HEALTHINF 2021 ([PDF](https://www.scitepress.org/Papers/2021/102020/102020.pdf),
  [code](https://github.com/ChantalMP/Exploiting-Food-Embeddings-for-Ingredient-Substitution)).
  Per the CookBERT thesis: DAPT of cased BERT on Recipe1M+ instructions, with
  ingredient vocabulary added (ingredients seen at least 10 times, multiword
  names joined with underscores), used for substitute recommendation; there is
  also a multimodal variant. In CookBERT's experiments FoodBERT was below plain
  BERT on most tasks.
- Food NER with BERT (V): Stojanov et al., JMIR 2021 ([paper](https://www.jmir.org/2021/8/e28229)),
  fine-tuned BERT on FoodBase with FoodOn, SNOMED CT and Hansard tag sets.
  FoodBase (V): Popovski et al. 2019 ([PubMed](https://pubmed.ncbi.nlm.nih.gov/31682732/)),
  built from Allrecipes with the rule-based FoodIE tagger, 1,000 curated recipes.
- ProcBERT (V): Bai, Ritter and Xu, "Pre-train or Annotate? Domain Adaptation
  with a Constrained Budget", EMNLP 2021 ([arXiv](https://arxiv.org/abs/2109.04711),
  [model](https://huggingface.co/fbaigt/procbert)): BERT pretrained on a
  procedural corpus of PubMed articles, chemical patents and cooking recipes
  (over 12B tokens). Its main finding is relevant to you: at small budgets,
  annotating data beats more pretraining; at larger budgets the two combine.

### 1.6 Corrections for the project's own documents

- (V) `src/evaluation/model_registry.py` and `reports/week10_model_comparison.md`
  label CookBERT as "Strobelt"; the author is Pascal Strobel.
- (V) An earlier README version cited two papers for RecipeBERT and CookBERT. The RecipeBERT card links no paper, and the
  CookBERT repo points to Strobel's thesis. Whether papers with those exact
  titles exist was not verified; they do not describe the two models you
  compared against. Replace them with the HF card and the thesis (J).

---

## 2. Related work map

What matters for novelty is whether an idea is already published in the food
domain. "Food domain: yes" means I found a published food or recipe paper using it.

| Technique | Key reference (verified link) | Food domain? | Note for FoodoBERT |
|---|---|---|---|
| Domain-adaptive and task-adaptive pretraining (DAPT, TAPT) | Gururangan et al., ACL 2020 ([arXiv](https://arxiv.org/abs/2004.10964)) | yes: FoodBERT, CookBERT, RecipeBERT, FoodoBERT-v1 | FoodoBERT-v1 is this; no novelty left here |
| Entity- and phrase-level masking | ERNIE (Baidu), Sun et al. 2019 ([arXiv](https://arxiv.org/abs/1904.09223)) | not found in food | Week-9 plan item 1; general idea is published |
| Span masking + span boundary objective | SpanBERT, Joshi et al., TACL 2020 ([arXiv](https://arxiv.org/abs/1907.10529)) | not found | span masking without an entity list |
| PMI-based collocation masking | Levine et al., ICLR 2021 ([OpenReview](https://openreview.net/forum?id=3Aoft6NWFej)) | not found | a principled version of the Week-9 PMI idea; their PMI is over n-gram collocations within the corpus, not corpus vs general English |
| Selective (task-guided) masking | Gu et al., EMNLP 2020 ([arXiv](https://arxiv.org/abs/2004.09733)) | not found | mask tokens important for the downstream task |
| Masking choice and knowledge retention | arXiv 2306.07185 ([link](https://arxiv.org/abs/2306.07185)) | no | entity and PMI masking retain more factual knowledge than random masking |
| Contrastive sentence embeddings | SimCSE, Gao et al., EMNLP 2021 ([ACL](https://aclanthology.org/2021.emnlp-main.552/)) | not found as a recipe BERT | Week-9 plan item 2 |
| Self-supervised alignment of recipe parts (title, ingredients, instructions) | Salvador et al., CVPR 2021 hierarchical transformers ([arXiv](https://arxiv.org/abs/2103.13061)) | yes | multi-view recipe contrastive loss is already published, inside an image-recipe retrieval model, not a BERT DAPT |
| Replaced token detection | ELECTRA, Clark et al., ICLR 2020 ([arXiv](https://arxiv.org/abs/2003.10555)) | not found (one search; absence is not proof) | candidate in 5.6 |
| Knowledge-infused LMs | K-BERT, AAAI 2020 ([arXiv](https://arxiv.org/abs/1909.07606)); KnowBERT, EMNLP 2019 ([arXiv](https://arxiv.org/abs/1909.04164)); ERNIE-THU, ACL 2019 ([arXiv](https://arxiv.org/abs/1905.07129)); KEPLER, TACL 2021 ([arXiv](https://arxiv.org/abs/1911.06136)); DRAGON, NeurIPS 2022 ([arXiv](https://arxiv.org/abs/2210.09338)) | partly: AgriBERT (below) | candidate in 5.4 |
| Food knowledge-infused LM | AgriBERT, IJCAI 2022 ([PDF](https://www.ijcai.org/proceedings/2022/0715.pdf)): uses FoodOn as external knowledge for food-nutrition matching | yes | "FoodOn + BERT" alone is not new |
| Food LLMs with KGs | FoodGPT, food testing domain, incremental pretraining + KG retrieval ([arXiv](https://arxiv.org/abs/2308.10173)); KERL, ACL 2025, KG + LLM recipe recommendation ([arXiv](https://arxiv.org/abs/2505.14629)); FoodSEM, LLM for food entity linking to FoodOn/SNOMED/Hansard ([arXiv](https://arxiv.org/abs/2509.22125)) | yes | KG + LM in food exists for LLMs and linking |
| Food knowledge graphs | FoodKG, Haussmann et al., ISWC 2019 ([PDF](http://www.cs.rpi.edu/~zaki/PaperDir/ISWC19.pdf)): Recipe1M + USDA + FoodOn | yes | Week-12 KG has a clear precedent |
| Flavor-molecule graph embeddings | FlavorGraph, Park et al., Sci. Rep. 2021 ([paper](https://www.nature.com/articles/s41598-020-79422-8)): recipes + flavor molecules, metapath2vec | yes (graph embeddings, not an LM) | FlavorDB knowledge inside a recipe encoder: not found |
| Document-link pretraining | LinkBERT, ACL 2022 ([arXiv](https://arxiv.org/abs/2203.15827)) | not found | possible: link recipes that share a dish or KG neighbours |
| Order-as-supervision pretraining on recipes | "Order-Based Pre-training Strategies for Procedural Text Understanding", NAACL 2024 ([arXiv](https://arxiv.org/abs/2404.04676)): permutation classification, embedding regression, Skip-Clip; evaluated on NPN-Cooking and ProPara | yes | step-order prediction for recipes is published |
| Entity state tracking in recipes | Neural Process Networks, Bosselut et al., ICLR 2018 ([arXiv](https://arxiv.org/abs/1711.05313)) | yes | procedural/state ideas have food precedents |
| Ingredient-instruction structure | SIMMR, Jermsurawong & Habash, EMNLP 2015 ([ACL](https://aclanthology.org/D15-1090/)): ingredient-instruction dependency trees and a supervised parser | yes (supervised parsing) | prior art for "which ingredient goes into which step", but as annotation and parsing, not as a pretraining loss |
| Recipe flow graphs | Yamakata, Mori & Carroll, LREC 2020 ([ACL](https://aclanthology.org/2020.lrec-1.638/), [data](https://github.com/yamakata/recipe_dataset)): 300 Allrecipes UK/Ireland recipes with recipe-NE tags and flow-graph edges | yes | ideal human-labeled, likely decontaminated test set (4.5) |
| Recipe comprehension benchmark | RecipeQA, Yagcioglu et al., EMNLP 2018 ([arXiv](https://arxiv.org/abs/1809.00812)): about 20K recipes, textual cloze and ordering tasks | yes | possible extra probe |
| Image-recipe models | Recipe1M+, Marín et al., TPAMI ([arXiv](https://arxiv.org/abs/1810.06553)): over 1M recipes and 13M images; VLPCook ([arXiv](https://arxiv.org/abs/2212.04267)); TFood ([arXiv](https://arxiv.org/abs/2204.09730)) | yes | multimodal is a crowded field and expensive (5.9) |
| Vocabulary expansion with mean-subword init | IndoBERTweet, Koto et al., EMNLP 2021 ([arXiv](https://arxiv.org/abs/2109.04607)) | food: CookBERT and FoodBERT expanded vocab with random init | mean init is established practice, not a contribution |

What is already published for food (so not claimable as new): plain recipe
DAPT (three models), vocabulary expansion (FoodBERT, CookBERT), contrastive
alignment of recipe components (Salvador et al. 2021), order-based recipe
pretraining (NAACL 2024), entity state tracking (NPN), food KGs (FoodKG),
FoodOn-infused BERT (AgriBERT), flavor-molecule graph embeddings (FlavorGraph).

What I did not find (limited searching, so treat as "not found", not "proved
new"): a recipe encoder pretrained with an ingredient-to-step grounding loss; a
recipe encoder infused with FlavorDB flavor-molecule knowledge; a food-domain
ELECTRA; an ontology/SHACL-driven label-repair loop for recipe NER. A deeper
literature check is needed before any of these is called novel in the thesis.

---

## 3. Foodoscope

### 3.1 Is it Prof. Bagler's initiative?

Confirmed (V):

- The Foodoscope Fork-IT Challenge 2024 page describes the hackathon as hosted
  by IIIT Delhi's CoSy Lab, E-Cell IIITD and Foodoscope, built on the CoSyLab
  APIs RecipeDB and FlavorDB ([2024 page](https://api.unstop.com/hackathons/foodoscope-fork-it-challenge-2024-indraprastha-institute-of-information-technology-iiit-delhi-1202746));
  the 2025/26 edition tells participants to explore https://www.foodoscope.com/
  and name the RecipeDB/FlavorDB endpoints they will use ([page](http://api.unstop.com/hackathons/foodoscope-fork-it-challenge-2025-indraprastha-institute-of-information-technology-iiit-delhi-1628182)).
- The GastroSym2024 programme at IIIT-Delhi lists an item titled "Foodoscope:
  The Digital Building Blocks of Food" (seen in a search snippet; the page itself
  failed to load with a certificate error) ([GastroSym2024](https://iiitd.ac.in/gastrosym2024/)).
- CoSyLab is Prof. Ganesh Bagler's Complex Systems Lab at IIIT-Delhi
  ([cosylab.iiitd.edu.in](https://cosylab.iiitd.edu.in/)).
- foodoscope.com is a JavaScript app titled "Foodoscope" that loads a Razorpay
  checkout script, which suggests paid plans (V for the script; the actual API
  terms, quotas and prices were not verified).
- Whether Foodoscope is a company, a lab spin-off or a lab portal: not verified.

The 14-week plan already lists "Foodoscope API, OOD evaluation (Indian
recipes)" (V, plan PDF page 3).

### 3.2 Resources that could make FoodoBERT distinctive

| Resource | Facts | Access / license | Overlap with RecipeNLG | How to use it (J) |
|---|---|---|---|---|
| RecipeDB (Batra et al., Database 2020, [OUP](https://academic.oup.com/database/article/doi/10.1093/database/baaa077/6006228), full text via [Europe PMC](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC7687679/fullTextXML)) | (V) 118,171 recipes, 26 geocultural regions, 74 countries, 268 processes, 20,262 to 23,548 ingredients; linked to FlavorDB, USDA nutrition and DietRx. Recipes were aggregated from GeniusKitchen (now Food.com) and AllRecipes; Tarla Dalal, Epicurious, Food Network and others were reviewed but not used. Region labels follow the sites' crowd-sourced categories, which the authors say may not be fully accurate. | (V) RecipeDB is released under CC BY-NC-SA 3.0 Unported (paper's Availability section); paper itself CC BY 4.0. API via Foodoscope (terms not verified). | (C) High risk: food.com is the second-largest RecipeNLG source (499,616 recipes, 22.4%) and allrecipes.com has 64,602 (2.9%). Exact RecipeDB overlap not computed. | A real-label cuisine benchmark (26 regions) to replace the keyword labels, after near-duplicate removal against FoodoBERT's pretraining split (`src/data/duplicates.py` has MinHash/LSH). Report scores separately for recipes that are in RecipeNLG's test split, in its train split, and not in RecipeNLG at all. |
| RecipeDB cuisine-classification baseline | (V) Sharma, Upadhyay & Bagler 2020, "Classification of Cuisines from Sequentially Structured Recipes" ([arXiv](https://arxiv.org/abs/2004.14165)): RoBERTa best, 73.30% accuracy. Class count and split details not verified. | open paper | same as RecipeDB | A published external number to compare against. |
| RecipeDB process inventory | (V) 268 processes (paper) vs 85 verbs in this project's gazetteer | as RecipeDB | n/a | Could fill the silver PROCESS gaps (`add`, `cook`, `pour`, `heat`...). Whether the list is downloadable: not verified. |
| FlavorDB / FlavorDB2 (Garg et al., NAR 2018, [OUP](https://academic.oup.com/nar/article/46/D1/D1210/4559748); [FlavorDB2](https://arxiv.org/abs/2205.05451)) | (V) 25,595 flavor molecules; 2,254 linked to 936 natural ingredients in 34 categories | API via Foodoscope; license not verified | n/a (not recipe text) | Knowledge for a flavor-aware auxiliary objective, pairing and substitution probes (5.4). Coverage is limited to about 936 ingredients. |
| Lab NER data (Diwan, Batra & Bagler 2020, [arXiv](https://arxiv.org/abs/2004.12184); companion data [cosylabiiit/Recipedb-companion-data](https://github.com/cosylabiiit/Recipedb-companion-data)) | (V) Manually tagged ingredient phrases from AllRecipes and Food.com in 7 classes (name, quantity, unit, state, size, temperature, dry/fresh): 6,611 train and 2,187 test phrases (per Goel et al. 2024). Diwan et al. also reported F1 0.95 ingredient, 0.88 process, 0.90 utensil on instructions (as summarised by Goel et al.). | No license shown on the repo page; ask the authors before redistributing. | ingredient lines from the same two sites | A human-labeled external NER test. It is ingredient-line NER, not instruction NER, and it is close to saturated (next row), so use it in few-shot mode. |
| Lab deep-learning NER (Goel et al. 2024, [arXiv](https://arxiv.org/abs/2402.17447)) | (V) augmented 26,445 phrases, machine-annotated 88,526; fine-tuned spaCy-transformer about 95.9 to 96.0 macro F1; LLM few-shot prompting performed badly | paper open; data terms not verified | same | Shows full-data ingredient-phrase NER is saturated; differences between encoders will only show at low data. |
| Ratatouille (Goel et al. 2022, [arXiv](https://arxiv.org/abs/2206.08267)) | (V) recipe generation with LSTMs and GPT-2 | | | Not relevant to an encoder, except as related work. |
| Indian recipes (OOD) | (C) RecipeNLG's 27 source domains include no tarladalal.com and none of the other Indian sites I checked; (V) RecipeDB did not use Tarla Dalal | via CoSyLab/Foodoscope if they hold such data (not verified); scraping terms not verified | none at the domain level | The plan's Week-14 OOD test, and a possible cross-cuisine DAPT add-on (5.8). |

---

## 4. Why the current benchmark cannot show a difference, and how to fix it

### 4.1 The label ceiling (NER)

(V) Per-label F1 on the 1,000 gold sentences, silver labeler vs fine-tuned models
(means of 3 seeds):

| Label | Silver labeler | BERT | FoodoBERT-v1 | RecipeBERT | CookBERT |
|---|---|---|---|---|---|
| INGREDIENT | 0.606 | 0.634 | 0.622 | 0.628 | 0.631 |
| PROCESS | 0.561 | 0.567 | 0.566 | 0.566 | 0.566 |
| STATE | 0.418 | 0.422 | 0.418 | 0.422 | 0.418 |
| UTENSIL | 0.760 | 0.760 | 0.762 | 0.762 | 0.761 |
| micro | 0.603 | 0.617 | 0.612 | 0.615 | 0.615 |

All models learn the labeling functions (deterministic gazetteer and pattern
rules, easy to memorise from 100k sentences x 3 epochs) and add at most about 3
points of generalisation. The largest gap between any two models is 0.5 points
of micro F1. STATE has only 115 gold spans, so one span is about 0.9 points.
The gold set itself is LLM-annotated and not yet human-verified
(`reports/gold_ner_annotation.md`), which should be fixed by the planned human
spot-check before any final claim.

### 4.2 Cuisine evaluation noise

(V) Eval support: Italian 259, Greek 250, American 164, Chinese 147, Mexican 104,
Indian 48, Thai 15, French 13 (`week10_model_comparison.json`).
(V) The weak labels come from `src/data/vocabulary.py::_CUISINE_SIGNALS`
applied to title and ingredient names: "Greek" fires on `lemon` or `oregano`,
"American" on `mustard` or `biscuits`, "Chinese" on `ginger`, "Italian" on
`basil`, `oregano` or `pasta`. The model sees instructions only, so the task is
mostly "guess which signal ingredients are in the list from the instructions".

(C) Numbers:

- Binomial standard error of accuracy at about 0.86 with n = 1,000 is 1.1 points
  (95% interval about +-2.1 points) per model.
- FoodoBERT minus CookBERT: +0.23 accuracy points (about 2 recipes), +0.43 macro
  F1; seed ranges overlap (0.865 to 0.874 vs 0.866 to 0.870); Welch t over seeds
  0.79 for accuracy.
- FoodoBERT minus BERT: +1.56 accuracy, +1.39 macro F1; seed ranges do not
  overlap (Welch t about 4.4), but seeds only capture fine-tuning noise on one
  fixed test set. A paired test over the 1,000 recipes (McNemar or paired
  bootstrap) is needed, and it needs per-recipe predictions.
- (V) The results JSON stores only aggregate metrics, and the cuisine runner
  trains inside a temporary directory (`src/evaluation/cuisine_finetune.py`), so
  neither predictions nor models were kept; a paired test needs a re-run.
- The report's 2-decimal rounding hides all of this; report 3 to 4 decimals with
  intervals.
- Mean per-class F1 (C): FoodoBERT is highest or tied in 7 of 8 classes, but by
  margins well inside the per-class noise (Thai 0.718 to 0.769 on 15 recipes).

### 4.3 MLM perplexity is a home-format advantage

(C) On the same 2,000 val docs that `src/evaluation/mlm_eval.py` samples
(`random.Random(42)` over `corpus/structured/val.txt`):

- Format: `[RECIPE] title [INGREDIENT] a [INGREDIENT] b ... [PROCESS] v ...
  [INSTRUCTIONS] text`, with 16.6 structural markers per doc on average.
- FoodoBERT's tokenizer has these as special tokens, which are never masked. For
  BERT, RecipeBERT and CookBERT each marker becomes three maskable word-pieces
  (`[`, `process`, `]`), about 50 of their 173 tokens per doc (29%).
- Maskable tokens per doc: FoodoBERT 131.4 vs BERT 171; ratio 0.768, matching the
  logged masked-token ratio 39,266 / 51,027 = 0.770. The models are scored on
  different token sets.
- 36% of FoodoBERT's tokens are in the title and list header; 57.6% of header
  words also appear in the instructions, and 81.9% of `[PROCESS]`-list words
  appear verbatim in the instructions. A model trained on this format learns to
  copy them; the others never saw the format.
- 339 of the 2,000 docs are longer than 256 FoodoBERT tokens and are truncated.
- CookBERT pretrained on the instructions of about 95% of these val recipes and
  still has perplexity 17.1, so format, not content exposure, dominates the gap.

A fairer MLM view (J): evaluate on plain instruction text
(`corpus/instructions/val.txt`) with word-level scoring (all pieces of a word
masked together, loss summed per word), and treat it as a sanity check, not as
evidence of understanding.

### 4.4 Contamination, quantified

(V) FoodoBERT's `recipe_id` is the RecipeNLG CSV row index (`src/data/loader.py`
renames the unnamed index column to `id`; `splits.csv` ids run 0 to 2,231,141
contiguously). CookBERT trained on RecipeNLG rows 111,557 onward (1.1).

(C):

| Set | In CookBERT's pretraining text | Recipes1M-sourced (could be in RecipeBERT's) |
|---|---|---|
| FoodoBERT train / val / test partitions | 95.0% / 95.0% / 95.0% | 26.4% / 26.3% / 26.4% |
| Gold NER test recipes (997) | 968 (97.1%) | 312 (31.3%) |
| Week-10 MLM eval docs (val partition) | about 95% (partition-level figure; the exact 2,000-doc count was not computed) | about 26% |

RecipeBERT's 90/10 split is not published, so the Recipes1M column is an upper
bound for exposure, not a measured overlap.

### 4.5 Evaluation changes that would let any better method show up

| Change | What it measures | Cost (estimate) | What already exists in the repo |
|---|---|---|---|
| Save per-example predictions; paired bootstrap over sentences (NER) and recipes (cuisine), McNemar for cuisine; report intervals | whether a gap is real | re-run the 24 Week-10 fine-tunes, about 5 GPU h (NER about 8 min/run, cuisine about 17 min/run, from the Week-10 log); tests take CPU seconds | `src/evaluation/ner_finetune.py`, `cuisine_finetune.py`, `gold_ner.py`; no bootstrap utility found in `src/evaluation/` |
| Few-shot NER trained on gold: grouped k-fold CV over the 1,000 gold sentences (group by `recipe_id`), learning curves at 50 / 100 / 250 / 500 / about 800 training sentences; optionally silver pre-fine-tune then gold | label efficiency, which is exactly where pretraining differences show (ProcBERT paper; CookBERT's own gains) | about 1 to 2 min per run; 4 models x 4 sizes x 5 folds x 2 seeds = 160 runs, about 3 to 5 GPU h | gold loader and scorer in `src/evaluation/gold_ner.py`; fine-tune loop in `ner_finetune.py`; needs a k-fold driver |
| Score the 764 gold sentences that are not verbatim in silver | removes boilerplate memorisation | CPU, once predictions exist | suggested in `reports/gold_ner_annotation.md` §9 |
| Frozen-encoder probes: linear token probe for the 4 NER labels (gold folds); linear probe on mean-pooled recipe embeddings for cuisine | what the encoder itself knows, without fine-tuning washing it out | under 1 GPU h total | `src/evaluation/head_models.py` builds heads; needs a freeze option |
| Label-free retrieval on the test split: title to instructions, ingredients to instructions (e.g. 10k queries, R@1/5/10, MRR) | cross-section understanding; the plan's own claim for the contrastive objective | minutes on GPU, about 1 h on the Mac CPU | `src/corpus/multiview.py` builds per-partition views (test excluded on purpose, so add a test-only build for evaluation) |
| Step-order probe: pairwise order of consecutive steps on test recipes, frozen encoder + small head | procedural knowledge | under 1 GPU h | `src/training/objectives.py::build_sop_examples`, `make_sop_head`; 1.80% of val pairs flagged order-independent (`reports/week9_sop_dataset_stats.json`) |
| Decontaminated, human-labeled NER: English Recipe Flow Graph corpus (300 Allrecipes UK/Ireland recipes, about 2,250 sentences, tags F/T/Ac/Sf/St/D/Q...; [data](https://github.com/yamakata/recipe_dataset), [NER page](https://sites.google.com/view/yy-lab/resource/english-recipe-ner)); map F to INGREDIENT, T to UTENSIL, Ac to PROCESS, Sf to STATE | generalisation to unseen recipes with human labels; the flow-graph edges also test ingredient-to-action linking | under 1 GPU h for 10-fold CV x 4 models | (C) allrecipes.co.uk is not among RecipeNLG's 27 source domains; run a near-duplicate check with `src/data/duplicates.py`. License not stated on the repo (not verified). BERT reference: F1 90.13 with a 240/30/30 split (lab page). |
| CookBERT's own benchmarks: FoodBase 5 tagging schemes, Cookversational Search, DoQA cooking | head-to-head on the tasks CookBERT reported, with human labels | a few GPU h (10-fold CV) | datasets are in the CookBERT repo (`datasets/`); licenses not verified |
| Real-label cuisine: RecipeDB regions after deduplication | cuisine understanding instead of keyword guessing | data access + a few GPU h | Foodoscope/RecipeDB (3.2); `src/data/duplicates.py` |

---

## 5. Novel training options

### 5.0 Audit of the Week-9 implementation (read before running it)

(V, by reading the code; the CPU smoke test in `reports/predictions/week9_predicted.md`
did not catch these because it only checked that training ran):

1. Step-order prediction is not trained. `src/training/multiobj_pretrain.py`
   builds `sop_head` and keeps it in `MultiObjectiveModel`, but
   `MultiObjectiveTrainer.compute_loss` only adds MLM and contrastive losses;
   `sop_weight` (0.3) appears only in the plan dictionary.
   `build_sop_examples` is used only for statistics.
2. The entity-salience boost is never switched on. The collator is created with
   `curriculum_progress=0.0` and a comment saying a callback will ramp it, but
   the only callback registered is `EarlyStoppingCallback`. With progress 0,
   `EntityMaskingConfig.entity_probability` returns the base 0.15 for every
   entity, so masking is uniform.
3. Masking is per word-piece, not per entity or word.
   `make_entity_salience_collator` draws `random.random() < prob` for every
   token independently, so "garam masala" is usually masked partially. This is a
   step back from v1's whole-word masking. There is also no 80/10/10 replacement.
4. No attention mask. `src/training/data.py::build_mlm_dataset` pads every
   document to 512 (`padding="max_length"`); the custom collator returns only
   `input_ids` and `labels`; `compute_loss` and `pooled_output` call the backbone
   without `attention_mask`, so the model attends to padding. The contrastive
   inputs are padded to 64 (titles) and 256 (instructions) the same way.
5. The contrastive task is weak. Only title vs instructions is used (the
   ingredient view is unused), with in-batch negatives from a batch of
   `per_device_train_batch_size` = 4 (`configs/week9_v2a.yaml`), i.e. 3 negatives
   per anchor; gradient accumulation does not add negatives.
6. No warmup. The config asks for `warmup_ratio: 0.1`, the driver passes
   `warmup_steps=0`.
7. v2b's mean-subword initialization is never applied. `expanded_init_embeddings`
   exists in the config dataclass but the driver never reads it, and
   `tokenizer/culinary_vocab/expanded/init_embeddings.npy` does not exist
   locally. New rows would be random, added with plain `add_tokens` (the
   fragmentation problem in 1.2).
8. The eval loss is computed under the custom collator, so it is not comparable
   to v1's eval loss.

About the salience table (C, `reports/week9_entity_salience_table.json`): 3.16% of
the 87,381 terms have positive PMI, but weighted by corpus count 74.9% of
INGREDIENT occurrences and 99.7% of PROCESS occurrences do; 638 of the 1,000 most
frequent ingredients are positive. The "3%" figure mostly reflects a long tail of
rare multiword phrases, whose PMI is pushed to zero because the phrase count is
compared with the geometric mean of single-word frequencies. Also `add` and
`cook` appear in the INGREDIENT gazetteer with PMI 0 and are not among the 85
process verbs, so gazetteer-driven masking would not up-weight the very verbs the
silver labels miss.

GPU anchors used below (V): Week 8 ran 6.08 optimizer steps/s at effective batch
32 with 512-token padding; 111,430 steps took about 5.1 h of stepping plus about
5.9 h of validation passes (55 passes of about 6.4 min); Week 9 was predicted at
about 1.6 steps/s and about 19.3 h for 2 epochs. Estimates below assume
continuing from the FoodoBERT-v1 checkpoint and evaluating on a 10k to 20k-doc
val subset; dynamic padding (average doc 172 tokens vs 512 padded) should cut step
time substantially, but that speed-up is not measured (J).

Fair-comparison rule (J): every continued-pretraining arm needs a control that
continues FoodoBERT-v1 with plain MLM for the same number of steps on the same
data; otherwise any gain could come from extra MLM steps.

### 5.1 Candidate list

| # | Option | Novelty vs CookBERT/RecipeBERT | Prior art (honest) | Repo status | Expected benefit, where | GPU cost (estimate) | Main risk |
|---|---|---|---|---|---|---|---|
| A | Repaired Week-9 package: whole-entity span masking + 3-view contrastive (title, ingredients, instructions) + step-order loss | they use plain MLM only | entity/span/PMI masking (ERNIE, SpanBERT, PMI-Masking); recipe-component contrastive (Salvador et al. 2021); recipe order pretraining (NAACL 2024) | about 70% built, 8 issues in 5.0 | retrieval (large), step-order probe, small few-shot NER gain | continuation of 20k to 30k steps at about 1.6 to 3 steps/s: about 2 to 5 h per arm; 4 to 5 ablation arms about 10 to 20 h | MLM quality drop; contrastive needs bigger batches on a shared 10 GB GPU (use gradient caching or short sequences) |
| B | Ingredient-step grounding (structure-aware): per step, predict which list ingredients it uses; mask an ingredient mention in a step and point to the right list item | new kind of signal; they never see list and steps together (CookBERT) or only as flat text (RecipeBERT) | SIMMR (2015) and flow graphs (2020) annotate this structure for supervised parsing; NPN tracks entities; no pretraining loss of this kind found | structured corpus already pairs list and instructions; multiview corpus has ordered steps and lists; Week-6 distant supervision gives the step-level matches | flow-graph edge probe, few-shot NER, ingredient-to-instructions retrieval | about 1.1 to 1.3x MLM cost: about 1.5 to 2.5 h per 25k-step arm | shortcut: if the mention stays visible the task is string matching, so mask mentions; distant labels miss `oil`, `water` (gold report §7) |
| C | Knowledge-guided replaced-ingredient detection (ELECTRA-style, discriminator only): swap ingredient/process/utensil mentions with type-consistent alternatives from the gazetteer, FoodOn or FlavorDB categories, and detect the swap | discriminative, knowledge-driven negatives such as "whisk the skillet" | ELECTRA (2020); entity-replacement detection exists in the general domain (WKLM, not verified this session); no food ELECTRA found | gazetteers in `src/extraction/gazetteers.py`; collator pattern in `objectives.py` | plausibility probes from the Week-10 probe plan (process-ingredient compatibility), NER | close to MLM cost: about 1.5 to 2 h per 25k-step arm | type cues make it too easy; needs hard, same-category swaps |
| D | KG/ontology-infused pretraining: KEPLER-style joint loss (ingredient description embeddings vs KG triples) or auxiliary heads predicting FoodOn category, flavor-compound classes or dietary class of masked ingredients | adds external knowledge they lack | AgriBERT (FoodOn, food-nutrition matching), KEPLER, KnowBERT, K-BERT, DRAGON; FlavorGraph for graph embeddings; FlavorDB inside a recipe encoder not found | KG is planned for Weeks 11 to 12; concept inventory and CQs exist (`ontology/`) | substitution, pairing, category and dietary probes, link prediction | KG build dominates; training about 2 to 4 h per arm | entity-linking errors, low FlavorDB coverage (936 ingredients), unclear license |
| E | Neuro-symbolic label repair (Week 13 loop): ontology rules and SHACL violations relabel silver spans, then retrain NER, iterate | targets the real bottleneck (labels), not the encoder | constraint-driven or rule-guided self-training is a known general idea (not verified this session); not found for recipe NER | silver pipeline in `src/extraction/`; gold scorer; loop planned for Week 13 | gold NER above the silver ceiling (0.603) and above the current best (0.617) | fine-tuning only: about 10 min per iteration | rules encode the same conventions as gold, so gains may partly reflect convention matching; report per rule |
| F | Vocabulary expansion done right: extend WordPiece (`vocab.txt` entries plus `##` pieces), single-word culinary terms, mean-subword init; compare with CookBERT-style add_tokens and random init | CookBERT did the risky version without ablation | CookBERT, FoodBERT, IndoBERTweet (mean init) | Week-5 list and `src/tokenization/expansion.py::mean_subword_init` exist; driver does not apply it | tokenization efficiency (25.7M tokens saved per Week 5), rare-ingredient NER | about 1 to 2 h per arm | small effect; low novelty, useful as ablation E |
| G | Procedural / state-change objective: predict the state an ingredient ends in after a step (chopped, melted, browned) using parsed ingredient states and step verbs | they have no procedural signal | NPN (2018), recipe order pretraining (2024), RecipeQA | `ingredients_parsed[].state`, `instruction_meta` (concept inventory) | state probes, flow-graph Sf tags, ordering | about 2 to 3 h per arm | weak labels; overlaps with B |
| H | Cross-cuisine coverage: add Indian (and other non-US) recipes to continued pretraining | they are US-centric too | data contribution, not a method | none; access via CoSyLab/Foodoscope not verified | OOD drop in Week 14 | data collection is the bottleneck; training about 1 to 3 h | license and access; small corpus |
| I | Multimodal (Recipe1M+ images) | different modality | crowded: Recipe1M+, H-T, VLPCook, TFood | none | image-recipe retrieval | very high (13M images, image encoder, storage); access terms not verified | out of scope for Weeks 11 to 14 |

### 5.2 Notes per option

- A: Fix the 8 issues first. Use whole-word or entity-span masking with
  span-level sampling; add the SOP loss; pass attention masks and use dynamic
  padding; use all three views and at least 32 to 64 contrastive pairs per step
  (short sequences, gradient caching, or a separate contrastive mini-batch with
  more pairs and smaller max length); restore warmup. Success: retrieval R@1 up
  clearly (not inside the bootstrap interval) and step-order probe accuracy up,
  without losing few-shot NER.
- B: Build it on the structured format you already have (list + instructions in
  one sequence, add a `[STEP]` marker per step). Two heads: step-to-ingredient
  multi-label prediction (from step representations to list-item
  representations), and a pointer head for masked mentions. Labels come from
  matching the recipe's ingredient names into each step, the same distant
  supervision as Week 6. Success: better zero/few-shot linking of food to action
  on the flow-graph corpus edges, and better few-shot INGREDIENT recall on gold.
- C: Pairs naturally with B (the swaps happen in the steps). Discriminator-only
  training avoids ELECTRA's generator cost. Success: process-ingredient
  compatibility probe and the "Bake ice cream at 400 F" style stress tests from
  the Week-14 plan.
- D: Wait for the Week 11 to 12 KG; then the same triples that populate the KG
  feed the auxiliary loss. Success: substitution agreement with the KG
  (Week 12 framing), category and dietary probes.
- E: This is the plan's stated Week-13 contribution and the only option that
  directly addresses the label ceiling in 4.1. Success: gold F1 rises across
  loop iterations, PROCESS recall on `add`/`cook`/`pour`/`heat` goes up, with
  paired bootstrap intervals.

### 5.3 Top-3 recommendation (J)

1. B + C as one "recipe-grounded pretraining" objective, continued from
   FoodoBERT-v1 with a matched MLM-only control. It is the most clearly
   different from CookBERT and RecipeBERT, I found no direct prior art for it as
   a pretraining loss, it uses data you already have, it is cheap (a few GPU
   hours per arm), and it connects naturally to the ontology/KG story
   (IngredientSpecification, hasStep, usesProcess).
2. A, repaired, as the ablation backbone. It is mostly built and matches the
   plan's Week-14 ablations B, C and D; frame it as a careful ablation of known
   objectives in the recipe domain, not as new objectives.
3. E, the neuro-symbolic label-repair loop. It is the only way to move NER past
   the silver ceiling, it is fine-tuning only, and it is what the plan already
   names as the contribution.

None of these will show up on the current Week-10 benchmark; section 4.5 comes
first.

---

## 6. Recommended plan for the remaining weeks (J)

What remains in the plan (V, plan PDFs): Week 10's retrieval, substitution,
probe suite and significance tests; Week 11 ontology (NeOn or SAMOD, axioms,
IngredientSpecification, state-transition DAG, SHACL, FoodOn/schema.org/USDA
alignment); Week 12 KG triples, USDA linking, provenance and confidence, PyKEEN
link prediction framed as substitution; Week 13 forward pipeline and the
neuro-symbolic loop ("the contribution"); Week 14 ablations A to I, significance
tests, Foodoscope OOD, per-cuisine bias audit, GLUE forgetting, CKA. The Week-10
gate asks FoodoBERT to beat BERT-base on NER or retrieval with non-overlapping
confidence intervals; the risk register says to diagnose and shift emphasis to
the ontology/KG if that fails.

Order:

1. Now (about 1 week, mostly CPU plus about 10 GPU h): evaluation overhaul from
   4.5. Save predictions; paired bootstrap; gold k-fold learning curves; flow-graph
   NER; retrieval and step-order probes; human spot-check of 100 gold sentences
   plus the 115 STATE spans. Fix the "Strobelt" label and the README references.
   This alone may already give a claim (for example FoodoBERT-v1 vs BERT in
   few-shot NER or retrieval), and it will show honestly where CookBERT ties.
2. Week 11 (GPU, in parallel with the ontology): fix the Week-9 issues, then run
   continued-pretraining arms from FoodoBERT-v1 at matched steps: MLM-only
   control, A (span masking + contrastive + SOP), and B + C (grounded). About 3 to
   4 arms of 2 to 5 h each.
3. Week 12: once the KG exists, add D as an extra arm if time allows; otherwise
   use the KG for evaluation (substitution, category probes).
4. Week 13: the label-repair loop (E) on the best encoder; measure gold F1 per
   iteration.
5. Week 14: ablations and significance on the new benchmark, Foodoscope OOD if
   data access comes through, model card.

Thesis claims that would be defensible, with the evidence each needs:

- Analysis claim (available after step 1): existing culinary BERTs (CookBERT,
  RecipeBERT, FoodoBERT-v1) do not beat stock BERT when NER is trained on weak
  labels, because fine-tuning reproduces the labeler (4.1); under label-efficient
  and decontaminated evaluation, the ranking is X. Evidence: learning curves with
  paired bootstrap intervals, flow-graph results.
- Method claim (after step 2): recipe-grounded continued pretraining improves
  label-efficient culinary NER and cross-section retrieval over plain-MLM culinary
  encoders at matched compute. Evidence that would count: a gain outside the
  paired-bootstrap 95% interval at two or more of the four gold budgets and on
  retrieval R@1, consistent over at least 3 seeds, holding on the flow-graph set,
  and absent from the MLM-only control.
- System claim (after step 4): ontology-guided label repair raises gold NER F1
  above the weak-label ceiling (0.603 labeler, 0.617 best model), with per-rule
  attribution.

---

## Appendix A. Not verified in this session

- Exact RecipeDB-to-RecipeNLG overlap (needs RecipeDB data); RecipeDB URL fields.
- Foodoscope API terms, prices, quotas, and its organisational status.
- FlavorDB license; licenses of the CookBERT evaluation datasets, the RecipeDB
  companion NER data and the flow-graph corpus.
- Whether papers matching the README's RecipeBERT and CookBERT citations exist.
- RecipeBERT's sequence length, masking scheme, GPU type and count, and author.
- Exact CookBERT exposure of the 2,000 MLM eval docs (partition-level 95% only).
- Class count and setup of the RecipeDB cuisine-classification result (73.30%).
- WKLM, ALBERT's sentence-order objective, SapBERT and general constraint-driven
  learning were not searched in this session.
- All GPU-hour figures marked "estimate" are extrapolations from the Week-8,
  Week-9 and Week-10 measurements, not measurements.

## Appendix B. How the computed (C) numbers were produced

Throwaway Python scripts in `/tmp` (removed afterwards), reading only JSON, text,
CSV and protobuf files:

- Contamination: `data/processed/splits.csv` ids and partitions; CookBERT
  pretraining rows = ids >= 111,557; gold recipe ids from
  `annotations/culinary_ner/gold/gold_test_v1.jsonl`.
- Source domains: the `link` column of `dataset/full_dataset.csv` (27 domains).
- Vocabulary: the two `added_tokens.json` files and the local tokenizers
  (bert-base-uncased cache, CookBERT checkpoint, FoodoBERT-v1 tokenizer).
- Format analysis: the same 2,000 val lines as `mlm_eval.sample_val_doc_ids`
  (seed 42), tokenized with the three tokenizers.
- Cuisine statistics: per-seed metrics in `reports/week10_model_comparison.json`.
- Salience statistics: `reports/week9_entity_salience_table.json`.
- RecipeBERT training details: protobuf parse of the five TensorBoard event files
  in the model repo's `runs/` folder.
- CookBERT schedule and resume artifact: `trainer_state.json` log history.
