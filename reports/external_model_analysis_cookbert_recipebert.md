# CookBERT and RecipeBERT, in depth, and how FoodoBERT can beat them

Read-only investigation. Nothing in the repo was changed except this file. No model
was trained or fine-tuned. The only compute was inference (section 5), about 35
minutes on the Mac (MPS). No third-party pickle was opened: the Mereddy zip holds
no pickles, CookBERT's `pytorch_model.bin` was loaded only through
`transformers.from_pretrained`, and no `training_args.bin` was read. Third-party
notebooks were read as JSON text and never run.

Evidence labels: (V) verified in a named file, log, paper or web page; (C) computed
by me, method in Appendix B; (J) my judgment. "Not published" means the authors
never released it; "not verified" means I could not confirm it.

This report builds on `reports/novelty_research.md` (cited as "NR section X") and
does not repeat what that report verified.

---

## Plain-language summary

- There are two different models called "RecipeBERT". The paper you found is by
  Divya Mereddy and Jeevan Beedareddy. The model you tested in Week 10 is
  `alexdseo/RecipeBERT` on Hugging Face, by Alex DongHyeon Seo. They have different
  authors, data, training method and purpose. A 2026 paper uses the name a third time.
- The Mereddy paper was published at the IEEE/WIC WI-IAT 2024 conference
  (pages 796 to 803). An earlier copy is on Zenodo.
- Mereddy's RecipeBERT did not learn recipes from scratch. It takes a ready-made
  2019 sentence model (SBERT) and teaches it with about 4,000 recipe pairs that
  ChatGPT scored from 0 to 1.
- Their test is not a fair test. In the released run, 99.6% of the test pairs were
  also in the training data. Simply copying the training score for each pair beats
  every model in their Table I.
- All their test recipes come from the first 52 rows of RecipeNLG. FoodoBERT saw 39
  of those 48 recipes during pretraining. CookBERT saw none of them.
- `alexdseo/RecipeBERT` was made for a nutrition paper about restaurant menus
  (MINT, USC). It was only a side baseline there, and a simple FastText model beat it.
- CookBERT's own tests can be copied exactly: the folds, settings and even
  CookBERT's per-fold predictions are public. So CookBERT's published numbers can be
  a direct target, with fair paired tests.
- A test with no training (find a recipe's steps from its title among 2,000 test
  recipes): FoodoBERT-v1 was the best of the four BERT models. It put the right recipe
  first 7.0% of the time, against 3.2% for RecipeBERT, 1.5% for CookBERT and 0.4% for
  plain BERT. A general sentence model (all-mpnet) managed 29.8%.
- On the Mereddy recipe pairs, with no training, FoodoBERT-v1 ranked worst of the four
  BERT models (Spearman 0.38), and the old SBERT ranked best (0.64). Models trained only
  to fill in hidden words judge whole-recipe similarity poorly. Contrastive training is
  the fix.
- A hidden detail in FoodoBERT-v1's training: the Transformers 5.x masking tool
  turned every chosen word into [MASK]. The usual 10% random words and 10% unchanged
  words were switched off. Every recipe was also padded to 512 tokens, about three
  times more compute than needed.
- The current NER test cannot show a winner: all models copy the same automatic
  labels. Big, provable gaps are possible on retrieval, recipe similarity,
  human-labelled NER with few training examples, and step-order tests.
- The best training idea for a large gain: contrastive training that pulls a
  recipe's title, ingredient list and steps together. CookBERT and RecipeBERT never
  did this.
- The best idea for novelty: teach the model which ingredient is used in which step,
  and to spot a swapped ingredient. No published recipe model does this as pretraining
  (as far as I found).
- Better NER fine-tuning (self-training, label repair, CRF, learning-rate search)
  raises every model's score. Use it, but apply it to all four models, or it is not a
  fair comparison.
- Most steps cost one to three GPU hours each on the shared GPU. The evaluation
  fixes come first, because without them no gain can be proved.

## What is new compared with novelty_research.md

- The Mereddy and Beedareddy RecipeBERT paper is found, published (WI-IAT 2024),
  and its released code, data and Hugging Face weights are audited (section 1).
  NR did not cover it.
- I reproduced their Table II exactly and their pretrained-SBERT and TF-IDF rows
  closely from the released outputs, and found that their test set leaks into
  training (section 1.4).
- `alexdseo` is identified: Alex DongHyeon Seo, USC Information Sciences Institute.
  RecipeBERT is described in his MINT preprint (section 3.1). NR section 1.3 said
  author and paper were not published; that is now corrected.
- New fact about FoodoBERT-v1: whole-word masking in Transformers 5.x forces 100%
  [MASK] replacement (section 3.6). NR section 5.0 listed the missing 80/10/10 split
  only for the Week-9 collator.
- CookBERT's evaluation protocol is fully reproducible, and its per-fold predictions
  for CookBERT, BERT and FoodBERT are public (section 3.2).
- New human-labelled benchmarks with licences: ReciFineGold (500 recipes,
  CC BY-NC 4.0, 2026), TASTEset (MIT), NYT ingredient tagger data (Apache-2.0)
  (section 3.3).
- Measured zero-shot probes for all four models plus two sentence-encoder references
  (section 5).
- The README citations for "RecipeBERT" and "CookBERT" could not be found anywhere
  (section 3.5).

---

## 1. Dossier: the Mereddy and Beedareddy "RecipeBERT"

### 1.1 Citation and versions

(V) Published version: D. Mereddy and J. S. R. Beedareddy, "Enabling Next-Generation
Smart Homes Through Bert Personalized Food Recommendations - RecipeBERT", 2024
IEEE/WIC International Conference on Web Intelligence and Intelligent Agent
Technology (WI-IAT), Bangkok, 9 to 12 Dec 2024, pp. 796 to 803,
doi:[10.1109/WI-IAT62293.2024.00130](https://doi.org/10.1109/WI-IAT62293.2024.00130),
IEEE Xplore document 10973364 ([Crossref record](https://api.crossref.org/works/10.1109/WI-IAT62293.2024.00130),
[Semantic Scholar/DBLP id conf/webi/MereddyB24](https://www.semanticscholar.org/paper/e1a7db507e215b37f867696a3709b841ae0d30a0)).
Crossref lists 33 references and affiliations "Vanderbilt University, computer
science" and "Houzz", Nashville, TN. Cited by 1 (Crossref, at the time of checking).

(V) Preprint: Zenodo concept record [10.5281/zenodo.7619035](https://doi.org/10.5281/zenodo.7619035),
9 versions. The first (8 Feb 2023) was titled "NLP-based food suggestions system,
smart homes"; versions from June and Nov 2023 were titled "Enabling next-generation
smart homes through AI-driven personalized food recommendations"; the RecipeBERT
title appears from 7 Nov 2023. Only the last version,
[10.5281/zenodo.14041762](https://zenodo.org/records/14041762) (5 Nov 2024), carries
a PDF (`IEEE_Conference_Template-6.pdf`, 8 pages, built 1 Nov 2024). Zenodo lists a
single creator, "MEREDDY DIVYA", University of Cincinnati, licence CC BY 3.0 US.
The paper's own front page says Vanderbilt.

Differences between your transcription and the Zenodo PDF (I could not read the
paywalled IEEE Xplore text; it has the same title, authors, page count and 33
references, so it is very likely the same text (J)):

- The second author is printed as "Jeevan Beedareddy" in the PDF; "Jeevan Sai Reddy
  Beedareddy" is the IEEE/Crossref form. (V)
- Everything else in your transcription matches the PDF, including all of Table I,
  Table II, the conflicting text numbers (0.7431190 twice, 18% and 13%, "epoch 50",
  conclusion 0.743 and 0.759), the 0.00-to-0.10 scale, 12.5k records and n = 3. (V)
- Small additions in the PDF: the introduction says two transformer families were
  tested ("BERT and RoBERTa"), section III.B says "Sentence BERT and Sentence
  distilled RoBERTa", and the abstract says three. The partial fine-tuning section
  describes two scenarios (last two layers; one added layer) while Table I has three
  partial rows. (V)

### 1.2 Dossier table

Sources: the paper (Zenodo PDF), the GitHub repo
[DivyaMereddy007/SLiM-Smart_Living_with_Intelligent_Modeling](https://github.com/DivyaMereddy007/SLiM-Smart_Living_with_Intelligent_Modeling)
(`RecipeBert/`), the zip `RECIPE BERT - Code and Data-For Reproducability.zip`, and
the author's Hugging Face models.

| Field | Mereddy and Beedareddy RecipeBERT |
|---|---|
| Authors, venue | (V) Divya Mereddy (Vanderbilt CS; OELE Lab acknowledged; Zenodo says University of Cincinnati) and Jeevan Sai Reddy Beedareddy (Houzz). WI-IAT 2024, peer-reviewed conference. |
| Task | (V) Item-to-item recipe similarity for content-based recommendation: embed each recipe, cosine similarity, n x n matrix, top-k (Algorithm 1). |
| Base checkpoints | (V) "SBERT" = `sentence-transformers/bert-base-nli-mean-tokens` (zip notebook cells 35 to 72; `main_base_code.py`). Its own model card marks it deprecated for low-quality embeddings. "Sentence distilled RoBERTa" = `distilbert/distilroberta-base`, a plain MLM model loaded through `SentenceTransformer`, which logs that no sentence-transformers model was found and adds mean pooling (zip notebook cells 74 and 194). "Sentence distilled BERT" = `sentence-transformers/distilbert-base-nli-mean-tokens` (base model named on the author's HF model cards; not in the released notebook). |
| Text embedded | (V) `title + ' ' + ingredients + ' ' + directions`, where `ingredients` and `directions` are the raw RecipeNLG CSV strings, i.e. JSON lists with brackets and quotes (zip notebook cells 14 and 171). For the SBERT and DistilBERT models the sequence is cut at 128 word-pieces (`max_seq_length: 128` on the HF cards; card statistics: mean 118.8 tokens, max 128), so in practice the model sees the title, the ingredient list and the start of the directions (J). |
| Pretrained-SBERT baseline vectors | (V) Read from a precomputed pickle `fulldataset_sentence_vecs_v1.pkl` (2,231,142 x 768) that is not released. `main_base_code.py` builds such vectors from `ingredients + title + directions + source + NER`; whether the released baseline used that text: not verified. |
| Objective | (V) Supervised regression of cosine similarity on (recipe1, recipe2, score) with `losses.CosineSimilarityLoss` (MSE between cosine and label). No domain pretraining, no MLM. |
| Fine-tuning variants | (V) Full fine-tuning in stages of 5 + 5 + 10 + 20 = 40 epochs, batch 16 (the paper says 32), warm-up re-created at each stage; partial: last 2 layers ("v1") or last 1 layer plus pooler ("v2") unfrozen, 20 epochs, batch 32 (the paper says 25 epochs); frozen SBERT plus Linear-ReLU-LayerNorm-Dropout, 30 + 20 + 50 = 100 epochs, batch 32; distilroberta 5 + 5 + 10 + 30 = 50 epochs, batch 16. No validation set, no early stopping. No Optuna code in the release. |
| Pair data released | (V) Four CSVs `CreateData_ChainOfThoughts_v3..v6` (columns Recipe1 title, Recipe2 title, Similarity). See 1.3 for sizes. |
| Label source and scale | (V) All four files are named "ChainOfThoughts", i.e. ChatGPT chain-of-thought labels; nothing in the release marks which labels, if any, are human. Scale 0 to 1 (not 0 to 0.10). No file with two annotators' scores, so the 0.91 inter-annotator and 0.85 ChatGPT-vs-manual correlations cannot be checked. |
| Recipe identity | (V) Titles only, no ids. Joined to RecipeNLG by exact title; for each title the first (lowest-index) RecipeNLG row is used (pandas left merge then `drop_duplicates`, cells 23 to 27 and 172). |
| Folds | (V) Not ordinary 3-fold CV: v3 is always in training, and v4, v5, v6 take turns as the test file (notebook cell 0). |
| Metrics | (V) R script `BERT_Corr_NDCG_Calculations.R`: for every Recipe1 with at least 5 distinct Recipe2, rank Recipe2 by gold and by model (ties = min), compute Spearman, Kendall (tau-b) and Goodman-Kruskal gamma (DescTools) per Recipe1, then take the median over Recipe1. Self-pairs (same recipe twice, label 1.0) are included. NDCG@k is computed but not reported in the paper. |
| Released weights | (V) Not in the GitHub repo or the paper, but on the HF Hub under user DivyaMereddy007: `RecipeBert1` (Feb 2024), `RecipeBert_v3`, `RecipeBert_v4`, `RecipeBert_v5` (Mar 2024; all fine-tuned from `bert-base-nli-mean-tokens`, 4 to 10 epochs, batch 16; the v5 card links Zenodo record 11098598), and three `...DistilledBert` models (Jun 2024; base `distilbert-base-nli-mean-tokens`, 1,746 training pairs, 50 epochs, lr 5e-5; the card cites the WI-IAT paper). No licence tags. ([HF author listing](https://huggingface.co/api/models?author=DivyaMereddy007)) |
| Indian-food notebook | (V) `RecipeRLG_Model_validation_Indianfood.ipynb` selects RecipeNLG titles matching `paneer|masala|curry|pulusu|charu|Pizza|pasta` (63,655 rows), keeps the first 500, cross-joins them into 250,000 candidate pairs for manual labelling, and computes pretrained-SBERT cosines. It contains no labels and no results. Only 3 titles in the released pair files match that pattern (C), so this subset was not used in the released data (J). |
| Compute | (V) Google Colab; 11.5 h per run, 34.5 h over three runs (`Read ME.docx`, `Energy Cost.xlsx`). The docx says TPU; the code uses CUDA. |
| Licence | (V) GitHub repo: none. Zenodo preprint: CC BY 3.0 US. HF models: none stated. |
| Author-stated limitation | (V) Not tested on real user data. |

### 1.3 What the released pair data contains

(C) From the four CSVs (Appendix B.1):

| File | Rows | Distinct ordered pairs | Recipe1 titles | Titles | Self-pairs | Label mean | Role in run 1 / 2 / 3 |
|---|---:|---:|---:|---:|---:|---:|---|
| v3 (2-decimal) | 2,646 | 2,646 | 2,240 | 4,149 | 0 | 0.283 | train / train / train |
| v4 | 2,238 | 2,238 | 52 | 110 | 45 | 0.197 | train / train / test |
| v5 | 2,237 | 2,237 | 50 | 108 | 46 | 0.212 | train / test / train |
| v6 | 2,238 | 2,238 | 52 | 63 | 47 | 0.192 | test / train / train |

- 9,359 rows in total, 73 with empty labels, 4,253 distinct unordered pairs over 4,214
  titles. The paper's "12.5k records" is not in the release. (C)
- v3 is a sparse sample (median one partner per Recipe1), so it cannot be ranked per
  query. v4, v5 and v6 are dense grids over the same roughly 50 x 48 recipes. (C)
- v4, v5 and v6 are three labelings of the same grid, not three folds: v6 shares 2,033
  ordered pairs with v4 and 1,951 with v5. On shared pairs the labels agree with
  Pearson 0.87 to 0.90 and pooled Spearman 0.74 to 0.76; between 782 and 951 labels
  are identical. (C)
- In run 1 (test v6), 1,848 of the 1,855 evaluated test pairs (99.6%) are also in the
  training data, 1,845 in the same order. In runs 2 and 3 it is the same kind:
  1,195 of 1,342 (89%) and 1,216 of 1,351 (90%) unordered test pairs of v5 and v4 are
  also in the other files. (C)
- Title mapping: 3,736 of 4,214 titles match a RecipeNLG title exactly; 2,720 of them
  are ambiguous (median 8 RecipeNLG rows per title), and the code takes the first row.
  3,724 of the 3,736 first-match rows have id < 100,000, matching the TF-IDF notebook
  that used only the first 100,000 recipes; all but one are "Gathered". (C)
- The evaluation grid (v4 to v6) maps to 48 recipes, all with RecipeNLG id <= 51,
  i.e. the first 52 rows of the CSV (cookbooks.com). 27 of these 48 titles are
  ambiguous in RecipeNLG. (C)
- In the released run-1 output CSV the columns `Recipe1_sentences` and
  `Recipe2_sentences` are swapped relative to the titles (a merge-order slip). This is
  harmless for cosine similarity but confusing for reuse. (C)

### 1.4 Reproducing their tables from the released outputs

The zip holds the model outputs for run 1 only
(`jeevan_cv_run1_all_models_combined_validation_data_output_v2.csv`, 1,855 test
pairs, 43 query recipes). Scoring its columns with the R script's procedure (C):

| Model column (run 1) | gamma | tau | rho | Paper Table I (gamma / tau / rho) |
|---|---:|---:|---:|---|
| TF-IDF (on the NER column) | 0.527 | 0.341 | 0.398 | 0.447 / 0.326 / 0.389 |
| Pretrained SBERT (bert-base-nli-mean-tokens) | 0.618 | 0.499 | 0.628 | 0.605 / 0.502 / 0.645 |
| Full FT SBERT, 40 epochs | 0.805 | 0.650 | 0.775 | 0.759 / 0.624 / 0.749 |
| Last 2 layers ("Few_Layers v1") | 0.744 | 0.578 | 0.694 | two-layer row 0.682 / 0.552 / 0.681 |
| Last 1 layer ("Few_Layers v2") | 0.720 | 0.560 | 0.712 | one-layer row 0.707 / 0.589 / 0.709 |
| Added layer, 100 epochs | 0.726 | 0.561 | 0.676 | 0.692 / 0.559 / 0.680 |
| distilroberta-base, no fine-tuning | 0.100 | 0.088 | 0.108 | text: 0.111 / 0.094 / 0.121 |
| distilroberta-base, 50 epochs | 0.796 | 0.648 | 0.783 | 0.751 / 0.621 / 0.746 |
| Column `RecipeBert_finetuning_v3` (origin not in the code) | 0.753 | 0.583 | 0.730 | (perhaps the distilled-BERT row, 0.753 / 0.622 / 0.737; not verified) |
| **Lookup: copy the training label of the same pair** | **0.933** | **0.734** | **0.835** | not in the paper |

- Table II is reproduced exactly: per-recipe gamma for Fresh Strawberry Pie
  0.343 / 0.632 / 0.991, Quick Barbecue Wings 0.579 / 0.762 / 0.879, Vegetable-Burger
  Soup 0.578 / 0.876 / 0.889 (TF-IDF / pretrained SBERT / FT SBERT 40 epochs). These
  are single recipes from run 1, not medians as the text says. (C)
- The pretrained rows (TF-IDF, SBERT, distilroberta) are close to Table I. The
  fine-tuned rows are 3 to 5 points higher in run 1 than in Table I, which fits Table I
  being an average over the three runs (not verified: runs 2 and 3 outputs are not
  released). (C, J)
- A model that just returns the ChatGPT label the same pair had in training scores
  rho 0.835 and gamma 0.933, above every fine-tuned model in Table I. The fine-tuned
  scores therefore measure how well the model memorised labels of the same pairs,
  not how well it ranks new recipes. (C, J)
- Test-retest of the labels: one label version predicting another on the same pairs
  gives median per-query rho 0.80 to 0.85 and gamma 0.94 to 0.95 (C). This is a rough
  ceiling for any model scored against one ChatGPT labeling.

### 1.5 Internal inconsistencies

1. Model count: two families in the introduction ("BERT and RoBERTa"), three in the
   abstract and Table I. (V)
2. Full FT SBERT: the text gives Spearman and gamma both as 0.7431190; Table I gives
   0.749 and 0.759; the conclusion gives Spearman 0.743 and gamma 0.759. (V)
3. "18% gamma and 13% Spearman improvement" equals (0.7431 - 0.6054) / 0.7431 = 18.5%
   and (0.7431 - 0.6448) / 0.7431 = 13.2%: it uses the duplicated 0.7431 and divides
   by the new value instead of the baseline. With Table I and the usual definition the
   gains are +25.5% (gamma) and +16.1% (rho), or +0.154 and +0.104 absolute. (C)
4. Best epoch: "epoch 50" in the text; Table I says 40 for SBERT (50 is the distilled
   models). (V)
5. Partial fine-tuning: two scenarios in the text, three rows in Table I; 25 epochs in
   the paper, 20 in the code and the energy sheet. (V)
6. "Under performed by 5% and 2%" matches no pair of Table I rows (gamma gaps 5.2,
   7.7 and 6.7 points; rho gaps 4.0, 6.8 and 6.9). (C)
7. Batch size: 32 in the paper, 16 in the code for full fine-tuning. (V)
8. Label scale "0.00 to 0.10" vs 0 to 1 in the data; ChatGPT "two-decimal precision"
   vs "gold standard ... 1 decimal point"; the files mix 0, 1 and 2 decimals. (V, C)
9. Data size: "12.5k" and "12K records" vs 9,359 released rows; run 1 trains on 4,185
   pairs and tests on 1,855. (V, C)
10. The paper says the distilled models were "not pre-trained on contrastive losses",
    but `distilbert-base-nli-mean-tokens` is NLI-trained like SBERT, while the
    "sentence distilled RoBERTa" is a plain MLM model; that is why its zero-shot rho is
    0.12. (V)
11. The paper claims to beat "recent state-of-the-art content based similarity
    models" [20], [15] (LLM-Rec, TagGPT), which are never evaluated. (V)
12. Table II is described as medians over all recipes but holds three single-recipe
    values (1.4). (C)
13. Pearson is rejected as a metric, yet the agreement numbers (0.91, 0.85) are not
    labelled and the analysis notebook computes Pearson for label comparisons (J).
14. "As the amount of data increased, performance increased": no data-size experiment
    is in the release. (V)

### 1.6 Methodological weaknesses

- LLM labels used as gold, with no released human labels; ChatGPT test-retest on the
  same pairs is only about 0.80 to 0.85 per-query rho (C).
- Test pairs are inside the training set (99.6% in run 1), and the three "folds" are
  re-labelings of one grid. Nothing measures generalisation to unseen recipes. (C)
- Tiny and narrow evaluation: 43 query recipes and 48 candidates, all from the first
  52 rows of RecipeNLG (one site, cookbooks.com, US home cooking). (C)
- Self-pairs are included in every per-query correlation, which inflates all scores.
  Removing them lowers the run-1 rho by about 0.02 to 0.06 per model (C).
- No validation set; epoch counts were picked from test results (J, from the code's
  structure of training and scoring each epoch stage on the test file).
- Medians over 43 queries with no confidence intervals or significance tests.
- 128-token truncation means "procedure similarity" is mostly not seen by the SBERT
  models (J).
- Weak baselines: a deprecated 2019 SBERT, a plain distilroberta, and TF-IDF on
  ingredient names. No modern sentence encoder (for example all-mpnet-base-v2, E5,
  GTE) and no domain encoder (FoodBERT, CookBERT, alexdseo RecipeBERT). No domain-
  adaptive pretraining baseline at all.
- Title-only identity with 56% ambiguous titles in the grid; we do not know what text
  ChatGPT saw when it scored a pair.
- Only run 1's outputs are released, so Table I cannot be reproduced in full.

### 1.7 Exposure of the Mereddy recipes to FoodoBERT and CookBERT (task A.5)

(C) Using the first-match RecipeNLG row per title, `data/processed/splits.csv`, and
the CookBERT rule of NR section 4.4 (CookBERT trained on rows with id >= 111,557):

| Set | Mapped recipes | FoodoBERT train / val / test | In CookBERT's MLM text | Recipes1M-sourced |
|---|---:|---|---:|---:|
| All released pairs (v3 to v6) | 3,736 | 3,005 / 382 / 349 | 11 (0.3%) | 1 |
| Evaluation grid (v4 to v6) and run-1 test | 48 | 39 / 4 / 5 | 0 | 0 |

- On this benchmark the exposure is reversed compared with Week 10: FoodoBERT saw 39
  of the 48 test recipes as unlabelled pretraining text; CookBERT saw none (they fall
  in its first-5% validation lines); `alexdseo/RecipeBERT` almost certainly saw none
  (only Recipes1M-sourced rows could be in its data). (C, J)
- Any FoodoBERT win on this grid must be reported with that caveat, or the grid must
  be restricted to FoodoBERT test-partition recipes (only 5), or a new grid built from
  test-partition recipes (section 6, E4). (J)

---

## 2. Which RecipeBERT is which, and what to cite

| | `alexdseo/RecipeBERT` (Week 10 baseline) | Mereddy and Beedareddy RecipeBERT | ReciFine "RecipeBERT-KA" |
|---|---|---|---|
| Authors | (V) DongHyeon (Alex) Seo, USC ISI, with A. Horn, A. Abeliuk, K. Burghardt | (V) D. Mereddy, J. S. R. Beedareddy | (V) HF user `nuhuibrahim`, code at `nuhu-ibrahim/ReciFine`; full author list not verified |
| Where described | (V) MINT preprint, medRxiv 2023.12.08.23299691 ([PMC10723558](https://pmc.ncbi.nlm.nih.gov/articles/PMC10723558/)), plus the HF card | (V) WI-IAT 2024 paper | (V) EACL 2026 long paper "Knowledge Augmentation Enhances Token Classification for Recipe Understanding" (title seen in a search result; page not fetched) |
| Base model | (V) bert-base-uncased | (V) bert-base-nli-mean-tokens (SBERT), distilbert-base-nli-mean-tokens, distilroberta-base | BERT and RoBERTa (V, HF dataset card) |
| Data | (V) Recipe1M+ (1,029,720 records), 90/10 | (V) about 4,000 to 9,000 ChatGPT-scored RecipeNLG pairs | (V) ReciFineGold, 500 recipes, human span labels |
| Objective | (V) MLM | (V) supervised cosine-similarity regression | (V) token classification with knowledge prompts |
| Dates | (V) HF repo created 17 Nov 2023 | (V) Zenodo Feb 2023 to Nov 2024; GitHub 5 Nov 2023; HF Feb to Jun 2024; paper Dec 2024 | (V) datasets Jan 2026 |
| Artefacts | (V) fill-mask model, TensorBoard logs | (V) sentence-transformers models, pair CSVs | (V) models, datasets |
| Cross-references | (V) none to Mereddy | (V) none to alexdseo | none checked |

- No cross-reference in either direction: the alexdseo card and the MINT repository
  never mention Mereddy, and none of the Mereddy files mention alexdseo or Recipe1M
  (C, text search of all downloaded files).
- The alexdseo identity is settled (section 3.1).
- Week 10 used `alexdseo/RecipeBERT`: `src/evaluation/model_registry.py` sets
  `RECIPEBERT_HUB_ID = "alexdseo/RecipeBERT"` and labels it "RecipeBERT (alexdseo,
  Recipe1M+)". (V)

What to call and cite in the thesis (J):

- "RecipeBERT (Seo et al., 2023)": cite Seo, Horn, Abeliuk and Burghardt, "What's On the
  Menu? Towards Predicting Nutritional Quality of Food Environments", medRxiv
  2023.12.08.23299691, and the HF model `alexdseo/RecipeBERT`. Describe it as "BERT-base
  continued with MLM on Recipe1M+".
- "SBERT-RecipeBERT (Mereddy and Beedareddy, 2024)": cite the WI-IAT paper. Describe it
  as "SBERT fine-tuned on ChatGPT-scored recipe pairs"; it is a sentence-similarity
  model, not a domain-pretrained encoder, so it belongs in the retrieval/similarity
  comparison, not in the NER comparison.
- Always add the first author's name next to "RecipeBERT" in tables and figures, and
  footnote the naming collision (including ReciFine's RecipeBERT-KA).

---

## 3. Additions on CookBERT and alexdseo/RecipeBERT

### 3.1 alexdseo/RecipeBERT: author and paper found

- (V) GitHub user `alexdseo` is "Alex DongHyeon Seo", Statistics, University of
  Southern California ([GitHub API](https://api.github.com/users/alexdseo)); the MINT
  repository gives a contact address at isi.edu, and an OpenReview paper lists
  DongHyeon Seo at USC's Information Sciences Institute.
- (V) The MINT preprint (Seo, Horn, Abeliuk, Burghardt; medRxiv, posted 10 Dec 2023)
  says the authors also fine-tuned BERT's masked language model on Recipe1M+
  ("RecipeBERT") to compare with their FastText model, used mean pooling for 768-d
  embeddings, and point to the shared repository. In their ablation table the
  RecipeBERT variants score below the FastText-based MINT, and the authors conclude
  that BERT and RecipeBERT perform worse than FastText for this task
  ([PMC10723558](https://pmc.ncbi.nlm.nih.gov/articles/PMC10723558/)).
- (V) The MINT code (`data/embeddings.py`, [alexdseo/mint](https://github.com/alexdseo/mint),
  Apache-2.0) loads `alexdseo/bert-base-uncased-finetuned-recipe1m-ALL`. The HF API
  resolves that old id to the same repository as `alexdseo/RecipeBERT` (same internal
  id `655730f966423b57b2f5995b`), and the card's model-index name is
  `bert-base-uncased-finetuned-recipe1m-ALL`. So the Week-10 model is the MINT model.
- (V) The same file builds the Recipe1M+ text as `title + ' ' + ingredients + recipe`,
  where ingredient texts and instruction texts are concatenated with no separator at
  all. That is the FastText corpus; RecipeBERT's card describes the same order ("food
  name, followed by its ingredients and recipes"), so the MLM text was very likely
  the same (J). Sequence length, masking rate and GPU: still not published.

### 3.2 CookBERT's benchmark suite: data, licences, splits, and whether FoodoBERT can run it exactly

(V, from the [CookBERT repository tree](https://github.com/paschistrobel/CookBERT) and
its notebooks and scripts)

| Benchmark | Copy in CookBERT repo | Original source and licence | Exact CookBERT protocol | Released CookBERT outputs |
|---|---|---|---|---|
| FoodBase NER, 5 schemes (food-classification, FoodOn, Hansard-closest, Hansard-parent, SNOMED CT) from Stojanov et al. 2021 | `datasets/foodBase/foodbase_with_tags_for_5_tasks.json` (one recipe per line, pre-shuffled), per-scheme `train-*.txt`/`test-*.txt`, original BioC XML (curated and uncurated) | FoodBase: Popovski et al., *Database* 2019 ([PMC6827550](https://pmc.ncbi.nlm.nih.gov/articles/PMC6827550/)), 1,000 curated Allrecipes recipes, 12,844 annotations; the article does not state a separate data licence in the text I read. Tag sets: [ds4food/FoodNer](https://github.com/ds4food/FoodNer), no licence. | 10 folds = contiguous 10% slices of the JSON file (`train[k%:k+10%]` as test, rest as train; `run_ner.py` lines 312 to 318); 15 epochs, lr 2e-5, batch 16 x 2 accumulation, seed 42, seqeval | `predictions_fold_0..9.txt` and per-fold metrics for CookBERT, BERT-base-uncased and FoodBERT, all 5 schemes |
| Cookversational Search, information-need classification (level 1, 11 classes; no context and 1 previous turn) | `datasets/cookversational_search/*.csv` | Frummet et al. (Regensburg); licence not verified | `StratifiedKFold(n_splits=10, shuffle=True, random_state=42)`; 4 epochs, lr 2e-5, batch 16 x 2, seed 42 | per-fold predictions for all 3 models, both conditions |
| DoQA cooking (answer-span QA) | `datasets/doqa/doqa-cooking-{train,dev,test}.json`, `doqa_all.json` | Campos et al. 2020 ([arXiv 2005.01328](https://arxiv.org/abs/2005.01328)); licence not stated on the HF dataset card; Stack Exchange text is CC BY-SA, so CC BY-SA is likely (J) | 10 folds over `doqa_all.json`; 3 epochs, lr 5e-5, batch 16 | per-fold metrics for all 3 models |

- The CookBERT repository itself has no licence (NR section 1.1). Use the copies for
  research, cite the original datasets, and do not redistribute them in this repo (J).
- Yes, FoodoBERT can run CookBERT's exact protocol: the fold rules are deterministic
  and use files in the repo. The published thesis numbers (NR section 1.1 table)
  become a direct target, and because CookBERT's per-fold predictions are public, the
  comparison can be paired per recipe (NER) and per utterance (classification). (J)
- Run bert-base-uncased once under the same script to check that your environment
  reproduces CookBERT's BERT numbers (for example FoodBase food-classification
  93.29 F1); then reuse CookBERT's released CookBERT predictions rather than
  re-training CookBERT. (J)
- Contamination: FoodBase recipes are from Allrecipes, and allrecipes.com has 64,602
  recipes in RecipeNLG (NR section 3.2). Run a near-duplicate check of FoodBase
  against RecipeNLG before claiming a clean test (J; not computed here).

### 3.3 Other human-labelled food NER and recipe benchmarks

| Dataset | Size and labels | Licence | Contamination risk vs RecipeNLG | Use |
|---|---|---|---|---|
| ReciFineGold (EACL 2026) | (V) 500 recipes' instructions, span labels FOOD, TOOL, DURATION, QUANTITY, ACTION_BY_CHEF, ACTION_BY_FOOD, ACTION_BY_TOOL, FOOD_STATE, TOOL_STATE (flow-graph-style); a results table in the card source gives BERT 89.88 F1 and RoBERTa 89.14 F1 in the plain setting ([HF card](https://huggingface.co/datasets/nuhuibrahim/recifinegold)) | (V) CC BY-NC 4.0 | high (J): its silver sibling ReciFine is derived from RecipeNLG; source of the 500 gold recipes not verified | Closest match to this project's labels (FOOD to INGREDIENT, TOOL to UTENSIL, ACTION_BY_CHEF to PROCESS, FOOD_STATE to STATE). Best new instruction-NER target. |
| English Recipe Flow Graph corpus (Yamakata et al., LREC 2020) | (V, NR) 300 Allrecipes UK/Ireland recipes, NE tags and flow edges; BERT reference F1 90.13 | (V) no licence on [yamakata/recipe_dataset](https://github.com/yamakata/recipe_dataset) | low (NR: allrecipes.co.uk is not a RecipeNLG domain) | Decontaminated NER and food-action linking |
| TASTEset (Wróblewska et al. 2022) | (V) 700 recipes, more than 13,000 entities, 9 types (FOOD, QUANTITY, UNIT, PROCESS, PHYSICAL_QUALITY, COLOR, TASTE, PURPOSE, PART) ([arXiv 2204.07775](https://arxiv.org/abs/2204.07775)); TASTEset-2.0: 1,000 recipes | (V) MIT ([taisti/TASTEset-2.0](https://github.com/taisti/TASTEset-2.0)) | unknown, recipe sources not verified | Ingredient-line NER, few-shot |
| NYT ingredient phrase tagger | (V) labelled ingredient phrases from NYT Cooking ([nytimes/ingredient-phrase-tagger](https://github.com/nytimes/ingredient-phrase-tagger), archived); tag set name, quantity, unit, comment (J, from memory; size not verified) | (V) Apache-2.0 (`LICENSE.md`) | low (NYT Cooking is not a RecipeNLG domain, J) | Ingredient-line NER; near-saturated at full data, use few-shot |
| RecipeDB companion NER data (CoSyLab) | (V, NR) 6,611 train and 2,187 test ingredient phrases, 7 classes | (V) no licence on the GitHub repo | high: AllRecipes and Food.com | Ingredient-line NER |
| FoodBase (above) | 1,000 recipes | not stated | medium: Allrecipes | CookBERT head-to-head |

### 3.4 Encoders and benchmarks from 2023 on that change the novelty picture

- ReciFine (EACL 2026): knowledge-augmented token classification for recipes, with
  large gains from knowledge prompts (the card shows about 94 to 96 F1 vs about 89 to
  90 without). This means "inject culinary knowledge into a BERT for recipe NER" is
  now published as a fine-tuning method; FoodoBERT's knowledge story must differ (for
  example knowledge used in pretraining, or for label repair). (V for the numbers on
  the card; J for the implication)
- `moranmiz/recipe-sbert-model` (HF, 2025; "Cooking Up Creativity"): an SBERT
  fine-tuned for recipe similarity because plain SBERT grouped recipes by instructions
  and ignored ingredients. Another recipe-similarity baseline. (V, search snippet)
- Image-recipe retrieval keeps moving (for example SIMMER, an MLLM-embedding approach
  on Recipe1M, 2026, [arXiv 2604.15628](https://arxiv.org/abs/2604.15628)); these are
  multimodal and not direct competitors for a text encoder. (V, abstract)
- I found no 2023+ text-only recipe encoder trained with an ingredient-to-step
  grounding objective, and no text-only recipe retrieval benchmark with human
  relevance labels. Limited searching; "not found" is not proof. (J)

### 3.5 README citations

An earlier README version cited two papers for RecipeBERT and CookBERT. Exact-title web searches and a Crossref
bibliographic query returned nothing matching either title or author. (V for the
negative search results) Treat both as non-existent and replace them with the MINT
preprint, the WI-IAT paper and Strobel's thesis (J).

### 3.6 Re-checks and corrections to novelty_research.md

1. NR section 1.3 ("author, paper: not published") is now outdated: see 3.1.
2. NR section 1.4 lists FoodoBERT-v1 masking as "whole-word, 15%, dynamic". It should
   add "100% [MASK], no random or kept tokens". In Transformers 5.19.0
   (`transformers/data/data_collator.py`, `DataCollatorForLanguageModeling.__post_init__`)
   `whole_word_mask=True` warns that random replacement is not supported and sets
   `mask_replace_prob = 1` and `random_replace_prob = 0`. FoodoBERT-v1's
   `config.json` records Transformers 5.20.2 on the GPU server, and
   `src/training/data.py::make_mlm_collator` uses this collator with
   `whole_word_mask=True`. (V for 5.19.0; the 5.20.2 source was not read, so "same in
   5.20.2" is J.) In the original BERT ablation, 100%-[MASK] lost about 0.5 F1
   (fine-tuned) and 0.9 F1 (feature-based) on CoNLL-2003 NER compared with 80/10/10
   ([Devlin et al., Table 8](https://arxiv.org/abs/1810.04805); J for the exact
   figures, recalled, not re-fetched).
3. NR section 5.0 item 4 (no attention mask) applies to the Week-9 collator only. The
   Week-8 run did pass attention masks (the tokenizer output is kept); its cost was
   padding every document to 512 (`build_mlm_dataset`, `padding="max_length"`). (V)
4. NR Appendix A items closed here: README citations (3.5), RecipeBERT author (3.1),
   flow-graph and RecipeDB companion licences (none on GitHub), CookBERT dataset copies
   and splits (3.2). Still open: see Appendix A.
5. Prior art for NR option C: WKLM (Xiong et al., ICLR 2020) already trains a model to
   detect entities replaced with same-type alternatives, with gains of 2.7 F1 on
   entity-centric QA and 5.7 accuracy on FIGER typing
   ([arXiv 1912.09637](https://arxiv.org/abs/1912.09637)). "Replaced-ingredient
   detection" is therefore an adaptation of a known objective to recipes, not a new
   objective. (V)

---

## 4. Side by side

| | FoodoBERT-v1 | CookBERT | RecipeBERT (Seo, alexdseo) | SBERT-RecipeBERT (Mereddy) |
|---|---|---|---|---|
| Kind | DAPT encoder | DAPT encoder | DAPT encoder | supervised sentence-similarity model |
| Base | bert-base-uncased | bert-base-uncased | bert-base-uncased | bert-base-nli-mean-tokens (also distilled variants) |
| Text | RecipeNLG train, structured with 4 markers | RecipeNLG instructions, 95% of rows | Recipe1M+ title + ingredients + instructions, 90% | about 4k to 9k ChatGPT-scored RecipeNLG pairs (first 100k rows) |
| Objective | WWM MLM 15%, 100% [MASK] (3.6) | token MLM 15%, 80/10/10 (HF 4.16 collator) | MLM, details not published | CosineSimilarityLoss |
| Vocabulary | +4 special tokens | +1,229 words, random init | unchanged | unchanged |
| Max length | 512, padded to 512 | 256 | not published | 128 |
| Steps x batch | 111,430 x 32 | 198,711 x 32 | 39,858 x 64 to 128 | 40 to 50 epochs over about 4k pairs |
| Released | local weights | Google Drive weights, code, datasets, fold predictions | HF weights, TensorBoard logs | HF weights (not linked from the paper), code, pair CSVs |
| Evaluated on | silver-trained NER, weak cuisine, MLM (Week 10) | FoodBase, Cookversational, DoQA (10-fold) | MINT nutrient prediction (ablation) | 43-query ChatGPT similarity grid (leaky) |
| Saw FoodoBERT's test recipes | no | (C) 95.6% of the probe sample | (C) at most the 27.3% Recipes1M-sourced | (C) 349 of its 3,736 mapped recipes are FoodoBERT-test |

Sources: NR sections 1.1 to 1.4, sections 1 to 3 above, `models/foodobert_v1/training_metadata.json`.

---

## 5. Probe results (inference only)

All numbers in this section are (C); method and commands in Appendix B.4. Total
compute: 6 models x about 5 min on the Mac's MPS GPU (31 min).

### 5.1 Zero-shot cross-view retrieval on 2,000 test recipes

Setup: 2,000 recipes sampled from the TEST partition (`random.Random(42)` reservoir
sample; 8 of 221,931 test recipes skipped for an empty view). Views as plain text
(no FoodoBERT markers): title (cut at 64 tokens), ingredient names joined with ", "
(128), instruction steps joined with spaces (256). Mean pooling of the last layer over
the attention mask, cosine similarity, 2,000 candidates per query. Exposure of this
sample: FoodoBERT 0 (test partition), CookBERT 1,911 recipes (95.6%) seen as
instruction text, RecipeBERT at most 545 (27.3%, the Recipes1M-sourced ones).

| Model | title to instructions: R@1 / R@10 / MRR [95% CI] | ingredients to instructions | title to ingredients | Anisotropy (instructions) |
|---|---|---|---|---:|
| BERT-base-uncased | 0.4% / 3.1% / 0.016 [0.013, 0.019] | 3.2% / 9.5% / 0.055 [0.047, 0.063] | 2.7% / 9.0% / 0.051 [0.043, 0.059] | 0.877 |
| **FoodoBERT-v1** | **7.0% / 22.8% / 0.122** [0.111, 0.134] | **9.2% / 25.7% / 0.146** [0.135, 0.159] | **9.2% / 27.5% / 0.156** [0.143, 0.169] | 0.631 |
| CookBERT | 1.5% / 7.7% / 0.038 [0.032, 0.044] | 8.8% / 25.5% / 0.144 [0.131, 0.156] | 3.4% / 11.9% / 0.066 [0.057, 0.074] | 0.718 |
| RecipeBERT (Seo) | 3.2% / 12.4% / 0.064 [0.056, 0.072] | 6.9% / 21.6% / 0.119 [0.108, 0.130] | 6.4% / 20.8% / 0.114 [0.104, 0.125] | 0.788 |
| all-mpnet-base-v2 (reference) | 29.8% / 55.2% / 0.386 [0.367, 0.406] | 14.6% / 36.9% / 0.219 [0.204, 0.234] | 12.9% / 32.7% / 0.199 [0.185, 0.214] | 0.440 |
| bert-base-nli-mean-tokens (Mereddy's base) | 1.2% / 7.0% / 0.036 [0.030, 0.041] | 3.9% / 11.9% / 0.070 [0.062, 0.079] | 5.7% / 19.1% / 0.104 [0.093, 0.114] | 0.777 |

Anisotropy = mean cosine of 10,000 random non-matching pairs within the instruction
view (cross-view values are in Appendix B.4); lower is better spread.

Paired bootstrap of the MRR difference, FoodoBERT-v1 minus the other model (2,000
resamples of the 2,000 queries):

| Direction | vs BERT | vs CookBERT | vs RecipeBERT | vs all-mpnet |
|---|---|---|---|---|
| title to instructions | +0.106 [+0.095, +0.118] | +0.084 [+0.074, +0.095] | +0.058 [+0.048, +0.069] | -0.263 [-0.283, -0.245] |
| ingredients to instructions | +0.091 [+0.079, +0.103] | +0.003 [-0.007, +0.012] | +0.027 [+0.016, +0.037] | -0.073 [-0.088, -0.058] |
| title to ingredients | +0.105 [+0.094, +0.116] | +0.090 [+0.080, +0.101] | +0.042 [+0.032, +0.051] | -0.043 [-0.056, -0.029] |

A cheap unsupervised fix, subtracting each view's mean embedding before the cosine,
raises every MLM model a lot (MRR title to instructions / ingredients to instructions /
title to ingredients): FoodoBERT-v1 0.261 / 0.404 / 0.282, CookBERT 0.157 / 0.373 /
0.166, RecipeBERT 0.183 / 0.370 / 0.203, BERT 0.067 / 0.211 / 0.085, all-mpnet 0.413 /
0.525 / 0.276.

What this shows:

- FoodoBERT-v1 already beats CookBERT and RecipeBERT on retrieval that involves the
  title, with intervals far from zero. This is a real, measurable difference that the
  Week-10 tests could not show. (C)
- The likely reason is training format, not exposure: FoodoBERT saw title, ingredient
  list and instructions in one sequence; CookBERT saw instructions only, and its
  exposure to 95.6% of these recipes did not help it. On ingredients to instructions,
  where both saw ingredient words inside instructions, FoodoBERT and CookBERT tie. (J)
- A general contrastive sentence encoder is still 2 to 4 times better on raw cosine.
  all-mpnet-base-v2 was fine-tuned contrastively on more than one billion sentence
  pairs, mostly Reddit comments (726M), S2ORC citation and title-abstract pairs,
  WikiAnswers duplicates and Stack Exchange title-body pairs (V, its model card in the
  local HF cache). It has no recipe-specific training, but Stack Exchange includes the
  cooking site (J). Closing that gap is exactly what P1 (section 6.2) targets.
- After mean-centring, FoodoBERT-v1 matches all-mpnet on title to ingredients (0.282
  vs 0.276), so part of the MLM models' weakness is anisotropy rather than missing
  knowledge. (C)

### 5.2 Zero-shot similarity on the Mereddy pairs

Setup: the exact strings of their released run-1 file (1,855 pairs, 43 queries), and
runs 2 and 3 rebuilt from v5 and v4 with their title-to-row rule (my rebuild of run 1
gives the same 1,855 pairs and the same strings). Cosine of mean-pooled embeddings at
128 tokens (their SBERT setting) unless noted; their per-query median metric with
self-pairs (Appendix B.3).

| Model | Run 1: gamma / tau / rho | rho without self-pairs | Run 2 rho | Run 3 rho | Mean rho, 3 runs | Run 1 rho at 512 tokens | All 3,287 non-self pairs, pooled Spearman |
|---|---|---:|---:|---:|---:|---:|---:|
| BERT-base-uncased | 0.400 / 0.333 / 0.459 | 0.417 | 0.407 | 0.403 | 0.423 | 0.356 | 0.351 |
| FoodoBERT-v1 | 0.378 / 0.305 / 0.390 | 0.342 | 0.421 | 0.336 | 0.382 | 0.410 | 0.350 |
| CookBERT | 0.465 / 0.356 / 0.436 | 0.396 | 0.449 | 0.417 | 0.434 | 0.468 | 0.393 |
| RecipeBERT (Seo) | 0.414 / 0.305 / 0.392 | 0.344 | 0.439 | 0.397 | 0.409 | 0.424 | 0.360 |
| all-mpnet-base-v2 | 0.590 / 0.478 / 0.602 | 0.570 | 0.595 | 0.597 | 0.598 | 0.601 | 0.511 |
| bert-base-nli-mean-tokens | 0.639 / 0.494 / 0.627 | 0.596 | 0.662 | 0.637 | 0.642 | 0.597 | 0.536 |
| Their TF-IDF column (run 1) | 0.527 / 0.341 / 0.398 | | | | | | 0.390 |
| Their pretrained-SBERT column (run 1) | 0.618 / 0.499 / 0.628 | | | | | | 0.566 |
| Their FT SBERT 40 epochs (run 1, leaky) | 0.805 / 0.650 / 0.775 | | | | | | 0.735 |

What this shows:

- My pipeline reproduces their pretrained-SBERT baseline (rho 0.627 vs their 0.628 on
  run 1; 0.642 averaged over three runs vs Table I's 0.645). (C)
- All four MLM-only models score between 0.38 and 0.43 rho, around their TF-IDF
  baseline (0.389 in Table I) and far below the NLI-trained SBERT (0.64). FoodoBERT-v1
  is the lowest at 128 tokens (0.382 mean) although it saw 39 of the 48 recipes during
  pretraining; the gaps among the four are inside the noise of 43 queries (J; run-to-run
  spread is about 0.05 to 0.09). (C)
- So the Mereddy benchmark rewards sentence-level training, not recipe knowledge.
  Beating their pretrained SBERT (0.645) zero-shot is a realistic target for a
  contrastive FoodoBERT (P1); beating their fine-tuned 0.749 is only meaningful under a
  recipe-disjoint protocol (E4), because their own split leaks.

---

## 6. Implementation plan: how FoodoBERT can beat CookBERT and RecipeBERT

### 6.0 Premise (read first)

- Where a large, significant gap is possible: tasks that test the frozen or lightly
  tuned encoder, or that give it little supervision. (1) Retrieval and recipe
  similarity: MLM-only encoders (all three baselines) make poor sentence embeddings,
  and a contrastive stage changes this by tens of points (SimCSE: mean-pooled BERT
  averages 39.7 on STS, unsupervised SimCSE-BERT 76.3,
  [arXiv 2104.08821](https://arxiv.org/abs/2104.08821); J for the exact figures,
  recalled). (2) Human-labelled NER with 50 to 500 training sentences, where
  pretraining differences survive fine-tuning (ProcBERT,
  [arXiv 2109.04711](https://arxiv.org/abs/2109.04711); CookBERT's own gains were on
  small human-labelled sets, NR section 1.1). (3) Procedural probes (step order,
  ingredient-to-step linking), which no baseline was trained for.
- Why the current NER test cannot show it: every model is fine-tuned on 100k silver
  sentences produced by deterministic rules and learns those rules. Per-label F1
  sits within about 0 to 3 points of the rules' own F1 against gold, and the four
  models are within 0.5 points of each other (NR section 4.1). More pretraining
  cannot move a score that the labels cap.
- Measured evidence that such gaps exist (section 5.1, C): zero-shot title to
  instructions MRR is 0.122 for FoodoBERT-v1 vs 0.038 for CookBERT, a paired
  difference of +0.084 [+0.074, +0.095]. The same models are within 0.5 F1 on the
  silver-trained NER test.
- So: change the tests first (6.1), then add pretraining that gives FoodoBERT abilities
  the baselines lack (6.2). Fine-tuning improvements (6.3) raise every model and must
  be applied to all four.

GPU anchors used for all estimates (V unless marked): Week 8 ran 6.08 optimizer
steps/s at batch 32 x 512 tokens (padded) and needed 5,009 MB; one full validation
pass took about 6.4 min; NER fine-tuning took about 8 min per run and cuisine about
17 min per run in Week 10 (`reports/week10_model_comparison.md`). With dynamic
padding (average document 172 tokens) I expect 2 to 3 times more documents per
second (J, not measured). A 25,000-step continuation at the Week-8 rate is
25,000 / 6.08 = 69 min of stepping (C), plus about 3 min for ten evaluations on a
10,000-document validation subset (C, from 576 samples/s).

Fairness rule for every pretraining arm (J): continue FoodoBERT-v1 with plain MLM for
the same number of steps on the same data as a control, and compare against it, not
only against CookBERT. Otherwise extra steps, not the method, may explain the gain.

### 6.1 Evaluation prerequisites (do these first; they raise no model's score)

**E1. Save predictions; paired tests; more decimals.**
- What: keep per-sentence NER tags and per-recipe cuisine predictions; add paired
  bootstrap and McNemar; report 3 to 4 decimals with 95% intervals.
- Repo: `src/evaluation/ner_finetune.py::run_ner_finetune` already builds the
  `predictions` dict before scoring; return it and write it to
  `experiments/ner/<model>/seed<k>.jsonl`. Same for `src/evaluation/cuisine_finetune.py::run_cuisine_finetune`
  (`predict_cuisine` output). New `src/evaluation/significance.py` (paired bootstrap
  over sentences or recipes; McNemar). Reuse `src/evaluation/gold_ner.py::evaluate_predictions`
  inside the bootstrap.
- Cost: NER 12 runs x 8 min = 1.6 h; cuisine 12 x 17 min = 3.4 h (C from anchors).
- Success: every later claim carries a paired 95% interval.

**E2. Few-shot gold NER learning curves.**
- What: grouped 5-fold CV over the 1,000 gold sentences (group by `recipe_id`),
  training on 50 / 100 / 250 / 500 / about 800 gold sentences, 2 to 3 seeds; also a
  "silver pre-fine-tune then gold" variant. Human spot-check of 100 sentences plus the
  115 STATE spans first (`reports/gold_ner_annotation.md` section 10).
- Repo: new `src/evaluation/gold_kfold.py` reusing `build_ner_dataset`,
  `predict_bio_tags`, `build_label_maps` from `ner_finetune.py` and `load_gold_test`
  from `gold_ner.py`.
- Cost: 4 models x 5 sizes x 5 folds x 2 seeds = 200 runs at 1 to 2 min, about 4 to 6 h (J).
- Success: a gap between models outside the paired interval at two or more sizes.

**E3. CookBERT's benchmark suite under CookBERT's exact protocol (section 3.2).**
- Numbers to beat (thesis, macro F1): FoodBase food-classification 94.47,
  FoodOn 73.42, Hansard-parent 85.83, Hansard-closest 76.08, SNOMED CT 71.87;
  Cookversational 50.72 (no context) and 54.05 (one previous turn); DoQA EM/F1
  12.51 / 30.64 (BERT-base: 14.06 / 32.39) (V, NR section 1.1).
- Repo: new `src/evaluation/cookbert_suite.py` that copies the fold rules
  (contiguous 10% slices for FoodBase and DoQA, `StratifiedKFold(10, shuffle=True,
  random_state=42)` for Cookversational) and the hyperparameters; data read from a
  local copy of CookBERT's `datasets/` (not committed). Paired tests against
  CookBERT's released fold predictions.
- Cost: about 3 h per model (FoodBase about 1.7 h, Cookversational about 0.3 h, DoQA
  about 1 h) (J); run FoodoBERT, BERT (calibration) and RecipeBERT: about 9 h.
- Risk: FoodBase recipes may be in RecipeNLG (Allrecipes); report a near-duplicate
  check with `src/data/duplicates.py` (MinHash/LSH).
- Success: FoodoBERT beats CookBERT's released predictions on at least 3 of the 5
  FoodBase schemes with paired significance, or the thesis honestly reports a tie.

**E4. The Mereddy similarity benchmark, fixed.**
- What: (a) zero-shot on their grid (section 5.2); (b) supervised with a
  recipe-disjoint split: train on v3 pairs that do not contain any grid recipe, test on
  the grid with labels averaged over v4 to v6; (c) also report their leaky protocol
  and the label-lookup baseline for comparability; (d) build a second grid from
  FoodoBERT test-partition recipes with an LLM labeller and a human check of 200 pairs,
  so FoodoBERT's 39-of-48 exposure (section 1.7) does not taint the result.
- Numbers to beat: pretrained SBERT rho 0.645 and TF-IDF 0.389 (Table I);
  fine-tuned SBERT 0.749 (leaky). Report the per-query median exactly as their R script
  does (self-pairs included) and also without self-pairs.
- Repo: new `src/evaluation/recipe_similarity.py` (port of the per-query metric in
  Appendix B.3; the pair CSVs and the title-to-row rule of section 1.2).
- Cost: zero-shot minutes; supervised about 10 min per model (J).

**E5. Label-free probes.** Cross-view retrieval on the test split (section 5.1, as a
module `src/evaluation/retrieval_probe.py`), and a step-order probe: frozen encoder +
logistic head on consecutive step pairs of test recipes, reusing
`src/training/objectives.py::build_sop_examples` (1.80% flagged order-independent,
`reports/week9_sop_dataset_stats.json`). Cost under 1 GPU h.

**E6. Decontaminated human-labelled sets.** Flow-graph corpus, ReciFineGold,
TASTEset, NYT (section 3.3), each with a MinHash check against RecipeNLG train and a
per-model exposure table. About 1 to 2 GPU h each for 10-fold CV of four models (J).

### 6.2 Methods that raise only FoodoBERT's score (pretraining changes)

These are the only kind of change that can make FoodoBERT better than CookBERT and
RecipeBERT, because the baselines do not get them.

**P0. Pretraining hygiene (prerequisite for every arm).**
- What: dynamic padding instead of 512; evaluation on a 10,000-document validation
  subset; a word-level masking collator with the 80/10/10 split; warm-up; continuing
  from `models/foodobert_v1` instead of bert-base-uncased; mixing the plain-text
  corpus variants A (`corpus/instructions/`) and B (`corpus/final/`) with C so the
  model is not tied to its special-token format (the Week-10 MLM table shows how much
  that format dominates, NR section 4.3).
- Mechanism: about 3 times fewer processed tokens (172 vs 512 average) makes every
  later arm cheap; 80/10/10 trains representations of unmasked tokens too, which
  matters for frozen embeddings and token tasks (3.6).
- Repo: `src/training/data.py::build_mlm_dataset` (drop `padding="max_length"`);
  new collator `make_wwm_collator` in `src/training/objectives.py` that pads
  `offset_mapping` itself, groups word-pieces into words, samples 15% of words and
  applies 80/10/10 per word; `src/training/pretrain.py::run_dapt` gains `init_from`
  and `max_val_docs` (it already has `max_train_docs`/`max_val_docs` plumbing);
  `configs/week11_p0.yaml`; `scripts/run_week8_gpu.sh` gets a `continue` target.
- Cost: code only; the control run is 25k steps, about 0.5 to 1.2 h (J).
- Risk: a custom collator bug; unit-test it against the HF collator on masking rates.
- Success: same or lower validation loss than v1 at matched steps, and 2x or more
  documents/s (measure it).

**P1. Contrastive multi-view training (title, ingredients, instructions).**
- What: continue FoodoBERT-v1 with MLM plus symmetric InfoNCE between the three views
  of each recipe, mean pooling, in-batch negatives, 256 or more negatives per step.
- Mechanism: none of the baselines was trained to put a recipe's parts close in
  embedding space; this directly targets retrieval and similarity, where Week 10 has
  no evidence yet.
- Evidence: SimCSE gains of tens of STS points over mean-pooled BERT (6.0); recipe
  component alignment helps recipe retrieval (Salvador et al. 2021,
  [arXiv 2103.13061](https://arxiv.org/abs/2103.13061)); GradCache gives large
  contrastive batches at fixed memory ([arXiv 2101.06983](https://arxiv.org/abs/2101.06983)).
- Benchmark and target: section 5.1 retrieval. Measured starting points (C): title to
  instructions R@1 7.0% (FoodoBERT-v1), 1.5% (CookBERT), 3.2% (RecipeBERT), 29.8%
  (all-mpnet); Mereddy zero-shot mean rho 0.382 (FoodoBERT-v1) vs 0.642 for their
  pretrained SBERT and 0.645 in their Table I. A contrastive FoodoBERT should clear
  all-mpnet on at least one direction and 0.645 on the Mereddy grid (J).
- Repo: reuse `objectives.info_nce_loss` and `make_contrastive_head`; rewrite the
  contrastive part of `multiobj_pretrain.py::run_multiobj`: pass `attention_mask`,
  use mean pooling, use all three views, draw a separate contrastive batch of 128 to
  256 recipes with max lengths 32 / 96 / 192 (Week-9 used 4 pairs, 64 / 256 padded),
  seed the sampler, restore warm-up, keep MLM weight 1.0. Data:
  `corpus/multiview/train.jsonl.gz` (train partition only, so test retrieval stays clean).
  Add gradient checkpointing or GradCache to fit 10 GB.
- Cost: 20k steps, about 1.5 to 3 h (J).
- Risks: small NER loss (check with E2); false negatives from duplicate titles (drop
  same-title pairs in a batch); the model may learn title-word copying (also test
  ingredients to instructions, where copying helps less).
- Fairness: apply the same contrastive stage to CookBERT and bert-base (two extra runs)
  to show that recipe DAPT plus contrastive beats contrastive alone; compare with
  all-mpnet-base-v2 as an upper reference trained on far more pairs.
- Success: R@1 and MRR above CookBERT, RecipeBERT and the matched MLM control outside
  the bootstrap interval in all three directions; zero-shot Mereddy rho above 0.645.

**P2. Ingredient-to-step grounding plus replaced-ingredient detection (NR options B and C).**
- What: in the structured format, per step predict which `[INGREDIENT]` list items it
  uses (multi-label, from distant matches), with the mention masked; and detect
  ingredient mentions swapped for a same-category alternative.
- Mechanism: teaches links between the ingredient list and the steps, which CookBERT
  (instructions only) and RecipeBERT (flat text) never see together as a task.
- Evidence: WKLM-style entity-replacement detection (+2.7 F1 entity QA, +5.7 FIGER,
  3.6); ELECTRA's replaced-token detection is more sample-efficient than MLM
  ([arXiv 2003.10555](https://arxiv.org/abs/2003.10555)); SIMMR and flow graphs show
  the structure exists (NR section 2).
- Benchmark: flow-graph food-to-action edges, few-shot INGREDIENT recall (E2),
  ingredients-to-instructions retrieval, plausibility probes.
- Repo: new `src/training/grounding.py` (labels from
  `src/extraction/labeling.py::lf_ingredient_distant` applied per step of the
  multiview corpus; candidate swaps from `src/extraction/gazetteers.py` categories);
  new heads in `src/training/objectives.py`; hook into the fixed driver from P1.
- Cost: about 1.1 to 1.3 x MLM per step; 25k steps about 1.5 to 2.5 h (J).
- Risks: string-matching shortcut (mask mentions); distant labels miss `oil`, `water`
  (gold report section 7); swaps must be hard (same category).
- Success: gains over the matched control on the flow-graph edge probe and on few-shot
  INGREDIENT F1 at two or more budgets.

**P3. Whole-entity or span masking, done right.**
- What: fix the Week-9 collator defects (NR section 5.0): entity spans as units,
  word-level sampling, 80/10/10, attention masks, a curriculum callback that actually
  ramps `curriculum_progress`, and a PROCESS list that includes `add`, `cook`, `pour`,
  `cut`, `heat`.
- Evidence: ERNIE, SpanBERT and PMI-masking report modest gains; on NER expect 0 to
  1 F1 (J).
- Repo: `src/training/objectives.py::make_entity_salience_collator`;
  `src/training/multiobj_pretrain.py` (register the ramp callback).
- Cost: 25k steps, about 1 to 2 h (J). Success: +1 F1 over the matched control at two
  few-shot sizes.

**P4. ELECTRA-style replaced-token detection continuation.**
- What: continue FoodoBERT-v1 as an ELECTRA discriminator, with a small generator (or
  a frozen FoodoBERT-v1 as generator) and the P2 swaps as extra hard negatives.
- Evidence: ELECTRA-base reaches GLUE 85.1 vs BERT-base 82.2 at similar compute
  ([arXiv 2003.10555](https://arxiv.org/abs/2003.10555); J for the figures, recalled).
- Repo: new `src/training/rtd.py`; same driver as P1.
- Cost: about 1.3 to 1.5 x MLM per step; 25k steps about 2 to 3 h (J).
- Risk: generator too strong or too weak; tune its size. Success: few-shot NER and
  CookBERT-suite gains over the matched control.

**P5. Vocabulary expansion, done right.**
- What: add single-word culinary terms to `vocab.txt` (and `##` pieces where needed),
  initialise each new row as the mean of its old word-piece embeddings, compare with
  CookBERT-style `add_tokens` and random init.
- Evidence: mean-subword init beats random init (IndoBERTweet,
  [arXiv 2109.04607](https://arxiv.org/abs/2109.04607)); expected effect small (J).
- Repo: `src/tokenization/expansion.py::mean_subword_init` exists;
  `tokenizer/culinary_vocab/expanded/added_tokens.json` has 2,000 entries with
  `piece_ids` (1,771 are multiword and need a different treatment, NR section 1.2);
  `multiobj_pretrain.py` must read `expanded_init_embeddings` (NR section 5.0 item 7).
- Cost: 1 to 2 h per arm. Success: no loss on E2 plus fewer tokens per recipe.

**P6. A stronger backbone with the same domain pretraining.**
- What: run the fixed P0 pipeline on RoBERTa-base, DeBERTa-v3-base or ModernBERT-base.
- Evidence: the ModernBERT paper reports GLUE 84.7 (BERT-base), 86.4 (RoBERTa-base),
  88.1 (DeBERTa-v3-base), 88.4 (ModernBERT-base)
  ([arXiv 2412.13663](https://arxiv.org/abs/2412.13663); J for the figures, recalled).
- Fairness: the comparison then needs the stock backbone (for example DeBERTa-v3-base
  without DAPT) and should be presented as a separate track; most of any gain over
  CookBERT would come from the backbone, not from FoodoBERT's method.
- Cost: one epoch DAPT with dynamic padding about 3 to 6 h, DeBERTa about 1.5 to 2x
  slower than BERT (J). Risk: tokenizer change breaks the gold first-subword
  convention only if the tokenizer is not fast; ModernBERT needs a recent Transformers.

**P7. Knowledge infusion (FoodOn, FlavorDB, RecipeDB) and cross-cuisine data.**
- What: after the Week-12 KG, an auxiliary head predicting the FoodOn category of a
  masked ingredient, KG-derived hard negatives for P2, and SapBERT-style synonym
  alignment of ingredient names; continued pretraining on Indian and other non-US
  recipes if access allows.
- Evidence: KEPLER, ERNIE and K-BERT gain on knowledge tasks (NR section 2); ReciFine
  shows knowledge helps recipe NER at fine-tuning time (3.4).
- Cost: 2 to 4 h per arm plus KG work. Risks: entity-linking errors, licences
  (RecipeDB CC BY-NC-SA 3.0), overlap with Food.com and AllRecipes.

**P8. Task-adaptive pretraining (TAPT).**
- What: a short MLM pass on each task's unlabelled text (FoodBase recipes, DoQA
  cooking texts, flow-graph recipes, the Mereddy grid recipes).
- Evidence: TAPT adds roughly 1 to 4 points on small tasks and combines with DAPT
  (Gururangan et al., [arXiv 2004.10964](https://arxiv.org/abs/2004.10964); J for the
  range).
- Fairness: any encoder can be TAPT-ed. Either apply it to all models or report it as
  a separate row; it cannot by itself justify "FoodoBERT beats CookBERT".
- Cost: minutes to 1 h per task.

### 6.3 Methods that raise every model's score (fine-tuning and evaluation changes)

Use them, but give them to all four models; they do not make FoodoBERT better than
CookBERT on their own.

**F1. Distant-supervision NER methods for the silver labels.** BOND-style
self-training ([arXiv 2006.15509](https://arxiv.org/abs/2006.15509)),
positive-unlabelled learning ([arXiv 1906.01378](https://arxiv.org/abs/1906.01378)),
partial-annotation losses that treat silver O as unknown (expected entity ratio,
[arXiv 2108.07216](https://arxiv.org/abs/2108.07216)), gazetteer augmentation with the
87,296-term ingredient vocabulary and RecipeDB's 268 processes, and rule-based label
repair of the systematic misses (`add`, `cook`, `pour`, `cut`, `heat`; `oil`,
`water`, `pepper`) in `src/extraction/labeling.py`. These attack the 0.603 silver
ceiling; I expect several F1 points for every model (J). This is also the Week-13
neuro-symbolic loop.

**F2. Fine-tuning practice.** Per-model learning-rate sweep (1e-5 to 5e-5), 10%
warm-up and weight decay 0.01 (the Week-10 runs used Trainer defaults: no warm-up, no
weight decay; `ner_finetune.py`), a CRF head, layer-wise learning-rate decay about 0.9,
10 to 20 epochs for sets under 1,000 sentences, 5 seeds (seed variance is large on
small data, [arXiv 2002.06305](https://arxiv.org/abs/2002.06305); stable few-sample
fine-tuning, [arXiv 2006.05987](https://arxiv.org/abs/2006.05987)). Expected 0.2 to 1
F1 each (J).

**F3. Supervised similarity fine-tuning on the Mereddy pairs** (E4b): the direct
head-to-head with the paper. Fine-tune FoodoBERT-v1, the P1 model, CookBERT,
RecipeBERT and their own base (`bert-base-nli-mean-tokens`) with the same loss
(MSE between cosine and label, i.e. CosineSimilarityLoss), mean pooling, 128 and 256
tokens, lr 2e-5, 10% warm-up, batch 16, early stopping on a held-out 10% of the
training pairs, 3 seeds. Train on the v3 pairs that contain no grid recipe; test on the
grid. Repo: training mode in the new `src/evaluation/recipe_similarity.py` (plain
PyTorch or the HF Trainer; `sentence-transformers` is not installed in `.venv`).
Cost: about 2,500 training pairs, a few minutes per run (J). Target: their 0.749
(leaky) is not comparable; report it next to your recipe-disjoint score and the
lookup baseline (0.835 on their split). Success: the P1 model beats their fine-tuned
architecture trained under the same recipe-disjoint split, with a bootstrap interval
over the 43 queries. It raises every encoder, so the claim is about the starting
encoder, not the fine-tuning.

**F4. Knowledge-augmented fine-tuning** in the ReciFine style (3.4).

### 6.4 Ranking by expected gain against CookBERT and RecipeBERT per GPU hour (J)

| Rank | Item | Benchmark that can show it | Expected gain vs CookBERT/RecipeBERT | GPU cost | Raises |
|---|---|---|---|---|---|
| 1 | E1 to E6 evaluation | all | enables every claim | about 10 to 20 h total, mostly re-runs | none |
| 2 | P0 + P1 contrastive | retrieval, Mereddy similarity | large (tens of R@1 points likely) | 2 to 4 h | FoodoBERT only |
| 3 | P2 grounding + swap detection | flow-graph links, few-shot NER, ingr-to-instr retrieval | moderate, novel | 2 to 3 h | FoodoBERT only |
| 4 | P4 RTD continuation | few-shot NER, CookBERT suite | small to moderate | 2 to 3 h | FoodoBERT only |
| 5 | P3 span masking (fixed) | few-shot NER | small | 1 to 2 h | FoodoBERT only |
| 6 | P5 vocabulary (fixed) | few-shot NER, efficiency | small | 1 to 2 h | FoodoBERT only |
| 7 | P6 stronger backbone | human-labelled NER | moderate, but confounded | 4 to 8 h | FoodoBERT track |
| 8 | P7 knowledge, cross-cuisine | probes, OOD | uncertain | 2 to 4 h + KG | FoodoBERT only |
| 9 | P8 TAPT | small tasks | small; fair only if given to all | under 1 h per task | any model |
| - | F1 to F4 | silver-to-gold NER, similarity | none relative; large absolute | 1 to 5 h | all models |

---

## 7. Recommended sequence (remaining plan weeks)

The plan PDFs put retrieval, substitution, probes and significance tests in Week 10,
the ontology in Week 11, the KG in Week 12, integration and the neuro-symbolic loop in
Week 13, and ablations, significance and Foodoscope OOD in Week 14 (V, plan pages 24 to
33). Proposed fit (J):

| Week | Model track (GPU) | Evidence produced |
|---|---|---|
| 10 (finish) | E1 re-runs with saved predictions; E2 few-shot gold; E3 CookBERT suite for FoodoBERT and BERT; E4 zero-shot + recipe-disjoint split; E5 probes; human spot-check of gold; fix the "Strobelt" label and README citations | first honest ranking with intervals; CookBERT head-to-head |
| 11 (with the ontology) | P0 hygiene; matched MLM control; P1 contrastive arm; contrastive controls on CookBERT and BERT | retrieval and similarity claim |
| 12 (with the KG) | P2 grounding + swap detection (KG categories for hard swaps); optional P4 or P3 | novelty claim with ablation |
| 13 (integration) | F1 label repair loop with ontology/SHACL rules for all four encoders; F3 head-to-head on Mereddy pairs; best encoder in the hybrid retrieval demo | system claim |
| 14 (evidence) | ablations B to E and the backbone track if time; final paired tests; OOD | final tables |

---

## 8. Claims each step would support, and the evidence needed (J)

0. Available now: "FoodoBERT-v1's structured pretraining (title, ingredient list and
   instructions in one sequence) gives better zero-shot title-based recipe retrieval
   than CookBERT and RecipeBERT." Evidence: section 5.1 paired intervals; add a second
   sample seed and the centred variant before using it; state that the gain comes from
   the training format and that it ties CookBERT on ingredients to instructions.
1. Analysis claim (after Week 10): "Existing culinary-BERT evaluations cannot separate
   encoders: silver-trained NER reproduces the labeller, and the published RecipeBERT
   similarity benchmark leaks test pairs into training (a label lookup reaches rho
   0.835, above the best published model)." Evidence: NR section 4.1 numbers, sections
   1.3 to 1.4 here, released files.
2. Head-to-head claim: "Under CookBERT's own protocol, FoodoBERT-v1 is better / equal /
   worse than CookBERT on FoodBase, Cookversational and DoQA." Evidence: E3 with paired
   tests against CookBERT's released predictions and a reproduced BERT row.
3. Method claim: "Contrastive multi-view continuation makes FoodoBERT a better recipe
   encoder than CookBERT and RecipeBERT for retrieval and similarity." Evidence: P1 vs
   matched MLM control and vs the same stage on CookBERT and BERT, R@1/MRR with
   bootstrap intervals in three directions, Mereddy zero-shot and recipe-disjoint scores.
4. Novelty claim: "Ingredient-to-step grounding improves ingredient-step linking and
   few-shot ingredient NER over plain MLM at matched compute." Evidence: P2 vs control
   on flow-graph edges and E2 curves, with paired tests at two or more sizes, 3 seeds.
5. System claim: "Ontology-guided label repair raises gold NER above the silver
   ceiling (0.603 labeller, 0.617 best model) for every encoder." Evidence: F1 loop
   iterations with per-rule attribution.

---

## Appendix A. Not verified

- IEEE Xplore full text of the WI-IAT paper (paywalled); the Zenodo PDF was used.
- Which Mereddy labels are human; the 2,500 manual pairs; the 0.91 and 0.85 figures.
- Mereddy runs 2 and 3 outputs; whether Table I averages the three runs.
- The text used for Mereddy's precomputed pretrained-SBERT vectors.
- Source of the 500 ReciFineGold recipes; its overlap with RecipeNLG.
- Licences: FoodBase data, Cookversational Search, DoQA (no tag on HF), FlavorDB;
  Foodoscope API terms (NR).
- RecipeBERT (Seo) sequence length, masking scheme, hardware.
- Whether Transformers 5.20.2 has the same whole-word-masking behaviour as 5.19.0.
- Exact RecipeDB-to-RecipeNLG overlap (NR, still open); FoodBase-to-RecipeNLG overlap.
- Literature figures marked "recalled" (BERT masking ablation, SimCSE, ELECTRA,
  ModernBERT GLUE): checked against memory, not re-fetched in this session.
- All GPU-hour figures marked (J) are extrapolations from the Week-8 and Week-10 logs.

## Appendix B. How each (C) number was produced

All scratch files are in `/tmp/rb_probe/`. Python: the repo's `.venv/bin/python`.

B.1 Mereddy pair statistics, overlaps and title mapping:
`/tmp/rb_probe/pairs_analysis.py` reads the four `CreateData_ChainOfThoughts_*.csv`
files from the zip, strips quotes from titles as the authors do, counts rows, pairs,
titles and self-pairs, computes pairwise overlaps and label agreement, maps titles to
the first row of `dataset/full_dataset.csv` with the same title (chunked read of the
id and title columns), and looks the ids up in `data/processed/splits.csv`.
CookBERT exposure = id >= 111,557 (NR section 4.4).

B.2 Leakage and lookup baseline: inline script that rebuilds the run-1 training set
exactly as notebook cells 6 to 27 (concatenate v4, v5, v3; drop empty labels; mean per
ordered pair), then finds each of the 1,855 run-1 test pairs in it (either order) and
scores "training label" as a predictor with the per-query metric.

B.3 Per-query metric (`/tmp/rb_probe/mereddy_metrics.py`): group by Recipe1; keep
groups with at least 5 distinct Recipe2; per group Spearman (scipy), Kendall tau-b
(scipy) and Goodman-Kruskal gamma ((C - D) / (C + D) over all pairs, ties excluded);
median over groups; self-pairs kept unless stated. Validated by reproducing Table II
exactly and Table I's pretrained rows within 0.02 rho.

B.4 Probes: `/tmp/rb_probe/build_sample.py` (reservoir sample of 2,000 test-partition
recipes from `data/processed/recipes_clean.jsonl.gz`, `random.Random(42)`, skipping 8
recipes with an empty view) and `/tmp/rb_probe/probes.py` (models loaded with
`AutoModel.from_pretrained`, `HF_HUB_OFFLINE=1`, MPS, mean pooling over the attention
mask, L2 normalisation, cosine). Commands:

```
.venv/bin/python /tmp/rb_probe/build_sample.py
.venv/bin/python /tmp/rb_probe/probes.py   # writes /tmp/rb_probe/out/probe_results.json
```

Details:

- Retrieval: for each direction, S = Q C^T over L2-normalised embeddings; the rank of
  the true candidate is 1 + the number of candidates with a strictly higher cosine.
  R@1, R@10, MRR are means over the 2,000 queries; MRR 95% intervals from 1,000
  bootstrap resamples of queries; paired differences from 2,000 resamples
  (`numpy.random.default_rng(1)`). "Centred" subtracts the mean query embedding and
  the mean candidate embedding (computed on the same 2,000) and re-normalises.
- Anisotropy: 10,000 random index pairs (i != j, `default_rng(42)`); mean cosine within
  a view, and across views for non-matching pairs. Cross-view values (title to
  instructions / ingredients to instructions / title to ingredients): BERT 0.561 /
  0.727 / 0.615; FoodoBERT-v1 0.418 / 0.532 / 0.503; CookBERT 0.490 / 0.591 / 0.580;
  RecipeBERT 0.554 / 0.675 / 0.602; all-mpnet 0.239 / 0.295 / 0.282;
  bert-base-nli-mean-tokens 0.456 / 0.646 / 0.553.
- Mereddy pairs: texts are `title + ' ' + ingredients + ' ' + directions` from
  `dataset/full_dataset.csv`, first row per exact title, as in their notebook; run-1
  strings taken directly from their released CSV. "All pairs": union of v3 to v6 with
  text available, self-pairs removed, labels averaged per unordered pair (3,287 pairs),
  pooled Spearman.
- Model sources: `bert-base-uncased`, `alexdseo/RecipeBERT`,
  `sentence-transformers/all-mpnet-base-v2` and
  `sentence-transformers/bert-base-nli-mean-tokens` from the local HF cache (the last
  two downloaded for this probe as safetensors); FoodoBERT-v1 from
  `models/foodobert_v1` with `models/foodobert_v1/tokenizer`; CookBERT from
  `models/external/cookbert/CookBERT-checkpoint`. Seconds per model (C.1 + C.2):
  311, 325, 309, 298, 347, 290.

B.5 Exposure of the probe sample: ids of the 2,000 sampled recipes; CookBERT rule
id >= 111,557 (1,911); `source == "Recipes1M"` (545).

B.6 Literature figures: values marked "recalled" were not re-fetched; all others were
read in the linked page during this session.
