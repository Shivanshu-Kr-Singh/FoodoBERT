# Comparison v2 — reading the P0 / P1 / P2 results

Numbers are in `comparison_v2.md`; every claim below is read from its
"Key contrasts" section (paired, same held-out items, 95% bootstrap CI). Retrieval is
scored on 2,000 held-out test recipes; few-shot NER on the 1,000-sentence gold set.

## P1 — contrastive multi-view training

**Supported: it transforms retrieval.** Against its own matched MLM-only control
(same init, data, order, 10k steps), contrastive training raises MRR by
+0.560 / +0.644 / +0.497 (title→instructions / ingredients→instructions / title→ingredients),
all CIs far from 0. Absolute MRR goes from 0.139 / 0.187 / 0.138 (control) to 0.699 / 0.831 / 0.635.
Language-model quality under the shared protocol is unchanged (perplexity 2.83 vs 2.82).

**Not supported as a strong claim: "recipe pretraining + contrastive beats contrastive alone."**
The starting point matters only a little once contrastive training is applied:
- vs CookBERT+contrastive: title→instructions −0.003 [−0.012, +0.005] and title→ingredients
  +0.007 [−0.002, +0.016] (both indistinguishable from 0); ingredients→instructions +0.010
  [+0.002, +0.017] (significant, tiny).
- vs bert-base+contrastive: +0.030 / +0.017 / +0.021, all significant, but small next to the
  +0.5 contrastive effect.
- Caveat: the bert-base arm also received the same 10k steps of recipe-text MLM, so it is
  "a little recipe adaptation + contrastive", not contrastive from raw bert-base.

**A real cost: few-shot NER.** Contrastive FoodoBERT is worse than its MLM-only control at
small labelled budgets: −0.054 micro-F1 at 100 sentences [−0.061, −0.047], −0.010 at 300
[−0.015, −0.006], and −0.004 at 800 [−0.008, +0.000] (not significant). At size 100 the per-entity F1 drop (means over folds × seeds, not paired) is largest on
PROCESS (0.823 vs 0.911), then UTENSIL (0.478 vs 0.529) and INGREDIENT (0.661 vs 0.694). Step-order probe accuracy is also lower
(0.614 vs 0.635; unpaired CIs just overlap, not tested). The contrastive weight (1.0) and
temperature were not tuned; whether a smaller weight keeps most of the retrieval gain with less
NER cost is untested.

## P0 — pretraining hygiene (dynamic padding, 80/10/10, continue from v1)

**No downstream quality benefit detected.** Hygiene vs the Week-8-style continuation: few-shot NER
differences are −0.0002 / +0.0002 / +0.0015 (all CIs include 0). Retrieval is mixed:
title→ingredients is worse (−0.046 [−0.054, −0.038]), ingredients→instructions marginally
better (+0.008 [+0.000, +0.016]). The report's expectation that 80/10/10 helps token tasks is not
borne out here. Its measurable benefit is compute: 58 vs 74 minutes for the same 25k steps.
A 25k-step continuation of a model already trained for 111k steps is a small intervention, so
"no effect at this scale" is the supported reading, not "80/10/10 never matters".

The MLM-protocol numbers (hygiene ppl 2.79 vs control 2.32) mostly reflect that the control matches
the evaluation's masking (whole-word, 100% [MASK], structured text); they are not a quality ranking.

## P2 — ingredient-to-step grounding + replaced-ingredient detection

**It learned its objective, clearly.** On held-out test recipes, a frozen-encoder probe (fresh
logistic head per model, identical rows) gives grounding AUC 0.961 vs 0.869 for the matched
MLM-only control (+0.092 [+0.086, +0.099]) and swap-detection AUC 0.980 vs 0.840
(+0.140 [+0.123, +0.157]). Its own val metrics at the end of training: grounding F1 0.871,
swap accuracy 96.9%. Caveat: the probe uses the same example format P2 trained on, so this shows
the objective was learned, not that the skill transfers to other inputs.

**Transfer to the downstream tests the research report named is not shown.**
- Few-shot INGREDIENT F1 vs the control: −0.016 at 100 sentences [−0.025, −0.008], +0.000 at 300,
  +0.004 at 800 (both CIs include 0). The report's success criterion was gains at two or more
  budgets; it is not met. Micro-F1: −0.013* / −0.000 / +0.006* (the size-800 gain is real but small).
- Retrieval got much WORSE, not better: MRR −0.089 / −0.174 / −0.098 vs the control
  (all significant). Ingredients→instructions MRR is 0.012 vs 0.187 for the control, and
  below v1's 0.104 — the direction the report expected P2 to help most. The cause is untested; the
  auxiliary losses train the encoder on a list-plus-masked-step input format very different from
  the plain-text views the probe embeds, and mean-pooled geometry on those views may be
  disturbed. No ablation was run to separate the grounding loss from the swap loss.
- Step-order accuracy 0.641 vs 0.635 (unpaired CIs overlap; not tested). MLM perplexity
  2.86 vs 2.82 (common protocol).

**What can honestly be said:** the model can be trained to solve ingredient-to-step grounding and
to spot replaced ingredients, but with this setup (loss weights 1.0/1.0, in-list swaps only, one
seed, 10k steps) that did not improve few-shot ingredient tagging, and it damaged retrieval.
The novelty claim "grounding improves downstream recipe understanding" is therefore NOT supported
by these experiments. Untried: lower auxiliary weights, grounding without swap (or the reverse),
category-aware hard negatives once an ontology exists, and extra seeds.

## Reference points worth keeping in view

- The extra 10k steps of plain-text MLM alone (P1 control vs v1) already lift retrieval
  (+0.033 / +0.082 MRR) and leave NER unchanged, because plain text matches the probe's format.
  The matched control, not v1, is the right reference for the contrastive effect.
- FoodoBERT-v1 is still behind CookBERT at 100 labelled sentences (−0.080) and level at 800,
  as in comparison v1. Nothing in P0/P1 closes that gap; contrastive widens it.
- Absolute retrieval MRR of the contrastive models (0.70 / 0.83 / 0.64) is above the all-mpnet
  reference quoted in the research report (0.386 / 0.219 / 0.199), but that reference comes from the research
  report's own scratch script and was not re-run here; treat it as indicative, not a paired result.

## Not yet established

- Silver-NER, cuisine and FoodBase were not re-run for the Phase-3 arms (hours per model); the
  few-shot gold NER above is the NER evidence for them.
- Single training seed per Phase-3 arm; the differences above are paired over evaluation items,
  not over training runs.
