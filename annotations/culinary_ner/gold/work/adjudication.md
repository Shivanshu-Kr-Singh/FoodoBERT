# Adjudication of the 150-sentence overlap (gold_id 0-149)

Pass A (`pass_a/a_00..a_02`, in gold_id order) and pass B (`pass_b/b_00..b_02`,
shuffled order, seed 7, written in later contexts without opening any pass-A
output) were compared with `python -m src.extraction.gold_finalize agreement`
(results in `agreement.json`; `corrected_tags` filled in
`overlap_annotatorA.csv` / `overlap_annotatorB.csv`).

## Result

| Measure | Value |
|---|---|
| Sentences / tokens compared | 150 / 1,246 |
| Token-level Cohen's kappa (`token_level_agreement`) | 1.0000 (observed agreement 1.0000) |
| Entity-level strict-span F1, micro (A as reference) | 1.000 (334 / 334 spans; 0 FP, 0 FN) |
| Per label F1 | INGREDIENT 1.000 (146), PROCESS 1.000 (139), UTENSIL 1.000 (42), STATE 1.000 (7), CUISINE n/a (0) |
| Disagreeing sentences | 0 |

No sentence needed a tie-break, so there is no per-sentence adjudication
rationale to record. `adjudicated.jsonl` holds the 150 consensus annotations
(pass A = pass B, span for span), which become the final overlap tags.

## Caveats on the perfect score

- Both passes were made by the same LLM annotator, so this is
  self-consistency, not human inter-annotator agreement.
- Pass B was allowed to read `DECISIONS.md`, which was written during pass A
  and cites 31 of the 150 overlap sentences by gold_id together with the
  decision taken (e.g. gold 18, 50, 71, 82, 101, 104, 111, 119, 126, 129,
  134, 145); `PROGRESS.md` mentions two more (gold 0, 45). On those 33 the
  rule log effectively fixes the answer. On the other 117 overlap sentences
  agreement is also 100%.
- The overlap sentences are short and mostly formulaic (8.3 tokens per
  sentence; 7 STATE spans and no CUISINE span), which leaves little room
  for disagreement. The kappa is therefore an upper bound on reliability and
  says nothing about whether the shared rules are the right ones. A human
  spot-check is still needed.

## Ambiguous overlap sentences (flagged in a note by at least one pass)

Both passes produced the same spans for each; listed for the record.

- 3 `remove giblets from hens`: giblets = INGREDIENT (edible offal, I9).
- 18 `allow to melt before icing`: icing = gerund of ice, PROCESS (P7); `While hot` = O (S3); `cover with milk chocolate pieces` = PROCESS (P9).
- 25 `pie plate that has been sprayed with Mazola oil spray`: sprayed = O (S6); `Mazola oil spray` = INGREDIENT (I2 cooking spray).
- 28 `ungreased 9 x 13-inch casserole`: casserole = the dish, UTENSIL (U1).
- 30 `Salt and pepper chicken.`: salt, pepper = imperative verbs, PROCESS (P11).
- 39 `Sprinkle roast with salt`: roast = the meat, INGREDIENT.
- 44 `Sprinkle flour over meat (water)`: water = INGREDIENT (I5).
- 48 `waxed paper lined cookie sheet`: waxed paper, cookie sheet = 2 UTENSIL spans; lined = O (S4).
- 50 `to form course crumbs`: texture target, O (I7b); `- cool -` = PROCESS.
- 70 `... and eggs and cream together`: cream = the creaming verb, PROCESS (no cream in the ingredient list).
- 86 `Peel off paper cups`: peel = O on a non-food object (P12); paper cups = UTENSIL.
- 115 `as bag instructions indicate`: bag = oven bag, UTENSIL (U7).
- 117 `Form into rolls and roll tightly in Saran Wrap`: form, roll = PROCESS (P13); rolls = O (I7); Saran Wrap = UTENSIL (U8).
- 119 `unbuttered side of each tortilla`: unbuttered = STATE (S7).
- 143 `Grease rectangular pan with butter`: grease = O (P5); butter = INGREDIENT; rectangular = O (U2).
- 145 `remove edge and around cone`: edge, cone = utensil parts, O (U6).
