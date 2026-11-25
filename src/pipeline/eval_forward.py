"""Run the forward pipeline on held-out recipes and write the Week 13a report.
Run:  python -m src.pipeline.eval_forward --model models/foodobert_v1_ner --n 200
Held-out = recipes whose id is NOT in the 20k-recipe KG sample (src.kg.build_kg.sample_lines(20000, 13);
kg.nt's 3K sample uses the same seed and stream). Candidates are drawn with byte-offset
sampling under --seed (default 2024), same method as the KG build.
"""
from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

from src.kg.build_kg import RECIPES, normalize_name, sample_lines
from src.pipeline.forward import load_ner, run_forward

ROOT = Path(__file__).resolve().parents[2]


def held_out(n: int, seed: int) -> list[dict]:
    used = {json.loads(x)["id"] for x in sample_lines(20000, 13)}
    size = os.path.getsize(RECIPES)
    rng = random.Random(seed)
    seen, out = set(), []
    with open(RECIPES, "rb") as fh:
        while len(out) < n:
            fh.seek(rng.randrange(size))
            fh.readline()
            start = fh.tell()
            line = fh.readline()
            if not line or start in seen:
                continue
            seen.add(start)
            r = json.loads(line)
            if r["id"] in used or not r.get("ingredients_raw") or not r.get("instructions"):
                continue
            if not [p for p in r.get("ingredients_parsed", []) if p.get("name")]:
                continue
            out.append(r)
    return out


def prf(tp: int, fp: int, fn: int) -> dict:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(2 * p * r / (p + r), 4) if p + r else 0.0}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "models/foodobert_v1_ner"))
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=2024)
    ap.add_argument("--report", default=str(ROOT / "reports/week13_forward_pipeline.md"))
    a = ap.parse_args()
    recipes = held_out(a.n, a.seed)
    ner = load_ner(a.model)
    triples = ents = 0
    by_label: dict[str, int] = {}
    ing = ing_kg = ing_usda = proc = proc_kg = 0
    conf_sum = 0.0
    agree = {"all": [0, 0, 0], "lines": [0, 0, 0]}  # tp, fp, fn
    for r in recipes:
        res = run_forward(ingredients=r["ingredients_raw"], instructions=r["instructions"],
                          recipe_id=str(r["id"]), ner=ner)
        triples += len(res.graph)
        for e in res.entities:
            ents += 1
            by_label[e.label] = by_label.get(e.label, 0) + 1
            conf_sum += e.confidence
            if e.label == "INGREDIENT" and e.normalized:
                ing += 1
                ing_kg += e.kg_linked
                ing_usda += bool(e.usda_fdc_id)
            elif e.label == "PROCESS":
                proc += 1
                proc_kg += e.kg_linked
        gold = {normalize_name(p["name"]) for p in r["ingredients_parsed"] if p.get("name")} - {""}
        for key, src in (("all", None), ("lines", "ingredients")):
            pred = res.ingredient_names(src)
            agree[key][0] += len(pred & gold)
            agree[key][1] += len(pred - gold)
            agree[key][2] += len(gold - pred)
    m = {"model": a.model, "n_recipes": len(recipes), "seed": a.seed, "triples": triples,
         "triples_per_recipe": round(triples / len(recipes), 1), "entities": ents, "by_label": by_label,
         "mean_entity_confidence": round(conf_sum / max(1, ents), 4),
         "ingredient_mentions": ing, "kg_link_rate": round(ing_kg / max(1, ing), 4),
         "usda_link_rate": round(ing_usda / max(1, ing), 4),
         "process_mentions": proc, "process_link_rate": round(proc_kg / max(1, proc), 4),
         "agreement_all": prf(*agree["all"]), "agreement_ingredient_lines": prf(*agree["lines"])}
    rp = Path(a.report)
    rp.parent.mkdir(exist_ok=True)
    (rp.parent / "week13_forward_pipeline.json").write_text(json.dumps(m, indent=1))
    rp.write_text(f"""# Week 13a: forward pipeline (NER -> normalize -> link -> graph)

Code: `src/pipeline/forward.py` (`run_forward`), evaluation `src/pipeline/eval_forward.py`, test `tests/test_forward_pipeline.py`.
NER model: `{a.model}` (gold micro F1 0.6211). Run on CPU.

## Held-out sample
{m['n_recipes']} recipes, seed {a.seed}. Candidates are drawn by byte-offset sampling of `recipes_clean.jsonl` (same method as the KG build). Any recipe whose id is in the 20k KG sample (`sample_lines(20000, 13)`, a superset of the 3K sample behind `kg.nt`) is skipped. Recipes need non-empty ingredient and instruction lists.

## Results
| Metric | Value |
|---|---|
| Triples produced | {m['triples']} ({m['triples_per_recipe']} per recipe) |
| Entities | {m['entities']} {by_label} |
| Mean entity confidence | {m['mean_entity_confidence']} |
| Ingredient mentions | {ing} |
| KG link rate (ingredient in `kg.nt` vocabulary) | {m['kg_link_rate']:.1%} |
| USDA link rate (ingredient mentions) | {m['usda_link_rate']:.1%} |
| Process link rate (surface form in process vocabulary) | {m['process_link_rate']:.1%} |

## Agreement with parsed ingredient lists
Recipe-level set comparison of normalized names against `normalize_name(ingredients_parsed[].name)`, micro-averaged.

| Predicted from | Precision | Recall | F1 |
|---|---|---|---|
| ingredient lines + instructions | {m['agreement_all']['precision']} | {m['agreement_all']['recall']} | {m['agreement_all']['f1']} |
| ingredient lines only | {m['agreement_ingredient_lines']['precision']} | {m['agreement_ingredient_lines']['recall']} | {m['agreement_ingredient_lines']['f1']} |

The parsed list is a rule-based parser's output, not human gold, so this measures agreement and not accuracy.
""")
    print(json.dumps(m, indent=1))


if __name__ == "__main__":
    main()
