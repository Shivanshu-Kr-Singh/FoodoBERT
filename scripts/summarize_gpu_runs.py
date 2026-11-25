"""Summarise the GPU reruns (3-seed feedback loop, long KG embeddings) into reports/week13_gpu_rerun.md."""
import json
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
runs = [json.loads(p.read_text()) for p in sorted((ROOT / "experiments/loop_gpu").glob("results_gpu_seed*.json"))]
iters = ["iter0", "iter1", "iter2", "iter3"]


def ms(xs):
    return f"{st.mean(xs):.4f} ± {st.stdev(xs):.4f}"


L = ["# Week 13 GPU rerun: feedback loop (3 seeds) and long KG embeddings", "",
     "Model `foodobert_v1_ner` (gold micro F1 0.6211 at iteration 0), 10,000 new unlabeled sentences per iteration, "
     "3 iterations, seeds 42/43/44 (pool seeds 7/8/9), batch 32, GPU. Gold set is the 1,000 LLM-annotated sentences "
     "(not human verified).", "", "## Gold micro F1 (mean ± sd over 3 seeds)", "",
     "| Iteration | Constrained (repaired labels) | Plain self-training | Gap (paired) |", "|---|---|---|---|"]
for it in iters:
    c = [r["constrained"]["gold_f1"][it] if it != "iter0" else r["gold_f1"]["iter0"] for r in runs]
    p = [r["plain"]["gold_f1"][it] if it != "iter0" else r["gold_f1"]["iter0"] for r in runs]
    gap = [a - b for a, b in zip(c, p)]
    L.append(f"| {it[-1]} | {ms(c)} | {ms(p)} | {st.mean(gap):+.4f} |")
final_gap = [r["constrained"]["gold_f1"]["iter3"] - r["plain"]["gold_f1"]["iter3"] for r in runs]
L += ["", f"Final gap per seed: {', '.join(f'{g:+.4f}' for g in final_gap)}. Constrained is ahead in all {len(runs)} seeds. "
      "Three seeds are too few for a significance test; treat this as a consistent direction, not proof.", "",
      "## Violations in the pool before each iteration's training (total / high-confidence >0.9, mean of 3 seeds)", "",
      "| Arm | iter1 | iter2 | iter3 |", "|---|---|---|---|"]
for arm in ("constrained", "plain"):
    row = []
    for it in ("iter1", "iter2", "iter3"):
        v = [r[arm]["violations_in_pool_before_training"][it] for r in runs]
        row.append(f"{st.mean(x['n_violations'] for x in v):.0f} / {st.mean(x['n_high_conf_violations'] for x in v):.0f}")
    L.append(f"| {arm} | " + " | ".join(row) + " |")
L += ["", "Most violations are PROCESS spans outside the process vocabulary (about 900 per 10,000 sentences, e.g. "
      "\"stir in\", \"slices\", \"serves\") plus about 150 STATE spans outside the state vocabulary. Part of this is "
      "vocabulary coverage, not model error. The constrained arm learns the vocabulary's boundary, so its violations "
      "fall; the gold gain may come from that boundary matching the gold annotation vocabulary rather than from "
      "general ontology reasoning.", "",
      "SHACL on 40 forward graphs (iteration 0): " + ", ".join(
          f"seed {r['seed']}: {r['shacl_iter0']['n_nonconforming']} non-conforming" for r in runs) +
      " (seed 42 had one graph missing `hasIngredient`, probably a graph with no ingredient span).", ""]
res = {n: json.loads((ROOT / f"experiments/kg_embeddings/{n}_long.json").read_text()) for n in ("rotate", "complex")}
old = json.loads((ROOT / "experiments/kg_embeddings/results.json").read_text())["models"]
L += ["## KG embeddings, longer training (24,157 entities, test 31,267 triples)", "",
      "| Model | Epochs | MRR | Hits@1 | Hits@3 | Hits@10 | Substitution same-category@10 (random) |", "|---|---|---|---|---|---|---|"]
for k, nm in (("RotatE", "rotate"), ("ComplEx", "complex")):
    m = res[nm]["models"][k]
    o = old[k]
    L.append(f"| {k} (40 ep, before) | {o['epochs_trained']} | {o['mrr']:.3f} | {o['hits@1']:.3f} | {o['hits@3']:.3f} | {o['hits@10']:.3f} | {o['substitution_same_category@10']:.3f} ({o['substitution_random_baseline']:.3f}) |")
    L.append(f"| **{k} (long)** | {m['epochs_trained']} | {m['mrr']:.3f} | {m['hits@1']:.3f} | {m['hits@3']:.3f} | {m['hits@10']:.3f} | {m['substitution_same_category@10']:.3f} ({m['substitution_random_baseline']:.3f}) |")
L += ["", "MRR per relation (RotatE long / ComplEx long / popularity baseline):", "",
      "| Relation | RotatE | ComplEx | Popularity |", "|---|---|---|---|"]
pop = res["rotate"]["popularity_baseline"]
for rel in pop:
    L.append(f"| {rel} | {res['rotate']['models']['RotatE']['per_relation'][rel]['mrr']:.3f} | "
             f"{res['complex']['models']['ComplEx']['per_relation'][rel]['mrr']:.3f} | {pop[rel]['mrr']:.3f} |")
L += ["", "Longer training raises RotatE MRR from 0.034 to 0.173 and ComplEx from 0.0003 to 0.088 (ComplEx now trained "
      "with cross-entropy over all entities). The popularity baseline still wins on every relation, so these embeddings "
      "do not beat \"always predict the most common answer\" at link prediction. Where they do help is substitution: "
      "RotatE neighbours share the ingredient's food category 32% of the time versus 10% by chance.", ""]
(ROOT / "reports/week13_gpu_rerun.md").write_text("\n".join(L))
print("\n".join(L))
