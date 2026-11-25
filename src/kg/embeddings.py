"""KG embeddings with PyKEEN (Week 12): link prediction + ingredient-substitution probe.

Run:  python -m src.kg.embeddings --kg knowledge_graph/triples/kg_20k.nt --epochs 40
Writes experiments/kg_embeddings/{results.json, neighbors.json}.

Training graph (clean, non-reified): containsIngredient, belongsToCuisine,
recipeUsesProcess (derived: recipe -> step -> process), hasDietaryAttribute,
ingredient rdf:type -> category.  Ingredients seen in < --min-count recipes are
dropped.  Metrics are filtered rank-based (MRR, Hits@1/3/10), overall and per relation.
Substitution framing: nearest ingredients in embedding space, scored by
(a) same FoodCategory@10 vs a random baseline.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FOS = "http://foodobert.org/ontology#"
LINE = re.compile(r"^<([^>]*)> <([^>]*)> <([^>]*)> \.$")
KEEP = {FOS + "containsIngredient", FOS + "belongsToCuisine", FOS + "hasDietaryAttribute"}
TYPE = "http://www.w3.org/1999/02/22-rdf-syntax-ns#type"
CATEGORIES = {FOS + c for c in (
    "Meat Seafood Dairy Egg Honey AnimalDerivedOther SpiceHerb OilFat Sweetener Legume NutSeed "
    "Grain Fruit Vegetable Beverage Condiment BakingIngredient OtherFood").split()}


def load_triples(path: Path, min_count: int) -> list[tuple[str, str, str]]:
    triples, step_recipe, ing_count = [], {}, Counter()
    step_procs = defaultdict(set)
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            m = LINE.match(line)
            if not m:
                continue
            s, p, o = m.groups()
            if p in KEEP:
                triples.append((s, p.split("#")[-1], o))
                if p == FOS + "containsIngredient":
                    ing_count[o] += 1
            elif p == TYPE and o in CATEGORIES and "/ontology#ing_" in s:
                triples.append((s, "hasCategory", o))
            elif p == FOS + "hasStep":
                step_recipe[o] = s
            elif p == FOS + "usesProcess":
                step_procs[s].add(o)
    for st, procs in step_procs.items():
        r = step_recipe.get(st)
        if r:
            for pr in procs:
                triples.append((r, "recipeUsesProcess", pr))
    triples = list(set(triples))
    keep_ing = {i for i, c in ing_count.items() if c >= min_count}
    out = []
    for s, p, o in triples:
        if p == "containsIngredient" and o not in keep_ing:
            continue
        if p == "hasCategory" and s not in keep_ing:
            continue
        out.append((s, p, o))
    return out


def per_relation_metrics(model, tf_test, tf_all_mapped, evaluator_cls, batch):
    """Filtered rank metrics on the test triples, split by relation."""
    rel_ids = tf_test.mapped_triples[:, 1].unique().tolist()
    id_to_rel = {v: k for k, v in tf_test.relation_to_id.items()}
    out = {}
    for rid in rel_ids:
        sub = tf_test.mapped_triples[tf_test.mapped_triples[:, 1] == rid]
        if len(sub) < 20:
            continue
        ev = evaluator_cls()
        res = ev.evaluate(model=model, mapped_triples=sub, batch_size=batch,
                          additional_filter_triples=tf_all_mapped, use_tqdm=False)
        out[id_to_rel[rid]] = {
            "n_test": int(len(sub)),
            "mrr": round(res.get_metric("both.realistic.inverse_harmonic_mean_rank"), 4),
            "hits@1": round(res.get_metric("both.realistic.hits_at_1"), 4),
            "hits@3": round(res.get_metric("both.realistic.hits_at_3"), 4),
            "hits@10": round(res.get_metric("both.realistic.hits_at_10"), 4),
        }
    return out


def popularity_baseline(train, val, test) -> dict:
    """Rank tails by how often they appear as tail of the relation in train (filtered, realistic ties)."""
    import torch
    n_ent = train.num_entities
    allm = torch.cat([train.mapped_triples, val.mapped_triples, test.mapped_triples]).numpy()
    tr = train.mapped_triples.numpy()
    id_to_rel = {v: k for k, v in train.relation_to_id.items()}
    known = defaultdict(set)
    for h, r, t in allm:
        known[(h, r)].add(t)
    out = {}
    for rid, rname in id_to_rel.items():
        cnt = np.bincount(tr[tr[:, 1] == rid][:, 2], minlength=n_ent).astype(float)
        sub = test.mapped_triples.numpy()
        sub = sub[sub[:, 1] == rid]
        if len(sub) < 20:
            continue
        ranks = []
        for h, _, t in sub:
            others = np.array([x for x in known[(h, rid)] if x != t], dtype=int)
            c = cnt.copy()
            if len(others):
                c[others] = -1.0
            better, tie = (c > cnt[t]).sum(), (c == cnt[t]).sum() - 1
            ranks.append(1 + better + tie / 2)
        r = np.array(ranks)
        out[rname] = {"n_test": int(len(r)), "mrr": round(float((1 / r).mean()), 4),
                      "hits@1": round(float((r <= 1).mean()), 4), "hits@3": round(float((r <= 3).mean()), 4),
                      "hits@10": round(float((r <= 10).mean()), 4)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kg", default=str(ROOT / "knowledge_graph/triples/kg_20k.nt"))
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--min-count", type=int, default=3)
    ap.add_argument("--models", default="RotatE,ComplEx")
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--negs", type=int, default=16)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--freq", type=int, default=10)
    ap.add_argument("--out-name", default="results.json")
    a = ap.parse_args()
    import torch
    from pykeen.evaluation import RankBasedEvaluator
    from pykeen.pipeline import pipeline
    from pykeen.triples import TriplesFactory

    out_dir = ROOT / "experiments/kg_embeddings"
    out_dir.mkdir(parents=True, exist_ok=True)
    triples = load_triples(Path(a.kg), a.min_count)
    arr = np.array(triples, dtype=str)
    tf = TriplesFactory.from_labeled_triples(arr)
    train, val, test = tf.split([0.8, 0.1, 0.1], random_state=a.seed)
    info = {"triples": len(triples), "entities": tf.num_entities, "relations": tf.num_relations,
            "relation_counts": dict(Counter(t[1] for t in triples)),
            "train": train.num_triples, "val": val.num_triples, "test": test.num_triples}
    print(json.dumps(info, indent=1))
    results = {"graph": info, "models": {}, "popularity_baseline": popularity_baseline(train, val, test)}
    print("popularity baseline:", json.dumps(results["popularity_baseline"]))
    cats = {}
    for s, p, o in triples:
        if p == "hasCategory":
            cats[s] = o
    for name in a.models.split(","):
        kwargs = dict(model=name, training=train, validation=val, testing=test, random_seed=a.seed,
                      device=a.device, model_kwargs={"embedding_dim": a.dim},
                      training_kwargs={"num_epochs": a.epochs, "batch_size": a.batch, "use_tqdm": False},
                      optimizer="Adam", optimizer_kwargs={"lr": a.lr},
                      negative_sampler_kwargs={"num_negs_per_pos": a.negs},
                      evaluator_kwargs={"filtered": True}, evaluation_kwargs={"batch_size": 256, "use_tqdm": False},
                      stopper="early", stopper_kwargs={"frequency": a.freq, "patience": a.patience, "relative_delta": 0.002})
        if name == "RotatE":
            kwargs["loss"] = "NSSALoss"
            kwargs["loss_kwargs"] = {"margin": 9.0, "adversarial_temperature": 1.0}
        else:
            # ComplEx: 1-to-all training with cross-entropy (the stable recipe; sampled Softplus failed before)
            kwargs["loss"] = "CrossEntropyLoss"
            kwargs["training_loop"] = "lcwa"
            kwargs.pop("negative_sampler_kwargs", None)
        res = pipeline(**kwargs)
        mr = res.metric_results
        m = {"mrr": round(mr.get_metric("both.realistic.inverse_harmonic_mean_rank"), 4),
             "hits@1": round(mr.get_metric("both.realistic.hits_at_1"), 4),
             "hits@3": round(mr.get_metric("both.realistic.hits_at_3"), 4),
             "hits@10": round(mr.get_metric("both.realistic.hits_at_10"), 4),
             "epochs_trained": len(res.losses)}
        all_mapped = torch.cat([train.mapped_triples, val.mapped_triples, test.mapped_triples])
        m["per_relation"] = per_relation_metrics(res.model, test, all_mapped, RankBasedEvaluator, 256)
        # ---- substitution probe: nearest ingredients, same-category@10 ----
        ent = res.model.entity_representations[0](indices=None).detach().cpu()
        ent = torch.view_as_real(ent).flatten(1) if ent.is_complex() else ent
        ent = torch.nn.functional.normalize(ent, dim=1).numpy()
        e2id = tf.entity_to_id
        ings = [e for e in cats if e in e2id]
        ids = np.array([e2id[e] for e in ings])
        mat = ent[ids]
        counts = Counter(o for s, p, o in triples if p == "containsIngredient")
        probe = [i for i, _ in counts.most_common(400) if i in e2id and i in cats][:300]
        same, neigh = [], {}
        cat_arr = np.array([cats[e] for e in ings])
        base = np.mean([np.mean(cat_arr == c) for c in cat_arr[np.random.default_rng(0).integers(0, len(cat_arr), 500)]])
        for e in probe:
            v = ent[e2id[e]]
            sims = mat @ v
            order = np.argsort(-sims)
            top = [ings[j] for j in order[1:11]]
            same.append(np.mean([cats[t] == cats[e] for t in top]))
            if len(neigh) < 40:
                neigh[e.split("ing_")[-1]] = [t.split("ing_")[-1] for t in top[:5]]
        m["substitution_same_category@10"] = round(float(np.mean(same)), 4)
        m["substitution_random_baseline"] = round(float(base), 4)
        m["neighbors_sample"] = neigh
        results["models"][name] = m
        print(name, {k: v for k, v in m.items() if k not in ("per_relation", "neighbors_sample")})
        (out_dir / a.out_name).write_text(json.dumps(results, indent=1))
    print("done")


if __name__ == "__main__":
    main()
