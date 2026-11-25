"""Week 9 order probes: is an encoder invariant to ingredient order and
sensitive to instruction order?  (design: reports/week9_order_aware_research.md
sections 3.1-3.3 and Appendix B; this is a port of the /tmp/w9probe scripts.)

Inputs are 500 test-partition recipes (reservoir sample, seed 42) with at least
3 ingredients and 3 steps. For every recipe, deterministic perturbations from
``random.Random(42000 + i)``: 3 ingredient permutations, 3 full step
permutations (non-identity) and 3 adjacent swaps.

Measurements per model (frozen encoder, mean-pooled, max 512 tokens):
* **drift** = (1 - cos(original, perturbed)) / (1 - cos(original, nearest OTHER
  recipe)), median. Whole-recipe text is ``"<title> Ingredients: a, b
  Instructions: s1 s2"``; the single-view variants embed the ingredient list or
  the instruction text alone.
* **embedding scorer**: does cos(context, instructions) prefer the true order?
* **zero-shot MLM pseudo-likelihood**: with K shared random masks per recipe
  (rate 0.15, ``random.Random(7_000_000 + i*100 + k)``), is the true step order
  more likely than a shuffle? Recipes longer than 254 word-pieces are skipped.

Per-recipe arrays are kept so models can be compared with a paired bootstrap
(:func:`compare_models`, ``significance.paired_bootstrap`` machinery).
"""
from __future__ import annotations

import gzip
import json
import logging
import random
from collections.abc import Callable
from pathlib import Path

import numpy as np

from src.evaluation.significance import paired_bootstrap

logger = logging.getLogger("week9.order_probe")

N_DEFAULT = 500
KINDS = ("ing", "step", "adj")
MAXLEN = 512
SEED = 42


# ── sample + perturbations (torch-free) ───────────────────────────────────────

def sample_recipes(path: str | Path, n: int = N_DEFAULT, seed: int = SEED) -> dict:
    """Reservoir sample of eligible TEST-partition recipes."""
    from src.corpus.builder import _clean_ws, _ingredient_names

    rng = random.Random(seed)
    res: list[dict] = []
    seen = 0
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            if '"partition": "test"' not in line[:600]:
                continue
            row = json.loads(line)
            if row.get("partition") != "test":
                continue
            title = _clean_ws(row.get("title") or "")
            names = _ingredient_names(row)
            steps = [_clean_ws(s) for s in (row.get("instructions") or [])
                     if isinstance(s, str) and _clean_ws(s)]
            if not title or len(names) < 3 or len(steps) < 3:
                continue
            item = {"id": row.get("id"), "title": title, "ingredients": names, "steps": steps}
            seen += 1
            if len(res) < n:
                res.append(item)
            else:
                j = rng.randint(0, seen - 1)
                if j < n:
                    res[j] = item
    return {"n_eligible": seen, "recipes": res}


def load_sample(sample_path: str | Path, recipes_path: str | Path | None = None) -> list[dict]:
    p = Path(sample_path)
    if not p.exists():
        if recipes_path is None:
            raise FileNotFoundError(f"{p} missing and no recipes_path given")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(sample_recipes(recipes_path)))
    return json.loads(p.read_text())["recipes"]


def perm_nonid(n: int, rng: random.Random) -> list[int]:
    idx = list(range(n))
    while True:
        rng.shuffle(idx)
        if idx != list(range(n)):
            return list(idx)


def adj_swap(n: int, rng: random.Random) -> list[int]:
    i = rng.randrange(n - 1)
    idx = list(range(n))
    idx[i], idx[i + 1] = idx[i + 1], idx[i]
    return idx


def make_perturbations(recs: list[dict]) -> list[dict]:
    out = []
    for i, r in enumerate(recs):
        rng = random.Random(42_000 + i)
        ni, ns = len(r["ingredients"]), len(r["steps"])
        out.append({"ing": [perm_nonid(ni, rng) for _ in range(3)],
                    "step": [perm_nonid(ns, rng) for _ in range(3)],
                    "adj": [adj_swap(ns, rng) for _ in range(3)]})
    return out


def render(r: dict, ings: list[str], steps: list[str]) -> str:
    return f"{r['title']} Ingredients: {', '.join(ings)} Instructions: {' '.join(steps)}"


def _ap(lst, idx):
    return [lst[j] for j in idx]


def normalized_drift(cos_self: np.ndarray, base_nn_other: np.ndarray) -> np.ndarray:
    """(1 - cos) relative to the distance to the nearest other recipe."""
    return (1.0 - cos_self) / np.maximum(1.0 - base_nn_other, 1e-6)


# ── model-side measurements ───────────────────────────────────────────────────

def _embedder(tok, enc, dev):
    import torch

    @torch.no_grad()
    def embed(texts: list[str], maxlen: int = MAXLEN, bs: int = 32) -> np.ndarray:
        order = sorted(range(len(texts)), key=lambda k: len(texts[k]))
        out = np.zeros((len(texts), enc.config.hidden_size), dtype=np.float32)
        for s in range(0, len(texts), bs):
            ids = order[s:s + bs]
            b = tok([texts[k] for k in ids], truncation=True, max_length=maxlen,
                    padding=True, return_tensors="pt").to(dev)
            h = enc(**{k: v for k, v in b.items()
                       if k in ("input_ids", "attention_mask", "token_type_ids")}).last_hidden_state
            m = b["attention_mask"].unsqueeze(-1).to(h.dtype)
            e = torch.nn.functional.normalize((h * m).sum(1) / m.sum(1).clamp(min=1e-9), dim=-1)
            out[ids] = e.float().cpu().numpy()
        return out
    return embed


def _drift_block(embed, recs, P, kind, view, base, nn_other, fits):
    texts, owner = [], []
    for i, r in enumerate(recs):
        for idx in P[i][kind]:
            ings = _ap(r["ingredients"], idx) if kind == "ing" else r["ingredients"]
            steps = _ap(r["steps"], idx) if kind != "ing" else r["steps"]
            texts.append(render(r, ings, steps) if view == "full"
                         else ", ".join(ings) if view == "ing_only" else " ".join(steps))
            owner.append(i)
    owner = np.array(owner)
    E = embed(texts, maxlen=MAXLEN if view == "full" else 256)
    cos_self = (E * base[owner]).sum(1)
    drift = normalized_drift(cos_self, nn_other[owner])
    top1 = (E @ base.T).argmax(1) == owner
    m = fits[owner] if view == "full" else np.ones_like(owner, dtype=bool)
    # per-recipe mean over its 3 perturbations (paired unit for the bootstrap)
    per_recipe = drift.reshape(len(recs), -1).mean(1)
    return {"median_norm_drift": float(np.median(drift[m])),
            "mean_1_minus_cos": float((1 - cos_self[m]).mean()),
            "self_top1": float(top1[m].mean()), "n_pairs": int(m.sum()),
            "per_recipe_drift": per_recipe.tolist(),
            "per_recipe_fits": fits.tolist()}


def _mlm_order_scores(tok, lm, dev, recs, P, kind, K=10, rate=0.15, cap=254) -> dict:
    """Shared-mask pseudo-log-likelihood: true order vs one shuffle."""
    import torch

    mask_id = tok.mask_token_id
    diffs: dict[int, float] = {}
    with torch.no_grad():
        for i, r in enumerate(recs):
            step_ids = [tok(s, add_special_tokens=False)["input_ids"] for s in r["steps"]]
            if sum(len(x) for x in step_ids) > cap:
                continue
            units = [(s, o) for s, x in enumerate(step_ids) for o in range(len(x))]
            seqs = []
            for name, idx in (("orig", list(range(len(step_ids)))), ("pert", P[i][kind][0])):
                pos, ids = {}, [tok.cls_token_id]
                for s in idx:
                    for o, t in enumerate(step_ids[s]):
                        pos[(s, o)] = len(ids)
                        ids.append(t)
                ids.append(tok.sep_token_id)
                for k in range(K):
                    rr = random.Random(7_000_000 + i * 100 + k)
                    chosen = rr.sample(units, max(1, int(round(rate * len(units)))))
                    x = list(ids)
                    pp = [pos[u] for u in chosen]
                    for p in pp:
                        x[p] = mask_id
                    seqs.append((name, x, pp, [ids[p] for p in pp]))
            L = max(len(s[1]) for s in seqs)
            inp = torch.full((len(seqs), L), tok.pad_token_id, dtype=torch.long)
            att = torch.zeros((len(seqs), L), dtype=torch.long)
            for j, (_, x, _, _) in enumerate(seqs):
                inp[j, :len(x)] = torch.tensor(x)
                att[j, :len(x)] = 1
            logits = lm(input_ids=inp.to(dev), attention_mask=att.to(dev)).logits
            sc = {"orig": 0.0, "pert": 0.0}
            for j, (name, _, pp, tt) in enumerate(seqs):
                lp = torch.log_softmax(logits[j, pp].float(), -1)
                sc[name] += float(lp[torch.arange(len(pp)), torch.tensor(tt, device=lp.device)].sum())
            diffs[i] = sc["orig"] - sc["pert"]
    idx = sorted(diffs)
    d = np.array([diffs[i] for i in idx])
    correct = np.where(d > 0, 1.0, np.where(d == 0, 0.5, 0.0))
    return {"acc": float(correct.mean()) if len(d) else float("nan"), "n": len(d),
            "mean_logp_diff": float(d.mean()) if len(d) else float("nan"),
            "recipe_idx": idx, "correct": correct.tolist()}


def run_order_probe(model_key: str, recs: list[dict], *, device=None, mlm: bool = True,
                    dtype: str = "float16") -> dict:
    import torch

    from src.evaluation.encode import pick_device
    from src.evaluation.model_registry import get_model_spec, load_model_and_tokenizer

    dev = device or pick_device()
    tok, lm = load_model_and_tokenizer(get_model_spec(model_key))
    lm = lm.to(getattr(torch, dtype)).to(dev).eval()
    enc = lm.base_model
    embed = _embedder(tok, enc, dev)
    P = make_perturbations(recs)
    N = len(recs)
    texts0 = [render(r, r["ingredients"], r["steps"]) for r in recs]
    fits = np.array([len(tok(t)["input_ids"]) <= MAXLEN for t in texts0])
    res: dict = {"model": model_key, "n": N, "n_fit": int(fits.sum())}
    E0 = embed(texts0)
    S = E0 @ E0.T
    nn0 = np.where(np.eye(N, dtype=bool), -9, S).max(1)
    res["mean_cos_nearest_other"] = float(nn0.mean())
    for kind in KINDS:
        res[f"full_{kind}"] = _drift_block(embed, recs, P, kind, "full", E0, nn0, fits)
    ing_base = embed([", ".join(r["ingredients"]) for r in recs], maxlen=256)
    ins_base = embed([" ".join(r["steps"]) for r in recs], maxlen=256)
    nn_ing = np.where(np.eye(N, dtype=bool), -9, ing_base @ ing_base.T).max(1)
    nn_ins = np.where(np.eye(N, dtype=bool), -9, ins_base @ ins_base.T).max(1)
    all_fit = np.ones(N, dtype=bool)
    res["ingview_ing"] = _drift_block(embed, recs, P, "ing", "ing_only", ing_base, nn_ing, all_fit)
    res["instrview_step"] = _drift_block(embed, recs, P, "step", "instr_only", ins_base, nn_ins, all_fit)
    res["instrview_adj"] = _drift_block(embed, recs, P, "adj", "instr_only", ins_base, nn_ins, all_fit)
    ctx = embed([f"{r['title']} Ingredients: {', '.join(r['ingredients'])}" for r in recs], maxlen=256)
    zs = {}
    for kind in ("step", "adj"):
        e_p = embed([" ".join(_ap(r["steps"], P[i][kind][0])) for i, r in enumerate(recs)], maxlen=256)
        so, sp = (ctx * ins_base).sum(1), (ctx * e_p).sum(1)
        c = np.where(so > sp, 1.0, np.where(so == sp, 0.5, 0.0))
        zs[kind] = {"acc": float(c.mean()), "correct": c.tolist()}
    res["zeroshot_emb"] = zs
    if mlm:
        res["zeroshot_mlm"] = {k: _mlm_order_scores(tok, lm, dev, recs, P, k) for k in ("step", "adj")}
    del lm, enc
    return res


# ── paired comparison ─────────────────────────────────────────────────────────

def _median_fn(arr: np.ndarray, mask: np.ndarray | None = None) -> Callable[[np.ndarray], float]:
    def f(idx: np.ndarray) -> float:
        v = arr[idx]
        if mask is not None:
            v = v[mask[idx]]
        return float(np.median(v)) if len(v) else float("nan")
    return f


def _acc_series(block: dict, n: int) -> np.ndarray:
    """Accuracy vector over all n recipes (NaN where the recipe was skipped)."""
    out = np.full(n, np.nan)
    for i, c in zip(block["recipe_idx"], block["correct"], strict=True):
        out[i] = c
    return out


def compare_models(a: dict, b: dict, *, n_resamples: int = 2000, seed: int = 1) -> dict:
    """Paired bootstrap over recipes of (A - B) for each order measurement."""
    out = {}
    n = a["n"]
    for name in ("full_ing", "full_step", "full_adj", "ingview_ing", "instrview_step", "instrview_adj"):
        xa = np.array(a[name]["per_recipe_drift"])
        xb = np.array(b[name]["per_recipe_drift"])
        mask = np.array(a[name]["per_recipe_fits"]) & np.array(b[name]["per_recipe_fits"])
        r = paired_bootstrap(_median_fn(xa, mask), _median_fn(xb, mask), n,
                             model_a=a["model"], model_b=b["model"],
                             metric_name=f"median_norm_drift[{name}]",
                             n_resamples=n_resamples, seed=seed)
        out[f"drift:{name}"] = r.as_dict()
    for kind in ("step", "adj"):
        ca = np.array(a["zeroshot_emb"][kind]["correct"])
        cb = np.array(b["zeroshot_emb"][kind]["correct"])
        r = paired_bootstrap(lambda i, c=ca: float(c[i].mean()), lambda i, c=cb: float(c[i].mean()), n,
                             model_a=a["model"], model_b=b["model"],
                             metric_name=f"emb_order_acc[{kind}]", n_resamples=n_resamples, seed=seed)
        out[f"emb_acc:{kind}"] = r.as_dict()
        if "zeroshot_mlm" in a and "zeroshot_mlm" in b:
            xa = _acc_series(a["zeroshot_mlm"][kind], n)
            xb = _acc_series(b["zeroshot_mlm"][kind], n)
            both = ~np.isnan(xa) & ~np.isnan(xb)
            keep = np.flatnonzero(both)
            if len(keep):
                r = paired_bootstrap(lambda i, x=xa[keep]: float(x[i].mean()),
                                     lambda i, x=xb[keep]: float(x[i].mean()), len(keep),
                                     model_a=a["model"], model_b=b["model"],
                                     metric_name=f"mlm_pll_order_acc[{kind}]",
                                     n_resamples=n_resamples, seed=seed)
                out[f"mlm_acc:{kind}"] = r.as_dict()
    return out
