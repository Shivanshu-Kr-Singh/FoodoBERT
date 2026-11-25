"""CaT-Bench step-dependency probe (vanyacohen/CaT-Bench, MIT; arXiv 2406.15823).

Each row asks whether two steps of a recipe plan are *dependent*, i.e. whether
the earlier one must happen before the later one. Facts verified on the data
(see reports/week9_oa_results.md):

* ``origin_text`` is the LATER step, ``destination_text`` the EARLIER one; the
  label is True when a directed dependency path exists between them.
* One row per pair, labels balanced 50/50. The released data has no separate
  before/after rows, so both phrasings are built here.

Protocol (encoder fine-tuning, our own; the paper only evaluated LLMs):
``[CLS] plan [SEP] step_x [SEP] step_y [SEP]``. The *before* presentation puts
the earlier step first, the *after* presentation the later step first. The
label is the same for both (a dependency is symmetric under restatement), so
**temporal consistency** here is the fraction of pairs whose predicted label
agrees across the two presentations. This is an analogue of the paper's metric
(which compares answers to "must A happen before B?" vs "must B happen after
A?"), not an identical one.

Evaluation is recipe-grouped k-fold over all three released splits (288
recipes), out-of-fold predictions, macro F1 with a recipe-level (cluster)
paired bootstrap.
"""
from __future__ import annotations

import json
import logging
import random
from pathlib import Path

import numpy as np

from src.evaluation.significance import paired_bootstrap

logger = logging.getLogger("week9.catbench")

STEP_CHARS = 300


# ── data (torch-free) ─────────────────────────────────────────────────────────

def load_catbench(root: str | Path) -> list[dict]:
    """All splits, de-duplicated; pairs with conflicting labels are dropped."""
    seen: dict[tuple, bool] = {}
    conflict: set[tuple] = set()
    rows: dict[tuple, dict] = {}
    for split in ("train", "val", "test"):
        p = Path(root) / f"{split}.jsonl"
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            key = (r["title"], r["origin_text"], r["destination_text"])
            lab = bool(r["label"])
            if key in seen and seen[key] != lab:
                conflict.add(key)
            seen[key] = lab
            rows.setdefault(key, {"title": r["title"], "steps": r["steps"],
                                  "later": r["origin_text"], "earlier": r["destination_text"],
                                  "label": int(lab)})
    return [v for k, v in rows.items() if k not in conflict]


def assign_folds(rows: list[dict], k: int = 5, seed: int = 42) -> np.ndarray:
    """Fold id per row; all rows of a recipe (title) share a fold."""
    titles = sorted({r["title"] for r in rows})
    random.Random(seed).shuffle(titles)
    fold_of = {t: i % k for i, t in enumerate(titles)}
    return np.array([fold_of[r["title"]] for r in rows])


def plan_text(r: dict) -> str:
    return " ".join(s.strip() for s in r["steps"])


def pair_text(r: dict, presentation: str, sep: str) -> str:
    a, b = r["earlier"][:STEP_CHARS], r["later"][:STEP_CHARS]
    if presentation == "after":
        a, b = b, a
    return f"{a} {sep} {b}"


def macro_f1(y: np.ndarray, pred: np.ndarray) -> float:
    f = []
    for c in (0, 1):
        tp = float(((pred == c) & (y == c)).sum())
        fp = float(((pred == c) & (y != c)).sum())
        fn = float(((pred != c) & (y == c)).sum())
        d = 2 * tp + fp + fn
        f.append(2 * tp / d if d else 0.0)
    return float(np.mean(f))


def consistency(pred_before: np.ndarray, pred_after: np.ndarray) -> float:
    return float((pred_before == pred_after).mean())


# ── fine-tuning ───────────────────────────────────────────────────────────────

def _encode(tok, rows, presentation, max_len):
    return tok([plan_text(r) for r in rows],
               [pair_text(r, presentation, tok.sep_token) for r in rows],
               truncation="only_first", max_length=max_len, padding=True, return_tensors="pt")


def finetune_fold(model_key: str, train_rows, test_rows, *, epochs=2, lr=3e-5, batch_size=16,
                  max_len=320, seed=42, device=None) -> dict:
    """Train on both presentations of ``train_rows``; return p(dependent) for the
    before/after presentations of ``test_rows``."""
    import torch
    from torch import nn

    from src.evaluation.encode import load_encoder, pick_device

    dev = device or pick_device()
    torch.manual_seed(seed)
    tok, enc = load_encoder(model_key)
    enc.to(dev)
    head = nn.Sequential(nn.Dropout(0.1), nn.Linear(enc.config.hidden_size, 2)).to(dev)
    params = list(enc.parameters()) + list(head.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    examples = [(r, p) for r in train_rows for p in ("before", "after")]
    steps_total = epochs * ((len(examples) + batch_size - 1) // batch_size)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / (0.1 * steps_total), max(0.0, (steps_total - s) / (0.9 * steps_total))))
    use_bf16 = dev.type == "cuda"
    rng = random.Random(seed)

    def fwd(batch):
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=use_bf16):
            h = enc(**batch).last_hidden_state[:, 0]
            return head(h).float()

    enc.train()
    head.train()
    for _ in range(epochs):
        rng.shuffle(examples)
        for s in range(0, len(examples), batch_size):
            chunk = examples[s:s + batch_size]
            b = {k: v.to(dev) for k, v in tok(
                [plan_text(r) for r, _ in chunk],
                [pair_text(r, p, tok.sep_token) for r, p in chunk],
                truncation="only_first", max_length=max_len, padding=True, return_tensors="pt").items()}
            y = torch.tensor([r["label"] for r, _ in chunk], device=dev)
            loss = nn.functional.cross_entropy(fwd(b), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
    enc.eval()
    head.eval()
    out = {}
    with torch.no_grad():
        for p in ("before", "after"):
            probs = []
            for s in range(0, len(test_rows), 64):
                b = {k: v.to(dev) for k, v in _encode(tok, test_rows[s:s + 64], p, max_len).items()}
                probs.append(torch.softmax(fwd(b), -1)[:, 1].cpu().numpy())
            out[p] = np.concatenate(probs)
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return out


def run_catbench(model_key: str, rows: list[dict], *, k=5, folds_to_run=None, **kw) -> dict:
    folds = assign_folds(rows, k)
    pb = np.full(len(rows), np.nan)
    pa = np.full(len(rows), np.nan)
    for f in (folds_to_run if folds_to_run is not None else range(k)):
        tr = [r for r, g in zip(rows, folds, strict=True) if g != f]
        te_idx = np.flatnonzero(folds == f)
        out = finetune_fold(model_key, tr, [rows[i] for i in te_idx], **kw)
        pb[te_idx], pa[te_idx] = out["before"], out["after"]
        logger.info("%s fold %d done", model_key, f)
    done = ~np.isnan(pb)
    y = np.array([r["label"] for r in rows])
    return summarize(model_key, y, pb, pa, [r["title"] for r in rows], done)


def summarize(model_key, y, pb, pa, titles, done) -> dict:
    d = np.flatnonzero(done)
    b, a = (pb[d] > 0.5).astype(int), (pa[d] > 0.5).astype(int)
    return {"model": model_key, "n": int(len(d)), "y": y[d].tolist(),
            "pred_before": b.tolist(), "pred_after": a.tolist(),
            "titles": [titles[i] for i in d],
            "macro_f1_before": macro_f1(y[d], b), "macro_f1_after": macro_f1(y[d], a),
            "consistency": consistency(b, a),
            "accuracy_before": float((b == y[d]).mean())}


# ── paired comparison (cluster bootstrap over recipes) ────────────────────────

def _recipe_index(titles: list[str]):
    uniq = sorted(set(titles))
    pos = {t: i for i, t in enumerate(uniq)}
    groups = [[] for _ in uniq]
    for i, t in enumerate(titles):
        groups[pos[t]].append(i)
    return [np.array(g) for g in groups]


def compare_catbench(a: dict, b: dict, *, n_resamples=2000, seed=1) -> dict:
    """Paired bootstrap over RECIPES (rows of one recipe are not independent)."""
    if a["titles"] != b["titles"]:
        raise ValueError("models were scored on different rows")
    groups = _recipe_index(a["titles"])
    y = np.array(a["y"])
    out = {}

    def metric(res, which):
        pb, pa = np.array(res["pred_before"]), np.array(res["pred_after"])

        def f(idx):
            rows = np.concatenate([groups[g] for g in idx])
            return macro_f1(y[rows], pb[rows]) if which == "f1" else consistency(pb[rows], pa[rows])
        return f
    for which, name in (("f1", "macro_f1"), ("cons", "temporal_consistency")):
        r = paired_bootstrap(metric(a, which), metric(b, which), len(groups),
                             model_a=a["model"], model_b=b["model"], metric_name=name,
                             n_resamples=n_resamples, seed=seed)
        out[name] = r.as_dict()
    return out
