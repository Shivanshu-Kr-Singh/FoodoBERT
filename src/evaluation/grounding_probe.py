"""Frozen-encoder grounding / replaced-ingredient probe (Phase 3 / P2 evidence).

P2 trains two auxiliary heads, but those heads exist only for the P2 model, so
their accuracy cannot be compared with other models. This probe applies the SAME
task to every model with the SAME recipe: freeze the encoder, extract span-pooled
features for each example on held-out TEST recipes, fit a fresh logistic head on
a recipe-disjoint train split, and score the rest. A model whose frozen
representations already encode "which ingredient does this step use" or "does
this ingredient belong in this step" scores higher regardless of any head it
carried.

Examples come from :mod:`src.training.grounding` (the training-time builders),
using the TEST partition only, so no model saw these recipes during any Phase-3
continuation (the multiview corpus is train/val only).

Metrics are ROC-AUC (threshold-free, robust to the class imbalance — most list
items are NOT used by a given step, and only about half the swap examples contain
a swap) with bootstrap CIs and paired AUC differences between models on the same
held-out rows.

Known limit, stated up front: a head can partly exploit ingredient-name priors
(salt/water are mentioned often) without reading the step, which raises every
model's absolute level. The between-model differences, on identical rows, are the
evidence; absolute AUC is not a measure of grounding by itself.
"""

from __future__ import annotations

import gzip
import json
import logging
import random
from pathlib import Path

import numpy as np

from src.evaluation.significance import BootstrapCI, PairedBootstrapResult, paired_bootstrap
from src.training import grounding as grd

logger = logging.getLogger("phase3.grounding_probe")
RECIPES_CLEAN_PATH = "data/processed/recipes_clean.jsonl.gz"


def sample_test_records(n: int, *, seed: int = 42, max_scan: int | None = None,
                        recipes_clean_path: str | Path = RECIPES_CLEAN_PATH) -> list[dict]:
    """Reservoir-sample ``n`` TEST-partition recipes as ``{"id","ingredients","steps"}``
    (≥3 usable ingredient names and ≥1 step)."""
    rng = random.Random(seed)
    reservoir: list[dict] = []
    seen = scanned = 0
    with gzip.open(recipes_clean_path, "rt", encoding="utf-8") as fh:
        for line in fh:
            if max_scan is not None and scanned >= max_scan:
                break
            scanned += 1
            row = json.loads(line)
            if row.get("partition") != "test":
                continue
            names = grd.clean_names(row.get("ner"))
            steps = [s for s in (row.get("instructions") or []) if isinstance(s, str) and s.strip()]
            if len(names) < 3 or not steps:
                continue
            item = {"id": row.get("id"), "ingredients": names, "steps": steps}
            seen += 1
            if len(reservoir) < n:
                reservoir.append(item)
            else:
                j = rng.randint(0, seen - 1)
                if j < n:
                    reservoir[j] = item
    return reservoir


def build_examples(records: list[dict], *, seed: int = 42, p_swap: float = 0.5) -> dict:
    """``{"ground": [(recipe_id, example)], "swap": [...]}`` — one example of each
    kind per recipe where buildable, seeded per recipe so it is reproducible."""
    out = {"ground": [], "swap": []}
    for rec in records:
        for kind in ("ground", "swap"):
            rng = random.Random(f"{seed}-{rec['id']}-{kind}")
            ex = grd.build_example(rec, rng, kind, p_swap=p_swap)
            if ex is not None:
                out[kind].append((rec["id"], ex))
    return out


def split_ids(ids: list, *, test_frac: float = 0.3, seed: int = 42) -> set:
    """Recipe ids held out for testing (recipe-disjoint split)."""
    uniq = sorted(set(ids), key=str)
    random.Random(seed).shuffle(uniq)
    return set(uniq[:max(1, int(round(len(uniq) * test_frac)))])


def auc(y: np.ndarray, score: np.ndarray) -> float:
    """ROC-AUC via the rank statistic (average ranks for ties); 0.5 if a class is absent.
    Vectorised: this is called ~10^5 times inside the paired bootstraps."""
    from scipy.stats import rankdata

    y = np.asarray(y).astype(bool)
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    ranks = rankdata(score)
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def _features(tokenizer, encoder, items, kind, device, autocast_ctx, batch_size=32,
              max_length=192):
    """Feature rows + labels + recipe ids for one kind, from a frozen encoder."""
    import torch

    feats, labels, rids = [], [], []
    encoder.eval()
    with torch.no_grad():
        for s in range(0, len(items), batch_size):
            chunk = items[s:s + batch_size]
            enc = [grd.encode_example(tokenizer, ex, max_length) for _, ex in chunk]
            batch = {k: v.to(device) for k, v in grd.collate(enc, tokenizer.pad_token_id).items()}
            with autocast_ctx():
                hidden = encoder(input_ids=batch["input_ids"],
                                 attention_mask=batch["attention_mask"]).last_hidden_state
            hidden = hidden.float()
            ones = torch.ones(hidden.shape[0], 1, dtype=torch.bool, device=hidden.device)
            if kind == "ground":
                h = grd.span_pool(hidden, batch["ing_spans"], batch["ing_valid"])
                sv = grd.span_pool(hidden, batch["step_span"][:, None, :], ones)
                f = torch.cat([h, sv.expand_as(h), h * sv], dim=-1)
                ok, y = batch["ing_valid"], batch["ing_labels"]
            else:
                m = grd.span_pool(hidden, batch["mention_spans"], batch["mention_valid"])
                ctx = grd.span_pool(hidden, batch["list_span"][:, None, :], ones)
                f = torch.cat([m, m * ctx], dim=-1)
                ok, y = batch["mention_valid"], batch["mention_labels"]
            for r in range(f.shape[0]):
                sel = ok[r]
                if sel.any():
                    feats.append(f[r][sel].cpu().numpy())
                    labels.append(y[r][sel].cpu().numpy())
                    rids += [chunk[r][0]] * int(sel.sum())
    return np.concatenate(feats), np.concatenate(labels), rids


def run_grounding_probe(model_keys: list[str], examples: dict, *, test_frac: float = 0.3,
                        split_seed: int = 42, n_resamples: int = 1000, ci: float = 0.95,
                        bootstrap_seed: int = 1, head_seed: int = 42,
                        pairs: list[tuple[str, str]] | None = None) -> dict:
    """Per model: frozen features -> logistic head -> held-out AUC (+CI), and paired
    AUC differences on the identical held-out rows for ``pairs`` (default: every
    pair; pass the matched-control contrasts only when many models are scored,
    since each paired bootstrap resample costs two AUC evaluations)."""
    import contextlib

    import torch
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    from src.evaluation.encode import load_encoder, pick_device

    device = pick_device()

    def autocast_ctx():
        return (torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda"
                else contextlib.nullcontext())

    per_model: dict[str, dict] = {}
    scores: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
    for mk in model_keys:
        logger.info("Grounding probe: %s", mk)
        tokenizer, encoder = load_encoder(mk)
        encoder.to(device)
        per_model[mk] = {}
        for kind in ("ground", "swap"):
            items = examples[kind]
            test_ids = split_ids([i for i, _ in items], test_frac=test_frac, seed=split_seed)
            x, y, rids = _features(tokenizer, encoder, items, kind, device, autocast_ctx)
            is_test = np.array([r in test_ids for r in rids])
            scaler = StandardScaler().fit(x[~is_test])
            clf = LogisticRegression(max_iter=300, C=0.1, random_state=head_seed)
            clf.fit(scaler.transform(x[~is_test]), y[~is_test])
            sc = clf.decision_function(scaler.transform(x[is_test]))
            yt = y[is_test]
            scores[(mk, kind)] = (yt, sc)
            rng = np.random.default_rng(bootstrap_seed)
            boots = np.array([auc(yt[i], sc[i]) for i in
                              (rng.integers(0, len(yt), len(yt)) for _ in range(n_resamples))])
            a = 1.0 - ci
            per_model[mk][kind] = BootstrapCI(
                point=auc(yt, sc), mean=float(boots.mean()), std=float(boots.std(ddof=1)),
                lo=float(np.percentile(boots, 100 * a / 2)),
                hi=float(np.percentile(boots, 100 * (1 - a / 2))),
                ci=ci, n_resamples=n_resamples, n_units=len(yt)).as_dict()
            per_model[mk][kind]["positive_rate"] = round(float(yt.mean()), 4)
        del encoder

    if pairs is None:
        want = [(a_, b_) for i, a_ in enumerate(model_keys) for b_ in model_keys[i + 1:]]
    else:
        want = [(a_, b_) for a_, b_ in pairs if a_ in model_keys and b_ in model_keys]
    pairs_out: dict[str, list[dict]] = {"ground": [], "swap": []}
    for kind in ("ground", "swap"):
        for a_, b_ in want:
            ya, sa = scores[(a_, kind)]
            yb, sb = scores[(b_, kind)]
            assert np.array_equal(ya, yb), "models scored different held-out rows"
            res: PairedBootstrapResult = paired_bootstrap(
                lambda idx, ya=ya, sa=sa: auc(ya[idx], sa[idx]),
                lambda idx, yb=yb, sb=sb: auc(yb[idx], sb[idx]),
                len(ya), model_a=a_, model_b=b_, metric_name=f"{kind}_auc",
                n_resamples=n_resamples, ci=ci, seed=bootstrap_seed)
            pairs_out[kind].append(res.as_dict())
    return {"n_ground": len(examples["ground"]), "n_swap": len(examples["swap"]),
            "per_model": per_model, "paired_auc": pairs_out, "n_resamples": n_resamples, "ci": ci}
