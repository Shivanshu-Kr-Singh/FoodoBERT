"""Week 14 cheap honesty checks on the NER head (inference only, no training).

Checks: per-cuisine audit (weak cuisine labels), token-level ECE, perturbation
robustness, span-level error taxonomy. Metric helpers are pure functions so
they can be unit-tested without a model. Run:

    python -m src.evaluation.honesty_checks --model models/foodobert_v1_ner_small
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

from src.evaluation.gold_ner import SILVER_LABELS, bio_to_spans, load_gold_test, span_prf

WEAK_CUISINE_PATH = "annotations/culinary_ner/silver/weak_cuisine.jsonl.gz"
OUT_MD = "evaluation/honesty_checks.md"
OUT_JSON = "evaluation/honesty_checks.json"
SEED = 13


# ── pure metric helpers ──────────────────────────────────────────────────────
def expected_calibration_error(confidences, correct, n_bins: int = 10) -> tuple[float, list[dict]]:
    """ECE with equal-width bins on (0,1]. Returns (ece, reliability rows)."""
    n = len(confidences)
    if n != len(correct):
        raise ValueError("length mismatch")
    bins: list[list[tuple[float, int]]] = [[] for _ in range(n_bins)]
    for c, ok in zip(confidences, correct):
        idx = min(max(math.ceil(round(c * n_bins, 9)) - 1, 0), n_bins - 1)
        bins[idx].append((c, int(bool(ok))))
    ece, rows = 0.0, []
    for i, b in enumerate(bins):
        if not b:
            rows.append({"bin": f"({i / n_bins:.1f},{(i + 1) / n_bins:.1f}]", "n": 0,
                         "confidence": None, "accuracy": None})
            continue
        conf = sum(c for c, _ in b) / len(b)
        acc = sum(o for _, o in b) / len(b)
        ece += len(b) / n * abs(acc - conf)
        rows.append({"bin": f"({i / n_bins:.1f},{(i + 1) / n_bins:.1f}]", "n": len(b),
                     "confidence": round(conf, 4), "accuracy": round(acc, 4)})
    return (ece if n else 0.0), rows


def classify_errors(gold_tags, pred_tags, labels=SILVER_LABELS) -> tuple[Counter, list[dict]]:
    """Span-level error taxonomy for one sentence.

    correct | missed (no overlapping pred) | type_confusion (same boundaries,
    other label) | boundary_error (overlap, same label, other boundaries) |
    boundary_and_type (overlap, other label and boundaries) | spurious (pred
    span overlapping no gold span).
    """
    wanted = set(labels)
    g = [s for s in bio_to_spans(gold_tags) if s[0] in wanted]
    p = [s for s in bio_to_spans(pred_tags) if s[0] in wanted]
    counts: Counter = Counter()
    examples: list[dict] = []

    def overlap(a, b):
        return not (a[2] < b[1] or b[2] < a[1])

    for gs in g:
        if gs in p:
            counts["correct"] += 1
            continue
        ov = [ps for ps in p if overlap(gs, ps)]
        if not ov:
            kind = "missed"
        elif any(ps[1:] == gs[1:] for ps in ov):
            kind = "type_confusion"
        elif any(ps[0] == gs[0] for ps in ov):
            kind = "boundary_error"
        else:
            kind = "boundary_and_type"
        counts[kind] += 1
        examples.append({"kind": kind, "gold": gs, "pred": ov})
    for ps in p:
        if ps not in g and not any(overlap(ps, gs) for gs in g):
            counts["spurious"] += 1
            examples.append({"kind": "spurious", "gold": None, "pred": [ps]})
    return counts, examples


# ── perturbations (token-level, gold tags kept aligned) ──────────────────────
def _typo(tok: str, rng: random.Random) -> str:
    if len(tok) < 4 or not tok.isalpha():
        return tok
    i = rng.randrange(1, len(tok) - 2)
    return tok[:i] + tok[i + 1] + tok[i] + tok[i + 2:]


def perturb_lower(tokens, tags, rng):
    return [t.lower() for t in tokens], list(tags)


def perturb_upper(tokens, tags, rng):
    return [t.upper() for t in tokens], list(tags)


def perturb_typos(tokens, tags, rng, rate: float = 0.15):
    return [_typo(t, rng) if rng.random() < rate else t for t in tokens], list(tags)


def perturb_quantity_noise(tokens, tags, rng):
    """Insert an O-tagged quantity+unit before a random non-inside token."""
    qty = rng.choice(["1", "2", "1/2", "3", "250"])
    unit = rng.choice(["cup", "tbsp", "tsp", "g", "oz", "ml"])
    ok = [i for i in range(len(tokens) + 1) if i == len(tokens) or not tags[i].startswith("I-")]
    i = rng.choice(ok)
    return tokens[:i] + [qty, unit] + tokens[i:], tags[:i] + ["O", "O"] + tags[i:]


def perturb_no_punct(tokens, tags, rng):
    keep = [i for i, (t, g) in enumerate(zip(tokens, tags))
            if not (g == "O" and t and all(not c.isalnum() for c in t))]
    return [tokens[i] for i in keep], [tags[i] for i in keep]


PERTURBATIONS = {
    "lowercase": perturb_lower,
    "uppercase": perturb_upper,
    "typos_15pct": perturb_typos,
    "quantity_unit_noise": perturb_quantity_noise,
    "punctuation_removed": perturb_no_punct,
}


# ── model inference ──────────────────────────────────────────────────────────
def predict_with_conf(model, tokenizer, rows, id2label, device, batch_size=8, max_length=128):
    """Return {i: (pred_tags, conf)} per row index; conf = softmax max at the
    first subword of each token (tokens lost to truncation get 'O', conf 1.0)."""
    import torch

    out = {}
    model.eval()
    with torch.no_grad():
        for s in range(0, len(rows), batch_size):
            batch = rows[s:s + batch_size]
            enc = tokenizer([r["tokens"] for r in batch], is_split_into_words=True,
                            truncation=True, max_length=max_length, padding=True,
                            return_tensors="pt")
            probs = model(**{k: v.to(device) for k, v in enc.items()}).logits.softmax(-1).cpu()
            for i, r in enumerate(batch):
                tags = ["O"] * len(r["tokens"])
                conf = [1.0] * len(r["tokens"])
                seen = set()
                for pos, wid in enumerate(enc.word_ids(batch_index=i)):
                    if wid is None or wid in seen:
                        continue
                    seen.add(wid)
                    p, k = probs[i, pos].max(-1)
                    tags[wid], conf[wid] = id2label[int(k)], float(p)
                out[s + i] = (tags, conf)
    return out


def micro_f1(rows, pred_tags):
    return span_prf([r["tags"] for r in rows], pred_tags, SILVER_LABELS)["micro"]["f1"]


def load_weak_cuisine(recipe_ids: set[int], path: str = WEAK_CUISINE_PATH) -> dict[int, str | None]:
    out = {}
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            d = json.loads(line)
            if d["recipe_id"] in recipe_ids:
                out[d["recipe_id"]] = d["cuisine"]
    return out


# ── runner ───────────────────────────────────────────────────────────────────
def main() -> None:
    import torch
    from transformers import AutoModelForTokenClassification, AutoTokenizer

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/foodobert_v1_ner_small")
    ap.add_argument("--gold", default="annotations/culinary_ner/gold/gold_test_v1.jsonl")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    rows = load_gold_test(args.gold)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForTokenClassification.from_pretrained(args.model).to(args.device)
    id2label = {int(k): v for k, v in model.config.id2label.items()}
    dev = torch.device(args.device)

    base = predict_with_conf(model, tok, rows, id2label, dev)
    pred = [base[i][0] for i in range(len(rows))]
    base_f1 = micro_f1(rows, pred)
    res: dict = {"model": args.model, "n_sentences": len(rows), "base_micro_f1": base_f1}

    # 1. per-cuisine (weak labels, by recipe)
    cmap = load_weak_cuisine({r["recipe_id"] for r in rows})
    groups: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        groups[cmap.get(r["recipe_id"]) or "(no weak label)"].append(i)
    res["cuisine"] = {}
    for g, idx in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        m = span_prf([rows[i]["tags"] for i in idx], [pred[i] for i in idx], SILVER_LABELS)["micro"]
        res["cuisine"][g] = {"n_sentences": len(idx), "n_gold_spans": m["support"], "f1": m["f1"]}

    # 2. ECE (token level, all tokens vs gold tag)
    confs, correct = [], []
    for i, r in enumerate(rows):
        c = base[i][1]
        for t_pred, t_gold, cf in zip(pred[i], r["tags"], c):
            confs.append(cf)
            correct.append(t_pred == t_gold)
    ece, rel = expected_calibration_error(confs, correct)
    ent = [(c, k) for c, k, r_i in zip(confs, correct, _flat_gold(rows)) if r_i != "O"]
    ece_ent, _ = expected_calibration_error([c for c, _ in ent], [k for _, k in ent])
    res["ece"] = {"all_tokens": ece, "n_tokens": len(confs), "gold_entity_tokens": ece_ent,
                  "n_entity_tokens": len(ent), "mean_conf": sum(confs) / len(confs),
                  "token_acc": sum(correct) / len(correct), "reliability": rel}

    # 3. robustness
    res["robustness"] = {}
    for name, fn in PERTURBATIONS.items():
        rng = random.Random(SEED)
        prt = []
        for r in rows:
            t, g = fn(r["tokens"], r["tags"], rng)
            prt.append({"tokens": t, "tags": g})
        p = predict_with_conf(model, tok, prt, id2label, dev)
        f1 = micro_f1(prt, [p[i][0] for i in range(len(prt))])
        res["robustness"][name] = {"f1": f1, "delta": round(f1 - base_f1, 4)}

    # 4. error taxonomy
    tax: Counter = Counter()
    exs: dict[str, list] = defaultdict(list)
    for i, r in enumerate(rows):
        c, e = classify_errors(r["tags"], pred[i])
        tax.update(c)
        for x in e:
            if len(exs[x["kind"]]) < 3:
                exs[x["kind"]].append({"text": " ".join(r["tokens"]), **{k: x[k] for k in ("gold", "pred")}})
    res["taxonomy"] = {"counts": dict(tax), "examples": exs}

    Path(OUT_JSON).parent.mkdir(parents=True, exist_ok=True)
    Path(OUT_JSON).write_text(json.dumps(res, indent=1, default=str))
    Path(OUT_MD).write_text(render_md(res))
    print(json.dumps({k: res[k] for k in ("base_micro_f1",)}), res["ece"]["all_tokens"], tax)


def _flat_gold(rows):
    return [t for r in rows for t in r["tags"]]


def render_md(res: dict) -> str:
    lines = ["# Week 14 honesty checks (NER head)", "",
         f"Model: `{res['model']}`. Gold test: {res['n_sentences']} sentences, LLM-annotated "
         f"(not human-verified). Scoring: strict span match, labels {', '.join(SILVER_LABELS)}. "
         f"Base micro F1 **{res['base_micro_f1']}**. Inference only, CPU, batch 8, seed {SEED}.",
         "",
         "Note: `models/foodobert_v1_ner` (F1 0.6211) has a truncated model.safetensors on this "
         "machine (12 MB), so the documented fallback `foodobert_v1_ner_small` was used.", "",
         "## 1. Per-cuisine audit",
         "Groups come from the **weak** keyword-based cuisine label of the sentence's recipe, not "
         "from human annotation. Small groups give noisy F1.", "",
         "| Cuisine (weak) | Sentences | Gold spans | F1 |", "|---|---|---|---|"]
    for g, v in res["cuisine"].items():
        lines.append(f"| {g} | {v['n_sentences']} | {v['n_gold_spans']} | {v['f1']} |")
    e = res["ece"]
    lines += ["", "## 2. Calibration (token level)",
          f"ECE (10 equal-width bins, all {e['n_tokens']} tokens, confidence = softmax max of the "
          f"first subword): **{e['all_tokens']:.4f}**. Mean confidence {e['mean_conf']:.4f} vs token "
          f"accuracy {e['token_acc']:.4f}. ECE on gold-entity tokens only ({e['n_entity_tokens']}): "
          f"{e['gold_entity_tokens']:.4f}.", "",
          "| Bin | n | Mean conf | Accuracy |", "|---|---|---|---|"]
    for r in e["reliability"]:
        lines.append(f"| {r['bin']} | {r['n']} | {r['confidence']} | {r['accuracy']} |")
    lines += ["", "## 3. Robustness (micro F1 on perturbed gold tokens, tags kept aligned)",
          "Case changes have zero effect because the tokenizer lowercases its input (uncased vocabulary), "
          "so this is not evidence of case robustness learned by the model.", "",
          "| Perturbation | F1 | Change |", "|---|---|---|"]
    for k, v in res["robustness"].items():
        lines.append(f"| {k} | {v['f1']} | {v['delta']:+.4f} |")
    lines += ["", "## 4. Error taxonomy (span level, 4 silver labels)", "", "| Type | Count |", "|---|---|"]
    for k, v in sorted(res["taxonomy"]["counts"].items(), key=lambda kv: -kv[1]):
        lines.append(f"| {k} | {v} |")
    lines += ["", "Examples (gold/pred spans are `(label, start, end)` token indices):"]
    for kind, lst in res["taxonomy"]["examples"].items():
        for x in lst:
            lines.append(f"- **{kind}**: \"{x['text']}\" gold={x['gold']} pred={x['pred']}")
    lines += ["", "## Skipped",
          "- **GLUE forgetting**: SKIPPED. Needs the pre-/post-adaptation BERT GLUE fine-tuning runs (training/GPU).",
          "- **CKA**: SKIPPED. Needs hidden states from baseline and adapted models side by side plus a layer-wise comparison run, out of scope for NER-head-only inference.",
          "- **Foodoscope OOD**: SKIPPED. Needs the external Foodoscope data, which is not in this workspace.", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    main()
