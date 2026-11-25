"""Neuro-symbolic loop (Week 13b): ontology constraints as error signals for NER self-training.

Constraints checked on the model's predicted spans over an unlabeled sentence pool:
  R1  an INGREDIENT span must not be a cooking process or utensil (classes are disjoint)
  R2  a STATE span must be in the state vocabulary
  R3  a PROCESS span must be in the process vocabulary
and, separately, SHACL validation of small graphs populated by ``forward.run_forward``.
Violating spans are repaired (relabeled to the class whose vocabulary contains them, else
dropped to O). Two self-training arms use the same pool, sizes and hyper-parameters:
  constrained: pseudo-labels = repaired predictions
  plain:       pseudo-labels = raw predictions (control)

Run (tiny sizes only, <= 2000 sentences per iteration):
  python -m src.pipeline.loop --model models/foodobert_v1_ner_small --n 2000 --iters 2 --out experiments/loop/results.json
  python -m src.pipeline.loop --model ... --detect-only      # inference + violation counts only
"""
from __future__ import annotations

import argparse
import gc
import json
import random
import tempfile
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MAX_N = 2000
TRAIN_SEED = 42
POOL_SEED = 7
CONF_HIGH = 0.9


@dataclass
class Violation:
    sentence: int
    start: int
    end: int
    label: str         # predicted label
    surface: str
    rule: str          # R1_ingredient_disjoint | R2_state_vocab | R3_process_vocab
    confidence: float  # mean token probability of the span
    repair: str        # new label, or "O"


# ---------------------------------------------------------------- vocabularies
_VOC: dict | None = None


def vocab() -> dict:
    global _VOC
    if _VOC is None:
        from src.kg.build_kg import ING_VOCAB, PROCESS_SURFACE, STATE_SET
        from src.tokenization.culinary_vocab import UTENSIL_GAZETTEER
        _VOC = {"process": set(PROCESS_SURFACE), "utensil": {u.lower() for u in UTENSIL_GAZETTEER},
                "state": {s.lower() for s in STATE_SET}, "ingredient": {i.lower() for i in ING_VOCAB}}
    return _VOC


# ---------------------------------------------------------------- violation detector
def detect_violations(sentences: Sequence[Sequence[str]],
                      tagged: Sequence[Sequence[tuple[str, float]]],
                      voc: dict | None = None) -> list[Violation]:
    """Check predicted spans against the ontology vocabularies.

    An ingredient name that is also a process word (e.g. "cream", "season") is ambiguous and
    is not flagged by R1. ``voc`` has keys process/utensil/state/ingredient (sets of lowercase strings).
    """
    from src.pipeline.forward import decode_spans
    voc = voc or vocab()
    out: list[Violation] = []
    for si, (toks, tg) in enumerate(zip(sentences, tagged)):
        for lab, s, e, conf in decode_spans(toks, tg):
            surf = " ".join(toks[s:e]).lower()
            in_p, in_u, in_i = surf in voc["process"], surf in voc["utensil"], surf in voc["ingredient"]
            rule = repair = None
            if lab == "INGREDIENT" and not in_i and (in_p or in_u):
                rule, repair = "R1_ingredient_disjoint", "UTENSIL" if in_u else "PROCESS"
            elif lab == "STATE" and surf not in voc["state"]:
                rule, repair = "R2_state_vocab", "O"
            elif lab == "PROCESS" and not in_p:
                rule, repair = "R3_process_vocab", "UTENSIL" if in_u else "O"
            if rule:
                out.append(Violation(si, s, e, lab, surf, rule, round(conf, 4), repair))
    return out


def repair_tags(sentences: Sequence[Sequence[str]], tags: list[list[str]],
                violations: Sequence[Violation]) -> list[list[str]]:
    """Return a copy of ``tags`` with every violating span relabeled/dropped (valid BIO2)."""
    new = [list(t) for t in tags]
    for v in violations:
        for i in range(v.start, v.end):
            new[v.sentence][i] = "O" if v.repair == "O" else ("B-" if i == v.start else "I-") + v.repair
    return new


def summarize(violations: Sequence[Violation], n_sentences: int) -> dict:
    hi = [v for v in violations if v.confidence > CONF_HIGH]
    return {"n_sentences": n_sentences, "n_violations": len(violations),
            "n_sentences_with_violation": len({v.sentence for v in violations}),
            "n_high_conf_violations": len(hi),
            "by_rule": dict(Counter(v.rule for v in violations)),
            "high_conf_by_rule": dict(Counter(v.rule for v in hi)),
            "top_violating_surfaces": Counter(f"{v.label}:{v.surface}" for v in violations).most_common(10)}


# ---------------------------------------------------------------- SHACL on small populated graphs
def shacl_check(sentences: list[list[str]], tagged: list[list[tuple[str, float]]],
                n_graphs: int = 40, per_graph: int = 10) -> dict:
    """Populate ``n_graphs`` small graphs with forward.run_forward (``per_graph`` sentences each)
    and validate them against ontology/shapes.ttl. Counts only; no repair is derived from SHACL."""
    from pyshacl import validate
    from rdflib import RDF, Graph, Namespace

    from src.pipeline import forward
    shacl_ns = Namespace("http://www.w3.org/ns/shacl#")
    ont = Graph().parse(ROOT / "ontology/ontology.ttl", format="turtle")
    shapes = Graph().parse(ROOT / "ontology/shapes.ttl", format="turtle")
    lookup = {tuple(t): tg for t, tg in zip(sentences, tagged)}
    ner = lambda batch: [lookup.get(tuple(t), [("O", 1.0)] * len(t)) for t in batch]  # noqa: E731
    by_path: Counter = Counter()
    bad = total = 0
    for g_i in range(n_graphs):
        chunk = sentences[g_i * per_graph:(g_i + 1) * per_graph]
        if not chunk:
            break
        res = forward.run_forward(instructions=[" ".join(t) for t in chunk], recipe_id=f"pool{g_i}",
                                  ner=ner, link_usda=False)
        conforms, rg, _ = validate(res.graph, shacl_graph=shapes, ont_graph=ont, inference="none", advanced=True)
        n = 0
        for r in rg.subjects(RDF.type, shacl_ns.ValidationResult):
            n += 1
            by_path[f"{str(rg.value(r, shacl_ns.sourceShape)).split('#')[-1]}|{str(rg.value(r, shacl_ns.resultPath)).split('#')[-1]}"] += 1
        total += n
        bad += 0 if conforms else 1
    return {"n_graphs": min(n_graphs, len(sentences) // per_graph or 1), "n_nonconforming": bad,
            "n_violations": total, "by_shape_path": dict(by_path)}


# ---------------------------------------------------------------- model helpers
def predict_tagged(model, tok, sentences: list[list[str]], id2label: dict[int, str], device: str,
                   batch_size: int = 32) -> list[list[tuple[str, float]]]:
    import torch
    model.eval().to(device)
    out: list[list[tuple[str, float]]] = []
    for st in range(0, len(sentences), batch_size):
        chunk = [t if t else ["."] for t in sentences[st:st + batch_size]]
        enc = tok(chunk, is_split_into_words=True, truncation=True, max_length=128,
                  padding=True, return_tensors="pt")
        with torch.no_grad():
            probs = model(**{k: v.to(device) for k, v in enc.items()}).logits.softmax(-1).cpu()
        for i, toks in enumerate(sentences[st:st + batch_size]):
            row, seen = [("O", 1.0)] * len(toks), set()
            for j, wid in enumerate(enc.word_ids(batch_index=i)):
                if wid is None or wid in seen or wid >= len(toks):
                    continue
                seen.add(wid)
                p, k = probs[i, j].max(-1)
                row[wid] = (id2label[int(k)], float(p))
            out.append(row)
    return out


def gold_f1(model, tok, id2label, device) -> float:
    from src.evaluation.gold_ner import SILVER_LABELS, evaluate_predictions, load_gold_test
    from src.evaluation.ner_finetune import predict_bio_tags
    gold = load_gold_test()
    preds = predict_bio_tags(model, tok, gold, id2label, device=device, batch_size=32)
    return float(evaluate_predictions(gold, preds, labels=SILVER_LABELS)["micro"]["f1"])


def load_pool(n: int, offset: int = 0) -> list[list[str]]:
    """``n`` unlabeled silver sentences (tokens only; silver tags are ignored). ``offset`` picks a
    disjoint slice so each iteration sees new sentences."""
    from src.evaluation.ner_finetune import load_silver_sentences, sample_silver_sentence_ids
    pairs = sample_silver_sentence_ids(offset + n, POOL_SEED)
    random.Random(POOL_SEED).shuffle(pairs)
    rows = load_silver_sentences(sorted(pairs[offset:offset + n]))
    return [r["tokens"] for r in rows if r["tokens"]]


def fine_tune(model, tok, sentences, tags, label2id, device, epochs=1, lr=2e-5, batch=8, seed=42):
    from transformers import DataCollatorForTokenClassification, Trainer, TrainingArguments

    from src.evaluation.ner_finetune import build_ner_dataset
    ds = build_ner_dataset([{"tokens": t, "tags": g} for t, g in zip(sentences, tags)], tok, label2id)
    with tempfile.TemporaryDirectory() as tmp:
        args = TrainingArguments(output_dir=tmp, num_train_epochs=epochs, learning_rate=lr,
                                 per_device_train_batch_size=batch, save_strategy="no", eval_strategy="no",
                                 report_to="none", seed=seed, remove_unused_columns=False, disable_tqdm=True,
                                 use_cpu=(device == "cpu"))
        Trainer(model=model, args=args, train_dataset=ds,
                data_collator=DataCollatorForTokenClassification(tok, label_pad_token_id=-100)).train()
    return model


def run(model_dir: str, n: int, iters: int, device: str, detect_only: bool, out: Path,
        seed: int = 42, pool_seed: int = 7, allow_large: bool = False, batch: int = 8) -> dict:
    import torch
    from transformers import AutoModelForTokenClassification, AutoTokenizer
    global POOL_SEED, TRAIN_SEED
    POOL_SEED, TRAIN_SEED = pool_seed, seed
    if n > MAX_N and not allow_large:
        raise SystemExit(f"--n {n} exceeds the tiny-size cap {MAX_N}; pass --allow-large on the GPU")
    tok = AutoTokenizer.from_pretrained(model_dir)
    label2id = None
    results: dict = {"model": model_dir, "n": n, "iters": iters, "device": device, "pool_seed": pool_seed, "seed": seed}

    def fresh():
        nonlocal label2id
        m = AutoModelForTokenClassification.from_pretrained(model_dir)
        label2id = {v: int(k) for k, v in m.config.id2label.items()}
        return m, {int(k): v for k, v in m.config.id2label.items()}

    base, id2label = fresh()
    pool0 = load_pool(n, 0)
    t0 = time.time()
    tagged0 = predict_tagged(base, tok, pool0, id2label, device)
    viol0 = detect_violations(pool0, tagged0)
    results["detection_iter0"] = summarize(viol0, len(pool0))
    results["detection_iter0"]["violation_examples"] = [asdict(v) for v in sorted(viol0, key=lambda v: -v.confidence)[:10]]
    results["shacl_iter0"] = shacl_check(pool0, tagged0)
    results["detect_seconds"] = round(time.time() - t0, 1)
    results["gold_f1"] = {"iter0": gold_f1(base, tok, id2label, device)}
    print(json.dumps({k: results[k] for k in ("detection_iter0", "shacl_iter0")}, indent=1), flush=True)
    if not detect_only:
        for arm in ("constrained", "plain"):
            model, _ = fresh()
            f1s, dets = {"iter0": results["gold_f1"]["iter0"]}, {}
            for it in range(1, iters + 1):
                pool = load_pool(n, (it - 1) * n)
                tg = predict_tagged(model, tok, pool, id2label, device)
                viol = detect_violations(pool, tg)
                dets[f"iter{it}"] = summarize(viol, len(pool))
                tags = [[t for t, _ in row] for row in tg]
                if arm == "constrained":
                    tags = repair_tags(pool, tags, viol)
                fine_tune(model, tok, pool, tags, label2id, device, seed=seed, batch=batch)
                f1s[f"iter{it}"] = gold_f1(model, tok, id2label, device)
                print(arm, it, f1s[f"iter{it}"], flush=True)
            results[arm] = {"gold_f1": f1s, "violations_in_pool_before_training": dets}
            del model
            gc.collect()
            if device == "mps":
                torch.mps.empty_cache()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=1))
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "models/foodobert_v1_ner"))
    ap.add_argument("--n", type=int, default=MAX_N, help=f"sentences per iteration (cap {MAX_N})")
    ap.add_argument("--iters", type=int, default=2)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--detect-only", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--pool-seed", type=int, default=7)
    ap.add_argument("--allow-large", action="store_true", help="lift the Mac-safety cap on --n (GPU only)")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--out", default=str(ROOT / "experiments/loop/results.json"))
    a = ap.parse_args()
    run(a.model, a.n, a.iters, a.device, a.detect_only, Path(a.out), a.seed, a.pool_seed, a.allow_large, a.batch)


if __name__ == "__main__":
    main()
