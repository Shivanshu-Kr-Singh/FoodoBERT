"""Agreement, consistency audit and assembly of the gold NER test set.

Runs after the blind span annotation (see :mod:`src.extraction.gold_annotation`):

* ``agreement``  — loads pass A and pass B for the 150-sentence overlap, fills
  ``corrected_tags`` in ``overlap_annotator{A,B}.csv``, computes token-level
  Cohen's κ (:func:`src.extraction.agreement.token_level_agreement`) and
  strict entity-level F1 between the passes, and lists the disagreeing
  sentences that need adjudication.
* ``inventory``  — consistency-audit helper: every lowercased token whose
  occurrences received different labels (or O vs. a label) across the set.
* ``assemble``   — final tags = pass A (non-overlap) / adjudicated (overlap),
  then audit fixes; writes ``gold_test_v1.{jsonl,csv,manifest.json}``.
* ``silver``     — scores the weak-supervision pre-fill against the final gold.

No step proposes labels: every tag comes from the annotation files.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from src.evaluation.gold_ner import (
    ENTITY_LABELS,
    SILVER_LABELS,
    bio_to_spans,
    is_valid_bio2,
    span_prf,
    token_accuracy,
)
from src.extraction.agreement import token_level_agreement
from src.extraction.gold_annotation import (
    load_substrate,
    load_validated_tags,
    read_span_file,
    spans_to_bio2,
    validate_records,
)

GOLD_DIR = Path("annotations/culinary_ner/gold")
WORK_DIR = GOLD_DIR / "work"
ANNOTATOR = "llm:claude-opus-5.5"
ANNOTATION_MODE = "blind_span_annotation"
SPLITS_CSV = Path("data/processed/splits.csv")


# ──────────────────────────────────────────────────────────────────────────────
# Loading annotation passes
# ──────────────────────────────────────────────────────────────────────────────

def _manifest(work_dir: Path) -> dict:
    return json.loads((work_dir / "inputs" / "manifest.json").read_text(encoding="utf-8"))


def load_pass(work_dir: Path, substrate: dict[int, dict], prefix: str) -> dict[int, list[str]]:
    """Validated BIO2 tags from every batch file of one pass (``a`` or ``b``)."""
    batches = {k: v for k, v in _manifest(work_dir)["batches"].items()
               if k.startswith(prefix + "_")}
    pass_dir = work_dir / f"pass_{prefix}"
    tags: dict[int, list[str]] = {}
    for name, ids in sorted(batches.items()):
        path = pass_dir / f"{name}.jsonl"
        if not path.exists():
            raise FileNotFoundError(f"missing batch output {path}")
        tags.update(load_validated_tags(path, substrate, ids))
    return tags


def load_span_overrides(path: Path, substrate: dict[int, dict]) -> dict[int, list[str]]:
    """Tags from an optional span file without a fixed id list (adjudication, audit)."""
    if not path.exists():
        return {}
    records = read_span_file(path)
    problems = validate_records(records, substrate)
    if problems:
        raise ValueError(f"{path}: " + "; ".join(problems[:10]))
    return {r["gold_id"]: spans_to_bio2(len(substrate[r["gold_id"]]["tokens"]), r["spans"])
            for r in records}


# ──────────────────────────────────────────────────────────────────────────────
# Agreement
# ──────────────────────────────────────────────────────────────────────────────

def fill_overlap_csv(path: Path, tags_by_id: dict[int, list[str]]) -> int:
    """Fill the ``corrected_tags`` column in place; returns rows filled."""
    with open(path, encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        fields = reader.fieldnames
        rows = list(reader)
    filled = 0
    for row in rows:
        gid = int(row["gold_id"])
        if gid in tags_by_id:
            if len(tags_by_id[gid]) != len(row["tokens"].split()):
                raise ValueError(f"gold_id {gid}: tag count != token count")
            row["corrected_tags"] = " ".join(tags_by_id[gid])
            filled += 1
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return filled


def pairwise_entity_agreement(
    tags_a: dict[int, list[str]], tags_b: dict[int, list[str]],
) -> dict:
    """Strict span F1 between two passes (A as reference; F1 is symmetric)."""
    ids = sorted(set(tags_a) & set(tags_b))
    return span_prf([tags_a[g] for g in ids], [tags_b[g] for g in ids], ENTITY_LABELS)


def disagreement_ids(tags_a: dict[int, list[str]], tags_b: dict[int, list[str]]) -> list[int]:
    return sorted(g for g in set(tags_a) & set(tags_b) if tags_a[g] != tags_b[g])


def run_agreement(work_dir: Path = WORK_DIR, gold_dir: Path = GOLD_DIR) -> dict:
    substrate = load_substrate(work_dir / "substrate_1000.jsonl")
    tags_a_all = load_pass(work_dir, substrate, "a")
    tags_b = load_pass(work_dir, substrate, "b")
    tags_a = {g: tags_a_all[g] for g in tags_b}
    fill_overlap_csv(gold_dir / "overlap_annotatorA.csv", tags_a)
    fill_overlap_csv(gold_dir / "overlap_annotatorB.csv", tags_b)
    kappa = token_level_agreement(gold_dir / "overlap_annotatorA.csv",
                                  gold_dir / "overlap_annotatorB.csv")
    entity = pairwise_entity_agreement(tags_a, tags_b)
    dis = disagreement_ids(tags_a, tags_b)
    result = {"token_kappa": kappa, "entity_f1": entity,
              "n_overlap": len(tags_b), "n_disagreeing_sentences": len(dis),
              "disagreeing_gold_ids": dis}
    (work_dir / "agreement.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    return result


# ──────────────────────────────────────────────────────────────────────────────
# Final tags + consistency inventory
# ──────────────────────────────────────────────────────────────────────────────

def final_tags(work_dir: Path = WORK_DIR) -> tuple[dict[int, list[str]], dict]:
    """Pass A, replaced by adjudicated tags on the overlap, then audit fixes."""
    substrate = load_substrate(work_dir / "substrate_1000.jsonl")
    tags = load_pass(work_dir, substrate, "a")
    overlap = {g for g, r in substrate.items() if r["overlap_subset"]}
    tags_b = load_pass(work_dir, substrate, "b") if (work_dir / "pass_b").exists() else {}
    adjudicated = load_span_overrides(work_dir / "adjudicated.jsonl", substrate)
    dis = set(disagreement_ids({g: tags[g] for g in tags_b}, tags_b)) if tags_b else set()
    unresolved = sorted(dis - set(adjudicated))
    if unresolved:
        raise ValueError(f"disagreements without adjudication: {unresolved[:10]}")
    if set(adjudicated) - overlap:
        raise ValueError("adjudicated.jsonl contains non-overlap gold_ids")
    tags.update(adjudicated)
    fixes = load_span_overrides(work_dir / "audit_fixes.jsonl", substrate)
    tags.update(fixes)
    info = {"adjudicated_ids": sorted(adjudicated), "disagreeing_ids": sorted(dis),
            "audit_fixed_ids": sorted(fixes)}
    return tags, info


def label_inventory(substrate: dict[int, dict], tags: dict[int, list[str]]) -> dict[str, dict]:
    """``{lower token: {label_or_O: [gold_ids...]}}`` for alphabetic tokens whose
    occurrences carry more than one distinct entity type (O counts as a type)."""
    occ: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    for gid, row in substrate.items():
        for tok, tag in zip(row["tokens"], tags[gid]):
            if any(ch.isalpha() for ch in tok):
                occ[tok.lower()][tag[2:] if tag != "O" else "O"].append(gid)
    return {tok: dict(by_label) for tok, by_label in sorted(occ.items()) if len(by_label) > 1}


def write_inventory(work_dir: Path = WORK_DIR) -> Path:
    substrate = load_substrate(work_dir / "substrate_1000.jsonl")
    tags, _ = final_tags(work_dir)
    inv = label_inventory(substrate, tags)
    lines = ["# Surface forms with more than one label (token level, lowercased)", "",
             f"{len(inv)} forms. Format: form: LABEL x count (example gold_ids).", ""]
    for tok, by_label in inv.items():
        parts = [f"{lab} x{len(ids)} ({', '.join(map(str, ids[:8]))})"
                 for lab, ids in sorted(by_label.items(), key=lambda kv: -len(kv[1]))]
        lines.append(f"- `{tok}`: " + "; ".join(parts))
    out = work_dir / "label_inventory.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


# ──────────────────────────────────────────────────────────────────────────────
# Assembly
# ──────────────────────────────────────────────────────────────────────────────

def _recipe_meta(recipe_ids: set[int], splits_csv: Path = SPLITS_CSV) -> dict[int, dict]:
    meta: dict[int, dict] = {}
    with open(splits_csv, encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            rid = int(row["id"])
            if rid in recipe_ids:
                meta[rid] = {"source": row["source"], "partition": row["partition"]}
    return meta


def label_distribution(rows: list[dict]) -> dict:
    spans = Counter()
    sents = Counter()
    tokens = Counter()
    for r in rows:
        present = set()
        for lab, s, e in bio_to_spans(r["tags"]):
            spans[lab] += 1
            tokens[lab] += e - s + 1
            present.add(lab)
        for lab in present:
            sents[lab] += 1
    return {lab: {"spans": spans[lab], "sentences": sents[lab], "tokens": tokens[lab]}
            for lab in ENTITY_LABELS}


def assemble(work_dir: Path = WORK_DIR, gold_dir: Path = GOLD_DIR,
             splits_csv: Path = SPLITS_CSV) -> dict:
    substrate = load_substrate(work_dir / "substrate_1000.jsonl")
    tags, info = final_tags(work_dir)
    if set(tags) != set(substrate):
        raise ValueError("final tags do not cover the substrate")
    meta = _recipe_meta({r["recipe_id"] for r in substrate.values()}, splits_csv)
    adjudicated = set(info["adjudicated_ids"])
    rows = []
    for gid in sorted(substrate):
        sub = substrate[gid]
        t = tags[gid]
        if len(t) != len(sub["tokens"]) or not is_valid_bio2(t):
            raise ValueError(f"gold_id {gid}: invalid final tags")
        spans = bio_to_spans(t)
        rows.append({
            "gold_id": gid,
            "recipe_id": sub["recipe_id"],
            "source": meta.get(sub["recipe_id"], {}).get("source"),
            "sent_idx": sub["sent_idx"],
            "text": sub["text"],
            "tokens": sub["tokens"],
            "tags": t,
            "labels": sorted({lab for lab, _, _ in spans}),
            "n_spans": len(spans),
            "overlap_subset": sub["overlap_subset"],
            "adjudicated": gid in adjudicated,
            "annotator": ANNOTATOR,
            "annotation_mode": ANNOTATION_MODE,
        })
    bad_partition = [r["recipe_id"] for r in rows
                     if meta.get(r["recipe_id"], {}).get("partition") != "test"]
    if bad_partition:
        raise ValueError(f"recipes outside the test partition: {bad_partition[:5]}")

    jsonl_path = gold_dir / "gold_test_v1.jsonl"
    with open(jsonl_path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    csv_path = gold_dir / "gold_test_v1.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        for r in rows:
            writer.writerow({**r, "tokens": " ".join(r["tokens"]), "tags": " ".join(r["tags"]),
                             "labels": " ".join(r["labels"])})

    agreement = json.loads((work_dir / "agreement.json").read_text(encoding="utf-8")) \
        if (work_dir / "agreement.json").exists() else None
    n_tokens = sum(len(r["tokens"]) for r in rows)
    manifest = {
        "name": "FoodoBERT culinary NER gold test set",
        "version": "v1",
        "created": dt.date.today().isoformat(),
        "n_sentences": len(rows),
        "n_recipes": len({r["recipe_id"] for r in rows}),
        "n_tokens": n_tokens,
        "n_spans": sum(r["n_spans"] for r in rows),
        "n_sentences_with_entity": sum(1 for r in rows if r["n_spans"]),
        "label_set": list(ENTITY_LABELS),
        "encoding": "BIO2",
        "label_distribution": label_distribution(rows),
        "o_token_share": round(sum(t == "O" for r in rows for t in r["tags"]) / n_tokens, 4),
        "agreement": None if agreement is None else {
            "token_kappa": agreement["token_kappa"],
            "entity_micro_f1": agreement["entity_f1"]["micro"]["f1"],
            # None = undefined: neither pass produced a span of this label.
            "entity_per_label_f1": {lab: v["f1"] if v["support"] or v["fp"] else None
                                    for lab, v in
                                    agreement["entity_f1"]["per_label"].items()},
            "n_overlap": agreement["n_overlap"],
            "n_disagreeing_sentences": agreement["n_disagreeing_sentences"],
            "note": "both passes by the same LLM annotator: self-consistency, "
                    "not human inter-annotator agreement",
        },
        "n_adjudicated": len(adjudicated),
        "n_audit_fixed_sentences": len(info["audit_fixed_ids"]),
        "provenance": {
            "annotator": ANNOTATOR,
            "annotation_mode": ANNOTATION_MODE,
            "human_verified": False,
            "blind_to_silver_prefill": True,
            "guidelines": "annotations/culinary_ner/guidelines.md (v1.1 clarifications)",
            "decisions": "annotations/culinary_ner/gold/work/DECISIONS.md",
            "sampling": {
                "partition": "test",
                "gold_id_0_799": "Week-6 build_gold_substrate (reservoir, seed 42)",
                "gold_id_800_999": "extend_gold_substrate (reservoir, seed 43, "
                                   "excluding existing (recipe_id, sent_idx))",
                "min_chars": 10,
                "overlap_subset": "gold_id 0-149 (double-annotated, adjudicated)",
            },
            "final_tags": "pass A for non-overlap rows; adjudicated tags for overlap "
                          "rows; then consistency-audit fixes",
        },
        "files": {
            "jsonl": str(jsonl_path),
            "csv": str(csv_path),
            "jsonl_sha256": hashlib.sha256(jsonl_path.read_bytes()).hexdigest(),
        },
    }
    (gold_dir / "gold_test_v1.manifest.json").write_text(
        json.dumps(manifest, indent=1), encoding="utf-8")
    return manifest


# ──────────────────────────────────────────────────────────────────────────────
# Silver vs gold
# ──────────────────────────────────────────────────────────────────────────────

def silver_vs_gold(work_dir: Path = WORK_DIR, gold_dir: Path = GOLD_DIR) -> dict:
    """Score the weak-supervision pre-fill against the final gold tags."""
    gold_rows = [json.loads(x) for x in
                 (gold_dir / "gold_test_v1.jsonl").read_text(encoding="utf-8").splitlines() if x]
    prefill = {}
    for line in (work_dir / "silver_prefill.jsonl").read_text(encoding="utf-8").splitlines():
        if line:
            rec = json.loads(line)
            prefill[rec["gold_id"]] = rec["tags"]
    gold = [r["tags"] for r in gold_rows]
    silver = [prefill[r["gold_id"]] for r in gold_rows]
    result = {
        "all_labels": span_prf(gold, silver, ENTITY_LABELS),
        "silver_labels": span_prf(gold, silver, SILVER_LABELS),
        "token_accuracy": token_accuracy(gold, silver),
        "silver_label_distribution": label_distribution(
            [{"tags": t} for t in silver]),
    }
    (work_dir / "silver_vs_gold.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("cmd", choices=["agreement", "inventory", "assemble", "silver"])
    args = parser.parse_args(argv)
    if args.cmd == "agreement":
        res = run_agreement()
        print(json.dumps({k: v for k, v in res.items() if k != "entity_f1"}, indent=1))
        print("entity micro F1:", res["entity_f1"]["micro"])
    elif args.cmd == "inventory":
        print(write_inventory())
    elif args.cmd == "assemble":
        print(json.dumps(assemble(), indent=1))
    else:
        res = silver_vs_gold()
        print(json.dumps({k: res[k] for k in ("token_accuracy",)}, indent=1))
        for name in ("all_labels", "silver_labels"):
            print(name, "micro", res[name]["micro"], "macro", res[name]["macro"])
            for lab, v in res[name]["per_label"].items():
                print(f"  {lab:<11} P={v['precision']:.3f} R={v['recall']:.3f} "
                      f"F1={v['f1']:.3f} support={v['support']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
