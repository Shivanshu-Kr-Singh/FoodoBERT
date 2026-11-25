"""Blind span annotation tooling for the culinary-NER gold test set.

This module never proposes labels. It only:

1. **renders blind input batches** (gold_id, raw text, indexed tokens — no
   pre-fill) for an annotator to read;
2. **validates span-format batch outputs** written by the annotator, one JSON
   object per line::

       {"gold_id": 12, "spans": [[start_tok, end_tok, "LABEL"], ...], "notes": "..."}

   with *inclusive* token indices. A span may carry an optional 4th element,
   its surface text (the covered tokens joined by single spaces); when present
   it is checked against the tokens, which catches off-by-one index errors;
3. **converts** validated spans to BIO2 tags (one tag per fixed token);
4. **renders** an annotated batch back as bracketed text for self-review.

CLI::

    python -m src.extraction.gold_annotation render-inputs
    python -m src.extraction.gold_annotation validate work/pass_a/a_00.jsonl
    python -m src.extraction.gold_annotation render work/pass_a/a_00.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ENTITY_LABELS = ("INGREDIENT", "PROCESS", "STATE", "UTENSIL", "CUISINE")
SHORT_LABEL = {"INGREDIENT": "ING", "PROCESS": "PRO", "STATE": "STA",
               "UTENSIL": "UTE", "CUISINE": "CUI"}

DEFAULT_WORK_DIR = Path("annotations/culinary_ner/gold/work")
PASS_A_BATCH_SIZE = 50
PASS_B_BATCH_SIZE = 50
PASS_B_SHUFFLE_SEED = 7
_ALLOWED_KEYS = {"gold_id", "spans", "notes"}


# ──────────────────────────────────────────────────────────────────────────────
# Substrate + blind input batches
# ──────────────────────────────────────────────────────────────────────────────

def load_substrate(path: str | Path) -> dict[int, dict]:
    """Read ``substrate_1000.jsonl`` into ``{gold_id: row}``."""
    out: dict[int, dict] = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                row = json.loads(line)
                out[int(row["gold_id"])] = row
    return out


def render_sentence(row: dict) -> str:
    """One blind input item: gold_id, raw text and indexed tokens."""
    indexed = " ".join(f"[{i}]{tok}" for i, tok in enumerate(row["tokens"]))
    return (f"--- gold_id {row['gold_id']} ---\n"
            f"text:   {row['text']}\n"
            f"tokens: {indexed}\n")


def render_batch(rows: list[dict], name: str) -> str:
    """A whole blind batch file (header + one item per sentence)."""
    header = (f"# Batch {name}: {len(rows)} sentences. Labels: "
              f"{', '.join(ENTITY_LABELS)}.\n"
              "# Output: one JSON line per gold_id: "
              '{"gold_id": N, "spans": [[start, end, "LABEL", "surface"], ...]} '
              "(inclusive token indices).\n\n")
    return header + "\n".join(render_sentence(r) for r in rows)


def plan_batches(
    substrate: dict[int, dict],
    *,
    pass_a_size: int = PASS_A_BATCH_SIZE,
    pass_b_size: int = PASS_B_BATCH_SIZE,
    pass_b_seed: int = PASS_B_SHUFFLE_SEED,
) -> dict[str, list[int]]:
    """Batch plan: pass A covers every gold_id in order; pass B re-covers the
    overlap subset in a seeded shuffled order (so it is not read in pass-A order).
    """
    ids = sorted(substrate)
    plan: dict[str, list[int]] = {}
    for b, start in enumerate(range(0, len(ids), pass_a_size)):
        plan[f"a_{b:02d}"] = ids[start:start + pass_a_size]
    overlap = [g for g in ids if substrate[g].get("overlap_subset")]
    random.Random(pass_b_seed).shuffle(overlap)
    for b, start in enumerate(range(0, len(overlap), pass_b_size)):
        plan[f"b_{b:02d}"] = overlap[start:start + pass_b_size]
    return plan


def write_batch_inputs(substrate: dict[int, dict], inputs_dir: str | Path) -> dict:
    """Write ``a_XX.txt`` / ``b_XX.txt`` blind inputs and ``manifest.json``."""
    inputs_dir = Path(inputs_dir)
    inputs_dir.mkdir(parents=True, exist_ok=True)
    plan = plan_batches(substrate)
    for name, ids in plan.items():
        text = render_batch([substrate[g] for g in ids], name)
        (inputs_dir / f"{name}.txt").write_text(text, encoding="utf-8")
    manifest = {
        "batches": plan,
        "pass_a_batch_size": PASS_A_BATCH_SIZE,
        "pass_b_batch_size": PASS_B_BATCH_SIZE,
        "pass_b_shuffle_seed": PASS_B_SHUFFLE_SEED,
    }
    (inputs_dir / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return manifest


# ──────────────────────────────────────────────────────────────────────────────
# Span-format outputs: parse, validate, convert
# ──────────────────────────────────────────────────────────────────────────────

def read_span_file(path: str | Path) -> list[dict]:
    """Parse a span-format JSONL file; raises ``ValueError`` with the line number."""
    records = []
    with open(path, encoding="utf-8") as fh:
        for n, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{n}: invalid JSON ({exc})") from exc
            if not isinstance(rec, dict):
                raise ValueError(f"{path}:{n}: expected a JSON object")
            records.append(rec)
    return records


def validate_records(
    records: list[dict],
    substrate: dict[int, dict],
    expected_ids: list[int] | None = None,
) -> list[str]:
    """Return a list of human-readable problems (empty list = valid).

    Checks: known keys only, integer gold_id present in the substrate, every
    expected gold_id exactly once, span shape ``[start, end, label(, surface)]``,
    indices in range with ``start <= end``, labels in the 5-label set, optional
    surface text matching the tokens, and no overlapping spans.
    """
    problems: list[str] = []
    seen: dict[int, int] = {}
    for rec in records:
        gid = rec.get("gold_id")
        if not isinstance(gid, int) or isinstance(gid, bool):
            problems.append(f"record without integer gold_id: {rec!r:.80}")
            continue
        seen[gid] = seen.get(gid, 0) + 1
        extra = set(rec) - _ALLOWED_KEYS
        if extra:
            problems.append(f"gold_id {gid}: unknown keys {sorted(extra)}")
        if "notes" in rec and not isinstance(rec["notes"], str):
            problems.append(f"gold_id {gid}: notes must be a string")
        if gid not in substrate:
            problems.append(f"gold_id {gid}: not in substrate")
            continue
        tokens = substrate[gid]["tokens"]
        spans = rec.get("spans")
        if not isinstance(spans, list):
            problems.append(f"gold_id {gid}: 'spans' must be a list")
            continue
        clean = []
        for span in spans:
            if not isinstance(span, list) or len(span) not in (3, 4):
                problems.append(f"gold_id {gid}: bad span {span!r}")
                continue
            start, end, label = span[0], span[1], span[2]
            if not all(isinstance(x, int) and not isinstance(x, bool) for x in (start, end)):
                problems.append(f"gold_id {gid}: non-integer indices in {span!r}")
                continue
            if not (0 <= start <= end < len(tokens)):
                problems.append(f"gold_id {gid}: indices out of range in {span!r} "
                                f"(n_tokens={len(tokens)})")
                continue
            if label not in ENTITY_LABELS:
                problems.append(f"gold_id {gid}: unknown label {label!r}")
                continue
            if len(span) == 4:
                surface = " ".join(tokens[start:end + 1])
                if span[3] != surface:
                    problems.append(f"gold_id {gid}: surface mismatch in {span!r}; "
                                    f"tokens[{start}:{end}] = {surface!r}")
                    continue
            clean.append((start, end, label))
        clean.sort()
        for (s1, e1, l1), (s2, e2, l2) in zip(clean, clean[1:]):
            if s2 <= e1:
                problems.append(f"gold_id {gid}: overlapping spans [{s1},{e1},{l1}] "
                                f"and [{s2},{e2},{l2}]")
    for gid, count in sorted(seen.items()):
        if count > 1:
            problems.append(f"gold_id {gid}: appears {count} times")
    if expected_ids is not None:
        expected = set(expected_ids)
        missing = sorted(expected - set(seen))
        unexpected = sorted(set(seen) - expected)
        if missing:
            problems.append(f"missing gold_ids: {missing}")
        if unexpected:
            problems.append(f"gold_ids not in this batch: {unexpected}")
    return problems


def spans_to_bio2(n_tokens: int, spans: list) -> list[str]:
    """Convert inclusive token spans ``[start, end, label, ...]`` to BIO2 tags."""
    tags = ["O"] * n_tokens
    for span in spans:
        start, end, label = span[0], span[1], span[2]
        tags[start] = f"B-{label}"
        for i in range(start + 1, end + 1):
            tags[i] = f"I-{label}"
    return tags


def batch_name_for(path: str | Path) -> str:
    """``.../pass_a/a_03.jsonl`` -> ``a_03``."""
    return Path(path).stem


def load_validated_tags(
    path: str | Path,
    substrate: dict[int, dict],
    expected_ids: list[int] | None = None,
) -> dict[int, list[str]]:
    """Validate a span file and return ``{gold_id: BIO2 tags}``; raise on problems."""
    records = read_span_file(path)
    problems = validate_records(records, substrate, expected_ids)
    if problems:
        raise ValueError(f"{path}: {len(problems)} problem(s): " + "; ".join(problems[:10]))
    return {rec["gold_id"]: spans_to_bio2(len(substrate[rec["gold_id"]]["tokens"]),
                                          rec["spans"])
            for rec in records}


def render_annotation(tokens: list[str], spans: list) -> str:
    """Bracketed view, e.g. ``[Preheat]/PRO [oven]/UTE to 350 ° F .``"""
    starts = {s[0]: s for s in spans}
    out = []
    i = 0
    while i < len(tokens):
        if i in starts:
            start, end, label = starts[i][0], starts[i][1], starts[i][2]
            out.append("[" + " ".join(tokens[start:end + 1]) + "]/" + SHORT_LABEL[label])
            i = end + 1
        else:
            out.append(tokens[i])
            i += 1
    return " ".join(out)


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

def _load_manifest(work_dir: Path) -> dict:
    return json.loads((work_dir / "inputs" / "manifest.json").read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--work-dir", default=str(DEFAULT_WORK_DIR))
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("render-inputs", help="write blind a_XX/b_XX input batches")
    p_val = sub.add_parser("validate", help="validate span-format batch outputs")
    p_val.add_argument("files", nargs="+")
    p_ren = sub.add_parser("render", help="bracketed view of an annotated batch")
    p_ren.add_argument("file")
    args = parser.parse_args(argv)

    work_dir = Path(args.work_dir)
    substrate = load_substrate(work_dir / "substrate_1000.jsonl")

    if args.cmd == "render-inputs":
        manifest = write_batch_inputs(substrate, work_dir / "inputs")
        print(f"wrote {len(manifest['batches'])} batches to {work_dir / 'inputs'}")
        return 0

    manifest = _load_manifest(work_dir)
    if args.cmd == "validate":
        status = 0
        for f in args.files:
            expected = manifest["batches"].get(batch_name_for(f))
            if expected is None:
                print(f"{f}: no batch named {batch_name_for(f)!r} in manifest")
                status = 1
                continue
            try:
                records = read_span_file(f)
            except ValueError as exc:
                print(exc)
                status = 1
                continue
            problems = validate_records(records, substrate, expected)
            if problems:
                status = 1
                print(f"{f}: INVALID ({len(problems)} problem(s))")
                for p in problems:
                    print(f"  - {p}")
            else:
                n_spans = sum(len(r["spans"]) for r in records)
                print(f"{f}: OK ({len(records)} sentences, {n_spans} spans)")
        return status

    records = read_span_file(args.file)
    for rec in records:
        row = substrate[rec["gold_id"]]
        note = f"   # {rec['notes']}" if rec.get("notes") else ""
        print(f"{rec['gold_id']:>4} | {render_annotation(row['tokens'], rec['spans'])}{note}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
