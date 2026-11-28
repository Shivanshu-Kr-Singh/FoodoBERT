"""Build data/vocab_slim.json and data/process_vocab.json from the full vocabularies.

The full ingredient vocabulary (about 59 MB) is not shipped with the demo. The slim
file keeps the top-N terms by recipe_count plus every canonicalName in the sample KG.

Usage:
  python scripts/build_slim_data.py --ingredient-vocab PATH/ingredient_vocabulary.json \
      --process-vocab PATH/cooking_process_vocabulary.json --sample-kg data/sample_kg.nt \
      --out-dir data --top-n 5000
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

CANON = re.compile(r'<http://foodobert\.org/ontology#canonicalName> "(.*)" \.$')


def kg_names(path: Path) -> set[str]:
    names: set[str] = set()
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            m = CANON.search(line.rstrip("\n"))
            if m:
                names.add(m.group(1))
    return names


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ingredient-vocab", required=True, type=Path)
    ap.add_argument("--process-vocab", required=True, type=Path)
    ap.add_argument("--sample-kg", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--top-n", type=int, default=5000)
    a = ap.parse_args()

    terms = json.loads(a.ingredient_vocab.read_text(encoding="utf-8"))["terms"]
    count = {t["canonical_term"]: int(t.get("recipe_count", 0)) for t in terms}
    del terms
    top = sorted(count, key=lambda n: (-count[n], n))[: a.top_n]
    keep = dict.fromkeys(top)
    for n in sorted(kg_names(a.sample_kg)):
        keep.setdefault(n)
    rows = [[n, count.get(n, 0)] for n in keep]
    a.out_dir.mkdir(parents=True, exist_ok=True)
    (a.out_dir / "vocab_slim.json").write_text(json.dumps({
        "derived_from": "ingredient_vocabulary.json (canonical_term, recipe_count)",
        "top_n": a.top_n,
        "terms": rows,
    }, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")

    proc = json.loads(a.process_vocab.read_text(encoding="utf-8"))["terms"]
    slim = [{k: t[k] for k in ("canonical_term", "category", "surface_forms", "confidence", "corpus_count")}
            for t in proc]
    (a.out_dir / "process_vocab.json").write_text(
        json.dumps({"terms": slim}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"vocab_slim: {len(rows)} terms; process_vocab: {len(slim)} terms")


if __name__ == "__main__":
    main()
