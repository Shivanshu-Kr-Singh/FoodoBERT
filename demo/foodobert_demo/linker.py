"""Entity linking: sample KG, vocabulary and USDA FoodData Central (exact name match only)."""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path

from .kg_index import KGIndex
from .text import slug

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
NUTRIENTS = ("Energy", "Protein", "Fat", "Carbohydrate", "Fiber", "Sugar", "Sodium")


def load_vocab(path: Path = DATA_DIR / "vocab_slim.json") -> dict[str, int]:
    """Slim ingredient vocabulary: canonical term -> recipe count."""
    return {n: int(c) for n, c in json.loads(path.read_text(encoding="utf-8"))["terms"]}


def load_usda(links: Path = DATA_DIR / "usda_links.tsv",
              nutrients: Path = DATA_DIR / "usda_nutrients.json") -> dict[str, dict]:
    """normalized name -> {fdc_id, description, method, score, per100g}."""
    nut = json.loads(nutrients.read_text(encoding="utf-8"))
    out: dict[str, dict] = {}
    with open(links, encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            name = row["ingredient"].strip().lower()
            if not row["fdc_id"].strip():  # the top-500 file also lists names with no USDA match
                continue
            out[name] = {
                "fdc_id": row["fdc_id"],
                "description": row["usda_description"],
                "method": row["method"],
                "score": float(row["score"]),
                "per100g": (nut.get(name) or {}).get("per100g"),
            }
    return out


@dataclass
class Linker:
    ix: KGIndex
    vocab: dict[str, int] = field(default_factory=dict)
    usda: dict[str, dict] = field(default_factory=dict)

    def usda_match(self, name: str) -> dict | None:
        """Exact normalized name, then its singular form; nothing fuzzy."""
        from .text import singular
        n = name.strip().lower()
        if n in self.usda:
            return self.usda[n]
        parts = n.split(" ")
        if parts:
            parts[-1] = singular(parts[-1])
            return self.usda.get(" ".join(parts))
        return None

    def link_ingredient(self, name: str) -> dict:
        key = slug(name)
        usda = self.usda_match(name) if name else None
        return {
            "kg_linked": key in self.ix.category,
            "vocab_linked": name in self.vocab,
            "usda": usda,
        }

    def link_process(self, canonical: str) -> bool:
        return canonical in self.ix.process_freq
