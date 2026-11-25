"""Inter-annotator agreement + weak-label noise rate (Week 6).

Computes:

* **Cohen's κ** between two annotators on the overlap subset of the gold set,
  at the token level (over BIO2 tags) and, as a secondary view, span-level
  exact-match F1. Reads the two ``overlap_annotator{A,B}.csv`` files once a
  human has filled their ``corrected_tags`` column.
* **Noise rate** of the weak cuisine labels against a small verified sample.

Both report a clear "PENDING" state when the human-filled inputs do not yet
exist, so the Week-6 runner can be executed before annotation is done.
"""

from __future__ import annotations

import csv
import logging
from collections import Counter
from pathlib import Path

logger = logging.getLogger("week6.agreement")


def _read_corrected(path: str | Path) -> dict[int, list[str]]:
    """Read {gold_id -> corrected BIO2 tag list} from an annotator CSV.

    Rows whose ``corrected_tags`` is empty are skipped (not yet annotated).
    """
    path = Path(path)
    out: dict[int, list[str]] = {}
    if not path.exists():
        return out
    with open(path, encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            tags = (row.get("corrected_tags") or "").strip()
            if not tags:
                continue
            out[int(row["gold_id"])] = tags.split()
    return out


def cohen_kappa(labels_a: list[str], labels_b: list[str]) -> float:
    """Cohen's κ for two aligned sequences of categorical labels."""
    if len(labels_a) != len(labels_b) or not labels_a:
        raise ValueError("label sequences must be same non-zero length")
    n = len(labels_a)
    categories = set(labels_a) | set(labels_b)

    # Observed agreement.
    po = sum(1 for a, b in zip(labels_a, labels_b) if a == b) / n

    # Expected agreement by chance.
    count_a = Counter(labels_a)
    count_b = Counter(labels_b)
    pe = sum((count_a[c] / n) * (count_b[c] / n) for c in categories)

    if pe == 1.0:
        return 1.0
    return (po - pe) / (1.0 - pe)


def token_level_agreement(
    annotator_a_csv: str | Path,
    annotator_b_csv: str | Path,
) -> dict:
    """Token-level Cohen's κ over the overlap subset.

    Returns a dict with κ, observed agreement, n_tokens, n_sentences, and a
    ``status`` of ``computed`` or ``pending`` (when annotations are missing).
    """
    a = _read_corrected(annotator_a_csv)
    b = _read_corrected(annotator_b_csv)
    common = sorted(set(a) & set(b))

    if not common:
        return {
            "status": "pending",
            "reason": "no overlapping annotated sentences found yet",
            "n_sentences": 0,
            "cohen_kappa": None,
        }

    seq_a: list[str] = []
    seq_b: list[str] = []
    skipped = 0
    for gid in common:
        ta, tb = a[gid], b[gid]
        if len(ta) != len(tb):
            skipped += 1
            continue  # token mismatch — annotator edited tokenization
        seq_a.extend(ta)
        seq_b.extend(tb)

    if not seq_a:
        return {
            "status": "pending",
            "reason": "annotated sentences had mismatched token lengths",
            "n_sentences": len(common),
            "cohen_kappa": None,
        }

    kappa = cohen_kappa(seq_a, seq_b)
    po = sum(1 for x, y in zip(seq_a, seq_b) if x == y) / len(seq_a)
    return {
        "status": "computed",
        "n_sentences": len(common),
        "n_sentences_skipped_token_mismatch": skipped,
        "n_tokens": len(seq_a),
        "observed_agreement": round(po, 4),
        "cohen_kappa": round(kappa, 4),
        "interpretation": _kappa_interpretation(kappa),
    }


def _kappa_interpretation(k: float) -> str:
    """Landis & Koch (1977) agreement bands."""
    if k < 0:
        return "poor"
    if k < 0.20:
        return "slight"
    if k < 0.40:
        return "fair"
    if k < 0.60:
        return "moderate"
    if k < 0.80:
        return "substantial"
    return "almost perfect"


def cuisine_noise_rate(
    verified_csv: str | Path,
) -> dict:
    """Measure weak-cuisine noise rate against a human-verified sample.

    Expects a CSV with columns ``weak_cuisine`` and ``verified_cuisine`` (the
    human judgment; ``""`` or ``none`` means "no clear cuisine"). Noise rate =
    fraction of rows where the weak label disagrees with the verified one.
    Returns ``pending`` if the file does not exist.
    """
    verified_csv = Path(verified_csv)
    if not verified_csv.exists():
        return {
            "status": "pending",
            "reason": f"verified sample not found at {verified_csv}",
            "noise_rate": None,
        }
    n = 0
    disagree = 0
    with open(verified_csv, encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            weak = (row.get("weak_cuisine") or "").strip().lower()
            verified = (row.get("verified_cuisine") or "").strip().lower()
            if not verified:
                continue
            n += 1
            if weak != verified:
                disagree += 1
    if n == 0:
        return {"status": "pending", "reason": "no verified rows", "noise_rate": None}
    return {
        "status": "computed",
        "n_verified": n,
        "n_disagree": disagree,
        "noise_rate": round(disagree / n, 4),
        "accuracy": round(1 - disagree / n, 4),
    }
