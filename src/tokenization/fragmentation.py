"""BERT tokenizer fragmentation analysis for culinary language (Week 5).

Quantifies how badly the stock ``bert-base-uncased`` WordPiece tokenizer
splits culinary terminology. A term that fragments into many subword pieces
is one the model must reassemble from context every time it appears, which is
exactly the kind of domain mismatch domain-adaptive pretraining is meant to
fix (and which the optional vocabulary-expansion experiment targets).

What "fragmentation" means here
-------------------------------
For a term ``t``, fragmentation is the number of WordPiece sub-tokens the
tokenizer produces for ``t`` *on its own* (``tokenizer.tokenize(t)``), with no
``[CLS]``/``[SEP]``. ``"salt"`` → ``["salt"]`` → 1 (in-vocabulary, ideal);
``"garam masala"`` → ``["ga","##ram","mas","##ala"]`` → 4 (badly fragmented).

Scale adaptation (2.23M-recipe corpus)
--------------------------------------
The plan asks for "the top 1000 NER terms". With ~87K distinct ingredient
names following a Zipfian distribution, a flat top-1000 cut ignores the long
tail the model actually sees. So every aggregate here is reported **two ways**:

* **unweighted** — the mean over *distinct* terms (vocabulary view), and
* **frequency-weighted** — the mean weighted by each term's corpus frequency
  (``corpus_count``), i.e. the fragmentation the model experiences per token
  occurrence during pretraining.

The frequency-weighted number is the honest one at scale: a rare 6-piece term
barely matters, a frequent 3-piece term matters a lot.

This module performs *analysis only* — it loads the tokenizer (reusing
:func:`src.corpus.builder.load_bert_tokenizer`) and never trains anything.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field

# A curated probe set straight from the Week-5 plan: terms that are culinary,
# multilingual, and known to stress a general-English tokenizer.
PROBE_TERMS: list[str] = [
    "garam masala",
    "tandoori",
    "panch phoron",
    "julienne",
    "béchamel",
    "cacciatore",
    "roux",
    "mise en place",
    "al dente",
]

# Common English words used as a sanity baseline: these should be 1-2 pieces.
ENGLISH_BASELINE_TERMS: list[str] = [
    "water", "sugar", "salt", "butter", "flour", "egg", "milk", "oil",
    "the", "and", "with", "cook", "heat", "add", "stir", "bake",
]


def tokenize_pieces(tokenizer, term: str) -> list[str]:
    """WordPiece sub-tokens for a term on its own (no special tokens)."""
    if not isinstance(term, str) or not term.strip():
        return []
    return tokenizer.tokenize(term.strip())


def fragmentation_of(tokenizer, term: str) -> int:
    """Number of WordPiece pieces for ``term`` (0 for empty/invalid)."""
    return len(tokenize_pieces(tokenizer, term))


@dataclass
class TermFragmentation:
    """Fragmentation record for a single term."""

    term: str
    pieces: list[str]
    n_pieces: int
    corpus_count: int = 0           # 0 when frequency is unknown (probe sets)
    category: str | None = None

    def to_row(self) -> dict:
        return {
            "term": self.term,
            "n_pieces": self.n_pieces,
            "pieces": " ".join(self.pieces),
            "corpus_count": self.corpus_count,
            "category": self.category,
        }


@dataclass
class FragmentationReport:
    """Aggregate fragmentation statistics over a set of terms."""

    label: str
    n_terms: int
    # Unweighted (vocabulary view): mean over distinct terms.
    avg_fragmentation: float
    # Frequency-weighted (corpus view): mean weighted by corpus_count.
    weighted_avg_fragmentation: float | None
    total_pieces: int
    total_term_occurrences: int                 # sum of corpus_count
    histogram: dict[int, int] = field(default_factory=dict)      # n_pieces -> #terms
    weighted_histogram: dict[int, int] = field(default_factory=dict)  # n_pieces -> sum corpus_count
    pct_in_vocab: float = 0.0                   # share of terms that are 1 piece
    pct_fragmented_gt4: float = 0.0             # share of terms with >4 pieces
    worst: list[dict] = field(default_factory=list)             # most-fragmented terms

    def to_dict(self) -> dict:
        return asdict(self)


def analyze_terms(
    tokenizer,
    terms: Iterable[str],
    *,
    counts: dict[str, int] | None = None,
    categories: dict[str, str] | None = None,
) -> list[TermFragmentation]:
    """Compute fragmentation for every term.

    Args:
        tokenizer: a loaded BERT tokenizer.
        terms: terms to analyze (deduplicated internally, order preserved).
        counts: optional term -> corpus_count (for frequency weighting).
        categories: optional term -> entity category label.

    Returns:
        A list of :class:`TermFragmentation`, one per distinct term.
    """
    counts = counts or {}
    categories = categories or {}
    seen: set[str] = set()
    out: list[TermFragmentation] = []
    for term in terms:
        if not isinstance(term, str):
            continue
        key = term.strip()
        if not key or key in seen:
            continue
        seen.add(key)
        pieces = tokenize_pieces(tokenizer, key)
        out.append(
            TermFragmentation(
                term=key,
                pieces=pieces,
                n_pieces=len(pieces),
                corpus_count=int(counts.get(key, 0)),
                category=categories.get(key),
            )
        )
    return out


def summarize(
    label: str,
    records: list[TermFragmentation],
    *,
    worst_n: int = 25,
) -> FragmentationReport:
    """Aggregate per-term fragmentation records into a report.

    Produces both the unweighted (per-distinct-term) and the
    frequency-weighted (per-corpus-occurrence) averages.
    """
    valid = [r for r in records if r.n_pieces > 0]
    n = len(valid)
    if n == 0:
        return FragmentationReport(
            label=label, n_terms=0, avg_fragmentation=0.0,
            weighted_avg_fragmentation=None, total_pieces=0,
            total_term_occurrences=0,
        )

    total_pieces = sum(r.n_pieces for r in valid)
    avg = total_pieces / n

    histogram: Counter[int] = Counter(r.n_pieces for r in valid)
    weighted_hist: Counter[int] = Counter()
    weighted_num = 0
    total_occ = 0
    for r in valid:
        weighted_hist[r.n_pieces] += r.corpus_count
        weighted_num += r.n_pieces * r.corpus_count
        total_occ += r.corpus_count
    weighted_avg = (weighted_num / total_occ) if total_occ > 0 else None

    in_vocab = sum(1 for r in valid if r.n_pieces == 1)
    frag_gt4 = sum(1 for r in valid if r.n_pieces > 4)

    worst = sorted(valid, key=lambda r: (r.n_pieces, r.corpus_count), reverse=True)
    worst_rows = [r.to_row() for r in worst[:worst_n]]

    return FragmentationReport(
        label=label,
        n_terms=n,
        avg_fragmentation=round(avg, 4),
        weighted_avg_fragmentation=round(weighted_avg, 4) if weighted_avg is not None else None,
        total_pieces=total_pieces,
        total_term_occurrences=total_occ,
        histogram=dict(sorted(histogram.items())),
        weighted_histogram=dict(sorted(weighted_hist.items())),
        pct_in_vocab=round(100 * in_vocab / n, 2),
        pct_fragmented_gt4=round(100 * frag_gt4 / n, 2),
        worst=worst_rows,
    )


def analyze_probe_set(tokenizer, terms: list[str] | None = None) -> dict:
    """Run the fixed curated probe set from the plan and return a report dict.

    This is the "BERT tokenizer analysis" task: tokenize the hand-picked
    culinary terms and observe fragmentation.
    """
    terms = terms if terms is not None else PROBE_TERMS
    records = analyze_terms(tokenizer, terms)
    report = summarize("probe_terms", records, worst_n=len(records))
    return {
        "report": report.to_dict(),
        "terms": [r.to_row() for r in records],
    }
