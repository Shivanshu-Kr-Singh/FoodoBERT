"""Whole-entity span masking with salience weighting (Week 9, plan item 1).

Plan requirements:
  * Mask complete multiword entities ("garam masala", "finely chopped"), not
    random wordpieces.
  * Weight mask probability by term salience: PMI or TF-IDF against a general
    corpus.
  * Culinary entities masked more often than function words.
  * Optional curriculum: start near-uniform, increase entity bias over
    training.

Grounding in real project data (no invented numbers):
  * The entity gazetteer is the Week-3/6 vocabularies already built over the
    FULL corpus: ``data/processed/ingredient_vocabulary.json`` (87,296 terms,
    ``corpus_count`` = exact full-corpus frequency) and
    ``data/processed/cooking_process_vocabulary.json`` (85 canonical cooking
    actions with ``corpus_count``). These are the same gazetteers Week 6's
    labeling functions use (``src/extraction/labeling.py``,
    ``src/extraction/gazetteers.py``), so "entity" here means exactly what
    Week 6 already calls INGREDIENT / PROCESS.
  * "Salience" is a PMI-style score: how much more frequent a term is in THIS
    corpus than in general English. General-English frequency comes from
    ``wordfreq`` (Spells/Speer's library, log-frequency over a large web+book
    corpus) — an external, general reference corpus, exactly as the plan
    specifies ("PMI ... against a general corpus"). A rare general-English
    word that is extremely common in recipes (e.g. "garam", "masala") scores
    high; a function word ("the", "and") scores low because it is common
    everywhere, not just here.

No torch is imported here — term salience + the entity gazetteer are pure
Python/JSON, so this module (and its full-dataset-derived salience table) can
be built and unit-tested on the Mac. The masking collator that CONSUMES this
table (built in :mod:`src.training.objectives`) needs ``torch`` and is lazy.
"""

from __future__ import annotations

import json
import logging
import math
import re
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger("week9.entity_salience")

DEFAULT_INGREDIENT_VOCAB = "data/processed/ingredient_vocabulary.json"
DEFAULT_PROCESS_VOCAB = "data/processed/cooking_process_vocabulary.json"

# Floor for general-English frequency lookups so a term wordfreq has never
# seen (frequency 0) doesn't produce a division-by-zero / infinite PMI. This
# mirrors standard PMI-smoothing practice; chosen as one order of magnitude
# below wordfreq's own minimum nonzero frequency for English (~1e-8).
_MIN_GENERAL_FREQ = 1e-9


@dataclass(frozen=True)
class SalienceEntry:
    """One gazetteer term with its corpus-internal and PMI-style salience."""

    term: str
    category: str              # "INGREDIENT" or "PROCESS"
    corpus_count: int          # exact full-corpus frequency (Week 3/6)
    corpus_freq: float         # corpus_count / total_corpus_tokens_estimate
    general_freq: float        # wordfreq general-English frequency
    pmi_score: float           # log(corpus_freq / general_freq), clipped >= 0

    def to_row(self) -> dict:
        return {
            "term": self.term,
            "category": self.category,
            "corpus_count": self.corpus_count,
            "corpus_freq": self.corpus_freq,
            "general_freq": self.general_freq,
            "pmi_score": self.pmi_score,
        }


def _load_terms(path: str | Path, category: str) -> list[tuple[str, int]]:
    """Load (term, corpus_count) pairs from a Week-3/6 vocabulary JSON."""
    path = Path(path)
    if not path.exists():
        logger.warning("Vocabulary not found at %s; skipping %s terms.", path, category)
        return []
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    rows = data.get("terms", [])
    out: list[tuple[str, int]] = []
    for row in rows:
        term = (row.get("canonical_term") or "").strip()
        if not term or term == "UNKNOWN":
            continue
        count = int(row.get("corpus_count", 0) or 0)
        if count <= 0:
            continue
        out.append((term, count))
    return out


def _general_frequency(term: str) -> float:
    """General-English frequency of a (possibly multiword) term via wordfreq.

    For a multiword term ("garam masala"), the whole-phrase frequency is
    approximated as the geometric mean of its constituent words' individual
    frequencies — wordfreq itself only scores single tokens. This is the
    standard way to extend a unigram frequency source to short phrases
    without inventing a new frequency model: a phrase is at most as frequent
    as its rarest constituent word, and the geometric mean captures that
    while still reflecting multiple rare words compounding (masala * garam is
    rarer in general English than either word alone appearing in isolation,
    which is exactly the PMI signal we want for "this is a distinctly
    culinary multiword unit").
    """
    from wordfreq import word_frequency

    words = term.lower().split()
    if not words:
        return _MIN_GENERAL_FREQ
    freqs = [max(word_frequency(w, "en"), _MIN_GENERAL_FREQ) for w in words]
    # geometric mean
    log_sum = sum(math.log(f) for f in freqs)
    return math.exp(log_sum / len(freqs))


def build_salience_table(
    ingredient_vocab_path: str | Path = DEFAULT_INGREDIENT_VOCAB,
    process_vocab_path: str | Path = DEFAULT_PROCESS_VOCAB,
    *,
    total_corpus_tokens: int = 306_652_780,
) -> list[SalienceEntry]:
    """Build the full-dataset entity salience table (INGREDIENT + PROCESS).

    Args:
        ingredient_vocab_path / process_vocab_path: the Week-3/6 vocabulary
            JSONs, built over the FULL 2,231,142-recipe corpus (not sampled —
            ``corpus_count`` in those files is an exact full-corpus count).
        total_corpus_tokens: the Week-4/8 measured per-epoch token count for
            the primary (structured) corpus variant (1,782,865 train docs x
            ~172 avg tokens/doc, from ``plan_dapt()`` / `training_metadata.json`
            — this is the SAME number Week 8's training plan uses, not a new
            estimate), used to convert a raw term count into an approximate
            corpus-internal frequency for the PMI ratio.

    Returns:
        A list of :class:`SalienceEntry`, one per gazetteer term, covering
        the full corpus vocabulary (not a sample of it) because the source
        vocabularies themselves are full-corpus artifacts from Week 3/6.
    """
    entries: list[SalienceEntry] = []
    for path, category in (
        (ingredient_vocab_path, "INGREDIENT"),
        (process_vocab_path, "PROCESS"),
    ):
        for term, count in _load_terms(path, category):
            corpus_freq = count / total_corpus_tokens
            general_freq = _general_frequency(term)
            # PMI-style score: log ratio of corpus-internal to general-English
            # frequency, clipped at 0 so a term that is LESS frequent here
            # than in general English (shouldn't normally happen for a
            # culinary gazetteer term, but guards against noise) does not
            # get a negative masking boost.
            pmi = math.log(corpus_freq / general_freq)
            entries.append(SalienceEntry(
                term=term,
                category=category,
                corpus_count=count,
                corpus_freq=corpus_freq,
                general_freq=general_freq,
                pmi_score=max(pmi, 0.0),
            ))
    entries.sort(key=lambda e: -e.pmi_score)
    return entries


def salience_table_summary(entries: list[SalienceEntry]) -> dict:
    """Aggregate stats: coverage, score distribution, category breakdown."""
    if not entries:
        return {"n_terms": 0}
    scores = [e.pmi_score for e in entries]
    scores_sorted = sorted(scores)
    n = len(scores_sorted)

    def _pct(p: float) -> float:
        idx = min(n - 1, int(round(p * (n - 1))))
        return round(scores_sorted[idx], 3)

    by_cat: dict[str, int] = {}
    for e in entries:
        by_cat[e.category] = by_cat.get(e.category, 0) + 1

    return {
        "n_terms": n,
        "by_category": by_cat,
        "pmi_score_min": round(scores_sorted[0], 3),
        "pmi_score_p50": _pct(0.50),
        "pmi_score_p90": _pct(0.90),
        "pmi_score_max": round(scores_sorted[-1], 3),
        "top_10_terms": [
            {"term": e.term, "category": e.category, "pmi_score": round(e.pmi_score, 3)}
            for e in entries[:10]
        ],
    }


def write_salience_table(entries: list[SalienceEntry], out_path: str | Path) -> Path:
    """Write the salience table + summary to JSON for reuse by the masking collator."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "summary": salience_table_summary(entries),
        "terms": [e.to_row() for e in entries],
    }
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=1)
    return out_path


# ──────────────────────────────────────────────────────────────────────────────
# Token-level salience lookup (used by the masking collator at train time)
# ──────────────────────────────────────────────────────────────────────────────

_WORD_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9'\-]*")


def build_term_pattern(entries: list[SalienceEntry]) -> re.Pattern:
    """Compile a longest-match-first, word-boundary regex over all entity terms.

    Reuses the exact matching convention already established in Week 6
    (``src.extraction.labeling._compile_gazetteer``): case-insensitive,
    longest term wins on overlap, matches only at word boundaries so
    "butter" does not match inside "buttermilk".
    """
    terms = sorted({e.term for e in entries if e.term}, key=len, reverse=True)
    if not terms:
        return re.compile(r"(?!x)x")
    alt = "|".join(re.escape(t) for t in terms)
    return re.compile(rf"(?<![A-Za-z]){alt}(?![A-Za-z])", re.IGNORECASE)


def find_entity_spans(text: str, pattern: re.Pattern) -> list[tuple[int, int, str]]:
    """Non-overlapping, longest-first entity character spans in ``text``."""
    spans: list[tuple[int, int, str]] = []
    last_end = -1
    for m in pattern.finditer(text):
        if m.start() < last_end:
            continue
        spans.append((m.start(), m.end(), m.group(0)))
        last_end = m.end()
    return spans
