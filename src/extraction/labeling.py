"""Weak-supervision labeling functions for culinary NER (Week 6).

Produces span labels over instruction sentences without hand annotation, using
the frozen Week-5 entity schema:

    INGREDIENT, PROCESS, STATE, UTENSIL, CUISINE   (+ O / FOOD_TERM fallback)

Signal sources
--------------
* **Distant supervision (INGREDIENT)** — the RecipeNLG ``ner`` column lists a
  recipe's ingredient names; we string-match those back into the instruction
  text with word-boundary, longest-match-first logic to emit high-precision
  INGREDIENT spans with real character offsets. This is the free, high-yield
  signal (millions of spans).
* **Labeling functions (PROCESS / STATE / UTENSIL / CUISINE)** — gazetteer and
  lexicon matches built from the Week-3/5 vocabularies:
    - PROCESS: cooking verbs (``_VERB_TO_CATEGORY``) + a fast rule-based
      imperative detector (optional spaCy backend).
    - STATE:   preparation adjectives (``_STATES``).
    - UTENSIL: the Week-5 ``UTENSIL_GAZETTEER``.
    - CUISINE: cuisine signal terms (``_CUISINE_SIGNALS``) — low priority.

Label model
-----------
:func:`apply_label_model` combines all labeling-function spans for one sentence
and resolves overlaps with a transparent, auditable rule (longest span wins;
ties broken by a fixed entity priority). It then converts the surviving spans
to BIO2 token tags aligned to a simple word/punctuation tokenization. This is a
deliberately simple stand-in for a Snorkel ``LabelModel``; because the LFs tag
largely disjoint token types, majority voting degenerates to priority merging.
Snorkel can be swapped in later without changing the span interface.

Nothing here requires a GPU; it runs over the full corpus on CPU.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from functools import lru_cache

from src.data.repair import normalize_ner_term
from src.data.vocabulary import (
    _CANONICAL,
    _CUISINE_SIGNALS,
    _STATES,
    _VERB_TO_CATEGORY,
)
from src.tokenization.culinary_vocab import UTENSIL_GAZETTEER

# ──────────────────────────────────────────────────────────────────────────────
# Entity labels (frozen Week-5 schema)
# ──────────────────────────────────────────────────────────────────────────────

INGREDIENT = "INGREDIENT"
PROCESS = "PROCESS"
STATE = "STATE"
UTENSIL = "UTENSIL"
CUISINE = "CUISINE"
OUTSIDE = "O"

ENTITY_LABELS = [INGREDIENT, PROCESS, STATE, UTENSIL, CUISINE]

# Conflict-resolution priority (higher wins on a length tie). INGREDIENT is the
# highest-precision signal (distant supervision from the gazetteer), so it wins.
_LABEL_PRIORITY = {
    INGREDIENT: 5,
    PROCESS: 4,
    STATE: 3,
    UTENSIL: 2,
    CUISINE: 1,
}


# ──────────────────────────────────────────────────────────────────────────────
# Span primitive + tokenization
# ──────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Span:
    """A labeled character span within a sentence."""

    start: int
    end: int
    label: str
    lf: str              # which labeling function produced it
    text: str = ""

    def to_row(self) -> dict:
        return asdict(self)


# Token = a run of word characters (incl. hyphen/apostrophe) OR a single
# punctuation char. Keeping offsets lets us align spans to tokens for BIO2.
_TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9'\-]*|[^\sA-Za-z0-9]")


def tokenize_with_offsets(text: str) -> list[tuple[str, int, int]]:
    """Tokenize ``text`` into (token, start, end) triples with char offsets."""
    return [(m.group(0), m.start(), m.end()) for m in _TOKEN_RE.finditer(text)]


# ──────────────────────────────────────────────────────────────────────────────
# Gazetteer matcher (word-boundary, longest-match-first)
# ──────────────────────────────────────────────────────────────────────────────

def _compile_gazetteer(terms) -> re.Pattern:
    """Compile a case-insensitive, word-boundary, longest-first alternation.

    Sorting by length descending ensures e.g. "baking sheet" matches before
    "sheet", and word boundaries ensure "butter" does not match inside
    "buttermilk".
    """
    cleaned = sorted(
        {t.strip() for t in terms if t and t.strip()},
        key=len, reverse=True,
    )
    if not cleaned:
        return re.compile(r"(?!x)x")  # matches nothing
    alt = "|".join(re.escape(t) for t in cleaned)
    # \b works at word chars; use lookarounds so multiword/pluralish terms match.
    return re.compile(rf"(?<![A-Za-z]){alt}(?![A-Za-z])", re.IGNORECASE)


def match_gazetteer(text: str, pattern: re.Pattern, label: str, lf: str) -> list[Span]:
    """Return non-overlapping longest-match spans for a compiled gazetteer."""
    spans: list[Span] = []
    last_end = -1
    for m in pattern.finditer(text):
        if m.start() < last_end:
            continue  # skip overlap (finditer already left-to-right)
        spans.append(Span(m.start(), m.end(), label, lf, m.group(0)))
        last_end = m.end()
    return spans


# ──────────────────────────────────────────────────────────────────────────────
# Labeling function 1: distant supervision for INGREDIENT
# ──────────────────────────────────────────────────────────────────────────────

def lf_ingredient_distant(text: str, ner_terms: list[str]) -> list[Span]:
    """Distant supervision: match this recipe's NER ingredient names in text.

    Only the recipe's own NER terms are matched (not a global gazetteer), which
    keeps precision high — the terms are known to be ingredients of *this*
    recipe. Matching is word-boundary and longest-first.
    """
    surfaces: set[str] = set()
    for term in ner_terms or []:
        if not isinstance(term, str):
            continue
        raw = term.strip()
        if len(raw) >= 3:
            surfaces.add(raw)
        norm = normalize_ner_term(term)
        if len(norm) >= 3:
            surfaces.add(norm)
    if not surfaces:
        return []
    pattern = _compile_gazetteer(surfaces)
    return match_gazetteer(text, pattern, INGREDIENT, "lf_ingredient_distant")


# ──────────────────────────────────────────────────────────────────────────────
# Labeling function 2: PROCESS (cooking verbs + imperative detection)
# ──────────────────────────────────────────────────────────────────────────────

# All known cooking-verb surface forms (base + inflections) from Week 3.
# Exclude surfaces that are also preparation adjectives in ``_STATES`` so that
# e.g. "chopped"/"minced"/"grated" resolve to STATE (their surface meaning),
# matching the Week-5 categorization decision. This keeps PROCESS = active verbs.
_STATE_SURFACES_LOWER = {s.lower() for s in _STATES}
_PROCESS_SURFACES = (
    (set(_VERB_TO_CATEGORY.keys()) | set(_CANONICAL.keys()))
    - _STATE_SURFACES_LOWER
)


@lru_cache(maxsize=1)
def _process_pattern() -> re.Pattern:
    return _compile_gazetteer(_PROCESS_SURFACES)


def lf_process(text: str) -> list[Span]:
    """Tag cooking-process verbs anywhere they appear (gazetteer match)."""
    return match_gazetteer(text, _process_pattern(), PROCESS, "lf_process")


def lf_process_imperative(text: str) -> list[Span]:
    """Tag the sentence-initial imperative verb as a PROCESS.

    Fast rule: a recipe step typically opens with an imperative cooking verb
    ("Stir the sauce.", "Preheat the oven."). We tag the first token if it is a
    known cooking verb. This complements :func:`lf_process` and raises recall
    for step-initial actions. (A spaCy dependency backend can replace this; see
    :func:`lf_process_spacy`.)
    """
    toks = tokenize_with_offsets(text)
    if not toks:
        return []
    first, start, end = toks[0]
    if first.lower() in _PROCESS_SURFACES:
        return [Span(start, end, PROCESS, "lf_process_imperative", first)]
    return []


def lf_process_spacy(text: str, nlp) -> list[Span]:
    """Optional higher-precision PROCESS detection via spaCy dependency parse.

    Tags tokens whose coarse POS is VERB and whose lemma is a known cooking
    verb. Only used when ``--use-spacy`` is passed and a model is available.
    """
    spans: list[Span] = []
    doc = nlp(text)
    for tok in doc:
        if tok.pos_ == "VERB":
            lemma = tok.lemma_.lower()
            if lemma in _PROCESS_SURFACES or tok.text.lower() in _PROCESS_SURFACES:
                spans.append(
                    Span(tok.idx, tok.idx + len(tok.text), PROCESS,
                         "lf_process_spacy", tok.text)
                )
    return spans


# ──────────────────────────────────────────────────────────────────────────────
# Labeling function 3: STATE (preparation adjectives)
# ──────────────────────────────────────────────────────────────────────────────

@lru_cache(maxsize=1)
def _state_pattern() -> re.Pattern:
    return _compile_gazetteer(_STATES)


def lf_state(text: str) -> list[Span]:
    """Tag ingredient preparation/modifier adjectives (chopped, melted, …)."""
    return match_gazetteer(text, _state_pattern(), STATE, "lf_state")


# ──────────────────────────────────────────────────────────────────────────────
# Labeling function 4: UTENSIL (Week-5 gazetteer)
# ──────────────────────────────────────────────────────────────────────────────

@lru_cache(maxsize=1)
def _utensil_pattern() -> re.Pattern:
    return _compile_gazetteer(UTENSIL_GAZETTEER)


def lf_utensil(text: str) -> list[Span]:
    """Tag cookware/equipment from the curated utensil gazetteer."""
    return match_gazetteer(text, _utensil_pattern(), UTENSIL, "lf_utensil")


# ──────────────────────────────────────────────────────────────────────────────
# Labeling function 5: CUISINE (signal terms, low priority)
# ──────────────────────────────────────────────────────────────────────────────

_CUISINE_SURFACES = sorted(
    {sig for sigs in _CUISINE_SIGNALS.values() for sig in sigs}
)


@lru_cache(maxsize=1)
def _cuisine_pattern() -> re.Pattern:
    return _compile_gazetteer(_CUISINE_SURFACES)


def lf_cuisine(text: str) -> list[Span]:
    """Tag cuisine signal terms (lowest priority; often overlaps INGREDIENT)."""
    return match_gazetteer(text, _cuisine_pattern(), CUISINE, "lf_cuisine")


# ──────────────────────────────────────────────────────────────────────────────
# Run all labeling functions over one sentence
# ──────────────────────────────────────────────────────────────────────────────

def apply_labeling_functions(
    text: str,
    ner_terms: list[str],
    *,
    nlp=None,
    include_cuisine: bool = False,
) -> list[Span]:
    """Run every labeling function over one sentence and return all spans.

    Args:
        text: the instruction sentence.
        ner_terms: this recipe's NER ingredient names (for distant supervision).
        nlp: optional loaded spaCy model (enables the dependency-based PROCESS LF).
        include_cuisine: include the low-priority CUISINE LF (off by default
            because cuisine is better handled per-recipe, not per-token).

    Returns:
        All spans from all LFs (unresolved; may overlap).
    """
    spans: list[Span] = []
    spans += lf_ingredient_distant(text, ner_terms)
    if nlp is not None:
        spans += lf_process_spacy(text, nlp)
    else:
        spans += lf_process(text)
        spans += lf_process_imperative(text)
    spans += lf_state(text)
    spans += lf_utensil(text)
    if include_cuisine:
        spans += lf_cuisine(text)
    return spans


# ──────────────────────────────────────────────────────────────────────────────
# Label model: resolve conflicts + emit BIO2
# ──────────────────────────────────────────────────────────────────────────────

def resolve_spans(spans: list[Span]) -> list[Span]:
    """Resolve overlapping spans: longest wins, then higher label priority.

    Deterministic and transparent. Returns a non-overlapping span list sorted
    by start offset.
    """
    # Sort so the "best" span for any region comes first: longer first, then
    # higher priority, then earlier start.
    ordered = sorted(
        spans,
        key=lambda s: (-(s.end - s.start), -_LABEL_PRIORITY.get(s.label, 0), s.start),
    )
    kept: list[Span] = []
    for s in ordered:
        if any(not (s.end <= k.start or s.start >= k.end) for k in kept):
            continue  # overlaps an already-kept (better) span
        kept.append(s)
    kept.sort(key=lambda s: s.start)
    return kept


def spans_to_bio2(
    text: str, spans: list[Span]
) -> tuple[list[str], list[str]]:
    """Convert resolved spans to (tokens, BIO2 tags) aligned by char offsets.

    A token is tagged ``B-<label>`` if it starts a span, ``I-<label>`` if it
    continues one, else ``O``.
    """
    toks = tokenize_with_offsets(text)
    tokens = [t for t, _, _ in toks]
    tags = [OUTSIDE] * len(toks)
    resolved = resolve_spans(spans)
    for span in resolved:
        first = True
        for i, (_, s_start, s_end) in enumerate(toks):
            # token overlaps the span?
            if s_start < span.end and s_end > span.start:
                tags[i] = ("B-" if first else "I-") + span.label
                first = False
    return tokens, tags


def label_sentence(
    text: str,
    ner_terms: list[str],
    *,
    nlp=None,
    include_cuisine: bool = False,
) -> dict:
    """Full pipeline for one sentence: LFs -> resolve -> BIO2.

    Returns a dict: {text, tokens, tags, spans (resolved, as rows),
    lf_spans (all, as rows)}.
    """
    all_spans = apply_labeling_functions(
        text, ner_terms, nlp=nlp, include_cuisine=include_cuisine
    )
    resolved = resolve_spans(all_spans)
    tokens, tags = spans_to_bio2(text, all_spans)
    return {
        "text": text,
        "tokens": tokens,
        "tags": tags,
        "spans": [s.to_row() for s in resolved],
        "lf_spans": [s.to_row() for s in all_spans],
    }
