"""Optional culinary vocabulary-expansion experiment (Week 5).

Adds high-value culinary terms to the BERT tokenizer as single tokens so the
model no longer has to reassemble them from word-pieces every time. This is an
**experiment** flagged for the Week-14 ablation — it is NOT assumed to help;
whether it does is an empirical question answered after pretraining.

Candidate selection (scale-aware)
---------------------------------
A term is only worth a vocabulary slot if adding it saves many subword tokens
across the whole corpus. We rank candidates by a **value score**::

    value_score = corpus_count * (n_pieces - 1)

which is exactly the number of subword tokens eliminated corpus-wide if the
term becomes one token. A rare 6-piece term scores low; a frequent 3-piece
term scores high. This beats "most fragmented" (which would add rare junk) and
"most frequent" (which would add already-single-token words like ``salt``).

Mean-subword initialization
----------------------------
The plan is explicit and important: each new token's embedding must be
initialized as the **mean of its original subword pieces' embeddings**, not
randomly. A random vector throws away everything BERT already knows; the mean
starts the new token at the centroid of its parts, which is a strong, informed
prior.

Because training happens on the GPU server (Week 8+) and this machine has no
model weights / torch, this module always emits a deterministic **manifest**
(the token list + the subword piece ids to average for each one) so the init
can be applied model-side at load time:

    model.resize_token_embeddings(len(tokenizer))
    for row in manifest:
        emb.weight[row.new_id] = emb.weight[row.piece_ids].mean(0)

If a BERT embedding matrix *is* available locally (``embedding_matrix`` passed
in, e.g. loaded from ``model.safetensors``), this module will also compute and
return the actual init vectors so they can be saved as ``init_embeddings.npy``.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

DEFAULT_EXPANDED_DIR = "tokenizer/culinary_vocab/expanded"


@dataclass
class ExpansionCandidate:
    """A term proposed for addition to the tokenizer vocabulary."""

    term: str
    category: str
    corpus_count: int
    n_pieces: int
    pieces: list[str]
    piece_ids: list[int]
    value_score: int             # corpus_count * (n_pieces - 1)

    def to_row(self) -> dict:
        return asdict(self)


def select_expansion_candidates(
    tokenizer,
    entries,
    *,
    top_k: int = 2000,
    min_pieces: int = 2,
    min_corpus_count: int = 50,
) -> list[ExpansionCandidate]:
    """Pick the highest-value terms to add to the tokenizer.

    Args:
        tokenizer: a loaded BERT tokenizer.
        entries: iterable of objects with ``.term``, ``.category``,
            ``.corpus_count`` (e.g. :class:`culinary_vocab.VocabEntry`).
        top_k: maximum number of tokens to add.
        min_pieces: only consider terms that currently fragment into at least
            this many pieces (1-piece terms are already in-vocabulary).
        min_corpus_count: ignore terms rarer than this (avoids wasting slots).

    Returns:
        Up to ``top_k`` candidates sorted by value_score descending.
    """
    candidates: list[ExpansionCandidate] = []
    seen: set[str] = set()
    for e in entries:
        term = getattr(e, "term", None)
        if not term or term in seen:
            continue
        corpus_count = int(getattr(e, "corpus_count", 0) or 0)
        if corpus_count < min_corpus_count:
            continue
        pieces = tokenizer.tokenize(term)
        n_pieces = len(pieces)
        if n_pieces < min_pieces:
            continue
        seen.add(term)
        piece_ids = tokenizer.convert_tokens_to_ids(pieces)
        candidates.append(
            ExpansionCandidate(
                term=term,
                category=getattr(e, "category", None) or "UNKNOWN",
                corpus_count=corpus_count,
                n_pieces=n_pieces,
                pieces=pieces,
                piece_ids=list(piece_ids),
                value_score=corpus_count * (n_pieces - 1),
            )
        )
    candidates.sort(key=lambda c: (-c.value_score, -c.corpus_count, c.term))
    return candidates[:top_k]


def mean_subword_init(
    candidates: Sequence[ExpansionCandidate],
    embedding_matrix,
):
    """Compute mean-subword init vectors for each candidate.

    Args:
        candidates: the selected expansion candidates.
        embedding_matrix: a 2-D array-like ``[vocab_size, hidden]`` (numpy).

    Returns:
        A numpy array ``[len(candidates), hidden]`` where row ``i`` is the mean
        of candidate ``i``'s subword-piece embeddings.
    """
    import numpy as np

    emb = np.asarray(embedding_matrix)
    hidden = emb.shape[1]
    out = np.zeros((len(candidates), hidden), dtype=emb.dtype)
    for i, c in enumerate(candidates):
        if c.piece_ids:
            out[i] = emb[c.piece_ids].mean(axis=0)
    return out


def expansion_summary(candidates: Sequence[ExpansionCandidate]) -> dict:
    """Aggregate stats about a proposed expansion set."""
    if not candidates:
        return {
            "n_added_tokens": 0,
            "total_tokens_saved": 0,
            "avg_pieces_of_added": 0.0,
            "by_category": {},
        }
    total_saved = sum(c.value_score for c in candidates)
    by_cat: dict[str, int] = {}
    for c in candidates:
        by_cat[c.category] = by_cat.get(c.category, 0) + 1
    return {
        "n_added_tokens": len(candidates),
        "total_tokens_saved": total_saved,
        "avg_pieces_of_added": round(
            sum(c.n_pieces for c in candidates) / len(candidates), 3
        ),
        "min_value_score": candidates[-1].value_score,
        "max_value_score": candidates[0].value_score,
        "by_category": dict(sorted(by_cat.items())),
    }


def save_expansion(
    candidates: Sequence[ExpansionCandidate],
    *,
    out_dir: str | Path = DEFAULT_EXPANDED_DIR,
    tokenizer=None,
    embedding_matrix=None,
    base_model: str = "bert-base-uncased",
) -> dict:
    """Write the expansion manifest (and optionally the init vectors + tokenizer).

    Always writes:
        * ``added_tokens.json`` — the manifest: for each new token, its subword
          pieces and piece ids (the mean-init recipe) + value score.
        * ``expansion_summary.json`` — aggregate statistics.

    Writes if possible:
        * ``init_embeddings.npy`` — mean-subword init vectors, aligned row-wise
          with the manifest (only if ``embedding_matrix`` is provided).
        * the expanded fast tokenizer (``tokenizer.save_pretrained``) with the
          new tokens added (only if ``tokenizer`` is provided).

    The mean-subword init is applied *model-side* at pretraining time; this
    manifest makes that deterministic and reproducible.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = {
        "base_model": base_model,
        "init_method": "mean_subword",
        "note": (
            "Experimental vocabulary expansion for the Week-14 ablation. "
            "Each added token's embedding should be initialized as the mean of "
            "its 'piece_ids' embeddings in the base model, NOT randomly."
        ),
        "n_added_tokens": len(candidates),
        "tokens": [c.to_row() for c in candidates],
    }
    manifest_path = out_dir / "added_tokens.json"
    with open(manifest_path, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=1)

    summary = expansion_summary(candidates)
    with open(out_dir / "expansion_summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=1)

    outputs = {
        "added_tokens": str(manifest_path),
        "expansion_summary": str(out_dir / "expansion_summary.json"),
    }

    # Optional: actual init vectors (only if base embeddings available).
    if embedding_matrix is not None and candidates:
        import numpy as np

        vecs = mean_subword_init(candidates, embedding_matrix)
        npy_path = out_dir / "init_embeddings.npy"
        np.save(npy_path, vecs)
        outputs["init_embeddings"] = str(npy_path)

    # Optional: the expanded tokenizer itself.
    if tokenizer is not None and candidates:
        tokenizer.add_tokens([c.term for c in candidates])
        tok_dir = out_dir / "tokenizer"
        tokenizer.save_pretrained(str(tok_dir))
        outputs["tokenizer"] = str(tok_dir)

    return {"summary": summary, "outputs": outputs}
