"""Text helpers: name normalisation, slugs, tokenising and BIO span decoding."""
from __future__ import annotations

import re
from collections.abc import Sequence

_TOKEN_RE = re.compile(r"\w+(?:[-']\w+)*|[^\w\s]")


def slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", s.strip()).strip("_").lower()


def singular(w: str) -> str:
    if len(w) <= 3 or w.endswith(("ss", "us", "is")):
        return w
    if w.endswith("ies"):
        return w[:-3] + "y"
    if w.endswith(("oes", "ches", "shes", "xes", "sses")):
        return w[:-2]
    if w.endswith("s"):
        return w[:-1]
    return w


def normalize_name(raw: str) -> str:
    n = re.sub(r"\([^)]*\)", " ", raw.lower())
    n = re.sub(r"[^a-zà-ÿ'\- ]+", " ", n)
    n = re.sub(r"\s+", " ", n).strip()
    if not n:
        return ""
    parts = n.split(" ")
    parts[-1] = singular(parts[-1])
    return " ".join(parts)


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text)


def split_text(text: str) -> list[str]:
    """Split free recipe text into sentences (newline, then sentence-final punctuation)."""
    out: list[str] = []
    for line in text.splitlines():
        out += [s.strip() for s in re.split(r"(?<=[.!?])\s+", line) if s.strip()]
    return out


def decode_spans(tokens: Sequence[str], tagged: Sequence[tuple[str, float]]) -> list[tuple[str, int, int, float]]:
    """BIO2 -> (label, start, end_exclusive, mean confidence). A stray I- starts a span."""
    spans, cur = [], None
    for i, (tag, p) in enumerate(tagged):
        if tag == "O":
            if cur:
                spans.append(cur)
            cur = None
            continue
        bio, lab = tag.split("-", 1)
        if bio == "B" or cur is None or cur[0] != lab:
            if cur:
                spans.append(cur)
            cur = [lab, i, i + 1, [p]]
        else:
            cur[2] = i + 1
            cur[3].append(p)
    if cur:
        spans.append(cur)
    return [(lab, s, e, sum(ps) / len(ps)) for lab, s, e, ps in spans]
