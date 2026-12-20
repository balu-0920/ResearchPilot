"""Candidate post-processing for retrieval: query clean-up, near-duplicate removal, and optional lexical fusion.

All of this works on the candidates the dense vector search already returned for ONE project, so it can never surface a
chunk from another project and never needs another database round trip.

* normalize_query     - whitespace/control-character clean-up only; the wording is never rewritten.
* drop_near_duplicates- the same passage uploaded twice (or heavily overlapping chunks) must not fill the top-K with copies.

(BM25 and rank fusion live in services/retrieval/: an independent project-wide BM25 index and weighted RRF.)
"""
import re

from app.services.text_analysis import tokens

_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")


def normalize_query(query: str) -> str:
    return re.sub(r"\s+", " ", _CONTROL.sub(" ", query)).strip()


def _jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def drop_near_duplicates(items: list, threshold: float = 0.9, key=lambda x: x.text) -> list:
    """Keep the first (best-ranked) of any group whose content-word sets overlap by at least `threshold` (Jaccard)."""
    kept: list = []
    kept_tokens: list[set[str]] = []
    for item in items:
        t = tokens(key(item))
        if any(_jaccard(t, other) >= threshold for other in kept_tokens):
            continue
        kept.append(item)
        kept_tokens.append(t)
    return kept
