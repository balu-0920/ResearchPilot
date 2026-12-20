"""Combining ranked candidate lists: weighted Reciprocal Rank Fusion (default) or min-max linear fusion.

Every candidate keeps the evidence of the retrievers that found it (`dense_*`, `bm25_*`), so the original rankings are preserved.
"""
from app.services.retrieval.types import Candidate

RRF_DEFAULT_K = 60  # Cormack et al. 2009


def _merge(into: dict[str, Candidate], items: list[Candidate]) -> None:
    for c in items:
        have = into.get(c.chunk_id)
        if have is None:
            into[c.chunk_id] = c
            continue
        for f in ("dense_score", "dense_rank", "bm25_score", "bm25_rank"):  # keep the best evidence from each retriever
            new, old = getattr(c, f), getattr(have, f)
            if new is not None and (old is None or (f.endswith("rank") and new < old) or (f.endswith("score") and new > old)):
                setattr(have, f, new)
        have.from_queries = sorted(set(have.from_queries) | set(c.from_queries))
        have.section = have.section or c.section
        have.title = have.title or c.title


def rrf(rankings: list[tuple[list[Candidate], float]], k: int = RRF_DEFAULT_K) -> list[Candidate]:
    """Weighted RRF over any number of ranked lists: score(d) = sum_i weight_i / (k + rank_i(d)). Overlapping chunks are merged."""
    merged: dict[str, Candidate] = {}
    scores: dict[str, float] = {}
    for items, weight in rankings:
        for rank, c in enumerate(items, start=1):
            scores[c.chunk_id] = scores.get(c.chunk_id, 0.0) + weight / (k + rank)
        _merge(merged, items)
    for cid, c in merged.items():
        c.fused_score = scores[cid]
    return sorted(merged.values(), key=lambda c: (-(c.fused_score or 0.0), c.chunk_id))


def _minmax(values: list[float]) -> list[float]:
    lo, hi = min(values), max(values)
    return [1.0 if hi == lo else (v - lo) / (hi - lo) for v in values]


def linear(rankings: list[tuple[list[Candidate], float]], key: list[str]) -> list[Candidate]:
    """Score-based fusion: min-max normalise each list's raw scores, then take the weighted sum. `key` names the raw score
    attribute of each list ("dense_score" / "bm25_score"). Shown for comparison; RRF is the default because raw BM25 and cosine
    scores are not on a comparable scale."""
    merged: dict[str, Candidate] = {}
    fused: dict[str, float] = {}
    for (items, weight), attr in zip(rankings, key):
        if not items:
            continue
        for c, n in zip(items, _minmax([getattr(c, attr) or 0.0 for c in items])):
            fused[c.chunk_id] = fused.get(c.chunk_id, 0.0) + weight * n
        _merge(merged, items)
    for cid, c in merged.items():
        c.fused_score = fused[cid]
    return sorted(merged.values(), key=lambda c: (-(c.fused_score or 0.0), c.chunk_id))
