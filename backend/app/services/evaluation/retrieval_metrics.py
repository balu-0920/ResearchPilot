"""Ranking and retrieval-quality metrics. Pure functions over ranked lists of ids and a set of relevant ids (binary relevance).

Conventions
* `ranked` is the list of retrieved ids in rank order (best first); duplicates are allowed and count as separate results.
* Recall is `None` when a question has no relevant items (it is then excluded from means rather than counted as zero).
"""
import math
import re

from app.services.text_analysis import tokens


def precision_at_k(ranked: list, relevant: set, k: int) -> float:
    top = ranked[:k]
    if not top:
        return 0.0
    return sum(1 for item in top if item in relevant) / len(top)


def recall_at_k(ranked: list, relevant: set, k: int) -> float | None:
    if not relevant:
        return None
    return len({item for item in ranked[:k] if item in relevant}) / len(relevant)


def hit_at_k(ranked: list, relevant: set, k: int) -> float:
    return 1.0 if any(item in relevant for item in ranked[:k]) else 0.0


def reciprocal_rank(ranked: list, relevant: set) -> float:
    for position, item in enumerate(ranked, start=1):
        if item in relevant:
            return 1.0 / position
    return 0.0


def average_precision(ranked: list, relevant: set, k: int | None = None) -> float | None:
    """AP over the (optionally truncated) list; the denominator is the number of relevant items that could appear in it."""
    if not relevant:
        return None
    top = ranked if k is None else ranked[:k]
    seen: set = set()
    hits, total = 0, 0.0
    for position, item in enumerate(top, start=1):
        if item in relevant and item not in seen:
            seen.add(item)
            hits += 1
            total += hits / position
    denominator = min(len(relevant), len(top)) if k is not None else len(relevant)
    return total / denominator if denominator else 0.0


def ndcg_at_k(ranked: list, relevant: set, k: int) -> float | None:
    if not relevant:
        return None
    seen: set = set()
    dcg = 0.0
    for position, item in enumerate(ranked[:k], start=1):
        if item in relevant and item not in seen:
            seen.add(item)
            dcg += 1.0 / math.log2(position + 1)
    ideal = sum(1.0 / math.log2(position + 1) for position in range(1, min(len(relevant), k) + 1))
    return dcg / ideal if ideal else 0.0


def mean(values) -> float | None:
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def ranking_metrics(ranked: list, relevant: set, k: int) -> dict:
    return {
        f"precision@{k}": precision_at_k(ranked, relevant, k), f"recall@{k}": recall_at_k(ranked, relevant, k),
        "ap": average_precision(ranked, relevant, k), "rr": reciprocal_rank(ranked, relevant),
        f"ndcg@{k}": ndcg_at_k(ranked, relevant, k), f"hit@{k}": hit_at_k(ranked, relevant, k),
    }


# ---- context-level metrics (use the text of what was retrieved) -------------------------------------------------------------

def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", text.lower())).strip()


def evidence_recall(retrieved_texts: list[str], evidence: list[str]) -> float | None:
    """Share of the required evidence phrases that appear somewhere in the retrieved context."""
    if not evidence:
        return None
    context = _norm(" ".join(retrieved_texts))
    return sum(1 for phrase in evidence if _norm(phrase) in context) / len(evidence)


def context_precision(is_relevant_flags: list[bool]) -> float:
    """Rank-weighted precision of the context: mean of precision@i over the positions that hold a relevant chunk (0 if none)."""
    hits, total = 0, 0.0
    for position, flag in enumerate(is_relevant_flags, start=1):
        if flag:
            hits += 1
            total += hits / position
    return total / hits if hits else 0.0


def context_relevance(is_relevant_flags: list[bool]) -> float:
    """Fraction of the retrieved chunks that are relevant (what share of the prompt context is useful)."""
    return sum(is_relevant_flags) / len(is_relevant_flags) if is_relevant_flags else 0.0


def diversity(retrieved: list[tuple[str, str]]) -> float:
    """Distinct source documents / retrieved chunks. `retrieved` is [(document_key, text)]. 1.0 means every chunk comes from a different document."""
    if not retrieved:
        return 0.0
    return len({doc for doc, _ in retrieved}) / len(retrieved)


def duplicate_rate(texts: list[str], threshold: float = 0.8) -> float:
    """Share of retrieved chunks that duplicate (Jaccard >= threshold on content terms) a chunk ranked above them."""
    if len(texts) < 2:
        return 0.0
    kept: list[set] = []
    dupes = 0
    for text in texts:
        terms = tokens(text)
        if any(terms and other and len(terms & other) / len(terms | other) >= threshold for other in kept):
            dupes += 1
        kept.append(terms)
    return dupes / len(texts)
