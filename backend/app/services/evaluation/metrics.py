"""Deterministic evaluation metrics. Every number here is computed from text and ground truth, never typed in.

The text-matching metrics are TOKEN-OVERLAP heuristics (the same content-word tokenizer the agent's verifier uses), not
semantic judgement: a paraphrase with different vocabulary scores lower than it deserves, and a sentence that reuses the
evidence's words while changing its meaning scores higher. They are cheap, reproducible and good for catching regressions;
they are NOT a substitute for human review or an LLM judge, and results on a small dataset are not statistically exact.
"""
from statistics import mean as _mean

from app.services.text_analysis import coverage, numbers, sentences, tokens

SUPPORT_THRESHOLD = 0.6  # share of a sentence's content words that must appear in the evidence (same value as source_verify)
POINT_THRESHOLD = 0.6  # share of an expected point's content words that must appear in a text for the point to count as covered


def mean(values) -> float | None:
    values = [v for v in values if v is not None]
    return round(_mean(values), 4) if values else None


def ratio(numerator: float, denominator: float) -> float | None:
    return round(numerator / denominator, 4) if denominator else None


def summarize(values) -> dict:
    """{"mean": float | None, "n": cases that had a value}."""
    present = [v for v in values if v is not None]
    return {"mean": mean(present), "n": len(present)}


def precision_at_k(relevant_flags: list[bool]) -> float | None:
    """Share of the retrieved items that are relevant. None when nothing was retrieved."""
    return ratio(sum(relevant_flags), len(relevant_flags))


def point_covered(point: str, text: str, threshold: float = POINT_THRESHOLD) -> bool:
    return coverage(tokens(point), tokens(text)) >= threshold


def points_covered(points: list[str], text: str) -> tuple[int, int]:
    """(expected points covered by `text`, number of points)."""
    return sum(point_covered(p, text) for p in points), len(points)


def question_term_coverage(question: str, text: str) -> float | None:
    """Answer-relevance proxy: share of the question's content words that the answer picks up."""
    q = tokens(question)
    return round(coverage(q, tokens(text)), 4) if q else None


def sentence_supported(sentence: str, evidence_text: str) -> bool:
    """A sentence is supported when enough of its content words, and ALL of its numbers, appear in the evidence."""
    s_tokens = tokens(sentence)
    if not s_tokens:
        return True  # nothing checkable (a bare connective)
    nums = numbers(sentence)
    if nums and not nums <= numbers(evidence_text):
        return False
    return coverage(s_tokens, tokens(evidence_text)) >= SUPPORT_THRESHOLD


def factual_sentences(answer: str) -> list[str]:
    """The checkable sentences of an answer: citation markers removed, very short fragments dropped."""
    import re

    clean = re.sub(r"\[(?:Source\s*)?\d+(?:\s*,\s*\d+)*\]", "", answer)
    return sentences(clean)


def faithfulness(answer: str, evidence_texts: list[str]) -> tuple[int, int]:
    """(answer sentences supported by the retrieved evidence, answer sentences). The evidence is the union of what was retrieved."""
    evidence = "\n".join(evidence_texts)
    claims = factual_sentences(answer)
    return sum(sentence_supported(s, evidence) for s in claims), len(claims)
