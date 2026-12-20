"""Query transformation before retrieval (deterministic: no LLM call, no latency, nothing invented).

* normalisation: whitespace/control characters only, the wording is never changed;
* acronym handling: a known acronym in the question adds its long form to the SEARCH text (and the other way round), so
  "BM25 vs RAG" also matches passages that spell out "retrieval-augmented generation";
* decomposition: only for questions that are clearly compound (several questions, or "compare/difference between A and B") the
  question is split into at most `max_subqueries` focused sub-queries. A simple question yields exactly one query.

Every generated query keeps the original question as its first element and is retrieved with a higher weight, so the user's own
wording always dominates. Conversational reformulation of follow-up questions ("and what about its limits?") happens earlier, in the
chat/graph planner that already rewrites the question into a standalone search query.
"""
import json
import re
from dataclasses import dataclass, field

from app.services.rag.ranking import normalize_query

GLOSSARY: dict[str, str] = {
    "rag": "retrieval augmented generation", "llm": "large language model", "llms": "large language models",
    "nlp": "natural language processing", "ml": "machine learning", "ai": "artificial intelligence",
    "bm25": "best matching 25 keyword ranking", "rrf": "reciprocal rank fusion", "ann": "approximate nearest neighbor",
    "hnsw": "hierarchical navigable small world", "ndcg": "normalized discounted cumulative gain", "mrr": "mean reciprocal rank",
    "map": "mean average precision", "cot": "chain of thought", "rlhf": "reinforcement learning from human feedback",
    "lora": "low rank adaptation", "ocr": "optical character recognition", "jwt": "json web token", "ssrf": "server side request forgery",
    "cors": "cross origin resource sharing", "api": "application programming interface",
}
_COMPARE = re.compile(r"\b(?:compare|contrast|difference(?:s)? between|differ(?:ence)? (?:of|from)|versus|vs\.?)\b", re.I)
_SPLIT_COMPARE = re.compile(r"\s+(?:and|with|to|versus|vs\.?|or)\s+", re.I)


@dataclass
class TransformedQuery:
    original: str
    search_text: str                                  # original + acronym expansions (used by BM25 and dense alike)
    subqueries: list[str] = field(default_factory=list)  # focused sub-queries (empty for a simple question)
    expansions: dict[str, str] = field(default_factory=dict)
    decomposed: bool = False

    @property
    def all_queries(self) -> list[str]:
        return [self.search_text, *self.subqueries]


def _glossary(extra_json: str | None) -> dict[str, str]:
    g = dict(GLOSSARY)
    if extra_json:
        try:
            g.update({str(k).lower(): str(v) for k, v in json.loads(extra_json).items()})
        except (ValueError, AttributeError):
            pass  # a malformed override must never break retrieval
    return g


def expand_acronyms(query: str, glossary: dict[str, str]) -> tuple[str, dict[str, str]]:
    """Add the long form of every UPPER-CASE acronym in the question (and the acronym of every spelled-out term)."""
    found: dict[str, str] = {}
    for w in re.findall(r"\b[A-Z][A-Z0-9]{1,7}s?\b", query):  # only acronyms written as acronyms: "map" the word is left alone
        key = w.lower().rstrip("s") if w.lower() not in glossary else w.lower()
        long_form = glossary.get(key)
        if long_form and long_form.lower() not in query.lower():
            found[w.upper()] = long_form
    for short, long_form in glossary.items():
        if re.search(rf"\b{re.escape(long_form)}\b", query, re.I) and not re.search(rf"\b{re.escape(short)}\b", query, re.I):
            found[short.upper()] = ""
    extra = " ".join(f"{k} {v}".strip() for k, v in found.items())
    return (f"{query} {extra}".strip() if extra else query), found


def decompose(query: str, max_subqueries: int) -> list[str]:
    """Focused sub-queries for a compound question; [] when the question is simple."""
    questions = [q.strip() for q in re.split(r"(?<=\?)\s+", query) if len(q.strip()) > 8]
    if len(questions) >= 2:
        return questions[:max_subqueries]
    m = _COMPARE.search(query)
    if m:
        tail = query[m.end():].strip(" ?.")
        sides = [s.strip(" ,") for s in _SPLIT_COMPARE.split(tail, maxsplit=1)]
        if len(sides) == 2 and all(len(s) >= 3 for s in sides):
            return sides[:max_subqueries]
    parts = [p.strip(" ,;") for p in re.split(r";|\s+and also\s+|\s+as well as\s+", query)]
    parts = [p for p in parts if len(p.split()) >= 3]
    return parts[:max_subqueries] if len(parts) >= 2 else []


def transform_query(query: str, *, expand: bool = True, multi: bool = True, max_subqueries: int = 3, extra_glossary: str | None = None) -> TransformedQuery:
    q = normalize_query(query)
    search_text, found = expand_acronyms(q, _glossary(extra_glossary)) if expand else (q, {})
    subs = decompose(q, max_subqueries) if multi else []
    subs = [s for s in subs if s.lower() != q.lower()]
    return TransformedQuery(original=q, search_text=search_text, subqueries=subs, expansions=found, decomposed=bool(subs))
