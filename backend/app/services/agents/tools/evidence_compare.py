"""Evidence Comparison Tool: finds agreement, disagreement and gaps across the collected evidence.

Deterministic on purpose: it compares the retrieved texts themselves (shared content words, negation/limitation cues)
and quotes them verbatim, so no model can invent a conflict or an agreement. The heuristics are crude (see the README);
what they report always points at real evidence ids.
"""
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from app.services.agents.evidence import EvidenceItem, coverage, evidence_items, is_negative, sentences, source_key, tokens
from app.services.agents.tools.base import ToolContext, ToolOutput, ToolInput

NAME = "evidence_compare"
DESCRIPTION = (
    "Compare the evidence collected so far from multiple sources. Reports agreement, disagreement (conflicting claims) and "
    "missing evidence for the sub-questions. Use when several sources were retrieved or when sources may disagree."
)
_MIN_SHARED = 3
_MIN_OVERLAP = 0.5
_MAX_LIST = 5


class EvidenceCompareInput(ToolInput):
    evidence_ids: list[str] = Field(default_factory=list, description="Evidence ids to compare; empty means all collected evidence.")


def _clip(text: str, n: int = 220) -> str:
    return text if len(text) <= n else text[: n - 1] + "…"


def compare_evidence(items: list[EvidenceItem], sub_questions: list[str] | None = None) -> dict:
    records = []  # (item, sentence, tokens, negative)
    for it in items:
        for s in sentences(it.content):
            t = tokens(s)
            if len(t) >= _MIN_SHARED:
                records.append((it, s, t, is_negative(s)))
    agreements, conflicts, seen_pairs = [], [], set()
    for i, (a, sa, ta, na) in enumerate(records):
        for b, sb, tb, nb in records[i + 1:]:
            if source_key(a) == source_key(b):
                continue  # compare *across* sources
            shared = ta & tb
            if len(shared) < _MIN_SHARED or len(shared) / min(len(ta), len(tb)) < _MIN_OVERLAP:
                continue
            pair = (a.id, b.id, na != nb)
            if pair in seen_pairs:
                continue
            seen_pairs.add(pair)
            if na != nb:
                conflicts.append({"topic": " ".join(sorted(shared)[:6]), "evidence_ids": [a.id, b.id], "statements": [_clip(sa), _clip(sb)]})
            else:
                agreements.append({"statement": _clip(sa), "evidence_ids": [a.id, b.id]})
    missing = []
    for q in sub_questions or []:
        qt = tokens(q)
        best = max((coverage(qt, tokens(it.content)) for it in items), default=0.0)
        if qt and best < 0.3:
            missing.append(q)
    return {
        "agreements": agreements[:_MAX_LIST], "conflicts": conflicts[:_MAX_LIST], "missing": missing,
        "sources_compared": len({source_key(i) for i in items}),
    }


def build(ctx: ToolContext) -> StructuredTool:
    def run(evidence_ids: list[str] | None = None) -> dict:
        try:
            items = evidence_items(ctx.evidence)
            if evidence_ids:
                wanted = set(evidence_ids)
                items = [i for i in items if i.id in wanted]  # unknown ids are simply not found; nothing is created for them
            if not items:
                return ToolOutput(tool=NAME, ok=False, summary="There is no evidence to compare yet.", data={}).model_dump()
            result = compare_evidence(items, ctx.sub_questions)
        except Exception as exc:  # noqa: BLE001
            return ToolOutput.failure(NAME, exc, "Comparing the evidence failed.").model_dump()
        n = result["sources_compared"]
        return ToolOutput(tool=NAME, summary=f"Compared information from {n} source{'s' if n != 1 else ''}", data=result).model_dump()

    return StructuredTool.from_function(func=run, name=NAME, description=DESCRIPTION, args_schema=EvidenceCompareInput)
