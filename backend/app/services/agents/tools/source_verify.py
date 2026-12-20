"""Source Verification Tool: checks whether claims are supported by the retrieved sources.

The verdict is computed, never asked of a model: a claim is `supported` only if some retrieved passage actually contains
its content words (and numbers) with the same polarity; `conflicting` if sources say the opposite (or disagree);
`unsupported` otherwise. Evidence ids a model suggested are ignored for the verdict, and unknown ids are counted, not used.
"""
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from app.services.agents.evidence import EvidenceItem, coverage, evidence_items, is_negative, numbers, sentences, tokens
from app.services.agents.tools.base import ToolContext, ToolOutput, ToolInput

NAME = "source_verify"
DESCRIPTION = (
    "Verify claims against the retrieved sources. For each claim returns 'supported', 'unsupported' or 'conflicting' with the "
    "ids of the evidence that supports or contradicts it. Results come from the retrieved text, not from a model."
)
SUPPORT_MIN = 0.6  # share of the claim's content words found together in one passage sentence
CONTRADICT_MIN = 0.5


class ClaimInput(BaseModel):
    text: str = Field(..., min_length=3, max_length=300)
    evidence_ids: list[str] = Field(default_factory=list, description="Ids the claim is believed to rest on (informational).")


class SourceVerifyInput(ToolInput):
    claims: list[ClaimInput] = Field(..., min_length=1, max_length=8)


def verify_claim(text: str, items: list[EvidenceItem]) -> dict:
    ct, cn, claim_neg = tokens(text), numbers(text), is_negative(text)
    supporting, contradicting = [], []
    for it in items:
        best_support = best_contra = 0.0
        for s in sentences(it.content) or [it.content]:
            cov = coverage(ct, tokens(s))
            if is_negative(s) == claim_neg:
                if not cn or cn <= numbers(s):  # a claim with a number is only supported by a passage containing that number
                    best_support = max(best_support, cov)
            else:
                best_contra = max(best_contra, cov)  # an opposite statement contradicts the claim whether or not it repeats the number
        if best_support >= SUPPORT_MIN:
            supporting.append(it.id)
        elif best_contra >= CONTRADICT_MIN:
            contradicting.append(it.id)
    status = "conflicting" if contradicting else "supported" if supporting else "unsupported"
    return {"text": text, "status": status, "supporting_ids": supporting, "contradicting_ids": contradicting}


def verify_claims(claims: list[ClaimInput], items: list[EvidenceItem]) -> dict:
    known = {i.id for i in items}
    results, unknown = [], 0
    for c in claims:
        unknown += sum(1 for e in c.evidence_ids if e not in known)
        results.append(verify_claim(c.text, items))
    counts = {k: sum(1 for r in results if r["status"] == k) for k in ("supported", "unsupported", "conflicting")}
    return {"results": results, "counts": counts, "unknown_evidence_ids": unknown}


def build(ctx: ToolContext) -> StructuredTool:
    def run(claims: list[ClaimInput | dict]) -> dict:
        try:
            parsed = [c if isinstance(c, ClaimInput) else ClaimInput.model_validate(c) for c in claims]
            items = evidence_items(ctx.evidence)
            if not items:
                return ToolOutput(tool=NAME, ok=False, summary="There is no evidence to verify against.", data={}).model_dump()
            data = verify_claims(parsed, items)
        except Exception as exc:  # noqa: BLE001
            return ToolOutput.failure(NAME, exc, "Verifying the claims failed.").model_dump()
        c = data["counts"]
        return ToolOutput(tool=NAME, summary=f"Verified {len(data['results'])} claims: {c['supported']} supported, {c['unsupported']} unsupported, {c['conflicting']} conflicting", data=data).model_dump()

    return StructuredTool.from_function(func=run, name=NAME, description=DESCRIPTION, args_schema=SourceVerifyInput)
