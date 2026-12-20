"""Claim-level evidence association for a final answer.

For every checkable sentence the answer makes, decide whether the retrieved evidence supports it, using the same
deterministic content-word test as the agent's source_verify tool (no model call, nothing invented):

* A sentence cited as [n] whose cited source supports it                         -> kept as is.
* A sentence whose cited source does NOT support it but another retrieved source does -> the citation is re-pointed to that
  source (the answer text is the model's, the source numbers are only ever real retrieved ones).
* A sentence that no retrieved source supports (clearly low overlap, or a number that appears nowhere in the evidence) ->
  its citation markers are removed and it is qualified with "(not verified against the sources)". Nothing is deleted
  silently and nothing is added to the claim.
* Sentences that are only weakly supported (between the two thresholds) are left alone but counted, because a lexical test
  cannot tell a paraphrase from an unsupported statement and must not damage good answers.

This is a token-overlap heuristic: it catches citations that point at the wrong source and statements with no basis in the
retrieved text; it cannot judge meaning. It is a safety net behind the prompt rules, not a proof of faithfulness.
"""
import re
from dataclasses import dataclass, field

from app.services.text_analysis import coverage, numbers, tokens

SUPPORTED = 0.6   # same bar as source_verify / the evaluation metrics
UNSUPPORTED = 0.35  # below this against ALL evidence a statement is qualified
QUALIFIER = " (not verified against the sources)"

_MARKER = re.compile(r"\[(?:Source\s*)?(\d+(?:\s*,\s*\d+)*)\]")
_SPLIT = re.compile(r"(?<=[.!?])\s+")


def _strip_markers(sentence: str) -> str:
    return re.sub(r"\s+([.!?,;:])", r"\1", re.sub(r"[ \t]{2,}", " ", _MARKER.sub("", sentence))).rstrip()


@dataclass
class ClaimCheck:
    answer: str
    claims: int = 0
    supported: int = 0
    weak: int = 0
    repointed: int = 0
    qualified: int = 0
    details: list[dict] = field(default_factory=list)  # {"sentence": ..., "status": ...}; no evidence text

    @property
    def changed(self) -> bool:
        return bool(self.repointed or self.qualified)


def _score(sentence: str, evidence: str) -> float:
    claim = tokens(sentence)
    if not claim:
        return 1.0
    nums = numbers(sentence)
    if nums and not nums <= numbers(evidence):
        return 0.0
    return coverage(claim, tokens(evidence))


def check_claims(answer: str, evidence_by_index: dict[int, str]) -> ClaimCheck:
    """`evidence_by_index` maps each returned source number to the retrieved text behind it (built from retrieval, not the model)."""
    result = ClaimCheck(answer=answer)
    if not answer.strip() or not evidence_by_index:
        return result
    all_text = "\n".join(evidence_by_index.values())
    out_lines: list[str] = []
    for line in answer.split("\n"):
        out_sentences: list[str] = []
        for sentence in _SPLIT.split(line):
            plain = _MARKER.sub("", sentence).strip()
            claim_tokens = tokens(plain)
            if len(plain) < 25 or len(claim_tokens) < 3:  # fragments, headings, connectives: nothing checkable
                out_sentences.append(sentence)
                continue
            cited = [int(n) for g in _MARKER.findall(sentence) for n in re.split(r"\s*,\s*", g)]
            cited = [n for n in dict.fromkeys(cited) if n in evidence_by_index]
            result.claims += 1
            if cited and any(_score(plain, evidence_by_index[n]) >= SUPPORTED for n in cited):
                result.supported += 1
                out_sentences.append(sentence)
                continue
            best_n, best = max(((n, _score(plain, t)) for n, t in evidence_by_index.items()), key=lambda x: x[1])
            if best >= SUPPORTED:
                if cited:  # supported, but by a different source than the one cited: fix the citation
                    stripped = _strip_markers(sentence)
                    m = re.search(r"([.!?])$", stripped)
                    fixed = (stripped[: m.start()] + f" [{best_n}]" + m.group(1)) if m else f"{stripped} [{best_n}]"
                    out_sentences.append(re.sub(r"\s+([,;:])", r"\1", fixed))
                    result.repointed += 1
                    result.details.append({"sentence": plain[:160], "status": "citation_repointed", "source": best_n})
                else:  # uncited but supported: leave the text alone
                    out_sentences.append(sentence)
                    result.supported += 1
                continue
            overall = _score(plain, all_text)
            if overall < UNSUPPORTED:
                stripped = _strip_markers(sentence)
                m = re.search(r"([.!?])$", stripped)
                q = (stripped[: m.start()] + QUALIFIER + m.group(1)) if m else stripped + QUALIFIER
                out_sentences.append(re.sub(r"\s+([,;:])", r"\1", q))
                result.qualified += 1
                result.details.append({"sentence": plain[:160], "status": "unsupported"})
            else:
                out_sentences.append(sentence)
                result.weak += 1
        out_lines.append(" ".join(out_sentences))
    result.answer = "\n".join(out_lines)
    return result
