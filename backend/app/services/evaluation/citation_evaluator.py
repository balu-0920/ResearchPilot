"""Citation checks for one answer.

* reference validity - every [n] marker must point at a source that was really returned with the answer;
* correctness        - the sentence a marker is attached to must be supported by THAT source's retrieved text;
* completeness       - factual sentences should carry a citation.

`evidence_by_index` maps a source number to the retrieved text behind it (built by the caller from the retrieved chunks /
pages, never from model output), so the check can't be satisfied by an invented source.
"""
import re
from dataclasses import dataclass, field

from app.services.evaluation.metrics import factual_sentences, ratio, sentence_supported

_MARKER = re.compile(r"\[(?:Source\s*)?(\d+(?:\s*,\s*\d+)*)\]")


@dataclass
class CitationReport:
    markers: int = 0  # [n] markers in the answer
    valid_markers: int = 0  # ... that point at a returned source
    supported_markers: int = 0  # ... whose sentence is supported by the cited source's text
    factual_sentences: int = 0
    cited_sentences: int = 0  # factual sentences with at least one valid citation
    invalid_indexes: list[int] = field(default_factory=list)

    @property
    def validity(self) -> float | None:
        return ratio(self.valid_markers, self.markers)

    @property
    def correctness(self) -> float | None:  # "citation accuracy"
        return ratio(self.supported_markers, self.valid_markers)

    @property
    def completeness(self) -> float | None:
        return ratio(self.cited_sentences, self.factual_sentences)


def evaluate_citations(answer: str, source_indexes: set[int], evidence_by_index: dict[int, str]) -> CitationReport:
    report = CitationReport()
    for raw_sentence in re.split(r"(?<=[.!?])\s+|\n+", answer):
        markers = [int(n) for group in _MARKER.findall(raw_sentence) for n in re.split(r"\s*,\s*", group)]
        sentence = raw_sentence.strip()
        checkable = bool(factual_sentences(sentence))
        valid_here = []
        for n in markers:
            report.markers += 1
            if n in source_indexes:
                report.valid_markers += 1
                valid_here.append(n)
                if checkable and sentence_supported(_MARKER.sub("", sentence), evidence_by_index.get(n, "")):
                    report.supported_markers += 1
                elif not checkable:
                    report.supported_markers += 1  # a marker on a fragment: nothing to contradict
            else:
                report.invalid_indexes.append(n)
        if checkable:
            report.factual_sentences += 1
            if valid_here:
                report.cited_sentences += 1
    return report
