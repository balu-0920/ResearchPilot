"""Step 3: light, meaning-preserving cleanup of extracted text."""
import re

_LIGATURES = {"ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi", "ﬄ": "ffl"}
_INVISIBLE = re.compile("[\x00­​‌‍⁠﻿]")
_CONTROL = re.compile(r"[\x01-\x08\x0b\x0c\x0e-\x1f\x7f]")
_HYPHEN_WRAP = re.compile(r"(\w)-\n(?=[a-z])")  # "informa-\ntion" -> "information"
_PAGE_NUMBER_LINE = re.compile(r"^\s*(?:page\s+)?\d{1,4}(?:\s*(?:of|/)\s*\d{1,4})?\s*$", re.IGNORECASE)
_LIST_MARKER = re.compile(r"^\s*(?:[-*•●▪]|\d{1,3}[.)])\s+")


def clean_text(text: str) -> str:
    """Normalise whitespace and remove obvious extraction artifacts.

    - strips invisible/control characters and expands typographic ligatures
    - re-joins words hyphenated across line breaks
    - drops lines that are only a page number ("12", "Page 3 of 9")
    - turns PDF hard line-wraps into spaces but keeps blank-line paragraph breaks and list items
    """
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    for lig, rep in _LIGATURES.items():
        text = text.replace(lig, rep)
    text = _INVISIBLE.sub("", text)
    text = _CONTROL.sub("", text)
    text = text.replace(" ", " ")
    text = _HYPHEN_WRAP.sub(r"\1", text)

    lines = [ln for ln in text.split("\n") if not _PAGE_NUMBER_LINE.match(ln)]
    paragraphs: list[list[str]] = [[]]
    for raw in lines:
        line = re.sub(r"[ \t]+", " ", raw).strip()
        if not line:
            if paragraphs[-1]:
                paragraphs.append([])
            continue
        current = paragraphs[-1]
        if current and _LIST_MARKER.match(line):
            paragraphs.append([line])  # list items stay on their own line
            continue
        current.append(line)

    return "\n\n".join(" ".join(p) for p in paragraphs if p).strip()
