"""Heading detection: turns raw extracted text into sections so chunks can carry the heading they belong to.

Extractors mark headings (DOCX styles, PDF font sizes) as Markdown `#` lines; plain text and Markdown are detected here:

* Markdown ATX headings            "## Chunking"
* Markdown setext headings         "Chunking" underlined with === or ---
* numbered headings                "2.1 Chunking", "3. Retrieval"  (short line, no sentence punctuation at the end)
* ALL-CAPS lines                   "RETRIEVAL METHODS"            (short, at least two letters)

A heading is only recognised on a line of its own and is never taken from the middle of a paragraph. Everything else is body text.
"""
import re
from dataclasses import dataclass

_ATX = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_NUMBERED = re.compile(r"^((?:\d{1,2}\.){1,3}\d{0,2}|\d{1,2}\.?)\s+([A-Z][^\n]{2,80})$")
_SETEXT = re.compile(r"^\s*(={3,}|-{3,})\s*$")
MAX_HEADING_CHARS = 90


@dataclass
class Section:
    path: list[str]   # heading trail, outermost first ([] before the first heading)
    body: str         # raw body text of the section (not cleaned)


def _is_caps_heading(line: str) -> bool:
    letters = [c for c in line if c.isalpha()]
    return len(letters) >= 3 and len(line) <= 60 and all(c.isupper() for c in letters) and not line.endswith((".", ",", ";", ":"))


def heading_level(line: str, next_line: str | None = None, prev_blank: bool = True) -> tuple[int, str] | None:
    """(level, text) when `line` is a heading, else None."""
    s = line.strip()
    if not s or len(s) > MAX_HEADING_CHARS:
        return None
    m = _ATX.match(s)
    if m:
        return len(m.group(1)), m.group(2).strip()
    if next_line is not None and _SETEXT.match(next_line) and len(s) >= 2 and not s.startswith(("-", "*", "|")):
        return (1 if "=" in next_line else 2), s
    if prev_blank:
        n = _NUMBERED.match(s)
        if n and not s.endswith((".", ",", ";")) and len(s.split()) <= 12:
            depth = n.group(1).rstrip(".").count(".") + 1
            return min(depth, 6), s
        if _is_caps_heading(s):
            return 1, s.title() if s.isupper() else s
    return None


def split_sections(text: str) -> list[Section]:
    """Split raw page/document text at its headings. Text before the first heading becomes a section with an empty path."""
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    sections: list[Section] = []
    trail: list[tuple[int, str]] = []
    body: list[str] = []
    in_fence = False

    def flush() -> None:
        content = "\n".join(body).strip()
        if content:
            sections.append(Section([h for _, h in trail], content))
        body.clear()

    i = 0
    while i < len(lines):
        line = lines[i]
        if line.strip().startswith("```"):
            in_fence = not in_fence
        prev_blank = i == 0 or not lines[i - 1].strip() or bool(_SETEXT.match(lines[i - 1]))
        nxt = lines[i + 1] if i + 1 < len(lines) else None
        found = None if in_fence else heading_level(line, nxt, prev_blank)
        if found:
            level, title = found
            flush()
            while trail and trail[-1][0] >= level:
                trail.pop()
            trail.append((level, title))
            i += 2 if (nxt is not None and _SETEXT.match(nxt) and not _ATX.match(line.strip())) else 1
            continue
        body.append(line)
        i += 1
    flush()
    return sections
