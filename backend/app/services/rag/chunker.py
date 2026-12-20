"""Step 4: split cleaned text into overlapping chunks that respect natural boundaries.

Strategy (in order of preference): paragraph -> sentence -> word -> character. Overlap carries whole
trailing sentences when they fit in the budget, else a word-aligned tail of the last sentence.
`chunk_size` and `overlap` are measured in CHARACTERS (800 chars is roughly 200 tokens, which sits
comfortably inside bge-small's 512-token window; see README). Chunks never span pages, so the page
number stored with each chunk is exact.
"""
import re
from dataclasses import dataclass

from app.services.rag.document_loader import PageText
from app.services.rag.structure import heading_level, split_sections
from app.services.rag.text_cleaner import clean_text

_SENTENCE_END = re.compile(r"(?<=[.!?])[\"')\]]*\s+(?=[\"'(\[]?[A-Z0-9])")


@dataclass(frozen=True)
class Chunk:
    index: int
    text: str
    page: int | None
    section: str | None = None  # heading trail, "Parent > Child" (None for the fixed strategy or text before any heading)


@dataclass(frozen=True)
class _Unit:
    text: str
    sep: str  # separator that goes BEFORE this unit when joining ("\n\n" paragraph start, " " otherwise)


def _hard_split(text: str, size: int) -> list[str]:
    """Last resort: split on whitespace, then (for absurdly long tokens) on characters."""
    pieces, buf = [], ""
    for word in text.split(" "):
        while len(word) > size:
            if buf:
                pieces.append(buf)
                buf = ""
            pieces.append(word[:size])
            word = word[size:]
        candidate = f"{buf} {word}" if buf else word
        if len(candidate) <= size:
            buf = candidate
        else:
            pieces.append(buf)
            buf = word
    if buf:
        pieces.append(buf)
    return pieces


def _units(text: str, size: int) -> list[_Unit]:
    units: list[_Unit] = []
    for para in re.split(r"\n{2,}", text):
        para = para.strip()
        if not para:
            continue
        first = True
        sentences = [para] if len(para) <= size else _SENTENCE_END.split(para)
        for sentence in sentences:
            pieces = [sentence] if len(sentence) <= size else _hard_split(sentence, size)
            for piece in pieces:
                units.append(_Unit(piece, "\n\n" if first else " "))
                first = False
    return units


def _join(units: list[_Unit]) -> str:
    return "".join((u.sep if i else "") + u.text for i, u in enumerate(units))


def _split_text(text: str, size: int, overlap: int) -> list[str]:
    chunks: list[str] = []
    current: list[_Unit] = []
    length = 0

    for unit in _units(text, size):
        add = len(unit.text) + (len(unit.sep) if current else 0)
        if current and length + add > size:
            chunks.append(_join(current))
            # carry whole trailing units (up to `overlap` chars) into the next chunk
            carried: list[_Unit] = []
            carried_len = 0
            for u in reversed(current):
                extra = len(u.text) + (len(u.sep) if carried else 0)
                if carried_len + extra > overlap:
                    break
                carried.insert(0, u)
                carried_len += extra
            if not carried and overlap > 0:
                # The last sentence alone is longer than the overlap budget: carry a word-aligned tail.
                last = current[-1].text
                tail = last[-overlap:]
                if len(last) > overlap:
                    cut = tail.find(" ")
                    if 0 <= cut < len(tail) - 1:
                        tail = tail[cut + 1 :]
                if tail.strip():
                    carried = [_Unit(tail.strip(), " ")]
                    carried_len = len(carried[0].text)
            # make sure the new unit still fits; otherwise shed overlap from the front
            while carried and carried_len + len(unit.sep) + len(unit.text) > size:
                dropped = carried.pop(0)
                carried_len -= len(dropped.text) + (len(carried[0].sep) if carried else 0)
            current = carried
            length = len(_join(current)) if current else 0
            add = len(unit.text) + (len(unit.sep) if current else 0)
        current.append(unit)
        length += add
    if current:
        chunks.append(_join(current))
    return chunks


def _drop_duplicate_chunks(chunks: list[Chunk]) -> list[Chunk]:
    """Identical passages inside one document (repeated headers/boilerplate) are stored once."""
    seen: set[str] = set()
    out: list[Chunk] = []
    for c in chunks:
        key = re.sub(r"\W+", " ", c.text.lower()).strip()
        if key in seen:
            continue
        seen.add(key)
        out.append(Chunk(index=len(out), text=c.text, page=c.page, section=c.section))
    return out


_MARKER = re.compile(r"^#{1,6}[ \t]+", re.M)


def document_title(pages: list[PageText], filename: str) -> str:
    """The first top-level heading, else the first heading, else the file name without its extension."""
    firsts: list[tuple[int, str]] = []
    for page in pages[:3]:
        for line in page.text.split("\n"):
            found = heading_level(line.strip())
            if found:
                firsts.append(found)
        if firsts:
            break
    if firsts:
        top = min(level for level, _ in firsts)
        return next(text for level, text in firsts if level == top)[:120]
    return re.sub(r"\.[A-Za-z0-9]{1,8}$", "", filename)[:120]


def _chunk_fixed(pages: list[PageText], size: int, overlap: int) -> list[Chunk]:
    """The original strategy: paragraph/sentence windows per page, no notion of headings."""
    out: list[Chunk] = []
    for page in pages:
        cleaned = clean_text(_MARKER.sub("", page.text))
        if not cleaned:
            continue
        for text in _split_text(cleaned, size, overlap):
            if re.search(r"\w", text):  # skip chunks with no letters/digits at all
                out.append(Chunk(index=len(out), text=text, page=page.page))
    return out


def _chunk_structure(pages: list[PageText], size: int, overlap: int, min_chars: int) -> list[Chunk]:
    """Heading-aware: each section is chunked on its own so a chunk never straddles two sections and carries its heading trail
    (e.g. "Retrieval > Reranking"). Very short sections are folded into the next one so headings don't become tiny chunks.
    Page numbers stay exact because sections never cross pages."""
    out: list[Chunk] = []
    carried_path: list[str] = []
    for page in pages:
        sections = split_sections(page.text)
        pending: list[tuple[list[str], str]] = []

        def emit(path: list[str], body: str) -> None:
            label = " > ".join(path) if path else None
            for text in _split_text(body, size, overlap):
                if re.search(r"\w", text):
                    out.append(Chunk(index=len(out), text=text, page=page.page, section=label))

        for n, sec in enumerate(sections):
            path = sec.path or carried_path  # text before a page's first heading belongs to the heading carried over
            body = clean_text(sec.body)
            if not body:
                continue
            carried_path = path or carried_path
            if len(body) < min_chars and n < len(sections) - 1:
                pending.append((path, body))
                continue
            if pending:
                lead = "\n\n".join(f"{p[-1]}: {t}" if p else t for p, t in pending)
                body, pending = f"{lead}\n\n{body}", []
            emit(path, body)
        if pending:  # a short trailing section: keep it, as its own chunk
            path = pending[-1][0]
            emit(path, "\n\n".join(f"{p[-1]}: {t}" if p else t for p, t in pending))
    return out


def chunk_pages(pages: list[PageText], chunk_size: int = 800, chunk_overlap: int = 150, *, strategy: str = "fixed", min_chars: int = 200) -> list[Chunk]:
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")
    chunks = _chunk_structure(pages, chunk_size, chunk_overlap, min_chars) if strategy == "structure" else _chunk_fixed(pages, chunk_size, chunk_overlap)
    return _drop_duplicate_chunks(chunks)


def embedding_input(chunk: Chunk, title: str | None) -> str:
    """What is embedded for a chunk: its text with the document title and section trail in front, so a passage such as
    "We use 800 characters." is embedded together with the heading that says what it is about. Queries are matched against
    this; the stored/cited chunk text stays the clean passage."""
    head = " > ".join(x for x in (title, chunk.section) if x)
    return f"{head}\n{chunk.text}" if head else chunk.text
