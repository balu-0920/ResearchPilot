"""Step 1-2 of the pipeline: validate an upload and extract its text (with page numbers when known)."""
import io
import re
import unicodedata
import zipfile
from dataclasses import dataclass

from app.core.exceptions import InvalidInputError, UnsupportedMediaError
from app.services.rag.errors import EmptyDocumentError, IngestionError

ALLOWED_TYPES = {"pdf", "docx", "txt", "md"}
_EXT_ALIASES = {"markdown": "md"}
MAX_DOCX_UNCOMPRESSED_BYTES = 100 * 1024 * 1024  # zip-bomb guard


@dataclass(frozen=True)
class OcrOptions:
    """Optional OCR for scanned PDF pages (needs the Tesseract binary; see README). Off unless OCR_ENABLED=true."""

    language: str = "eng"
    dpi: int = 200
    max_pages: int = 50  # OCR is slow (seconds per page), so it is capped per document


@dataclass(frozen=True)
class PageText:
    """Extracted text plus where it came from. `page` is None when the format has no pages (DOCX, TXT)."""

    page: int | None
    text: str


def sanitize_filename(raw: str | None) -> str:
    """Keep only a safe display name: no directories, control characters, or absurd lengths.

    The original file is never written to disk, so this is for display/storage hygiene.
    """
    name = (raw or "").replace("\\", "/").split("/")[-1]  # path traversal ("../../etc/passwd") keeps only the last part
    name = unicodedata.normalize("NFC", name)
    name = re.sub(r"[\x00-\x1f\x7f<>:\"|?*\u200b-\u200f\u202a-\u202e\ufeff]", "", name).strip(" .")
    name = re.sub(r"\.{2,}", ".", name)  # no ".." sequences left anywhere in the name
    if len(name) > 150:
        stem, dot, ext = name.rpartition(".")
        name = (stem[: 150 - len(ext) - 1] + "." + ext) if dot else name[:150]
    return name or "untitled"


# Declared Content-Type values accepted per extension. Browsers and tools are inconsistent (a .txt may arrive as
# application/octet-stream), so a missing/generic type is allowed: the CONTENT SIGNATURE check below is what decides.
# A type that clearly contradicts the extension (an image, HTML, an executable...) is rejected.
_GENERIC_TYPES = {"", "application/octet-stream", "binary/octet-stream", "application/x-download", "application/download"}
_MIME_BY_TYPE = {
    "pdf": {"application/pdf", "application/x-pdf", "application/acrobat", "text/pdf"},
    "docx": {"application/vnd.openxmlformats-officedocument.wordprocessingml.document", "application/zip", "application/x-zip-compressed"},
    "txt": {"text/plain", "text/markdown", "text/x-markdown"},
    "md": {"text/plain", "text/markdown", "text/x-markdown", "text/x-web-markdown"},
}


def check_declared_mime(ext: str, content_type: str | None) -> None:
    """Reject an upload whose declared Content-Type contradicts its extension. Raises UnsupportedMediaError."""
    declared = (content_type or "").split(";")[0].strip().lower()
    if declared in _GENERIC_TYPES:
        return
    if declared not in _MIME_BY_TYPE.get(ext, set()):
        raise UnsupportedMediaError("The file's type doesn't match its extension. Upload a PDF, DOCX, TXT or Markdown file.")


def detect_file_type(filename: str, content: bytes, content_type: str | None = None) -> str:
    """Validate extension AND content. Returns "pdf" | "docx" | "txt" | "md" or raises."""
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    ext = _EXT_ALIASES.get(ext, ext)
    if ext not in ALLOWED_TYPES:
        raise UnsupportedMediaError("Unsupported file type. Upload a PDF, DOCX, TXT or Markdown file.")
    check_declared_mime(ext, content_type)
    if not content:
        raise InvalidInputError("The file is empty.")

    if ext == "pdf":
        if b"%PDF-" not in content[:1024]:
            raise UnsupportedMediaError("This file doesn't look like a valid PDF.")
    elif ext == "docx":
        try:
            with zipfile.ZipFile(io.BytesIO(content)) as z:
                if "word/document.xml" not in z.namelist():
                    raise zipfile.BadZipFile
        except zipfile.BadZipFile:
            raise UnsupportedMediaError("This file doesn't look like a valid DOCX document.") from None
    else:
        if b"\x00" in content[:8192]:
            raise UnsupportedMediaError("This file doesn't look like a plain-text file.")
    return ext


OCR_MIN_CHARS = 20  # a page with fewer extracted characters than this is treated as a scan


def _pdf_page_text(page, body_size: float) -> str:
    """Page text with headings marked as Markdown lines. A heading is a short line set clearly larger than body text (or bold
    and slightly larger); everything else is returned unchanged."""
    out: list[str] = []
    try:
        blocks = page.get_text("dict")["blocks"]
    except Exception:
        return page.get_text("text")
    for block in blocks:
        for line in block.get("lines", []):
            spans = [sp for sp in line.get("spans", []) if sp.get("text", "").strip()]
            if not spans:
                continue
            text = "".join(sp["text"] for sp in spans).strip()
            size = max(sp["size"] for sp in spans)
            bold = all(bool(sp.get("flags", 0) & 16) or "bold" in sp.get("font", "").lower() for sp in spans)
            level = 1 if size >= body_size * 1.5 else 2 if size >= body_size * 1.25 else 3 if (bold and size >= body_size * 1.05) else 0
            if level and len(text) <= 90 and not text.endswith((".", ",", ";")) and len(text.split()) <= 12:
                out.append(f"\n{'#' * level} {text}\n")
            else:
                out.append(text)
    return "\n".join(out)


def _body_font_size(doc) -> float:
    """The most common (character-weighted) font size of the document = its body text size."""
    counts: dict[float, int] = {}
    for page in list(doc)[:20]:
        try:
            for block in page.get_text("dict")["blocks"]:
                for line in block.get("lines", []):
                    for sp in line.get("spans", []):
                        counts[round(sp["size"], 1)] = counts.get(round(sp["size"], 1), 0) + len(sp.get("text", ""))
        except Exception:
            continue
    return max(counts, key=counts.get) if counts else 11.0


def _ocr_page(page, language: str, dpi: int) -> str:
    """OCR one page with PyMuPDF's Tesseract integration. Returns "" when Tesseract is not installed or fails."""
    try:
        tp = page.get_textpage_ocr(language=language, dpi=dpi, full=True)
        return page.get_text("text", textpage=tp)
    except Exception:
        return ""


def ocr_available() -> bool:
    import shutil

    return shutil.which("tesseract") is not None


def _extract_pdf(content: bytes, max_pages: int, ocr: "OcrOptions | None" = None) -> list[PageText]:
    import pymupdf  # imported lazily so the rest of the app doesn't need it at import time

    try:
        doc = pymupdf.open(stream=content, filetype="pdf")
    except Exception:
        raise IngestionError("The PDF could not be read. It may be corrupted.") from None
    try:
        if doc.needs_pass:
            raise IngestionError("The PDF is password-protected.")
        if doc.page_count > max_pages:
            raise IngestionError(f"The PDF has more than {max_pages} pages.")
        body = _body_font_size(doc)
        pages: list[PageText] = []
        ocr_used = 0
        for i, page in enumerate(doc, start=1):
            text = _pdf_page_text(page, body)
            if ocr and len(text.strip()) < OCR_MIN_CHARS and ocr_used < ocr.max_pages and ocr_available():
                ocr_used += 1
                text = _ocr_page(page, ocr.language, ocr.dpi) or text
            pages.append(PageText(page=i, text=text))
        return pages
    except IngestionError:
        raise
    except Exception:
        raise IngestionError("Text could not be extracted from this PDF.") from None
    finally:
        doc.close()


def _extract_docx(content: bytes) -> list[PageText]:
    import docx

    try:
        with zipfile.ZipFile(io.BytesIO(content)) as z:
            if sum(i.file_size for i in z.infolist()) > MAX_DOCX_UNCOMPRESSED_BYTES:
                raise IngestionError("The DOCX file expands to an unreasonable size.")
        document = docx.Document(io.BytesIO(content))
    except IngestionError:
        raise
    except Exception:
        raise IngestionError("The DOCX file could not be read. It may be corrupted.") from None

    parts = []
    for p in document.paragraphs:
        style = (p.style.name if p.style is not None else "") or ""
        m = re.match(r"(?:Heading|Überschrift|Titre)\s*(\d)$", style, re.I)
        if p.text.strip() and (m or style.lower() == "title"):
            parts.append(f"{'#' * (int(m.group(1)) if m else 1)} {p.text.strip()}")  # keep the heading structure for the chunker
        else:
            parts.append(p.text)
    for table in document.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells if c.text.strip()]
            if cells:
                parts.append(" | ".join(cells))
    # DOCX has no fixed pages, so page is None.
    return [PageText(page=None, text="\n\n".join(parts))]


def _extract_txt(content: bytes) -> list[PageText]:
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise IngestionError("The text file isn't valid UTF-8.") from None
    return [PageText(page=None, text=text)]


def extract_text(content: bytes, file_type: str, *, max_pdf_pages: int = 500, ocr: OcrOptions | None = None) -> list[PageText]:
    """Extract text per page. Raises IngestionError/EmptyDocumentError with user-safe messages."""
    if file_type == "pdf":
        pages = _extract_pdf(content, max_pdf_pages, ocr)
    elif file_type == "docx":
        pages = _extract_docx(content)
    elif file_type in ("txt", "md"):
        pages = _extract_txt(content)
    else:
        raise IngestionError("Unsupported file type.")

    if not any(p.text.strip() for p in pages):
        hint = " This looks like a scanned PDF; enable OCR (OCR_ENABLED=true, Tesseract installed) to read it." if file_type == "pdf" else ""
        raise EmptyDocumentError("No readable text was found in this document." + hint)
    return pages
