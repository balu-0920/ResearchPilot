"""Readable text out of an HTML page: title, main content, publication date.

Heuristics, not a full readability engine: drop scripts/navigation/boilerplate, prefer <article>/<main>,
keep paragraph-like blocks, drop one- and two-word fragments (menu items, "Accept"), de-duplicate repeats,
then cut at a sentence/paragraph boundary at the configured length.
"""
import re
from dataclasses import dataclass

from bs4 import BeautifulSoup, Tag

from app.services.rag.text_cleaner import clean_text
from app.services.web.search import normalize_date

_DROP_TAGS = ["script", "style", "noscript", "template", "svg", "iframe", "canvas", "form", "button", "select", "nav", "header", "footer", "aside"]
_DROP_ROLES = {"navigation", "banner", "contentinfo", "complementary", "search", "dialog"}
_BOILERPLATE = re.compile(r"(^|[-_\s])(nav|navbar|menu|sidebar|footer|cookie|cookies|consent|advert|ads|promo|popup|modal|newsletter|share|social|breadcrumbs?)([-_\s]|$)", re.I)
_BLOCKS = ["h1", "h2", "h3", "h4", "p", "li", "pre", "blockquote", "td", "figcaption"]
_DATE_META = [
    ("property", "article:published_time"),
    ("property", "og:article:published_time"),
    ("name", "article:published_time"),
    ("itemprop", "datePublished"),
    ("name", "date"),
    ("name", "pubdate"),
    ("name", "publishdate"),
    ("name", "DC.date"),
    ("name", "dcterms.created"),
]
_MIN_WORDS = 3
_MAIN_MIN_CHARS = 200


@dataclass
class ParsedPage:
    title: str
    text: str
    published_date: str | None


def _meta(soup: BeautifulSoup, attr: str, value: str) -> str | None:
    tag = soup.find("meta", attrs={attr: value})
    content = tag.get("content") if isinstance(tag, Tag) else None
    return content.strip() if isinstance(content, str) and content.strip() else None


def _title(soup: BeautifulSoup) -> str:
    candidate = _meta(soup, "property", "og:title") or (soup.title.get_text(" ", strip=True) if soup.title else "")
    if not candidate:
        h1 = soup.find("h1")
        candidate = h1.get_text(" ", strip=True) if h1 else ""
    return re.sub(r"\s+", " ", candidate).strip()[:300]


def _published(soup: BeautifulSoup) -> str | None:
    for attr, value in _DATE_META:
        found = _meta(soup, attr, value)
        if found and (date := normalize_date(found)):
            return date
    time_tag = soup.find("time", attrs={"datetime": True})
    if isinstance(time_tag, Tag):
        return normalize_date(str(time_tag.get("datetime")))
    return None


def _strip_boilerplate(soup: BeautifulSoup) -> None:
    for tag in soup.find_all(_DROP_TAGS):
        tag.decompose()
    for tag in soup.find_all(attrs={"role": True}):
        if isinstance(tag, Tag) and str(tag.get("role")).lower() in _DROP_ROLES:
            tag.decompose()
    for tag in soup.find_all(True):
        if not isinstance(tag, Tag) or tag.decomposed or tag.name in ("html", "body", "main", "article"):
            continue
        marker = " ".join([*(tag.get("class") or []), str(tag.get("id") or "")])
        # Only small blocks: a page wrapper called "has-sidebar" must not take the whole article with it.
        if not marker or not _BOILERPLATE.search(marker) or len(tag.get_text(" ", strip=True)) >= 1500:
            continue
        if tag.find(["main", "article"]) or tag.find(attrs={"role": "main"}):
            continue  # a wrapper around the real content
        tag.decompose()


def _blocks(root: Tag) -> list[str]:
    seen, out = set(), []
    for el in root.find_all(_BLOCKS):
        if el.find(_BLOCKS):  # a container whose children are listed separately
            continue
        text = re.sub(r"\s+", " ", el.get_text(" ", strip=True)).strip()
        if len(text.split()) < _MIN_WORDS and el.name not in ("h1", "h2", "h3", "h4"):
            continue
        if len(text.split()) < 2 or text in seen:
            continue
        seen.add(text)
        out.append(text)
    return out


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    cut = text[:limit]
    for sep in ("\n\n", ". ", "! ", "? "):  # prefer ending at a paragraph or sentence
        pos = cut.rfind(sep)
        if pos > limit * 0.6:
            return cut[: pos + (0 if sep == "\n\n" else 1)].rstrip() + " …"
    return cut.rstrip() + " …"


def parse_html(html: str, max_chars: int) -> ParsedPage:
    """Never raises on bad markup; an unreadable page yields empty text (the caller falls back to the snippet)."""
    soup = BeautifulSoup(html, "html.parser")
    title, published = _title(soup), _published(soup)  # read before boilerplate removal (meta lives in <head>)
    _strip_boilerplate(soup)
    body = soup.body or soup
    main = soup.find("article") or soup.find("main") or soup.find(attrs={"role": "main"})
    blocks = _blocks(main) if isinstance(main, Tag) else []
    if sum(len(b) for b in blocks) < _MAIN_MIN_CHARS:
        blocks = _blocks(body) or blocks
    text = clean_text("\n\n".join(blocks))
    return ParsedPage(title, _truncate(text, max_chars), published)
