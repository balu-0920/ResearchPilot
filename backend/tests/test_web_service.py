"""Phase 4: the web layer in isolation (search providers, normalisation, fetching, parsing, service, limiter)."""
import json

import httpx
import pytest
from langchain_core.documents import Document

from app.core.config import Settings
from app.core.exceptions import InvalidInputError, RateLimitedError
from app.services.web import RateLimiter, WebResult, build_provider
from app.services.web.errors import FetchError, WebSearchError, WebSearchNotConfiguredError
from app.services.web.fetch import PageFetcher
from app.services.web.parser import parse_html
from app.services.web.retriever import WebSearchRetriever
from app.services.web.search import SerperProvider, TavilyProvider, domain_of, normalize_date, normalize_url
from tests.web_fakes import PUBLIC_IP, FakeSearchProvider, PageServer, article, make_fetcher, make_web_service

BASE = dict(mongodb_uri="mongodb://x", mongodb_database="d", jwt_secret="s" * 32)


def _client(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))


# ------------------------------------------------------------ search providers ---
def test_tavily_request_and_normalisation():
    seen = {}

    def handler(request):
        seen.update(url=str(request.url), auth=request.headers["authorization"], body=json.loads(request.content))
        return httpx.Response(200, json={"results": [
            {"title": "  A  title ", "url": "https://www.Example.com/a/?utm_source=x&id=2#frag", "content": "Snippet   text", "published_date": "2026-01-05T10:00:00Z", "score": 0.9},
            {"url": "https://other.org/b", "content": "only url and snippet"},   # no title, no date
            {"title": "bad scheme", "url": "javascript:alert(1)", "content": "x"},  # never a source
            {"title": "ftp", "url": "ftp://files.example.com/x", "content": "x"},
            {"title": "no url", "content": "x"},
            "not-a-dict",
        ]})

    results = TavilyProvider("tvly-key", _client(handler), 5).search("rag news", 5)
    assert seen["url"] == "https://api.tavily.com/search" and seen["auth"] == "Bearer tvly-key"
    assert seen["body"]["query"] == "rag news" and seen["body"]["max_results"] == 5
    assert [r.url for r in results] == ["https://www.example.com/a?id=2", "https://other.org/b"]
    first, second = results
    assert first.title == "A title" and first.snippet == "Snippet text" and first.published_date == "2026-01-05"
    assert first.source == "example.com"  # provider gave no site name: the domain
    assert second.title == "other.org" and second.published_date is None  # missing fields are handled


def test_serper_request_and_normalisation():
    seen = {}

    def handler(request):
        seen.update(url=str(request.url), key=request.headers["x-api-key"], body=json.loads(request.content))
        return httpx.Response(200, json={"organic": [
            {"title": "T", "link": "https://a.com/x", "snippet": "S", "date": "Jan 5, 2026", "position": 1},
            {"title": "U", "link": "https://b.com/y", "snippet": "S2", "date": "3 days ago"},
        ]})

    results = SerperProvider("serper-key", _client(handler), 5).search("q", 3)
    assert seen["url"] == "https://google.serper.dev/search" and seen["key"] == "serper-key" and seen["body"] == {"q": "q", "num": 3}
    assert [r.published_date for r in results] == ["2026-01-05", "3 days ago"]


@pytest.mark.parametrize("response,fragment", [
    (httpx.Response(401, json={}), "credentials"),
    (httpx.Response(403, json={}), "credentials"),
    (httpx.Response(429, json={}), "rate limiting"),
    (httpx.Response(500, text="LEAK sk-secret"), "returned an error"),
    (httpx.Response(200, text="<html>not json</html>"), "unreadable"),
    (httpx.Response(200, json=["list"]), "unreadable"),
])
def test_search_provider_errors_are_safe(response, fragment):
    with pytest.raises(WebSearchError) as e:
        TavilyProvider("tvly-secret", _client(lambda r: response), 5).search("q", 5)
    assert fragment in e.value.message and "LEAK" not in e.value.message and "tvly-secret" not in e.value.message


def test_search_timeout_and_connection_errors():
    def slow(request):
        raise httpx.ReadTimeout("slow")

    def down(request):
        raise httpx.ConnectError("refused")

    with pytest.raises(WebSearchError, match="too long"):
        TavilyProvider("k", _client(slow), 5).search("q", 5)
    with pytest.raises(WebSearchError, match="Couldn't reach"):
        SerperProvider("k", _client(down), 5).search("q", 5)


def test_provider_selection_and_missing_key():
    assert build_provider(Settings(**BASE)) is None
    assert type(build_provider(Settings(**BASE, web_search_provider="serper", web_search_api_key="k"))).__name__ == "SerperProvider"
    with pytest.raises(ValueError, match="WEB_SEARCH_API_KEY"):
        Settings(**BASE, web_search_provider="tavily")
    with pytest.raises(ValueError, match="WEB_SEARCH_PROVIDER"):
        Settings(**BASE, web_search_provider="bing", web_search_api_key="k")
    assert "k-secret" not in repr(Settings(**BASE, web_search_provider="tavily", web_search_api_key="k-secret"))
    blank = Settings(**BASE, web_search_provider="", web_search_api_key="", max_content_per_page="")  # as in .env.example
    assert blank.web_search_provider is None and blank.max_content_per_page == 4000


def test_unconfigured_service_raises_clear_error(settings):
    from app.services.web import WebResearchService

    with pytest.raises(WebSearchNotConfiguredError, match="isn't configured"):
        WebResearchService(settings, None).search("anything")


def test_url_and_date_helpers():
    assert normalize_url("HTTPS://Example.com/a/b/?utm_campaign=x&q=1&fbclid=z#top") == "https://example.com/a/b?q=1"
    assert normalize_url("https://example.com") == "https://example.com/"
    assert normalize_url("file:///etc/passwd") is None and normalize_url("//no-scheme.com") is None and normalize_url("") is None
    assert domain_of("https://www.example.com/x") == "example.com"
    assert normalize_date("2026-03-04T10:00:00+00:00") == "2026-03-04" and normalize_date("March 4, 2026") == "2026-03-04"
    assert normalize_date("") is None and normalize_date(None) is None and normalize_date(5) is None


# -------------------------------------------------------------- search service ---
def test_search_removes_duplicate_urls_and_empty_results(settings):
    results = [
        WebResult("A", "https://a.com/x", "A useful snippet that is long enough to be useful to a reader."),
        WebResult("A again", "https://a.com/x", "Same URL listed twice by the provider, with other text."),
        WebResult("Empty", "https://b.com/y", ""),  # nothing to judge it by
        WebResult("Thin", "https://c.com/z", "short"),
        WebResult("Good", "https://d.com/w", "Another useful snippet that is long enough to be a decent description."),
    ]
    service, provider, _ = make_web_service(settings, FakeSearchProvider(results))
    out = service.search("query")
    assert [r.url for r in out] == ["https://a.com/x", "https://d.com/w", "https://c.com/z"]  # deduped, empty gone, thin last
    assert provider.calls == [("query", 5)]  # exactly one provider call


def test_search_limits_and_validation(settings):
    many = [WebResult(f"R{i}", f"https://s{i}.com/", "A snippet that is comfortably long enough to count as useful.") for i in range(10)]
    service, provider, _ = make_web_service(settings, FakeSearchProvider(many), max_search_results=4)
    assert len(service.search("q", max_results=9)) == 4 and provider.calls[-1] == ("q", 4)  # capped by configuration
    assert len(service.search("q", max_results=2)) == 2
    with pytest.raises(InvalidInputError):
        service.search("   ")
    with pytest.raises(InvalidInputError, match="too long"):
        service.search("x" * 401)


def test_search_with_no_results_returns_empty_list(settings):
    service, _, _ = make_web_service(settings, FakeSearchProvider([]))
    assert service.search("nothing") == []
    assert service.research("nothing").documents == []


# ------------------------------------------------------------------- parser ---
def test_parser_extracts_main_text_title_and_date():
    html = article("My Article", "Retrieval augmented generation grounds language model answers in documents.", "2026-03-04") + "<script>evil()</script>"
    page = parse_html(html, 5000)
    assert page.title == "My Article" and page.published_date == "2026-03-04"
    assert "grounds language model answers" in page.text
    for junk in ("Pricing", "Copyright", "evil()"):
        assert junk not in page.text


def test_parser_removes_boilerplate_and_duplicates():
    html = """<html><body><div class="cookie-banner"><p>We use cookies to improve your experience here.</p></div>
    <div class="has-sidebar"><main><p>The real content paragraph explains how chunking affects retrieval quality.</p>
    <p>The real content paragraph explains how chunking affects retrieval quality.</p>
    <ul><li>OK</li></ul><p>Short.</p></main><aside><p>Related links and advertising that should not appear.</p></aside></div></body></html>"""
    text = parse_html(html, 5000).text
    assert text.count("real content paragraph") == 1  # duplicate removed
    assert "cookies" not in text and "advertising" not in text and "OK" not in text and "Short." not in text


def test_parser_truncates_at_a_sentence_and_handles_garbage():
    body = " ".join(f"Sentence number {i} says something useful about retrieval." for i in range(100))
    page = parse_html(f"<html><body><article><p>{body}</p></article></body></html>", 300)
    assert len(page.text) <= 310 and page.text.endswith("…") and "retrieval. …" in page.text
    assert parse_html("", 100).text == "" and parse_html("<<<not html>>>", 100).text == ""
    assert parse_html("<html><body><script>only()</script></body></html>", 100).text == ""


# ------------------------------------------------------------------ fetching ---
def test_fetcher_reads_a_page_and_follows_a_safe_redirect():
    def handler(request):
        if request.url.path == "/old":
            return httpx.Response(301, headers={"location": "/new"})
        return httpx.Response(200, text="<html><body>hello world page</body></html>", headers={"content-type": "text/html"})

    fetcher = PageFetcher(client=_client(handler), resolver=lambda h, p: [PUBLIC_IP])
    page = fetcher.fetch("https://example.com/old")
    assert page.url == "https://example.com/new" and "hello world page" in page.html


@pytest.mark.parametrize("url", [
    "http://localhost/admin", "http://127.0.0.1/", "http://10.0.0.5/secret", "http://192.168.1.1/", "http://169.254.169.254/latest/meta-data/",
    "http://[::1]/", "http://0.0.0.0/", "ftp://example.com/file", "file:///etc/passwd", "javascript:alert(1)", "https://example.com:22/", "https:///nohost",
])
def test_fetcher_blocks_unsafe_urls(url):
    server = PageServer({})
    fetcher = PageFetcher(client=_client(server), resolver=lambda h, p: ["127.0.0.1"] if h == "localhost" else [PUBLIC_IP])
    with pytest.raises(FetchError):
        fetcher.fetch(url)
    assert server.requests == []  # nothing was ever requested


def test_fetcher_blocks_hostnames_that_resolve_to_private_addresses_and_unresolvable_ones():
    fetcher = PageFetcher(client=_client(PageServer({})), resolver=lambda h, p: ["10.1.2.3"])
    with pytest.raises(FetchError, match="private or internal"):
        fetcher.fetch("https://internal.example.com/")

    def nxdomain(host, port):
        raise OSError("no such host")

    with pytest.raises(FetchError, match="address couldn't be found"):
        PageFetcher(client=_client(PageServer({})), resolver=nxdomain).fetch("https://nope.invalid/")


def test_fetcher_rechecks_every_redirect_hop():
    def handler(request):
        return httpx.Response(302, headers={"location": "http://169.254.169.254/latest/meta-data/"})

    with pytest.raises(FetchError, match="private or internal"):
        PageFetcher(client=_client(handler), resolver=lambda h, p: [PUBLIC_IP]).fetch("https://example.com/x")

    loop = lambda request: httpx.Response(302, headers={"location": "/again"})  # noqa: E731
    with pytest.raises(FetchError, match="too many times"):
        PageFetcher(client=_client(loop), resolver=lambda h, p: [PUBLIC_IP]).fetch("https://example.com/x")


@pytest.mark.parametrize("status,fragment", [(403, "blocked"), (429, "blocked"), (404, "no longer exists"), (500, "returned an error")])
def test_fetcher_maps_http_failures(status, fragment):
    with pytest.raises(FetchError, match=fragment):
        make_fetcher(PageServer({"https://example.com/p": status})).fetch("https://example.com/p")


def test_fetcher_rejects_non_pages_empty_pages_and_timeouts():
    def pdf(request):
        return httpx.Response(200, content=b"%PDF-1.4", headers={"content-type": "application/pdf"})

    def empty(request):
        return httpx.Response(200, content=b"  ", headers={"content-type": "text/html"})

    def slow(request):
        raise httpx.ReadTimeout("slow")

    for handler, fragment in [(pdf, "isn't a web page"), (empty, "empty"), (slow, "too long")]:
        with pytest.raises(FetchError, match=fragment):
            PageFetcher(client=_client(handler), resolver=lambda h, p: [PUBLIC_IP]).fetch("https://example.com/x")


def test_fetcher_caps_download_size():
    big = "<html><body><p>" + "word " * 100_000 + "</p></body></html>"
    fetcher = PageFetcher(client=_client(lambda r: httpx.Response(200, text=big, headers={"content-type": "text/html"})),
                          resolver=lambda h, p: [PUBLIC_IP], max_bytes=20_000)
    assert len(fetcher.fetch("https://example.com/big").html) <= 20_000


# ------------------------------------------------------------------- service ---
def test_read_builds_langchain_documents_with_web_metadata(settings, search):
    service, _, _ = make_web_service(settings)
    research = service.research("rag")
    assert research.pages_read == 3 and research.pages_failed == 0 and research.warnings == []
    assert all(isinstance(d, Document) for d in research.documents)
    doc = research.documents[0]
    assert set(doc.metadata) >= {"source_type", "title", "url", "domain", "published_date", "retrieved_at", "content_kind"}
    assert doc.metadata["source_type"] == "web" and doc.metadata["url"] == "https://example.org/rag-news"
    assert doc.metadata["domain"] == "example.org" and doc.metadata["published_date"] == "2026-03-01"
    assert doc.metadata["content_kind"] == "page" and "Hybrid retrieval and reranking" in doc.page_content
    assert "Pricing" not in doc.page_content  # navigation removed
    assert research.documents[2].metadata["published_date"] is None  # missing date stays missing


def test_failed_page_does_not_fail_the_research(settings):
    server = PageServer({"https://example.org/rag-news": 403, "https://docs.example.net/guide": httpx.ReadTimeout("slow"),
                         "https://research.example.com/rag-limits": article("RAG limitations explained", "Limits of retrieval augmented generation.")})
    service, _, _ = make_web_service(settings, server=server)
    research = service.research("rag")
    assert len(research.documents) == 3 and research.pages_read == 1 and research.pages_failed == 2
    kinds = {d.metadata["url"]: d.metadata["content_kind"] for d in research.documents}
    assert kinds["https://research.example.com/rag-limits"] == "page"
    assert kinds["https://example.org/rag-news"] == "snippet"  # fell back to the provider's own snippet
    assert "2 web pages couldn't be read" in research.warnings[0]


def test_page_without_snippet_is_dropped_when_it_fails(settings):
    results = [WebResult("Thin", "https://thin.example.com/", "tiny"), WebResult("Fine", "https://example.org/rag-news", "A long enough snippet about retrieval augmented generation news.")]
    service, _, _ = make_web_service(settings, FakeSearchProvider(results), PageServer({"https://thin.example.com/": 404}))
    docs = service.research("q").documents
    assert [d.metadata["domain"] for d in docs] == ["example.org"]


def test_max_pages_content_length_and_duplicate_content(settings):
    results = [WebResult(f"R{i}", f"https://s{i}.com/p", f"Snippet number {i} that is long enough to be used as a fallback when needed.") for i in range(5)]
    same = article("Same", "Identical body text that two different sites both published verbatim for readers.")
    pages = {f"https://s{i}.com/p": (same if i < 2 else article(f"T{i}", "Body " * 400)) for i in range(5)}
    server = PageServer(pages)
    service, _, _ = make_web_service(settings, FakeSearchProvider(results), server, max_pages_to_fetch=3, max_content_per_page=300)
    research = service.research("q")
    assert len(server.requests) == 3  # MAX_PAGES_TO_FETCH
    kinds = [d.metadata["content_kind"] for d in research.documents]
    assert kinds.count("page") == 2 and research.pages_read == 2  # the duplicate page content was removed
    assert all(len(d.page_content) <= 310 for d in research.documents)
    assert len({d.metadata["url"] for d in research.documents}) == len(research.documents)


def test_private_result_urls_are_not_fetched_but_snippet_is_kept(settings):
    results = [WebResult("Internal", "http://10.0.0.7/admin", "A snippet that claims to describe an internal admin page for users.")]
    server = PageServer({})
    service, _, _ = make_web_service(settings, FakeSearchProvider(results), server)
    docs = service.research("q").documents
    assert server.requests == [] and docs[0].metadata["content_kind"] == "snippet"


def test_web_retriever_returns_documents_and_reports_stages(settings):
    service, _, _ = make_web_service(settings)
    stages = []
    retriever = WebSearchRetriever(service=service, on_stage=stages.append)
    docs = retriever.invoke("rag")
    assert len(docs) == 3 and all(d.metadata["source_type"] == "web" for d in docs) and stages == ["reading_sources"]
    empty, _, _ = make_web_service(settings, FakeSearchProvider([]))
    stages.clear()
    assert WebSearchRetriever(service=empty, on_stage=stages.append).invoke("x") == [] and stages == []


# -------------------------------------------------------------- rate limiter ---
def test_rate_limiter_is_per_user_and_expires():
    now = [0.0]
    limiter = RateLimiter(2, 60, clock=lambda: now[0])
    limiter.check("u1"); limiter.check("u1")
    with pytest.raises(RateLimitedError) as e:
        limiter.check("u1")
    assert e.value.retry_after >= 1 and "wait" in e.value.message
    limiter.check("u2")  # another user is unaffected
    now[0] = 61
    limiter.check("u1")  # the window passed
