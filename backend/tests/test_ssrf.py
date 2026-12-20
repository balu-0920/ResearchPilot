"""SSRF protection for web research: nothing internal, no odd schemes, no unsafe redirects, and the agent can only fetch URLs
that a search of its own run returned."""
import httpx
import pytest

from app.services.web.errors import FetchError
from app.services.web.fetch import PageFetcher
from app.services.web.models import WebResult
from tests.web_fakes import PUBLIC_IP, FakeSearchProvider, PageServer, article, make_fetcher, make_web_service


def fetcher(resolver=lambda host, port: [PUBLIC_IP]) -> PageFetcher:
    return PageFetcher(client=httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, text="<html>ok</html>", headers={"content-type": "text/html"}))), resolver=resolver)


@pytest.mark.parametrize("url", [
    "http://127.0.0.1/", "http://127.1.2.3:80/", "http://localhost/", "http://10.0.0.5/", "http://172.16.0.1/", "http://192.168.1.1/",
    "http://169.254.169.254/latest/meta-data/", "http://100.64.0.1/", "http://0.0.0.0/", "http://[::1]/", "http://[fe80::1]/", "http://[fc00::1]/",
    "http://[::ffff:127.0.0.1]/", "http://[::ffff:10.0.0.1]/",
])
def test_internal_addresses_are_refused(url):
    names = {"localhost": "127.0.0.1"}
    f = fetcher(lambda host, port: [names.get(host, PUBLIC_IP)])
    with pytest.raises(FetchError, match="private or internal"):
        f.check_url(url)


@pytest.mark.parametrize("url", ["file:///etc/passwd", "ftp://example.com/x", "gopher://example.com", "data:text/html,hi", "javascript:alert(1)", "http:///nohost", "//example.com/x"])
def test_dangerous_schemes_are_refused(url):
    with pytest.raises(FetchError):
        fetcher().check_url(url)


@pytest.mark.parametrize("url", ["http://example.com:22/", "http://example.com:6379/", "https://example.com:27017/", "http://example.com:8080/", "http://example.com:99999/"])
def test_non_web_ports_are_refused(url):
    with pytest.raises(FetchError):
        fetcher().check_url(url)


def test_a_hostname_resolving_to_an_internal_address_is_refused_even_if_one_record_is_public():
    f = fetcher(lambda host, port: [PUBLIC_IP, "10.1.2.3"])
    with pytest.raises(FetchError, match="private"):
        f.check_url("https://rebind.example.com/")


def test_redirect_to_an_internal_address_is_refused():
    def handler(request):
        if request.url.host == "example.org":
            return httpx.Response(302, headers={"location": "http://169.254.169.254/latest/meta-data/"})
        return httpx.Response(200, text="secret")

    f = PageFetcher(client=httpx.Client(transport=httpx.MockTransport(handler)), resolver=lambda h, p: [PUBLIC_IP] if h == "example.org" else ["169.254.169.254"])
    with pytest.raises(FetchError, match="private"):
        f.fetch("https://example.org/start")


def test_download_has_a_size_limit():
    big = httpx.MockTransport(lambda r: httpx.Response(200, content=b"<p>" + b"a" * 5_000_000, headers={"content-type": "text/html"}))
    f = PageFetcher(client=httpx.Client(transport=big), resolver=lambda h, p: [PUBLIC_IP], max_bytes=100_000)
    assert len(f.fetch("https://example.org/").html) <= 100_000


def test_non_html_downloads_are_refused():
    pdf = httpx.MockTransport(lambda r: httpx.Response(200, content=b"%PDF", headers={"content-type": "application/pdf"}))
    with pytest.raises(FetchError, match="isn't a web page"):
        PageFetcher(client=httpx.Client(transport=pdf), resolver=lambda h, p: [PUBLIC_IP]).fetch("https://example.org/a.pdf")


def test_timeouts_are_applied_and_reported():
    def slow(request):
        raise httpx.ReadTimeout("slow", request=request)

    with pytest.raises(FetchError, match="too long"):
        PageFetcher(client=httpx.Client(transport=httpx.MockTransport(slow)), resolver=lambda h, p: [PUBLIC_IP], timeout=0.5).fetch("https://example.org/")


def test_search_results_pointing_inside_are_not_fetched(settings):
    results = [WebResult("Internal", "http://169.254.169.254/latest", "A snippet that is long enough to be used as a fallback source here.", "x", None)]
    server = PageServer({})
    service, _, _ = make_web_service(settings, FakeSearchProvider(results), server)
    out = service.read(service.search("anything"))
    assert server.requests == []  # never requested
    assert out.pages_read == 0


def test_agent_fetch_tool_only_accepts_urls_from_its_own_search(client, alice, llm):
    from tests.conftest import mk_project, mk_session

    p = mk_project(client, alice)
    s = mk_session(client, alice, p["id"])
    # the model proposes an internal URL: it is not a search result of this run, so it is rejected and the policy continues
    llm.actions = [{"action": "web_fetch", "urls": ["http://169.254.169.254/latest/meta-data/"]}, None, None, None, None, None, None]
    r = client.post("/api/research/query", json={"session_id": s["id"], "question": "What is the latest news about retrieval augmented generation?", "mode": "auto"}, headers=alice)
    assert r.status_code == 200
    assert "169.254" not in r.text
