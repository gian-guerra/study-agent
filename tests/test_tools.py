"""The research tools against a fake network: what they parse, and how they fail."""

import json

import httpx
import pymupdf
import pytest

from study_agent.tools import USER_AGENT, ToolError, http_client, window
from study_agent.tools.arxiv import arxiv_search
from study_agent.tools.web import fetch_page, web_search
from study_agent.tools.wikipedia import wikipedia_lookup


def fake(handler) -> httpx.Client:
    """A client whose requests go to `handler(request) -> httpx.Response`."""
    client = http_client()
    client._transport = httpx.MockTransport(handler)
    return client


ARXIV_FEED = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <id>http://arxiv.org/abs/2101.00001v2</id>
    <published>2021-01-04T00:00:00Z</published>
    <title>Creatine and
      Cognition</title>
    <summary>  We review trials of creatine on memory.  </summary>
    <author><name>Ana Silva</name></author>
    <author><name>Bo Chen</name></author>
  </entry>
</feed>"""


def test_arxiv_search_returns_cited_hits_with_the_pdf_to_read():
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, text=ARXIV_FEED)

    (hit,) = arxiv_search(fake(handler), "creatine cognition")
    assert seen[0].url.params["search_query"] == "all:creatine AND all:cognition"
    assert seen[0].headers["user-agent"] == USER_AGENT
    assert hit.source.title == "Creatine and Cognition"
    assert hit.source.authors == ["Ana Silva", "Bo Chen"]
    assert hit.source.citation() == "Silva 2021"
    assert hit.snippet == "We review trials of creatine on memory."
    assert hit.read_url == "http://arxiv.org/pdf/2101.00001v2"


def test_arxiv_search_with_no_results_is_empty_not_an_error():
    empty = '<feed xmlns="http://www.w3.org/2005/Atom"></feed>'
    assert arxiv_search(fake(lambda r: httpx.Response(200, text=empty)), "zzz") == []


def test_wikipedia_lookup_reads_the_best_match_in_slices():
    body = {
        "query": {
            "pages": [
                {
                    "title": "Creatine",
                    "fullurl": "https://en.wikipedia.org/wiki/Creatine",
                    "extract": "Creatine is an organic compound.",
                }
            ]
        }
    }
    client = fake(lambda r: httpx.Response(200, json=body))
    page = wikipedia_lookup(client, "creatine", max_chars=10)
    assert page.source.kind == "wikipedia"
    assert page.source.url == "https://en.wikipedia.org/wiki/Creatine"
    assert (page.text, page.next_start) == ("Creatine i", 10)
    rest = wikipedia_lookup(client, "creatine", start=10, max_chars=100)
    assert (rest.text, rest.next_start) == ("s an organic compound.", None)


def test_wikipedia_lookup_without_a_match_says_so():
    client = fake(lambda r: httpx.Response(200, json={"batchcomplete": True}))
    with pytest.raises(ToolError, match="no article matches 'qwxz'"):
        wikipedia_lookup(client, "qwxz")


def test_web_search_needs_a_key(monkeypatch):
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    with pytest.raises(ToolError, match="TAVILY_API_KEY isn't set"):
        web_search(fake(lambda r: httpx.Response(500)), "creatine")


def test_web_search_sends_the_key_and_parses_results(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "tvly-test")
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(
            200,
            json={
                "results": [
                    {
                        "title": "Creatine safety",
                        "url": "https://example.org/creatine",
                        "content": "Creatine is safe at 3-5 g a day.",
                        "published_date": "Tue, 12 Mar 2024 10:00:00 GMT",
                    },
                    {"title": "", "url": "https://www.nih.gov/x", "content": "c"},
                ]
            },
        )

    first, second = web_search(fake(handler), "creatine safety", max_results=2)
    assert seen[0].headers["authorization"] == "Bearer tvly-test"
    assert json.loads(seen[0].content)["max_results"] == 2
    assert (first.source.kind, first.source.year) == ("web", 2024)
    assert first.snippet == "Creatine is safe at 3-5 g a day."
    assert second.source.title == "nih.gov"  # no title: the site's name


HTML = """<html><head><title>Creatine and the brain</title>
<meta name="author" content="Ana Silva"><meta name="date" content="2023-05-01"></head>
<body><nav>Home | About | Login</nav><article><h1>Creatine and the brain</h1>
<p>Creatine supplementation raised brain phosphocreatine by about 8% in several trials,
mostly in people who eat little meat.</p>
<p>Effects on memory were small and appeared mainly under sleep deprivation.</p>
</article><footer>Cookie settings</footer></body></html>"""


def test_fetch_page_keeps_the_article_and_drops_the_page_furniture():
    client = fake(lambda r: httpx.Response(200, text=HTML, headers={"content-type": "text/html"}))
    page = fetch_page(client, "https://example.org/brain")
    assert "raised brain phosphocreatine" in page.text
    assert "Cookie settings" not in page.text and "Login" not in page.text
    assert page.source.title == "Creatine and the brain"
    assert page.source.authors == ["Ana Silva"]
    assert page.source.year == 2023


def pdf_bytes(*pages: str) -> bytes:
    doc = pymupdf.open()
    for text in pages:
        doc.new_page().insert_text((72, 72), text)
    doc.set_metadata({"title": "Creatine review", "author": "Ana Silva; Bo Chen"})
    return doc.tobytes()


def test_fetch_page_reads_pdfs_with_page_markers():
    content = pdf_bytes("Loading doses are 20 g a day.", "Maintenance is 3-5 g a day.")
    client = fake(
        lambda r: httpx.Response(200, content=content, headers={"content-type": "application/pdf"})
    )
    page = fetch_page(client, "https://arxiv.org/pdf/2101.00001")
    assert "[page 1]\nLoading doses are 20 g a day." in page.text
    assert "[page 2]\nMaintenance is 3-5 g a day." in page.text
    assert page.source.kind == "arxiv"
    assert page.source.authors == ["Ana Silva", "Bo Chen"]


@pytest.mark.parametrize(
    ("handler", "url", "message"),
    [
        (lambda r: httpx.Response(404), "https://example.org/x", "answered HTTP 404"),
        (
            lambda r: httpx.Response(
                200, content=b"\x89PNG", headers={"content-type": "image/png"}
            ),
            "https://example.org/x.png",
            "can't read image/png",
        ),
        (
            lambda r: httpx.Response(
                200, text="<html></html>", headers={"content-type": "text/html"}
            ),
            "https://example.org/empty",
            "no readable text",
        ),
        (lambda r: httpx.Response(200), "file:///etc/passwd", "isn't a web address"),
    ],
)
def test_fetch_page_failures_are_readable(handler, url, message):
    with pytest.raises(ToolError, match=message):
        fetch_page(fake(handler), url)


def test_network_failures_become_tool_errors(no_wait):
    def timeout(request):
        raise httpx.ConnectTimeout("slow")

    def refused(request):
        raise httpx.ConnectError("refused")

    with pytest.raises(ToolError, match="timed out"):
        fetch_page(fake(timeout), "https://example.org")
    with pytest.raises(ToolError, match="couldn't reach .* \\(ConnectError\\)"):
        arxiv_search(fake(refused), "x")


def test_window():
    assert window("abcdef", 0, 4) == ("abcd", 4)
    assert window("abcdef", 4, 4) == ("ef", None)
    assert window("abcd", 0, 4) == ("abcd", None)


EUROPE_PMC = {
    "resultList": {
        "result": [
            {
                "id": "123",
                "source": "MED",
                "doi": "10.1/abc",
                "title": "Creatine and memory: a meta-analysis.",
                "authorList": {
                    "author": [
                        {"firstName": "Edimar", "lastName": "Oliveira", "fullName": "Oliveira E"},
                        {"collectiveName": "Creatine Study Group"},
                    ]
                },
                "pubYear": "2024",
                "abstractText": "<h4>Background</h4>Creatine   improved memory.",
                "pubTypeList": {"pubType": ["Review", "Meta-Analysis", "Journal Article"]},
                "fullTextUrlList": {
                    "fullTextUrl": [
                        {"availabilityCode": "S", "documentStyle": "doi", "url": "https://pay/x"},
                        {
                            "availabilityCode": "OA",
                            "documentStyle": "pdf",
                            "url": "https://oa/x.pdf",
                        },
                    ]
                },
            },
            {"id": "456", "source": "PPR", "title": "A preprint", "pubYear": ""},
        ]
    }
}


def test_paper_search_marks_the_evidence_level_and_finds_free_full_text():
    from study_agent.tools.europepmc import paper_search

    meta, preprint = paper_search(fake(lambda r: httpx.Response(200, json=EUROPE_PMC)), "creatine")
    assert meta.source.kind == "paper"
    assert meta.source.title == "Creatine and memory: a meta-analysis"
    assert meta.source.citation() == "Oliveira 2024"
    assert meta.source.authors == ["Edimar Oliveira", "Creatine Study Group"]
    assert meta.source.url == "https://doi.org/10.1/abc"
    assert meta.snippet == "Background Creatine improved memory."
    assert meta.evidence_level == "meta-analysis"
    assert meta.read_url == "https://oa/x.pdf"  # the free PDF, not the paywalled DOI
    # No DOI, no free text: Europe PMC's own page, which shows the abstract.
    assert preprint.source.url == preprint.read_url == "https://europepmc.org/article/PPR/456"
    assert preprint.evidence_level is None and preprint.source.year is None
    assert meta.full_text and not preprint.full_text


def test_arxiv_queries_drop_stopwords():
    seen = []

    def handler(request):
        seen.append(request.url.params["search_query"])
        return httpx.Response(200, text=ARXIV_FEED)

    arxiv_search(fake(handler), "Is attention all you need?")
    assert seen == ["all:attention AND all:need"]
    with pytest.raises(ToolError, match="no words"):
        arxiv_search(fake(handler), "is the")


JATS = """<?xml version="1.0"?>
<article><front><article-meta>
  <title-group><article-title>Creatine and sleep loss</article-title></title-group>
  <contrib-group><contrib contrib-type="author">
    <name><surname>Gordji-Nejad</surname><given-names>Ali</given-names></name>
  </contrib></contrib-group>
  <pub-date><year>2024</year></pub-date>
  <abstract><title>Abstract</title>
    <p>A single dose improved cognition during sleep deprivation.</p></abstract>
</article-meta></front>
<body><sec><title>Methods</title><p>Fifteen   participants.</p></sec></body></article>"""


def test_open_access_papers_are_read_from_europe_pmc_xml():
    from study_agent.tools.europepmc import paper_search

    result = {
        "id": "1",
        "pmcid": "PMC123",
        "isOpenAccess": "Y",
        "title": "T",
        "fullTextUrlList": {
            "fullTextUrl": [
                {"availabilityCode": "OA", "documentStyle": "html", "url": "https://pmc/x"}
            ]
        },
    }
    client = fake(lambda r: httpx.Response(200, json={"resultList": {"result": [result]}}))
    (hit,) = paper_search(client, "creatine")
    assert hit.read_url.endswith("/rest/PMC123/fullTextXML")

    xml = fake(
        lambda r: httpx.Response(200, text=JATS, headers={"content-type": "application/xml"})
    )
    page = fetch_page(xml, hit.read_url)
    assert page.source.citation() == "Gordji-Nejad 2024"
    assert page.source.title == "Creatine and sleep loss"
    assert page.text == (
        "A single dose improved cognition during sleep deprivation."
        "\n\nMethods\nFifteen participants."
    )


def test_a_bot_check_page_is_an_error_not_content():
    html = "<html><body><p>Checking your browser before accessing the site.</p></body></html>"
    client = fake(lambda r: httpx.Response(200, text=html, headers={"content-type": "text/html"}))
    with pytest.raises(ToolError, match="bot check"):
        fetch_page(client, "https://pmc.example/x")


@pytest.fixture
def no_wait(monkeypatch):
    import study_agent.tools as tools

    monkeypatch.setattr(tools, "RETRY_DELAYS", (0.0, 0.0))
    monkeypatch.setattr(tools.time, "sleep", lambda s: None)


def test_slow_moments_and_rate_limits_are_retried(no_wait):
    from study_agent.tools.europepmc import paper_search

    answers = iter(
        [
            httpx.ConnectTimeout("slow"),
            httpx.Response(429, headers={"retry-after": "1"}),
            httpx.Response(200, json={"resultList": {"result": []}}),
        ]
    )

    def handler(request):
        answer = next(answers)
        if isinstance(answer, Exception):
            raise answer
        return answer

    assert paper_search(fake(handler), "creatine") == []


def test_retries_give_up_after_three_tries_and_never_retry_a_404(no_wait):
    calls = []

    def timeout(request):
        calls.append(request)
        raise httpx.ReadTimeout("slow")

    with pytest.raises(ToolError, match="timed out"):
        arxiv_search(fake(timeout), "x")
    assert len(calls) == 3

    calls.clear()

    def missing(request):
        calls.append(request)
        return httpx.Response(404)

    with pytest.raises(ToolError, match="HTTP 404"):
        fetch_page(fake(missing), "https://example.org/x")
    assert len(calls) == 1
