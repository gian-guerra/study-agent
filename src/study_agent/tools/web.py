"""Web search (Tavily) and reading any page or PDF.

Tavily: 1,000 free searches a month, no card, built for agents (results include an extract
of the page). Set TAVILY_API_KEY. Another provider only needs another `web_search`.
"""

import os
import re
import warnings
import xml.etree.ElementTree as ET
from urllib.parse import urlparse

import httpx
import pymupdf

with warnings.catch_warnings():
    # trafilatura imports urllib3's optional SOCKS support, which warns on every `sa` run.
    warnings.filterwarnings("ignore", message="SOCKS support in urllib3")
    import trafilatura

from study_agent.state import Source
from study_agent.tools import MAX_CHARS, Hit, Page, ToolError, get, post, window

TAVILY = "https://api.tavily.com/search"
# What a site shows a script instead of the page. Short pages only: an article may say this.
BOT_CHECK = re.compile(
    r"checking your browser|enable javascript|are you a robot|verify you are human|"
    r"access denied|captcha",
    re.I,
)


def web_search(client: httpx.Client, query: str, max_results: int = 5) -> list[Hit]:
    key = os.environ.get("TAVILY_API_KEY")
    if not key:
        raise ToolError(
            "web_search: TAVILY_API_KEY isn't set. Get a free key at tavily.com and add it to .env"
        )
    response = post(
        client,
        "web_search",
        TAVILY,
        headers={"Authorization": f"Bearer {key}"},
        json={"query": query, "max_results": max_results, "search_depth": "basic"},
    )
    hits = []
    for r in response.json().get("results", []):
        date = r.get("published_date") or ""
        year = re.search(r"\b(19|20)\d{2}\b", date)
        hits.append(
            Hit(
                source=Source(
                    kind="web",
                    title=r.get("title") or _host(r["url"]),
                    year=int(year.group()) if year else None,
                    url=r["url"],
                ),
                snippet=r.get("content", ""),
                read_url=r["url"],
            )
        )
    return hits


def fetch_page(client: httpx.Client, url: str, start: int = 0, max_chars: int = MAX_CHARS) -> Page:
    """Readable text of a web page or a PDF. PDFs keep `[page N]` markers, so claims from
    them can cite a page. Long documents come in slices: pass `next_start` to read on."""
    if urlparse(url).scheme not in ("http", "https"):
        raise ToolError(f"fetch_page: {url!r} isn't a web address")
    response = get(client, "fetch_page", url)
    kind = response.headers.get("content-type", "").split(";")[0].strip().lower()
    if kind == "application/pdf" or response.content[:5] == b"%PDF-":
        title, authors, year, text = _pdf(response.content)
    elif kind in ("application/xml", "text/xml") and "<article" in response.text[:2000]:
        title, authors, year, text = _jats(response.text)
    elif kind in ("text/html", "application/xhtml+xml", "text/plain", ""):
        title, authors, year, text = _html(response.text)
    else:
        raise ToolError(f"fetch_page: can't read {kind} ({url})")
    if not text.strip():
        raise ToolError(f"fetch_page: no readable text at {url}")
    if len(text) < 500 and BOT_CHECK.search(text):
        raise ToolError(f"fetch_page: {url} shows a bot check instead of the page; try another")
    text, next_start = window(text, start, max_chars)
    source = Source(
        kind="arxiv" if "arxiv.org" in _host(url) else "web",
        title=title or _host(url),
        authors=authors,
        year=year,
        url=str(response.url),
    )
    return Page(source=source, text=text, next_start=next_start)


def _html(html: str) -> tuple[str, list[str], int | None, str]:
    text = trafilatura.extract(html, include_comments=False, include_tables=True) or ""
    meta = trafilatura.extract_metadata(html)
    if meta is None:
        return "", [], None, text
    authors = [a.strip() for a in re.split(r";|,| and ", meta.author or "") if a.strip()]
    year = int(meta.date[:4]) if meta.date and meta.date[:4].isdigit() else None
    return meta.title or "", authors, year, text


def _jats(xml: str) -> tuple[str, list[str], int | None, str]:
    """A paper in JATS XML, the format of PubMed Central and Europe PMC full texts."""
    try:
        root = ET.fromstring(xml)
    except ET.ParseError:
        raise ToolError("fetch_page: the paper's XML couldn't be parsed") from None

    def text(el: ET.Element | None) -> str:
        return re.sub(r"\s+", " ", "".join(el.itertext())).strip() if el is not None else ""

    meta = root.find(".//article-meta")
    authors = [
        f"{text(c.find('name/given-names'))} {text(c.find('name/surname'))}".strip()
        for c in (meta.findall(".//contrib[@contrib-type='author']") if meta is not None else [])
        if c.find("name/surname") is not None
    ]
    year = root.findtext(".//pub-date/year") or ""
    abstract = root.find(".//abstract")
    paragraphs = list(abstract.iter("p")) if abstract is not None else []
    # Paragraph by paragraph: the abstract's own <title> would run into the first sentence.
    parts = ["\n".join(text(p) for p in paragraphs) if paragraphs else text(abstract)]
    for sec in root.findall("./body/sec"):
        parts.append("\n".join(text(p) for p in [sec.find("title"), *sec.iter("p")] if text(p)))
    return (
        text(root.find(".//article-title")),
        authors,
        int(year) if year.isdigit() else None,
        "\n\n".join(p for p in parts if p),
    )


def _pdf(content: bytes) -> tuple[str, list[str], int | None, str]:
    try:
        doc = pymupdf.open(stream=content, filetype="pdf")
    except Exception:
        raise ToolError("fetch_page: the PDF couldn't be opened") from None
    with doc:
        meta = doc.metadata or {}
        pages = [f"[page {n}]\n{p.get_text().strip()}" for n, p in enumerate(doc, 1)]
    date = meta.get("creationDate", "")  # "D:20190312..."
    year = int(date[2:6]) if date[2:6].isdigit() else None
    authors = [a.strip() for a in re.split(r";|,| and ", meta.get("author", "")) if a.strip()]
    return meta.get("title", ""), authors, year, "\n\n".join(pages)


def _host(url: str) -> str:
    return urlparse(url).netloc.removeprefix("www.")
