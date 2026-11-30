"""arXiv search through its public API (Atom XML, no key).

arXiv holds physics, computer science, maths and some quantitative biology: the place for
technical topics. Medicine and psychology are in Europe PMC (`europepmc.py`)."""

import re
import xml.etree.ElementTree as ET

import httpx

from study_agent.state import Source
from study_agent.tools import Hit, ToolError, get

API = "https://export.arxiv.org/api/query"
ATOM = "{http://www.w3.org/2005/Atom}"
STOPWORDS = set(
    "a an and are as at be by for from how in is it of on or that the this to was what when "
    "where which who why with you your all do does can vs versus".split()
)


def arxiv_search(client: httpx.Client, query: str, max_results: int = 5) -> list[Hit]:
    """Papers matching `query`, most relevant first, with their abstracts."""
    response = get(
        client,
        "arxiv_search",
        API,
        params={"search_query": _query(query), "max_results": max_results},
    )
    try:
        feed = ET.fromstring(response.text)
    except ET.ParseError:
        raise ToolError("arxiv_search: the API returned something that isn't XML") from None
    hits = []
    for entry in feed.findall(f"{ATOM}entry"):
        url = _text(entry, "id")
        title = _text(entry, "title")
        if not url or not title:  # the API reports query errors as an entry without these
            continue
        published = _text(entry, "published")
        hits.append(
            Hit(
                source=Source(
                    kind="arxiv",
                    title=title,
                    authors=[_text(a, "name") for a in entry.findall(f"{ATOM}author")],
                    year=int(published[:4]) if published[:4].isdigit() else None,
                    url=url,
                ),
                snippet=_text(entry, "summary"),
                read_url=url.replace("/abs/", "/pdf/"),
            )
        )
    return hits


def _query(query: str) -> str:
    """arXiv's syntax: `all:creatine supplementation` searches only the first word."""
    # arXiv doesn't index stopwords, so `all:is` matches nothing and sinks an AND query.
    words = [w for w in re.findall(r"[\w-]+", query.lower()) if w not in STOPWORDS]
    if not words:
        raise ToolError("arxiv_search: the query has no words")
    return " AND ".join(f"all:{w}" for w in words)


def _text(element: ET.Element, tag: str) -> str:
    found = element.find(f"{ATOM}{tag}")
    return re.sub(r"\s+", " ", found.text or "").strip() if found is not None else ""
