"""The research tools against the real services: `pytest -m net`."""

import os

import pytest

from study_agent.tools import http_client
from study_agent.tools.arxiv import arxiv_search
from study_agent.tools.web import fetch_page, web_search
from study_agent.tools.wikipedia import wikipedia_lookup

pytestmark = pytest.mark.net


@pytest.fixture
def client():
    with http_client() as c:
        yield c


def test_arxiv(client):
    hits = arxiv_search(client, "process scheduling multicore", max_results=3)
    assert hits and all(h.source.url and h.snippet for h in hits)


def test_wikipedia(client):
    page = wikipedia_lookup(client, "creatine")
    assert page.source.title == "Creatine" and "creatine" in page.text.lower()


def test_arxiv_pdf(client):
    (hit,) = arxiv_search(client, "attention is all you need", max_results=1)
    page = fetch_page(client, hit.read_url)
    assert page.text.startswith("[page 1]")


def test_web_page(client):
    page = fetch_page(client, "https://en.wikipedia.org/wiki/Social_status")
    assert "status" in page.text.lower()


@pytest.mark.skipif(not os.environ.get("TAVILY_API_KEY"), reason="TAVILY_API_KEY isn't set")
def test_web_search(client):
    hits = web_search(client, "creatine supplementation cognition meta-analysis", max_results=3)
    assert hits and all(h.source.url.startswith("http") for h in hits)


def test_papers(client):
    from study_agent.tools.europepmc import paper_search

    hits = paper_search(client, "creatine supplementation cognition", max_results=5)
    assert hits and all(h.source.kind == "paper" for h in hits)
    assert any(h.snippet for h in hits)  # some papers have no abstract in the index
