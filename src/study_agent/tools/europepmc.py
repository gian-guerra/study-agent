"""Paper search through Europe PMC: PubMed plus preprints and more, with abstracts. No key.

The place for medicine, nutrition and psychology, which arXiv doesn't cover. The index
records each paper's publication type, so a meta-analysis is marked as one before the agent
reads a word of it.
"""

import re

import httpx

from study_agent.state import EvidenceLevel, Source
from study_agent.tools import Hit, ToolError, get

REST = "https://www.ebi.ac.uk/europepmc/webservices/rest"
API = f"{REST}/search"

# Strongest first: a paper typed both "Review" and "Meta-Analysis" is a meta-analysis.
LEVELS: list[tuple[str, EvidenceLevel]] = [
    ("systematic review", "systematic-review"),
    ("meta-analysis", "meta-analysis"),
    ("randomized controlled trial", "rct"),
    ("clinical trial", "rct"),
    ("observational study", "observational"),
]


def paper_search(client: httpx.Client, query: str, max_results: int = 5) -> list[Hit]:
    """Peer-reviewed papers (and preprints) matching `query`, most relevant first."""
    response = get(
        client,
        "paper_search",
        API,
        params={"query": query, "format": "json", "resultType": "core", "pageSize": max_results},
    )
    try:
        results = response.json()["resultList"]["result"]
    except (ValueError, KeyError):
        raise ToolError("paper_search: unexpected answer from Europe PMC") from None
    return [_hit(r) for r in results if r.get("title")]


def _hit(r: dict) -> Hit:
    page = f"https://europepmc.org/article/{r.get('source', 'MED')}/{r.get('id', '')}"
    types = [t.lower() for t in r.get("pubTypeList", {}).get("pubType", [])]
    year = r.get("pubYear", "")
    return Hit(
        source=Source(
            kind="paper",
            title=r["title"].rstrip("."),
            authors=[_name(a) for a in r.get("authorList", {}).get("author", []) if _name(a)],
            year=int(year) if year.isdigit() else None,
            url=f"https://doi.org/{r['doi']}" if r.get("doi") else page,
        ),
        snippet=re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", r.get("abstractText", ""))).strip(),
        read_url=_open_access(r) or page,
        full_text=_open_access(r) is not None,
        evidence_level=next((level for name, level in LEVELS if name in types), None),
    )


def _name(author: dict) -> str:
    # "Edimar Oliveira", so the citation reads "Oliveira 2026", not "E 2026".
    if author.get("lastName"):
        return f"{author.get('firstName', '')} {author['lastName']}".strip()
    return author.get("collectiveName") or author.get("fullName", "")


def _open_access(r: dict) -> str | None:
    """A free full text that fetch_page can read, never a paywall."""
    if r.get("pmcid") and r.get("isOpenAccess") == "Y":
        # Europe PMC's own copy (JATS XML). The PMC website answers bots with a browser check.
        return f"{REST}/{r['pmcid']}/fullTextXML"
    urls = r.get("fullTextUrlList", {}).get("fullTextUrl", [])
    free = [u for u in urls if u.get("availabilityCode") in ("OA", "F")]
    for style in ("html", "pdf"):
        for u in free:
            if u.get("documentStyle") == style:
                return u["url"]
    return None
