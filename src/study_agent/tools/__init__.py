"""The research agent's tools: search papers (Europe PMC, arXiv), Wikipedia and the web,
and read a page.

Each tool returns clean text plus a `Source`, so whatever the agent extracts from it can be
cited. Tools raise `ToolError` with a readable message; the agent loop passes that message
back to the model instead of crashing, so it can try something else.

Every tool takes an `httpx.Client`, so tests swap the network for a fake transport.
"""

import httpx

from study_agent.state import EvidenceLevel, Model, Source

# Wikimedia asks automated clients to identify themselves. A generic name, no contact data.
USER_AGENT = "study-agent/0.1 (research tool)"
TIMEOUT = 20.0
MAX_CHARS = 20_000  # per page read: about 5K tokens, fits a local model with room to spare


class ToolError(RuntimeError):
    pass


class Hit(Model):
    """One search result."""

    source: Source
    snippet: str  # abstract, summary or the provider's extract
    read_url: str  # what to pass to fetch_page for the full text (an arXiv PDF, say)
    full_text: bool = True  # False: read_url is paywalled or a landing page; use the snippet
    evidence_level: EvidenceLevel | None = None  # when the index says (a meta-analysis, say)


class Page(Model):
    """Readable text of one page or document, possibly a slice of it."""

    source: Source
    text: str
    next_start: int | None = None  # set when there is more: fetch_page(url, start=next_start)


def http_client() -> httpx.Client:
    return httpx.Client(headers={"User-Agent": USER_AGENT}, timeout=TIMEOUT, follow_redirects=True)


def get(client: httpx.Client, tool: str, url: str, **kwargs) -> httpx.Response:
    """GET with errors the model can read."""
    return _send(client, tool, "GET", url, **kwargs)


def _send(client: httpx.Client, tool: str, method: str, url: str, **kwargs) -> httpx.Response:
    try:
        response = client.request(method, url, **kwargs)
    except httpx.TimeoutException:
        raise ToolError(f"{tool}: {url} timed out") from None
    except httpx.HTTPError as e:
        raise ToolError(f"{tool}: couldn't reach {url} ({type(e).__name__})") from None
    if response.status_code >= 400:
        raise ToolError(f"{tool}: {url} answered HTTP {response.status_code}")
    return response


def post(client: httpx.Client, tool: str, url: str, **kwargs) -> httpx.Response:
    return _send(client, tool, "POST", url, **kwargs)


def window(text: str, start: int, max_chars: int) -> tuple[str, int | None]:
    """A slice of `text` from `start`, and where the next one begins (None at the end)."""
    end = start + max_chars
    return text[start:end], (end if end < len(text) else None)
