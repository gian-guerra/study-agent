"""The research agent's tools: search papers (Europe PMC, arXiv), Wikipedia and the web,
and read a page.

Each tool returns clean text plus a `Source`, so whatever the agent extracts from it can be
cited. Tools raise `ToolError` with a readable message; the agent loop passes that message
back to the model instead of crashing, so it can try something else.

Every tool takes an `httpx.Client`, so tests swap the network for a fake transport.
"""

import time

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


# Waits before the second and third try. Public APIs have slow moments (Europe PMC timed
# out on 2 of 4 quick searches in a live run) and rate limits; one try lost 41 agent steps.
RETRY_DELAYS = (2.0, 5.0)
RETRY_STATUS = {429, 500, 502, 503, 504}


def _send(client: httpx.Client, tool: str, method: str, url: str, **kwargs) -> httpx.Response:
    for attempt in range(len(RETRY_DELAYS) + 1):
        last = attempt == len(RETRY_DELAYS)
        try:
            response = client.request(method, url, **kwargs)
        except httpx.TimeoutException:
            if last:
                raise ToolError(f"{tool}: {url} timed out") from None
        except httpx.HTTPError as e:
            if last or not isinstance(e, httpx.TransportError):
                raise ToolError(f"{tool}: couldn't reach {url} ({type(e).__name__})") from None
        else:
            if response.status_code < 400:
                return response
            if last or response.status_code not in RETRY_STATUS:
                raise ToolError(f"{tool}: {url} answered HTTP {response.status_code}")
            wait = _retry_after(response)
            if wait is not None:
                time.sleep(min(wait, 10.0))
                continue
        time.sleep(RETRY_DELAYS[attempt])
    raise AssertionError("unreachable")


def _retry_after(response: httpx.Response) -> float | None:
    value = response.headers.get("retry-after", "")
    return float(value) if value.replace(".", "", 1).isdigit() else None


def post(client: httpx.Client, tool: str, url: str, **kwargs) -> httpx.Response:
    return _send(client, tool, "POST", url, **kwargs)


def window(text: str, start: int, max_chars: int) -> tuple[str, int | None]:
    """A slice of `text` from `start`, and where the next one begins (None at the end)."""
    end = start + max_chars
    return text[start:end], (end if end < len(text) else None)
