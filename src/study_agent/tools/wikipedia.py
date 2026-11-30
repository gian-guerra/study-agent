"""Wikipedia lookup. For orientation only: the agent's rules forbid citing it as the final
source, so what it learns here should lead it to the sources Wikipedia cites."""

import httpx

from study_agent.state import Source
from study_agent.tools import MAX_CHARS, Page, ToolError, get, window

API = "https://en.wikipedia.org/w/api.php"


def wikipedia_lookup(
    client: httpx.Client, query: str, start: int = 0, max_chars: int = MAX_CHARS
) -> Page:
    """The plain text of the article that best matches `query`."""
    response = get(
        client,
        "wikipedia_lookup",
        API,
        params={
            "action": "query",
            "format": "json",
            "formatversion": 2,
            "generator": "search",
            "gsrsearch": query,
            "gsrlimit": 1,
            "prop": "extracts|info",
            "explaintext": 1,
            "inprop": "url",
            "redirects": 1,
        },
    )
    pages = response.json().get("query", {}).get("pages", [])
    if not pages:
        raise ToolError(f"wikipedia_lookup: no article matches {query!r}")
    article = pages[0]
    text, next_start = window(article.get("extract", ""), start, max_chars)
    return Page(
        source=Source(kind="wikipedia", title=article["title"], url=article["fullurl"]),
        text=text,
        next_start=next_start,
    )
