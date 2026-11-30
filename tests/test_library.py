"""The connection to not-trust-me-bro. Needs Weaviate (`docker compose up -d` in the RAG repo);
skipped if it isn't running."""

import pytest
from not_trust_me_bro.rag import open_rag
from weaviate.exceptions import WeaviateStartUpError

from study_agent.config import get_library_settings


def test_opens_the_library_and_lists_its_sources():
    try:
        session = open_rag(get_library_settings())
        rag = session.__enter__()
    except WeaviateStartUpError:
        pytest.skip("Weaviate is not running (docker compose up -d in the RAG repo)")
    try:
        sources = rag.sources()
    finally:
        session.__exit__(None, None, None)
    assert isinstance(sources, dict)
    assert all(isinstance(n, int) and n > 0 for n in sources.values())


def test_library_retrieves_passages_with_pages_for_a_question():
    from study_agent.stages.library_rag import Library, LibraryError

    library = Library(get_library_settings())
    try:
        if not library.sources():
            pytest.skip("the library is empty")
        chunks = library.retrieve("Why do people defer to high-status people?", None)
    except LibraryError:
        pytest.skip("Weaviate is not running (docker compose up -d in the RAG repo)")
    finally:
        library.close()
    assert chunks
    assert all(c.text and c.source and c.page_start >= 1 for c in chunks)
