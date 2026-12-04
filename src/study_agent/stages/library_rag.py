"""Library RAG: evidence from my own documents, through not-trust-me-bro.

For each research question, the library returns its best passages; the cheap model turns
the useful ones into claims, each with an exact quote. Retrieval itself stays in
not-trust-me-bro: this stage only asks questions and reads the answers.

Every quote is checked against its passage. A quote the model paraphrased instead of
copying is dropped and the claim is kept with low confidence, so nothing is lost but
nothing unverified looks verified.
"""

import re
from collections.abc import Callable, Iterator
from contextlib import contextmanager

from langsmith import traceable
from not_trust_me_bro.config import Settings as LibrarySettings
from not_trust_me_bro.rag import Rag, open_rag
from not_trust_me_bro.retrieval import RetrievedChunk, Retriever
from pydantic import Field
from weaviate.exceptions import WeaviateStartUpError

from study_agent.llm import LLM
from study_agent.prompts import load_prompt
from study_agent.state import Brief, Evidence, LibraryReport, Model, Plan, Source
from study_agent.tracing import retriever_outputs

# (question, sources or None for the whole library) -> passages, best first
Retrieve = Callable[[str, list[str] | None], list[RetrievedChunk]]


class LibraryError(RuntimeError):
    pass


# --- What the model returns ------------------------------------------------------------------


class ExtractedClaim(Model):
    passage: int = Field(ge=1)
    claim: str = Field(min_length=1)
    quote: str = ""


class Extraction(Model):
    claims: list[ExtractedClaim]


# --- Retrieval -------------------------------------------------------------------------------


class Library:
    """Opens not-trust-me-bro on the first question, so runs that don't use the library
    don't need Weaviate running."""

    def __init__(self, settings: LibrarySettings):
        self.settings = settings
        self._session = None
        self._rag: Rag | None = None

    def _open(self) -> Rag:
        if self._rag is None:
            session = open_rag(self.settings)
            try:
                self._rag = session.__enter__()
            except WeaviateStartUpError:
                raise LibraryError(
                    "can't reach the library: start Weaviate with `docker compose up -d` "
                    "in the not-trust-me-bro repo"
                ) from None
            self._session = session
        return self._rag

    def sources(self) -> list[str]:
        return list(self._open().sources())

    @traceable(run_type="retriever", name="library", process_outputs=retriever_outputs)
    def retrieve(self, question: str, sources: list[str] | None) -> list[RetrievedChunk]:
        rag, s = self._open(), self.settings
        return Retriever(rag.store, rag.embedder).retrieve(
            question,
            k=s.retrieval_k,
            mode=s.retrieval_mode,
            alpha=s.retrieval_alpha,
            fusion=s.retrieval_fusion,
            sources=sources,
        )

    def close(self) -> None:
        if self._session is not None:
            self._session.__exit__(None, None, None)
            self._session = self._rag = None


@contextmanager
def open_library(settings: LibrarySettings) -> Iterator[Library]:
    library = Library(settings)
    try:
        yield library
    finally:
        library.close()


def library_sources(brief: Brief, available: Callable[[], list[str]]) -> list[str] | None:
    """The brief's `library` as a retrieval filter: None searches everything."""
    if brief.library == "all":
        return None
    known = set(available())
    unknown = [s for s in brief.library if s not in known]
    if unknown:
        raise LibraryError(f"not in the library: {unknown}. Available sources: {sorted(known)}")
    return list(brief.library)


# --- Evidence --------------------------------------------------------------------------------


# In-text citations, which a model rightly leaves out of a quote: "(Eckert, 2025; Pratt et
# al., 2026)" and "[12]", "[3, 4]", "[5-7]".
CITATIONS = re.compile(r"\s*\([^()]*\b(?:1[89]|20)\d{2}[a-z]?\)|\s*\[\d+(?:\s*[-–,]\s*\d+)*\]")


def _normalize(text: str) -> str:
    # PDF text breaks lines and hyphenates words; the model rejoins them when quoting.
    text = re.sub(r"-\s*\n\s*", "", text)
    text = CITATIONS.sub("", text)
    return re.sub(r"\s+", " ", text).strip().lower()


def quote_in(quote: str, passage: str) -> bool:
    """Whether the quote is in the passage, give or take line breaks, hyphenation, case,
    in-text citations and a final full stop."""
    q = _normalize(quote).rstrip(" .")
    return bool(q) and q in _normalize(passage)


def gather_library_evidence(
    brief: Brief,
    plan: Plan,
    llm: LLM,
    retrieve: Retrieve,
    sources: list[str] | None,
) -> tuple[list[Evidence], LibraryReport]:
    evidence: list[Evidence] = []
    report = LibraryReport()
    for section in plan.sections:
        seen: set[tuple[str, int]] = set()  # a passage is read once per section
        for question in section.questions:
            report.questions += 1
            passages = []
            for chunk in retrieve(question, sources):
                key = (chunk.source, chunk.chunk_index)
                if key not in seen:
                    seen.add(key)
                    passages.append(chunk)
            if not passages:
                continue
            report.passages += len(passages)

            numbered = "\n\n".join(
                f"[{i}] ({c.citation})\n{c.text}" for i, c in enumerate(passages, 1)
            )
            messages = load_prompt(
                "extract",
                topic=brief.topic,
                section=f"{section.title}: {section.purpose}",
                question=question,
                passages=numbered,
            )
            claims = [
                c
                for c in llm.complete("cheap", messages, Extraction).claims
                if c.passage <= len(passages)  # a passage number that doesn't exist
            ]
            if not claims:
                report.empty_questions.append(question)
            for c in claims:
                chunk = passages[c.passage - 1]
                verified = quote_in(c.quote, chunk.text)
                report.claims += 1
                report.unverified_quotes += not verified
                evidence.append(
                    Evidence(
                        claim=c.claim,
                        quote=c.quote.strip() if verified else None,
                        source=Source(kind="library", title=chunk.source, page=chunk.page_start),
                        sections=[section.id],
                        confidence="high" if verified else "low",
                    )
                )
    return evidence, report
