import pytest
from not_trust_me_bro.retrieval import RetrievedChunk

from study_agent.brief import load_brief
from study_agent.llm import FakeLLM
from study_agent.stages.library_rag import (
    LibraryError,
    gather_library_evidence,
    library_sources,
    quote_in,
)
from study_agent.state import Brief, Plan

BRIEF = Brief(topic="Status", goal="Why people defer", library="all")

STATUS = RetrievedChunk(
    text="Status hierarchies form quickly in new groups.\nMembers agree on who ranks high "
    "within minutes of meeting.",
    source="handbook.pdf",
    page_start=12,
    page_end=12,
    section="Status",
    chunk_index=3,
    score=0.9,
)
POWER = RetrievedChunk(
    text="Power is control over valued resources; status is respect from others.",
    source="foundations.pdf",
    page_start=40,
    page_end=41,
    section="Power",
    chunk_index=7,
    score=0.8,
)


def plan(*sections: tuple[str, list[str]]) -> Plan:
    return Plan(
        requirements=[],
        sections=[
            {"id": sid, "title": sid.title(), "purpose": "p", "criteria": ["c"], "questions": qs}
            for sid, qs in sections
        ],
    )


def retrieve_from(results: dict[str, list[RetrievedChunk]]):
    calls = []

    def retrieve(question, sources):
        calls.append((question, sources))
        return results.get(question, [])

    retrieve.calls = calls
    return retrieve


def claims(*items: tuple[int, str, str]) -> dict:
    return {"claims": [{"passage": p, "claim": c, "quote": q} for p, c, q in items]}


def test_claims_become_evidence_with_page_citations_and_verified_quotes():
    llm = FakeLLM(
        {
            "cheap": [
                claims(
                    (1, "Hierarchies form fast", "Status hierarchies form quickly in new groups."),
                    (2, "Status differs from power", "Power is control over valued resources"),
                )
            ]
        }
    )
    retrieve = retrieve_from({"How do hierarchies form?": [STATUS, POWER]})
    evidence, report = gather_library_evidence(
        BRIEF, plan(("formation", ["How do hierarchies form?"])), llm, retrieve, None
    )
    first, second = evidence
    assert first.source.title == "handbook.pdf" and first.source.page == 12
    assert first.source.citation() == "handbook.pdf, p. 12"
    assert first.quote == "Status hierarchies form quickly in new groups."
    assert first.confidence == "high"
    assert first.sections == ["formation"]
    assert second.source.page == 40
    assert report.claims == 2 and report.unverified_quotes == 0
    prompt = llm.calls[0].messages[-1]["content"]
    assert "[1] (handbook.pdf, p. 12)" in prompt and "How do hierarchies form?" in prompt


def test_quotes_match_across_pdf_line_breaks_and_case():
    assert quote_in("Members agree on who ranks high within minutes", STATUS.text)
    assert quote_in("status hierarchies FORM quickly", STATUS.text)
    assert not quote_in("Hierarchies form slowly", STATUS.text)
    assert not quote_in("", STATUS.text)


def test_a_paraphrased_quote_keeps_the_claim_with_low_confidence():
    llm = FakeLLM({"cheap": [claims((1, "Fast", "Groups sort themselves very fast."))]})
    retrieve = retrieve_from({"q?": [STATUS]})
    (item,), report = gather_library_evidence(BRIEF, plan(("s", ["q?"])), llm, retrieve, None)
    assert item.quote is None and item.confidence == "low"
    assert report.unverified_quotes == 1


def test_a_passage_number_that_doesnt_exist_is_dropped():
    llm = FakeLLM({"cheap": [claims((5, "Invented", "x"))]})
    evidence, report = gather_library_evidence(
        BRIEF, plan(("s", ["q?"])), llm, retrieve_from({"q?": [STATUS]}), None
    )
    assert evidence == [] and report.empty_questions == ["q?"]


def test_a_passage_is_read_once_per_section_but_again_for_another_section():
    llm = FakeLLM({"cheap": [claims(), claims()]})
    retrieve = retrieve_from({"q1?": [STATUS], "q2?": [STATUS], "q3?": [STATUS]})
    _, report = gather_library_evidence(
        BRIEF, plan(("a", ["q1?", "q2?"]), ("b", ["q3?"])), llm, retrieve, None
    )
    assert len(llm.calls) == 2  # q2 found nothing new in section a: no model call
    assert report.questions == 3 and report.passages == 2


def test_sources_filter_is_passed_to_retrieval():
    retrieve = retrieve_from({})
    gather_library_evidence(BRIEF, plan(("s", ["q?"])), FakeLLM({}), retrieve, ["a.pdf"])
    assert retrieve.calls == [("q?", ["a.pdf"])]


def test_library_sources():
    def available():
        return ["a.pdf", "b.pdf"]

    assert library_sources(BRIEF, available) is None  # "all": no filter
    only_a = BRIEF.model_copy(update={"library": ["a.pdf"]})
    assert library_sources(only_a, available) == ["a.pdf"]
    typo = BRIEF.model_copy(update={"library": ["c.pdf"]})
    with pytest.raises(LibraryError, match=r"not in the library: \['c.pdf'\].*a.pdf"):
        library_sources(typo, available)


def test_the_social_status_example_searches_the_whole_library():
    from pathlib import Path

    brief = load_brief(Path(__file__).parent.parent / "briefs/examples/social-status.md")
    assert brief.library == "all" and brief.web is False


def test_quotes_may_leave_out_in_text_citations_and_the_final_full_stop():
    text = (
        "Reviews highlight considerable risk of bias (Eckert, 2025; Pratt et al., 2026). "
        "Doses of 3-5 g are safe [12]. Loading uses 20 g [3, 4]. See Smith (2019a) for more."
    )
    assert quote_in("Reviews highlight considerable risk of bias.", text)
    assert quote_in("considerable risk of bias (Eckert, 2025; Pratt et al., 2026).", text)
    assert quote_in("Doses of 3-5 g are safe. Loading uses 20 g", text)
    assert quote_in("See Smith for more", text)
    # Still strict about the words themselves, and an empty quote verifies nothing.
    assert not quote_in("Reviews highlight a low risk of bias.", text)
    assert not quote_in("(Eckert, 2025)", text)
    # Brackets that aren't citations stay.
    assert not quote_in("Doses of 3-5 g", "Doses of (about) 3-5 g")
