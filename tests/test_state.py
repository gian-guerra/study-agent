import pytest
from pydantic import ValidationError

from study_agent.state import Criterion, Evaluation, Evidence, Plan, Section, Source


def criteria() -> list[Criterion]:
    return [
        Criterion(id="concepts", name="Concepts", weight=0.25),
        Criterion(id="examples", name="Examples", weight=0.75),
    ]


def section(id: str, criteria: list[str]) -> Section:
    return Section(id=id, title=id.title(), purpose="p", criteria=criteria, questions=["q?"])


def test_plan_reports_uncovered_and_unknown_criteria():
    plan = Plan(requirements=[], sections=[section("intro", ["concepts", "history"])])
    assert plan.uncovered(criteria()) == ["examples"]
    assert plan.unknown_criteria(criteria()) == ["history"]


def test_plan_rejects_duplicate_section_ids():
    with pytest.raises(ValidationError, match="duplicate section ids"):
        Plan(requirements=[], sections=[section("a", ["concepts"]), section("a", ["examples"])])


def test_llm_output_with_an_unknown_field_fails_instead_of_losing_data():
    with pytest.raises(ValidationError, match="questoins"):
        Section(id="a", title="A", purpose="p", criteria=["c"], questions=["q"], questoins=[])


def test_web_sources_need_a_url_library_sources_dont():
    Source(kind="library", title="Operating System Concepts", page=12)
    with pytest.raises(ValidationError, match="needs a url"):
        Source(kind="web", title="Some page")


def test_citation():
    book = Source(kind="library", title="OSC", authors=["Abraham Silberschatz"], year=2018, page=12)
    assert book.citation() == "Silberschatz 2018, p. 12"
    assert Source(kind="web", title="Creatine FAQ", url="https://x.org").citation() == (
        "Creatine FAQ"
    )


def test_evidence_level_is_a_fixed_vocabulary():
    src = Source(kind="web", title="t", url="https://x.org")
    Evidence(claim="c", source=src, evidence_level="meta-analysis")
    with pytest.raises(ValidationError):
        Evidence(claim="c", source=src, evidence_level="trust me bro")


def test_evaluation_total_is_weighted_out_of_100():
    evaluation = Evaluation(
        scores=[
            {"criterion": "concepts", "score": 8, "justification": "j"},
            {"criterion": "examples", "score": 6, "justification": "j"},
        ]
    )
    assert evaluation.total(criteria()) == 65.0  # (0.25 * 8 + 0.75 * 6) * 10


def test_evaluation_total_needs_a_score_for_every_criterion():
    evaluation = Evaluation(scores=[{"criterion": "concepts", "score": 8, "justification": "j"}])
    with pytest.raises(ValueError, match="examples"):
        evaluation.total(criteria())


def test_references_say_who_when_what_and_where():
    from study_agent.state import Source

    paper = Source(
        kind="paper",
        title="Creatine and memory.",
        authors=["Ana Silva", "Bo Chen", "Cy Diaz"],
        year=2024,
        url="https://doi.org/10.1/abc",
    )
    assert paper.reference() == (
        "Ana Silva, Bo Chen et al. (2024). Creatine and memory. https://doi.org/10.1/abc"
    )
    site = Source(kind="web", title="Creatine | NIH", url="https://nih.gov/c")
    assert site.reference() == "Creatine | NIH. https://nih.gov/c"
    book = Source(kind="library", title="osc.pdf", page=7)
    assert book.reference() == "osc.pdf, p. 7"
