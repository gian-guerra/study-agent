import pytest

from study_agent.llm import FakeLLM
from study_agent.stages.writer import (
    citations,
    render_report,
    strip_citations,
    write_draft,
    write_section,
)
from study_agent.state import Brief, Criterion, Evidence, Plan, Source

BRIEF = Brief(topic="Status", goal="Why people defer", notes="I know basic psychology")
RUBRIC = [
    Criterion(
        id="mechanisms",
        name="Mechanisms",
        description="Explains why",
        weight=0.6,
        levels={"Excellent": "names each mechanism with a study"},
    ),
    Criterion(id="power", name="Power", description="Status vs power", weight=0.4),
]
PLAN = Plan(
    requirements=["Focus on mechanisms"],
    sections=[
        {
            "id": "why",
            "title": "Why we defer",
            "purpose": "Explain deference",
            "criteria": ["mechanisms"],
            "questions": ["q?"],
        },
        {
            "id": "power",
            "title": "Status and power",
            "purpose": "Tell them apart",
            "criteria": ["power"],
            "questions": ["q?"],
        },
    ],
)


def ev(id: int, section: str, quote: str | None = "a quote") -> Evidence:
    return Evidence(
        id=id,
        claim=f"claim {id}",
        quote=quote,
        source=Source(kind="library", title="handbook.pdf", page=id),
        sections=[section],
        confidence="high" if quote else "low",
    )


EVIDENCE = [ev(1, "why"), ev(2, "why", quote=None), ev(3, "power")]
WHY = PLAN.sections[0]


@pytest.mark.parametrize(
    ("text", "expected"),
    [("a [3] b [3][7] c [7, 2] d [12;5]", [3, 7, 2, 12, 5]), ("no citations", [])],
)
def test_citations(text: str, expected: list[int]):
    assert citations(text) == expected


def test_strip_citations_keeps_the_others_and_tidies_spacing():
    text = "Status is respect [3][9]. Power differs [9, 4] here [9]."
    assert strip_citations(text, {9}) == "Status is respect [3]. Power differs [4] here."


def test_section_prompt_has_only_its_evidence_its_criteria_and_the_outline():
    llm = FakeLLM({"writer": [{"text": "People defer to the competent [1][2]."}]})
    section = write_section(BRIEF, PLAN, RUBRIC, WHY, EVIDENCE, llm)
    assert section.cited == [1, 2] and not section.gap
    prompt = llm.calls[0].messages[-1]["content"]
    assert "[1] claim 1 (handbook.pdf, p. 1). Quote:" in prompt
    assert "[2] claim 2 (handbook.pdf, p. 2). (unverified quote)" in prompt
    assert "[3]" not in prompt  # another section's evidence
    assert "names each mechanism with a study" in prompt  # what "Excellent" means
    assert "→ Why we defer" in prompt and "  Status and power" in prompt


def test_citing_evidence_it_wasnt_given_gets_one_fix():
    llm = FakeLLM({"writer": [{"text": "Deference [1][3]."}, {"text": "Deference [1]."}]})
    section = write_section(BRIEF, PLAN, RUBRIC, WHY, EVIDENCE, llm)
    assert section.text == "Deference [1]." and section.invalid_citations == []
    assert "[3]" in llm.calls[1].messages[-1]["content"]


def test_invalid_citations_that_survive_the_fix_are_removed_and_recorded():
    llm = FakeLLM({"writer": [{"text": "Deference [1][3]."}, {"text": "Deference [1][3]."}]})
    section = write_section(BRIEF, PLAN, RUBRIC, WHY, EVIDENCE, llm)
    assert section.text == "Deference [1]."
    assert section.invalid_citations == [3] and section.cited == [1]


def test_a_section_without_evidence_is_a_gap_and_costs_no_call():
    llm = FakeLLM({})
    section = write_section(BRIEF, PLAN, RUBRIC, PLAN.sections[1], EVIDENCE[:2], llm)
    assert section.gap and section.text.startswith("[GAP:") and "Tell them apart" in section.text
    assert llm.calls == []


def test_revision_sends_the_previous_text_and_the_fixes():
    llm = FakeLLM({"writer": [{"text": "Better [1]."}]})
    write_section(
        BRIEF,
        PLAN,
        RUBRIC,
        WHY,
        EVIDENCE,
        llm,
        previous="Old text [1].",
        fixes=["Name the prestige mechanism"],
    )
    prompt = llm.calls[0].messages[-1]["content"]
    assert "Old text [1]." in prompt and "- Name the prestige mechanism" in prompt


def test_report_lists_only_cited_evidence_with_quotes():
    llm = FakeLLM({"writer": [{"text": "Why [2]."}, {"text": "Power [3]."}]})
    draft = write_draft(BRIEF, PLAN, RUBRIC, EVIDENCE, llm)
    report = render_report(BRIEF, draft, EVIDENCE)
    assert report.startswith("# Status\n")
    assert "## Why we defer\n\nWhy [2]." in report
    assert "[2] handbook.pdf, p. 2. (quote not verified)" in report
    assert '[3] handbook.pdf, p. 3. "a quote"' in report
    assert "[1] handbook.pdf" not in report  # never cited


def test_the_writer_sees_evidence_levels_and_conflicts():
    from study_agent.state import Conflict

    meta = ev(1, "why").model_copy(
        update={
            "evidence_level": "meta-analysis",
            "conflicts": [
                Conflict(with_id=2, note="A meta-analysis finds no effect; a trial finds one.")
            ],
        }
    )
    llm = FakeLLM({"writer": [{"text": "Evidence is mixed [1][2]."}]})
    write_section(BRIEF, PLAN, RUBRIC, WHY, [meta, ev(2, "why")], llm)
    prompt = llm.calls[0].messages[-1]["content"]
    assert "[1] claim 1 (handbook.pdf, p. 1) [meta-analysis]. Quote:" in prompt
    assert "    Conflicts with [2]: A meta-analysis finds no effect; a trial finds one." in prompt
    assert "present both sides" in llm.calls[0].messages[0]["content"]
