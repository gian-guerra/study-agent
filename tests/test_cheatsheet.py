"""The cheatsheet from merged evidence, with a scripted model."""

from study_agent.llm import FakeLLM
from study_agent.stages.cheatsheet import render_cheatsheet, write_cheatsheet
from study_agent.state import Brief, Evidence, Plan, Source

BRIEF = Brief(topic="Social status", goal="Know why people defer", outputs=["cheatsheet"])
PLAN = Plan(
    requirements=[],
    sections=[
        {
            "id": "why",
            "title": "Why we defer",
            "purpose": "p",
            "criteria": ["c"],
            "questions": ["q?"],
        }
    ],
)


def ev(n: int, claim: str, kind="library") -> Evidence:
    source = (
        Source(kind="library", title="notes.pdf", page=n)
        if kind == "library"
        else Source(
            kind="paper",
            title="Prestige study",
            authors=["Joey Cheng"],
            year=2013,
            url="https://doi.org/x",
        )
    )
    return Evidence(
        id=n,
        claim=claim,
        quote=f"quote {n}",
        source=source,
        sections=["why"],
        evidence_level="rct" if kind == "paper" else None,
    )


EVIDENCE = [
    ev(1, "Status is respect and admiration"),
    ev(2, "Power is control over resources"),
    ev(3, "Prestige gives influence without force", kind="paper"),
]


def concept(name, cite):
    return {
        "plain": f"{name} in plain words.",
        "analogy": "Like a captain.",
        "definition": f"{name} is defined so [{cite}].",
        "example": f"An example [{cite}][9].",  # 9 isn't this concept's evidence
        "why": "It explains deference.",
    }


def scripted():
    return FakeLLM(
        {
            "writer": [
                {
                    "topic": "Why people follow some people.",
                    "concepts": [
                        {"name": "Status", "evidence": [1]},
                        {"name": "Ghost", "evidence": [42]},  # no such evidence: skipped
                        {"name": "Power", "evidence": [2, 3]},
                    ],
                },
                concept("Status", 1),
                concept("Power", 2),
                {
                    "links": [
                        {"source": "Status", "target": "Power", "how": 'is "not" [the same]'},
                        {"source": "Status", "target": "Ghost", "how": "invents"},
                    ],
                    "confusions": [
                        {
                            "confusion": "Status is not power",
                            "because": "One is respect [1], one is control [2].",
                        }
                    ],
                    "glossary": [{"term": "Prestige", "definition": "Freely given respect."}],
                    "self_test": [
                        {"question": "How does prestige work?", "answer": "Without force [3][7]."}
                    ],
                },
            ]
        }
    )


def test_concepts_are_built_from_their_own_evidence_and_citations_are_checked():
    llm = scripted()
    sheet = write_cheatsheet(BRIEF, PLAN, EVIDENCE, llm)
    assert [c.name for c in sheet.concepts] == ["Status", "Power"]
    status, power = sheet.concepts
    assert status.example == "An example [1]."  # [9] removed
    assert status.evidence == [1]
    assert power.evidence == [2]
    assert sheet.invalid_citations == [7, 9]
    # Each concept's prompt holds only its own evidence.
    power_prompt = llm.calls[2].messages[-1]["content"]
    assert "[2] Power is control" in power_prompt and "[1] Status" not in power_prompt
    # Links to concepts that don't exist are dropped; answers keep only real citations.
    assert [(k.source, k.target) for k in sheet.links] == [("Status", "Power")]
    assert sheet.self_test[0].answer == "Without force [3]." and sheet.self_test[0].evidence == [3]
    assert sheet.confusions[0].evidence == [1, 2]
    assert sheet.cited() == [1, 2, 3]


def test_the_cheatsheet_renders_in_the_study_order():
    sheet = write_cheatsheet(BRIEF, PLAN, EVIDENCE, scripted())
    text = render_cheatsheet(BRIEF, sheet, EVIDENCE)
    order = [
        "In one sentence",
        "## Key concepts",
        "### 1. Status",
        "In plain words",
        "Think of it as",
        "Definition",
        "Example",
        "Why it matters",
        "## How they connect",
        "## Common confusions",
        "## Glossary",
        "## Self-test",
        "<details>",
        "## Sources",
    ]
    positions = [text.index(o) for o in order]
    assert positions == sorted(positions)
    # The concept map always parses: labels lose quotes and brackets.
    assert '    c1 -->|"is not the same"| c2' in text
    assert '- Status → is "not" [the same] → Power' in text
    # Questions first, answers hidden below them.
    assert "1. How does prestige work?\n" in text
    assert text.index("Without force [3].") > text.index("<details>")
    assert "[3] Joey Cheng (2013). Prestige study. https://doi.org/x. [rct]" in text


def test_a_cheatsheet_needs_at_least_one_concept_with_evidence():
    import pytest

    llm = FakeLLM({"writer": [{"topic": "t", "concepts": [{"name": "X", "evidence": [99]}]}]})
    with pytest.raises(ValueError, match="no concept had evidence"):
        write_cheatsheet(BRIEF, PLAN, EVIDENCE, llm)


def test_each_concept_hears_the_analogies_already_used_and_sources_are_grouped():
    llm = scripted()
    sheet = write_cheatsheet(
        BRIEF, PLAN, EVIDENCE + [ev(4, "Prestige is earned", kind="paper")], llm
    )
    assert "already use (pick a different one): (none yet)" in llm.calls[1].messages[-1]["content"]
    assert (
        "already use (pick a different one): Like a captain."
        in llm.calls[2].messages[-1]["content"]
    )

    sheet = sheet.model_copy(
        update={"concepts": [sheet.concepts[0].model_copy(update={"evidence": [3, 4]})]}
    )
    text = render_cheatsheet(BRIEF, sheet, EVIDENCE + [ev(4, "Prestige is earned", kind="paper")])
    assert "[3][4] Joey Cheng (2013). Prestige study. https://doi.org/x. [rct]" in text
