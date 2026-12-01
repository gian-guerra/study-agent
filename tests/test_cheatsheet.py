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


# --- Check and fix ----------------------------------------------------------------------------

from study_agent.stages.cheatsheet import check_cheatsheet, revise_cheatsheet  # noqa: E402
from study_agent.state import Cheatsheet, Concept, Question, Term  # noqa: E402

TWO_SECTIONS = Plan(
    requirements=[],
    sections=[
        {
            "id": "why",
            "title": "Why we defer",
            "purpose": "p",
            "criteria": ["c"],
            "questions": ["q?"],
        },
        {
            "id": "power",
            "title": "Status and power",
            "purpose": "p",
            "criteria": ["c"],
            "questions": ["q?"],
        },
    ],
)
POWER_EVIDENCE = EVIDENCE + [
    Evidence(
        id=4,
        claim="Power can be taken by force",
        source=Source(kind="library", title="b.pdf", page=1),
        sections=["power"],
    )
]


def make(name, plain="Plain words.", definition="It is so [1].", given=(1,)):
    return Concept(
        name=name,
        plain=plain,
        analogy=f"Like {name}.",
        definition=definition,
        example="e [1].",
        why="w.",
        evidence=[1],
        given=list(given),
    )


def sheet(*concepts, glossary=(), questions=()):
    return Cheatsheet(
        topic="t",
        concepts=list(concepts),
        glossary=[Term(term=t, definition="d") for t in glossary],
        self_test=[Question(question=q, answer="a [1].", evidence=[1]) for q in questions],
    )


def clean_review(n_concepts: int, review=None):
    return {"evaluator": [{"verdicts": []}] * n_concepts + [review or {}]}


def test_code_catches_jargon_order_length_and_coverage():
    draft = sheet(
        make("Status", plain="Status is a kind of prestige."),  # glossary term in plain words
        make("Prestige", definition="Prestige is earned [1]."),
        glossary=["prestige"],
    )
    draft.concepts[0].definition = "Status rests on Prestige [1]."  # before it's explained
    check = check_cheatsheet(
        BRIEF, TWO_SECTIONS, draft, POWER_EVIDENCE, FakeLLM(clean_review(2)), max_words=20
    )
    fixes = [(f.target, f.fix) for f in check.fixes]
    assert (
        "concept:Status",
        "'In plain words' uses 'prestige': say it in everyday words, without technical terms.",
    ) in fixes
    assert any(
        t == "concept:Status" and "uses 'Prestige' before that is explained (concept 2)" in f
        for t, f in fixes
    )
    assert any(
        "over its two-page limit of 20. This concept is" in f and "at most 6," in f
        for _, f in fixes
    )
    assert ("section:power", "No concept covers 'Status and power'.") in fixes
    assert check.jargon == 2 and check.uncovered == ["power"] and check.words > 20


def test_the_evaluator_catches_a_wrong_definition_undefined_terms_and_recall_questions():
    draft = sheet(
        make("Status"),
        glossary=["Status"],
        questions=["What is status?", "Why do groups defer to the competent?"],
    )
    llm = FakeLLM(
        {
            "evaluator": [
                {
                    "verdicts": [
                        {
                            "field": "definition",
                            "verdict": "wrong",
                            "explanation": "The evidence says status is respect, not control.",
                        },
                        {"field": "example", "verdict": "supported"},
                    ]
                },
                {"undefined_terms": ["dominance", "status"], "recall_questions": [1, 7]},
            ]
        }
    )
    check = check_cheatsheet(BRIEF, PLAN, draft, EVIDENCE, llm)
    assert check.unsupported == 1 and check.recall_questions == 1 and check.jargon == 1
    fixes = {f.fix: f.target for f in check.fixes}
    assert (
        fixes[
            "'definition' is wrong: The evidence says status is respect, not control. "
            "Correct it to what the evidence says, with its citation."
        ]
        == "concept:Status"
    )
    assert fixes["Add to the glossary: dominance."] == "extras"  # "status" is already a concept
    assert any(f.startswith("Self-test questions 1 only test recall") for f in fixes)
    # The checker sees each concept's evidence, with a different prompt from the writer's.
    assert "[1] Status is respect and admiration" in llm.calls[0].messages[-1]["content"]
    assert "Be strict" in llm.calls[0].messages[0]["content"]


def test_a_wrong_definition_is_caught_then_fixed():
    """The issue's done-when: a deliberately wrong definition goes through the loop."""
    draft = sheet(
        make("Status", definition="Status is control over resources [1]."),
        make("Power", definition="Power is control over resources [2].", given=(2,)),
    )
    wrong = {
        "verdicts": [
            {
                "field": "definition",
                "verdict": "wrong",
                "explanation": "[1] says status is respect and admiration.",
            }
        ]
    }
    check = check_cheatsheet(
        BRIEF, PLAN, draft, EVIDENCE, FakeLLM({"evaluator": [wrong, {"verdicts": []}, {}]})
    )
    assert [f.target for f in check.fixes] == ["concept:Status"]

    fixed = {
        "plain": "p",
        "analogy": "a",
        "definition": "Status is respect and admiration [1].",
        "example": "e [1].",
        "why": "w",
    }
    llm = FakeLLM({"writer": [fixed, {"self_test": []}]})
    revised = revise_cheatsheet(BRIEF, PLAN, draft, EVIDENCE, check, llm)
    assert revised.concepts[0].definition == "Status is respect and admiration [1]."
    assert revised.concepts[1] == draft.concepts[1]  # untouched: no fix named it
    prompt = llm.calls[0].messages[-1]["content"]
    assert "Revise this existing version" in prompt
    assert "[1] says status is respect and admiration." in prompt
    assert "Status is control over resources" in prompt  # the version being revised

    again = check_cheatsheet(BRIEF, PLAN, revised, EVIDENCE, FakeLLM(clean_review(2)))
    assert again.fixes == []


def test_an_uncovered_section_gets_a_concept_and_extras_get_their_fixes():
    draft = sheet(make("Status"))
    from study_agent.state import SheetCheck, SheetFix

    check = SheetCheck(
        fixes=[
            SheetFix(target="section:power", fix="No concept covers 'Status and power'."),
            SheetFix(target="extras", fix="Add to the glossary: dominance."),
        ]
    )
    llm = FakeLLM(
        {
            "writer": [
                {
                    "topic": "t",
                    "concepts": [
                        {"name": "Status", "evidence": [1]},  # exists
                        {"name": "Force", "evidence": [4]},
                    ],
                },
                {
                    "plain": "p",
                    "analogy": "a",
                    "definition": "Power can be taken [4].",
                    "example": "e",
                    "why": "w",
                },
                {"glossary": [{"term": "dominance", "definition": "d"}]},
            ]
        }
    )
    revised = revise_cheatsheet(BRIEF, TWO_SECTIONS, draft, POWER_EVIDENCE, check, llm)
    assert [c.name for c in revised.concepts] == ["Status", "Force"]
    # The pick only sees that section's evidence.
    assert "[4] Power can be taken" in llm.calls[0].messages[-1]["content"]
    assert "[1] Status" not in llm.calls[0].messages[-1]["content"]
    assert [t.term for t in revised.glossary] == ["dominance"]
    assert "Add to the glossary: dominance." in llm.calls[2].messages[-1]["content"]
