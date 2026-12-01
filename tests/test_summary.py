from study_agent.llm import Call, Usage
from study_agent.state import (
    Brief,
    Criterion,
    CriterionScore,
    Draft,
    DraftSection,
    Evaluation,
    Fix,
    LibraryReport,
    MergeReport,
)
from study_agent.summary import render_summary

RUBRIC = [
    Criterion(id="accuracy", name="Accuracy", description="d", weight=0.6),
    Criterion(id="depth", name="Depth", description="d", weight=0.4),
]


def evaluation(accuracy, depth, unsupported=0):
    return Evaluation(
        scores=[
            CriterionScore(criterion="accuracy", score=accuracy, justification="j"),
            CriterionScore(criterion="depth", score=depth, justification="j"),
        ],
        fixes=[Fix(section="a", fix="f")],
        citations_checked=10,
        unsupported=unsupported,
    )


def finished_state():
    return {
        "run_id": "r1",
        "brief": Brief(topic="Status", goal="Understand deference"),
        "rubric": RUBRIC,
        "library_report": LibraryReport(questions=8, passages=30, claims=40, unverified_quotes=6),
        "merge_report": MergeReport(
            before=40,
            after=33,
            gaps=["b"],
            sources={"a": {"paper.pdf": 9, "book.pdf": 2}},
            one_sided=["a"],
            conflicts=2,
            stronger_kept=3,
        ),
        "draft": Draft(
            sections=[
                DraftSection(id="a", title="Mechanisms", text="one two three [1]", cited=[1]),
                DraftSection(id="b", title="History", text="", gap=True),
            ]
        ),
        "evaluations": [evaluation(7, 8, unsupported=3), evaluation(9, 8)],
        "stop_reason": "reached the target",
    }


def test_the_summary_covers_every_stage():
    usage = Usage(
        [
            Call("writer", "anthropic/claude-sonnet-5-5", 1000, 500, 0.02, 12.0),
            Call("evaluator", "ollama_chat/qwen3:14b", 2000, 100, None, 30.0),
        ]
    )
    text = render_summary(finished_state(), usage, origin="Restarted from run r0.")
    assert text.startswith("# Run r1\n")
    assert "Restarted from run r0." in text
    assert "40 claims from 30 passages for 8 questions" in text
    assert "6 quotes didn't match" in text
    assert "Merged: 33 claims (7 duplicates)" in text
    assert "3 duplicates came from another source" in text
    assert "2 conflicts between sources" in text
    assert "| Mechanisms | 4 | 1 | paper.pdf 9, book.pdf 2 | one-sided |" in text
    assert "| History | | | | gap: no evidence |" in text
    assert "| 1 | 74 | 10 | 3 | 0 | 1 |" in text
    assert "| 2 | 86 | 10 | 0 | 0 | 1 |" in text
    assert "Stopped: reached the target." in text
    assert "- Accuracy: 9/10" in text
    assert "| writer | anthropic/claude-sonnet-5-5 | 1 | 1,500 | 12s | $0.0200 |" in text
    assert "| evaluator | ollama_chat/qwen3:14b | 1 | 2,100 | 30s | unpriced |" in text
    assert "Total: 2 calls, 42s of model time, $0.0200 + unpriced calls." in text


def test_a_run_that_stopped_early_only_shows_what_it_did():
    state = {k: v for k, v in finished_state().items() if k in ("run_id", "brief", "rubric")}
    text = render_summary(state, Usage())
    assert "## Evidence" not in text and "## Sections" not in text and "## Model" not in text


def test_the_summary_reports_the_cheatsheet():
    from study_agent.state import Cheatsheet, Concept, Question

    state = finished_state()
    state["cheatsheet"] = Cheatsheet(
        topic="t",
        concepts=[
            Concept(
                name="A", plain="p", analogy="a", definition="d", example="e", why="w", evidence=[1]
            ),
            Concept(name="B", plain="p", analogy="a", definition="d", example="e", why="w"),
        ],
        self_test=[Question(question="q", answer="a", evidence=[2])],
        invalid_citations=[9],
    )
    text = render_summary(state, Usage())
    assert (
        "- 2 concepts, 0 links, 0 confusions, 0 glossary terms, 1 self-test questions; cites 2"
        in text
    )
    assert "Concepts without a citation: B." in text
    assert "evidence it wasn't given: [9]" in text

    from study_agent.state import SheetCheck, SheetFix

    state["cheatsheet_checks"] = [
        SheetCheck(
            unsupported=2,
            jargon=3,
            recall_questions=4,
            uncovered=["x"],
            words=900,
            fixes=[SheetFix(target="extras", fix="f")] * 9,
        ),
        SheetCheck(
            jargon=1, words=850, fixes=[SheetFix(target="extras", fix="Add to the glossary: ATP.")]
        ),
    ]
    text = render_summary(state, Usage())
    assert "| 1 | 2 | 3 | 4 | 1 | 900 | 9 |" in text
    assert "| 2 | 0 | 1 | 0 | 0 | 850 | 1 |" in text
    assert "Still open after the last round:\n\n- Add to the glossary: ATP." in text
