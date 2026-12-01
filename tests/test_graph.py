"""The graph with a real SQLite checkpointer and a fake LLM. Each `session()` opens a new
checkpointer and graph, as a new `sa` process would."""

import logging
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import pytest

from study_agent.brief import load_brief
from study_agent.config import Settings
from study_agent.graph import (
    EVIDENCE_FILE,
    LIBRARY_EVIDENCE_FILE,
    PLAN_FILE,
    REPORT_FILE,
    WEB_EVIDENCE_FILE,
    RunError,
    build_graph,
    checkpointer,
    draft_file,
    new_run_id,
    restart_run,
    resume_run,
    start_run,
)
from study_agent.llm import FakeLLM
from study_agent.rubric import RubricError
from study_agent.state import Plan

EXAMPLES = Path(__file__).parent.parent / "briefs" / "examples"
# Web research and the cheatsheet off: these tests are about the other stages (research and
# the cheatsheet have their own tests).
ONLY_REPORT = {"web": False, "outputs": ["report"]}
OS = load_brief(EXAMPLES / "operating-systems.md").model_copy(update=ONLY_REPORT)
CREATINE = load_brief(EXAMPLES / "creatine.md").model_copy(update=ONLY_REPORT)

GENERATED = {
    "criteria": [
        {"name": "Mechanism", "description": "Phosphocreatine and ATP", "weight": 40},
        {"name": "Evidence on strength", "description": "What trials show", "weight": 35},
        {"name": "Dosing and safety", "description": "Loading, maintenance, risks", "weight": 25},
    ]
}


def plan_for(*criteria: str) -> dict:
    return {
        "requirements": [],
        "sections": [
            {
                "id": "all",
                "title": "All",
                "purpose": "p",
                "criteria": list(criteria),
                "questions": ["What is creatine?"],
            }
        ],
    }


class FakeLibrary:
    """Stands in for not-trust-me-bro. Finds nothing unless given passages."""

    def __init__(self, passages=None):
        self.passages = passages or {}
        self.questions = []

    def sources(self):
        return ["handbook.pdf"]

    def retrieve(self, question, sources):
        self.questions.append(question)
        return self.passages.get(question, [])


def distinct_claims(texts):
    """A fake embedding where no two claims are duplicates."""
    return [[1.0 if i == n else 0.0 for i in range(len(texts))] for n in range(len(texts))]


@contextmanager
def session(runs: Path, llm: FakeLLM, approve: bool = False, library=None, toolbox=None):
    with checkpointer(runs) as checkpoints:
        settings = Settings(_env_file=None, runs_dir=runs, outputs_dir=runs / "outputs")
        yield build_graph(
            llm,
            settings,
            checkpoints,
            library or FakeLibrary(),
            distinct_claims,
            approve=approve,
            toolbox=toolbox,
        )


def test_brief_with_a_rubric_runs_to_the_end_without_pausing(tmp_path: Path):
    ids = [c.id for c in OS.rubric]
    with session(tmp_path, FakeLLM({"planner": [plan_for(*ids)]})) as graph:
        result = start_run(graph, OS, "r1")
    assert result.paused_at is None
    assert result.state["rubric"] == OS.rubric
    saved = Plan.model_validate_json((tmp_path / "r1" / PLAN_FILE).read_text())
    assert saved == result.state["plan"]


def test_generated_rubric_pauses_then_my_edits_are_used_after_resuming(tmp_path: Path):
    with session(tmp_path, FakeLLM({"planner": [GENERATED]})) as graph:
        paused = start_run(graph, CREATINE, "r1")
    assert paused.paused_at == "approve_rubric"
    assert paused.rubric_path == tmp_path / "r1" / "rubric.md"
    assert "plan" not in paused.state

    # I drop "Dosing and safety" and rename a criterion, in my editor.
    paused.rubric_path.write_text(
        "## Mechanism (50%)\nPhosphocreatine and ATP.\n## Evidence on cognition (50%)\nTrials.\n"
    )

    planner = FakeLLM({"planner": [plan_for("mechanism", "evidence-on-cognition")]})
    with session(tmp_path, planner) as graph:  # a new process
        done = resume_run(graph, "r1")
    assert done.paused_at is None
    assert [c.id for c in done.state["rubric"]] == ["mechanism", "evidence-on-cognition"]
    prompt = planner.calls[0].messages[-1]["content"]
    assert "evidence-on-cognition" in prompt and "dosing" not in prompt


def test_resuming_doesnt_overwrite_my_edits(tmp_path: Path):
    with session(tmp_path, FakeLLM({"planner": [GENERATED]})) as graph:
        paused = start_run(graph, CREATINE, "r1")
    paused.rubric_path.write_text("## Only mine\n")
    with session(tmp_path, FakeLLM({"planner": [plan_for("only-mine")]})) as graph:
        resume_run(graph, "r1")
    assert paused.rubric_path.read_text() == "## Only mine\n"


def test_an_invalid_edit_keeps_the_run_paused_until_it_is_fixed(tmp_path: Path):
    with session(tmp_path, FakeLLM({"planner": [GENERATED]})) as graph:
        paused = start_run(graph, CREATINE, "r1")
    paused.rubric_path.write_text("## A (70%)\n## B (70%)\n")
    with session(tmp_path, FakeLLM({})) as graph, pytest.raises(RubricError, match="140%"):
        resume_run(graph, "r1")

    paused.rubric_path.write_text("## A (30%)\n## B (70%)\n")
    with session(tmp_path, FakeLLM({"planner": [plan_for("a", "b")]})) as graph:
        assert resume_run(graph, "r1").paused_at is None


def test_yes_accepts_a_generated_rubric_without_pausing(tmp_path: Path):
    llm = FakeLLM(
        {"planner": [GENERATED, plan_for("mechanism", "evidence-on-strength", "dosing-and-safety")]}
    )
    with session(tmp_path, llm, approve=True) as graph:
        result = start_run(graph, CREATINE, "r1")
    assert result.paused_at is None
    assert not (tmp_path / "r1" / "rubric.md").exists()


def test_resume_errors(tmp_path: Path):
    ids = [c.id for c in OS.rubric]
    with session(tmp_path, FakeLLM({"planner": [plan_for(*ids)]})) as graph:
        start_run(graph, OS, "done")
        with pytest.raises(RunError, match="no run named 'nope'"):
            resume_run(graph, "nope")
        with pytest.raises(RunError, match="already finished"):
            resume_run(graph, "done")


def test_every_state_model_is_registered_for_checkpoints(tmp_path: Path, caplog):
    # Unregistered types will be refused by a future LangGraph version.
    with caplog.at_level(logging.WARNING):
        with session(tmp_path, FakeLLM({"planner": [GENERATED]})) as graph:
            start_run(graph, CREATINE, "r1")
        with session(
            tmp_path,
            FakeLLM(
                {"planner": [plan_for("mechanism", "evidence-on-strength", "dosing-and-safety")]}
            ),
        ) as graph:
            resume_run(graph, "r1")
    assert "unregistered type" not in caplog.text


def test_run_ids_sort_by_time_and_name_the_topic():
    assert new_run_id(CREATINE, datetime(2026, 11, 30, 9, 5, 7)) == (
        "2026-11-30-090507-creatine-supplementation"
    )


def test_library_evidence_is_gathered_after_planning_and_saved(tmp_path: Path):
    from not_trust_me_bro.retrieval import RetrievedChunk

    chunk = RetrievedChunk(
        text="The dispatcher gives control of the CPU to the selected process.",
        source="osc.pdf",
        page_start=7,
        page_end=7,
        section="",
        chunk_index=1,
        score=1.0,
    )
    library = FakeLibrary({"What is creatine?": [chunk]})
    extraction = {
        "claims": [
            {
                "passage": 1,
                "claim": "The dispatcher hands over the CPU",
                "quote": "The dispatcher gives control of the CPU",
            }
        ]
    }
    ids = [c.id for c in OS.rubric]
    llm = FakeLLM(
        {
            "planner": [plan_for(*ids)],
            "cheap": [extraction],
            "writer": [{"text": "The dispatcher hands the CPU to the chosen process [1]."}],
            "evaluator": [
                {"scores": [{"criterion": i, "score": 9, "justification": "j"} for i in ids]},
                {"citations": [{"sentence": "s", "cited": [1], "verdict": "supported"}]},
            ],
        }
    )
    with session(tmp_path, llm, library=library) as graph:
        result = start_run(graph, OS, "r1")
    (item,) = result.state["library_evidence"]
    assert item.source.citation() == "osc.pdf, p. 7" and item.sections == ["all"]
    assert result.state["library_report"].claims == 1
    assert (tmp_path / "r1" / LIBRARY_EVIDENCE_FILE).exists()
    (merged,) = result.state["evidence"]
    assert merged.id == 1
    assert result.state["merge_report"].gaps == []
    assert (tmp_path / "r1" / EVIDENCE_FILE).exists()
    (section,) = result.state["draft"].sections
    assert section.cited == [1]
    assert "[1] osc.pdf, p. 7." in (tmp_path / "r1" / draft_file(1)).read_text()
    (evaluation,) = result.state["evaluations"]  # 90/100, no citation problems: done
    assert evaluation.total(OS.rubric) == 90
    assert "reached the target" in result.state["stop_reason"]
    assert (tmp_path / "outputs" / OS.slug / REPORT_FILE).exists()


def test_a_brief_without_library_never_touches_it(tmp_path: Path):
    library = FakeLibrary()
    llm = FakeLLM(
        {"planner": [GENERATED, plan_for("mechanism", "evidence-on-strength", "dosing-and-safety")]}
    )
    with session(tmp_path, llm, approve=True, library=library) as graph:
        result = start_run(graph, CREATINE, "r1")
    assert library.questions == []
    assert result.state["library_evidence"] == []
    assert result.state["merge_report"].gaps == ["all"]  # no evidence yet: web comes later


def creatine_chunk():
    from not_trust_me_bro.retrieval import RetrievedChunk

    return RetrievedChunk(
        text="Creatine raises phosphocreatine.",
        source="c.pdf",
        page_start=2,
        page_end=2,
        section="",
        chunk_index=1,
        score=1.0,
    )


EXTRACTION = {
    "claims": [{"passage": 1, "claim": "Raises PCr", "quote": "Creatine raises phosphocreatine."}]
}


def passing_evaluation():
    ids = [c.id for c in OS.rubric]
    return [
        {"scores": [{"criterion": i, "score": 9, "justification": "j"} for i in ids]},
        {"citations": [{"sentence": "s", "cited": [1], "verdict": "supported"}]},
    ]


def finished_run(runs: Path) -> None:
    """A run named "source" that went through every stage once."""
    llm = FakeLLM(
        {
            "planner": [plan_for(*[c.id for c in OS.rubric])],
            "cheap": [EXTRACTION],
            "writer": [{"text": "Local draft [1]."}],
            "evaluator": passing_evaluation(),
        }
    )
    library = FakeLibrary({"What is creatine?": [creatine_chunk()]})
    with session(runs, llm, library=library) as graph:
        start_run(graph, OS, "source")


def test_a_rerun_from_the_writer_reuses_the_evidence_and_keeps_the_source(tmp_path: Path):
    finished_run(tmp_path)
    library = FakeLibrary()
    # Only the writer and the evaluator are called: no planner, no extraction.
    llm = FakeLLM({"writer": [{"text": "Paid draft [1]."}], "evaluator": passing_evaluation()})
    with session(tmp_path, llm, library=library) as graph:
        result = restart_run(graph, "source", "writer", tmp_path, run_id="again")
        source = graph.get_state({"configurable": {"thread_id": "source"}}).values

    assert library.questions == []
    assert {c.role for c in llm.calls} == {"writer", "evaluator"}
    assert result.run_id == "again" and result.paused_at is None
    assert result.state["run_id"] == "again"
    assert result.state["evidence"] == source["evidence"]
    assert result.state["draft"].sections[0].text == "Paid draft [1]."
    assert source["draft"].sections[0].text == "Local draft [1]."  # untouched
    # The earlier stages' files are copied, so the new folder tells the whole story.
    folder = tmp_path / "again"
    assert {p.name for p in folder.iterdir()} >= {
        PLAN_FILE,
        LIBRARY_EVIDENCE_FILE,
        EVIDENCE_FILE,
        draft_file(1),
        "evaluations.json",
    }
    assert "Paid draft" in (folder / draft_file(1)).read_text()


def test_a_rerun_from_evaluate_starts_at_the_first_draft(tmp_path: Path):
    finished_run(tmp_path)
    llm = FakeLLM({"evaluator": passing_evaluation()})
    with session(tmp_path, llm) as graph:
        result = restart_run(graph, "source", "evaluate", tmp_path, run_id="again")
    assert len(result.state["evaluations"]) == 1
    assert (tmp_path / "again" / draft_file(1)).exists()  # copied, not rewritten


def test_rerun_errors(tmp_path: Path):
    with session(tmp_path, FakeLLM({"planner": [GENERATED]})) as graph:
        start_run(graph, CREATINE, "paused")  # waits for rubric approval
        with pytest.raises(RunError, match="choose one of: plan, library_rag"):
            restart_run(graph, "paused", "rubric", tmp_path)
        with pytest.raises(RunError, match="no run named 'nope'"):
            restart_run(graph, "nope", "merge", tmp_path)
        with pytest.raises(RunError, match="never reached 'merge'"):
            restart_run(graph, "paused", "merge", tmp_path)


def test_the_evaluator_loop_revises_then_stops(tmp_path: Path):
    from not_trust_me_bro.retrieval import RetrievedChunk

    chunk = RetrievedChunk(
        text="Creatine raises phosphocreatine.",
        source="c.pdf",
        page_start=2,
        page_end=2,
        section="",
        chunk_index=1,
        score=1.0,
    )
    extraction = {
        "claims": [
            {"passage": 1, "claim": "Raises PCr", "quote": "Creatine raises phosphocreatine."}
        ]
    }
    ids = [c.id for c in OS.rubric]

    def scores(n):
        return {
            "scores": [{"criterion": i, "score": n, "justification": "j"} for i in ids],
            "fixes": [{"section": "all", "fix": "Explain the mechanism"}],
        }

    llm = FakeLLM(
        {
            "planner": [plan_for(*ids)],
            "cheap": [extraction],
            "writer": [{"text": "It works [1]."}, {"text": "It raises phosphocreatine [1]."}],
            "evaluator": [
                scores(5),
                {
                    "citations": [
                        {
                            "sentence": "It works",
                            "cited": [1],
                            "verdict": "unsupported",
                            "explanation": "vague",
                        }
                    ]
                },
                scores(9),
                {"citations": [{"sentence": "s", "cited": [1], "verdict": "supported"}]},
            ],
        }
    )
    library = FakeLibrary({"What is creatine?": [chunk]})
    with session(tmp_path, llm, library=library) as graph:
        result = start_run(graph, OS, "r1")
    first, second = result.state["evaluations"]
    assert (first.total(OS.rubric), first.unsupported) == (50, 1)
    assert second.total(OS.rubric) == 90
    assert "reached the target" in result.state["stop_reason"]
    assert (tmp_path / "r1" / draft_file(2)).exists()
    report = (tmp_path / "outputs" / OS.slug / REPORT_FILE).read_text()
    assert "It raises phosphocreatine [1]." in report  # the revised text is the final one


def test_web_evidence_is_researched_saved_and_cited(tmp_path: Path):
    from study_agent.stages.research import Toolbox
    from study_agent.state import Source
    from study_agent.tools import Hit, Page

    paper = Hit(
        source=Source(
            kind="paper",
            title="Creatine trial",
            authors=["Ana Silva"],
            year=2024,
            url="https://doi.org/1",
        ),
        snippet="Creatine improved strength by 8% in 12 weeks.",
        read_url="https://doi.org/1",
        full_text=False,
        evidence_level="rct",
    )
    toolbox = Toolbox(
        search={"paper_search": lambda q: [paper]},
        wikipedia=lambda q: Page(source=paper.source, text=""),
        fetch=lambda url: Page(source=paper.source, text=""),
    )
    brief = CREATINE.model_copy(update={"web": True})
    ids = ["mechanism", "evidence-on-strength", "dosing-and-safety"]
    llm = FakeLLM(
        {
            "planner": [GENERATED, plan_for(*ids)],
            "researcher": [
                {"action": "paper_search", "query": "creatine strength"},
                {"action": "read", "hit": 1},
                {"action": "done"},
            ],
            "cheap": [
                {
                    "claims": [
                        {"passage": 1, "claim": "Strength +8%", "quote": "improved strength by 8%"}
                    ]
                }
            ],
            "writer": [{"text": "Creatine raised strength by 8% [1]."}],
            "evaluator": [
                {"scores": [{"criterion": i, "score": 9, "justification": "j"} for i in ids]},
                {"citations": [{"sentence": "s", "cited": [1], "verdict": "supported"}]},
            ],
        }
    )
    with session(tmp_path, llm, approve=True, toolbox=toolbox) as graph:
        result = start_run(graph, brief, "r1")
    (item,) = result.state["web_evidence"]
    assert (item.source.title, item.evidence_level, item.confidence) == (
        "Creatine trial",
        "rct",
        "high",
    )
    assert result.state["research_report"].reads == 1
    assert (tmp_path / "r1" / WEB_EVIDENCE_FILE).exists()
    assert result.state["evidence"][0].source.title == "Creatine trial"
    assert result.state["merge_report"].gaps == []
    report = (tmp_path / "outputs" / brief.slug / REPORT_FILE).read_text()
    assert '[1] Ana Silva (2024). Creatine trial. https://doi.org/1. [rct] "improved' in report


def test_a_rerun_from_merge_or_research_works_on_the_parallel_graph(tmp_path: Path):
    finished_run(tmp_path)
    llm = FakeLLM({"writer": [{"text": "Again [1]."}], "evaluator": passing_evaluation()})
    with session(tmp_path, llm) as graph:
        result = restart_run(graph, "source", "merge", tmp_path, run_id="from-merge")
    assert result.paused_at is None and len(result.state["evidence"]) == 1

    # From research: both evidence branches run again (the brief has no web, so only the
    # library does), and the plan is reused.
    llm = FakeLLM(
        {
            "cheap": [EXTRACTION],
            "writer": [{"text": "Again [1]."}],
            "evaluator": passing_evaluation(),
        }
    )
    library = FakeLibrary({"What is creatine?": [creatine_chunk()]})
    with session(tmp_path, llm, library=library) as graph:
        result = restart_run(graph, "source", "research", tmp_path, run_id="from-research")
    assert library.questions == ["What is creatine?"]
    assert result.paused_at is None
    assert (tmp_path / "from-research" / PLAN_FILE).exists()


def test_library_and_web_evidence_are_gathered_in_parallel_and_merged(tmp_path: Path):
    from study_agent.stages.research import Toolbox
    from study_agent.state import Source
    from study_agent.tools import Hit, Page

    chunk = creatine_chunk()
    paper = Hit(
        source=Source(kind="paper", title="Creatine trial", url="https://doi.org/1"),
        snippet=chunk.text,  # the same text, so either extraction answer verifies
        read_url="https://doi.org/1",
        full_text=False,
    )
    toolbox = Toolbox(
        search={"paper_search": lambda q: [paper]},
        wikipedia=lambda q: Page(source=paper.source, text=""),
        fetch=lambda url: Page(source=paper.source, text=""),
    )
    brief = OS.model_copy(update={"web": True})
    ids = [c.id for c in OS.rubric]
    llm = FakeLLM(
        {
            "planner": [plan_for(*ids)],
            "researcher": [
                {"action": "paper_search", "query": "creatine"},
                {"action": "read", "hit": 1},
                {"action": "done"},
            ],
            "cheap": [EXTRACTION, EXTRACTION],  # one per branch, in whichever order they run
            "writer": [{"text": "Creatine raises phosphocreatine [1][2]."}],
            "evaluator": passing_evaluation(),
        }
    )
    library = FakeLibrary({"What is creatine?": [chunk]})
    with session(tmp_path, llm, library=library, toolbox=toolbox) as graph:
        result = start_run(graph, brief, "r1")
    kinds = sorted(e.source.kind for e in result.state["evidence"])
    assert kinds == ["library", "paper"]
    assert [e.id for e in result.state["evidence"]] == [1, 2]
    assert (tmp_path / "r1" / LIBRARY_EVIDENCE_FILE).exists()
    assert (tmp_path / "r1" / WEB_EVIDENCE_FILE).exists()


class ByType(FakeLLM):
    """The report and the cheatsheet run in parallel and share the writer and evaluator
    roles, so the order of their calls varies. This answers by the type a call asks for."""

    def __init__(self, responses, typed: dict[str, list]):
        super().__init__(responses)
        self.typed = typed

    def complete(self, role, messages, response_model):
        queue = self.typed.get(response_model.__name__)
        if queue is None:
            return super().complete(role, messages, response_model)
        return FakeLLM({role: [queue.pop(0)]}).complete(role, messages, response_model)


def test_the_cheatsheet_branch_runs_next_to_the_report(tmp_path: Path):
    from study_agent.graph import CHEATSHEET_FILE

    brief = OS.model_copy(update={"outputs": ["report", "cheatsheet"]})
    ids = [c.id for c in OS.rubric]
    concept = {
        "plain": "p",
        "analogy": "a",
        "definition": "It raises PCr [1].",
        "example": "e",
        "why": "w",
    }
    score, citation_check = passing_evaluation()
    llm = ByType(
        {"planner": [plan_for(*ids)], "cheap": [EXTRACTION]},
        typed={
            "SectionText": [{"text": "Creatine raises phosphocreatine [1]."}],
            "RubricScores": [score],
            "SectionCheck": [citation_check],
            "ConceptPlan": [{"topic": "t", "concepts": [{"name": "PCr", "evidence": [1]}]}],
            "ConceptText": [concept],
            "Extras": [{"self_test": [{"question": "q?", "answer": "PCr rises [1]."}]}],
            "ConceptCheck": [{"verdicts": []}],
            "SheetReview": [{}],
        },
    )
    library = FakeLibrary({"What is creatine?": [creatine_chunk()]})
    with session(tmp_path, llm, library=library) as graph:
        result = start_run(graph, brief, "r1")
    assert result.paused_at is None
    assert [c.name for c in result.state["cheatsheet"].concepts] == ["PCr"]
    sheet = (tmp_path / "outputs" / brief.slug / CHEATSHEET_FILE).read_text()
    assert "### 1. PCr" in sheet and "It raises PCr [1]." in sheet
    cards = (tmp_path / "outputs" / brief.slug / "anki.csv").read_text()
    assert cards.startswith("#separator:Comma") and "q?" in cards
    (check,) = result.state["cheatsheet_checks"]  # clean on the first check: no fix round
    assert check.fixes == []
    assert (tmp_path / "outputs" / brief.slug / REPORT_FILE).exists()


def test_no_cheatsheet_unless_the_brief_asks(tmp_path: Path):
    ids = [c.id for c in OS.rubric]
    with session(tmp_path, FakeLLM({"planner": [plan_for(*ids)]})) as graph:
        result = start_run(graph, OS, "r1")  # outputs: [report]
    assert "cheatsheet" not in result.state
