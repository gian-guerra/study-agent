"""The pipeline as a LangGraph graph, with a checkpoint after every node.

Checkpoints live in SQLite (`runs/checkpoints.sqlite`), one thread per run, so a run can
stop and resume in another process, hours later. That is what the rubric approval pause
needs: the run stops after writing a generated rubric, I edit `runs/<run-id>/rubric.md`,
and `sa resume <run-id>` plans from my version.

    brief -> rubric -> approve_rubric (pauses if generated) -> plan -> library_rag -> merge
          -> writer -> END

The evaluator loop is added here next (PER-33).
"""

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command, interrupt
from pydantic import BaseModel

from study_agent import state as state_module
from study_agent.llm import LLM
from study_agent.rubric import load_rubric, render_rubric
from study_agent.stages.library_rag import Library, gather_library_evidence, library_sources
from study_agent.stages.merge import Embed, merge_evidence
from study_agent.stages.planner import make_plan, rubric_for
from study_agent.stages.writer import render_report, write_draft
from study_agent.state import Brief, Evidence, LibraryReport, State

RUBRIC_FILE = "rubric.md"
PLAN_FILE = "plan.json"
LIBRARY_EVIDENCE_FILE = "library-evidence.json"
EVIDENCE_FILE = "evidence.json"  # merged and numbered: what the writer cites
DRAFT_FILE = "draft.md"
REPORT_FILE = "report.md"  # in outputs/<topic>/


# --- Checkpoints -----------------------------------------------------------------------------


def _state_models() -> list[tuple[str, str]]:
    """Every Pydantic model in state.py. LangGraph only restores types it is told about."""
    return [
        (obj.__module__, obj.__name__)
        for obj in vars(state_module).values()
        if isinstance(obj, type)
        and issubclass(obj, BaseModel)
        and obj.__module__ == state_module.__name__
    ]


@contextmanager
def checkpointer(runs_dir: Path) -> Iterator[SqliteSaver]:
    runs_dir.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(runs_dir / "checkpoints.sqlite", check_same_thread=False)
    try:
        serde = JsonPlusSerializer(allowed_msgpack_modules=_state_models())
        yield SqliteSaver(conn, serde=serde)
    finally:
        conn.close()


# --- Graph -----------------------------------------------------------------------------------


def build_graph(
    llm: LLM,
    runs_dir: Path,
    checkpoints: SqliteSaver,
    library: Library | None = None,
    embed: Embed | None = None,
    approve: bool = False,
    dedupe_threshold: float = 0.90,
    outputs_dir: Path | None = None,
) -> CompiledStateGraph:
    """`approve=True` accepts a generated rubric without pausing (`sa run --yes`).
    `library` is only needed for briefs that search it; `embed`, when there is evidence
    to deduplicate."""

    def save(state: State, name: str, content: str) -> None:
        path = runs_dir / state["run_id"] / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)

    def rubric(state: State) -> State:
        criteria, generated = rubric_for(state["brief"], llm)
        return {"rubric": criteria, "rubric_generated": generated}

    def approve_rubric(state: State) -> State:
        if not state["rubric_generated"] or approve:
            return {}
        path = runs_dir / state["run_id"] / RUBRIC_FILE
        # On resume LangGraph runs this node again from the top. Writing the file only when
        # it's missing keeps my edits instead of overwriting them with the generated rubric.
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(render_rubric(state["rubric"], title=state["brief"].topic))
        interrupt({"rubric_path": str(path)})
        # Resumed: read my version. A RubricError leaves the run paused, so I can fix the file
        # and resume again.
        return {"rubric": load_rubric(path)}

    def plan(state: State) -> State:
        result = make_plan(state["brief"], state["rubric"], llm)
        save(state, PLAN_FILE, result.model_dump_json(indent=2))
        return {"plan": result}

    def library_rag(state: State) -> State:
        brief = state["brief"]
        if brief.library == []:
            return {"library_evidence": [], "library_report": LibraryReport()}
        if library is None:
            raise RuntimeError("this brief searches the library, but no library was given")
        sources = library_sources(brief, library.sources)
        evidence, report = gather_library_evidence(
            brief, state["plan"], llm, library.retrieve, sources
        )
        save(state, LIBRARY_EVIDENCE_FILE, _dump(evidence))
        return {"library_evidence": evidence, "library_report": report}

    def merge(state: State) -> State:
        evidence = state["library_evidence"]
        if evidence and embed is None:
            raise RuntimeError("there is evidence to merge, but no embedding function")
        merged, report = merge_evidence(
            evidence, state["plan"], embed or (lambda texts: []), dedupe_threshold
        )
        save(state, EVIDENCE_FILE, _dump(merged))
        return {"evidence": merged, "merge_report": report}

    def writer(state: State) -> State:
        brief, evidence = state["brief"], state["evidence"]
        draft = write_draft(brief, state["plan"], state["rubric"], evidence, llm)
        report = render_report(brief, draft, evidence)
        save(state, DRAFT_FILE, report)
        if outputs_dir is not None:
            path = outputs_dir / brief.slug / REPORT_FILE
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(report)
        return {"draft": draft}

    graph = StateGraph(State)
    graph.add_node("rubric", rubric)
    graph.add_node("approve_rubric", approve_rubric)
    graph.add_node("plan", plan)
    graph.add_node("library_rag", library_rag)
    graph.add_node("merge", merge)
    graph.add_node("writer", writer)
    graph.add_edge(START, "rubric")
    graph.add_edge("rubric", "approve_rubric")
    graph.add_edge("approve_rubric", "plan")
    graph.add_edge("plan", "library_rag")
    graph.add_edge("library_rag", "merge")
    graph.add_edge("merge", "writer")
    graph.add_edge("writer", END)
    return graph.compile(checkpointer=checkpoints)


def _dump(evidence: list[Evidence]) -> str:
    return "[\n" + ",\n".join(e.model_dump_json() for e in evidence) + "\n]\n"


# --- Runs ------------------------------------------------------------------------------------


class RunError(RuntimeError):
    pass


@dataclass(frozen=True)
class RunResult:
    run_id: str
    state: State
    paused_at: str | None  # the node waiting for me, or None when the run finished
    rubric_path: Path | None = None  # set when paused for rubric approval


def new_run_id(brief: Brief, now: datetime | None = None) -> str:
    return f"{(now or datetime.now()):%Y-%m-%d-%H%M%S}-{brief.slug}"


def _config(run_id: str) -> dict:
    return {"configurable": {"thread_id": run_id}}


def _result(graph: CompiledStateGraph, run_id: str) -> RunResult:
    snapshot = graph.get_state(_config(run_id))
    if not snapshot.next:
        return RunResult(run_id, snapshot.values, None)
    payload = snapshot.interrupts[0].value if snapshot.interrupts else {}
    path = payload.get("rubric_path")
    return RunResult(run_id, snapshot.values, snapshot.next[0], Path(path) if path else None)


def start_run(graph: CompiledStateGraph, brief: Brief, run_id: str) -> RunResult:
    graph.invoke({"brief": brief, "run_id": run_id}, _config(run_id))
    return _result(graph, run_id)


def resume_run(graph: CompiledStateGraph, run_id: str) -> RunResult:
    snapshot = graph.get_state(_config(run_id))
    if not snapshot.values:
        raise RunError(f"no run named {run_id!r}")
    if not snapshot.next:
        raise RunError(f"run {run_id!r} has already finished")
    graph.invoke(Command(resume=True), _config(run_id))
    return _result(graph, run_id)
