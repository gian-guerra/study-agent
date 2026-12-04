"""The pipeline as a LangGraph graph, with a checkpoint after every node.

Checkpoints live in SQLite (`runs/checkpoints.sqlite`), one thread per run, so a run can
stop and resume in another process, hours later. That is what the rubric approval pause
needs: the run stops after writing a generated rubric, I edit `runs/<run-id>/rubric.md`,
and `sa resume <run-id>` plans from my version.

The checkpoints also let a run start again from a later stage (`sa rerun <run-id> --from
merge`): a new run copies the state the old one had just before that stage, so debugging the
writer doesn't repeat the retrieval, and the writer can switch models without searching again.

    brief -> rubric -> approve_rubric (pauses if generated) -> plan -> library_rag ┐
                                                                    -> research    ┴-> merge
    merge -> writer -> evaluate -> (revise -> evaluate)* -> finalize -> END   (report branch)
    merge -> cheatsheet -> END                                                (study branch)
"""

import shutil
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from uuid import UUID, uuid4

from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command, StateUpdate, interrupt
from pydantic import BaseModel

from study_agent import state as state_module
from study_agent.config import Settings
from study_agent.exports.anki import render_anki
from study_agent.llm import LLM
from study_agent.rubric import load_rubric, render_rubric
from study_agent.stages.cheatsheet import (
    check_cheatsheet,
    render_cheatsheet,
    revise_cheatsheet,
    write_cheatsheet,
)
from study_agent.stages.evaluator import evaluate, next_step, revise
from study_agent.stages.library_rag import Library, gather_library_evidence, library_sources
from study_agent.stages.merge import Embed, find_conflicts, merge_evidence
from study_agent.stages.planner import make_plan, rubric_for
from study_agent.stages.research import Toolbox, gather_web_evidence
from study_agent.stages.writer import render_report, write_draft
from study_agent.state import Brief, Evidence, LibraryReport, ResearchReport, State

RUBRIC_FILE = "rubric.md"
PLAN_FILE = "plan.json"
LIBRARY_EVIDENCE_FILE = "library-evidence.json"
WEB_EVIDENCE_FILE = "web-evidence.json"
EVIDENCE_FILE = "evidence.json"  # merged and numbered: what the writer cites
EVALUATIONS_FILE = "evaluations.json"
REPORT_FILE = "report.md"  # in outputs/<topic>/
CHEATSHEET_FILE = "cheatsheet.md"  # in outputs/<topic>/
ANKI_FILE = "anki.csv"  # in outputs/<topic>/: import into Anki as is


SUMMARY_FILE = "summary.md"


def draft_file(round_: int) -> str:
    return f"draft-{round_}.md"  # one per round, to see what each revision changed


# The stages a run can restart from, in order, with the node that runs just before each and
# the readable file each one writes (copied to the new run when it comes before the restart).
# library_rag and research run in parallel after the plan: restarting from either reruns both,
# and merge waits for both, so restarting there marks both as done.
RESTART_POINTS: dict[str, tuple[tuple[str, ...], str]] = {
    "plan": (("approve_rubric",), PLAN_FILE),
    "library_rag": (("plan",), LIBRARY_EVIDENCE_FILE),
    "research": (("plan",), WEB_EVIDENCE_FILE),
    "merge": (("library_rag", "research"), EVIDENCE_FILE),
    "writer": (("merge",), draft_file(1)),
    "evaluate": (("writer",), EVALUATIONS_FILE),
}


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
    settings: Settings,
    checkpoints: SqliteSaver,
    library: Library | None = None,
    embed: Embed | None = None,
    approve: bool = False,
    toolbox: Toolbox | None = None,
) -> CompiledStateGraph:
    """`approve=True` accepts a generated rubric without pausing (`sa run --yes`).
    `library` is only needed for briefs that search it, `toolbox` for briefs with
    `web: true`, and `embed` when there is evidence to deduplicate."""

    runs_dir = settings.runs_dir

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

    def research(state: State) -> State:
        brief = state["brief"]
        if not brief.web:
            return {"web_evidence": [], "research_report": ResearchReport()}
        if toolbox is None:
            raise RuntimeError("this brief searches the web, but no research tools were given")
        evidence, report = gather_web_evidence(
            brief,
            state["plan"],
            llm,
            toolbox,
            settings.research_steps_per_question,
            settings.research_max_steps,
        )
        save(state, WEB_EVIDENCE_FILE, _dump(evidence))
        return {"web_evidence": evidence, "research_report": report}

    def merge(state: State) -> State:
        # Runs saved before the research stage existed have no web evidence.
        evidence = state["library_evidence"] + state.get("web_evidence", [])
        if evidence and embed is None:
            raise RuntimeError("there is evidence to merge, but no embedding function")
        embed_ = embed or (lambda texts: [])
        merged, report = merge_evidence(evidence, state["plan"], embed_, settings.dedupe_threshold)
        merged, report.conflicts = find_conflicts(
            merged, state["plan"], embed_, llm, settings.dedupe_threshold
        )
        save(state, EVIDENCE_FILE, _dump(merged))
        return {"evidence": merged, "merge_report": report}

    def writer(state: State) -> State:
        brief, evidence = state["brief"], state["evidence"]
        draft = write_draft(brief, state["plan"], state["rubric"], evidence, llm)
        save(state, draft_file(1), render_report(brief, draft, evidence))
        return {"draft": draft, "evaluations": []}

    def evaluate_draft(state: State) -> State:
        if all(s.gap for s in state["draft"].sections):
            return {"stop_reason": "nothing to evaluate: every section is a gap"}
        evaluation = evaluate(
            state["brief"], state["rubric"], state["draft"], state["evidence"], llm
        )
        evaluations = [*state["evaluations"], evaluation]
        save(
            state,
            EVALUATIONS_FILE,
            "[\n" + ",\n".join(e.model_dump_json() for e in evaluations) + "\n]\n",
        )
        step, reason = next_step(
            evaluations,
            state["rubric"],
            settings.target_score,
            settings.max_rounds,
            settings.min_gain,
        )
        return {"evaluations": evaluations, "stop_reason": "" if step == "revise" else reason}

    def revise_draft(state: State) -> State:
        brief, evidence = state["brief"], state["evidence"]
        draft = revise(
            brief,
            state["plan"],
            state["rubric"],
            state["draft"],
            evidence,
            state["evaluations"][-1],
            llm,
        )
        save(
            state, draft_file(len(state["evaluations"]) + 1), render_report(brief, draft, evidence)
        )
        return {"draft": draft}

    def cheatsheet(state: State) -> State:
        brief = state["brief"]
        if "cheatsheet" not in brief.outputs or not state["evidence"]:
            return {}
        plan, evidence = state["plan"], state["evidence"]
        sheet = write_cheatsheet(brief, plan, evidence, llm)
        # Check, fix what the check names, check again: at most `cheatsheet_rounds` fixes.
        checks = []
        for round_ in range(settings.cheatsheet_rounds + 1):
            check = check_cheatsheet(
                brief, plan, sheet, evidence, llm, settings.cheatsheet_max_words
            )
            checks.append(check)
            if not check.fixes or round_ == settings.cheatsheet_rounds:
                break
            sheet = revise_cheatsheet(brief, plan, sheet, evidence, check, llm)
        path = settings.outputs_dir / brief.slug / CHEATSHEET_FILE
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(render_cheatsheet(brief, sheet, state["evidence"]))
        # UTF-8 with no BOM: Anki reads it as is, accents and symbols included.
        (path.parent / ANKI_FILE).write_text(render_anki(brief, sheet, evidence), encoding="utf-8")
        save(state, "cheatsheet.json", sheet.model_dump_json(indent=2))
        return {"cheatsheet": sheet, "cheatsheet_checks": checks}

    def finalize(state: State) -> State:
        brief = state["brief"]
        path = settings.outputs_dir / brief.slug / REPORT_FILE
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(render_report(brief, state["draft"], state["evidence"]))
        return {}

    graph = StateGraph(State)
    graph.add_node("rubric", rubric)
    graph.add_node("approve_rubric", approve_rubric)
    graph.add_node("plan", plan)
    graph.add_node("library_rag", library_rag)
    graph.add_node("research", research)
    graph.add_node("merge", merge)
    graph.add_node("writer", writer)
    graph.add_node("evaluate", evaluate_draft)
    graph.add_node("revise", revise_draft)
    graph.add_node("finalize", finalize)
    graph.add_node("cheatsheet", cheatsheet)
    graph.add_edge(START, "rubric")
    graph.add_edge("rubric", "approve_rubric")
    graph.add_edge("approve_rubric", "plan")
    # The two evidence branches run in parallel; merge waits for both.
    graph.add_edge("plan", "library_rag")
    graph.add_edge("plan", "research")
    graph.add_edge(["library_rag", "research"], "merge")
    graph.add_edge("merge", "writer")
    graph.add_edge("merge", "cheatsheet")  # the study branch, in parallel with the report
    graph.add_edge("cheatsheet", END)
    graph.add_edge("writer", "evaluate")
    graph.add_conditional_edges(
        "evaluate",
        lambda state: "finalize" if state["stop_reason"] else "revise",
        ["revise", "finalize"],
    )
    graph.add_edge("revise", "evaluate")
    graph.add_edge("finalize", END)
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
    trace_id: UUID | None = None  # this invocation's root run in LangSmith, when tracing


def new_run_id(brief: Brief, now: datetime | None = None) -> str:
    return f"{(now or datetime.now()):%Y-%m-%d-%H%M%S}-{brief.slug}"


def _config(run_id: str) -> dict:
    return {"configurable": {"thread_id": run_id}}


def _invoke(graph: CompiledStateGraph, value, run_id: str, kind: str) -> RunResult:
    """Run the graph from `value`. The trace is named after the run, and the shared
    `thread_id` groups a run's start, resumes and reruns into one LangSmith thread."""
    trace_id = uuid4()
    config = _config(run_id) | {
        "run_id": trace_id,
        "run_name": f"{kind} {run_id}",
        "metadata": {"run_id": run_id, "kind": kind},
    }
    graph.invoke(value, config)
    return _result(graph, run_id, trace_id)


def _result(graph: CompiledStateGraph, run_id: str, trace_id: UUID | None = None) -> RunResult:
    snapshot = graph.get_state(_config(run_id))
    if not snapshot.next:
        return RunResult(run_id, snapshot.values, None, trace_id=trace_id)
    payload = snapshot.interrupts[0].value if snapshot.interrupts else {}
    path = payload.get("rubric_path")
    return RunResult(
        run_id, snapshot.values, snapshot.next[0], Path(path) if path else None, trace_id
    )


def start_run(graph: CompiledStateGraph, brief: Brief, run_id: str) -> RunResult:
    return _invoke(graph, {"brief": brief, "run_id": run_id}, run_id, "run")


def restart_run(
    graph: CompiledStateGraph,
    source_run_id: str,
    stage: str,
    runs_dir: Path,
    run_id: str | None = None,
) -> RunResult:
    """A new run that starts at `stage` with the state `source_run_id` had just before it.
    The source run stays as it was."""
    if stage not in RESTART_POINTS:
        raise RunError(f"can't restart from {stage!r}; choose one of: {', '.join(RESTART_POINTS)}")
    # History is newest first. The earliest match is the first time the run reached the stage
    # (evaluate runs once per round; restarting from it means from the first draft).
    reached = [s for s in graph.get_state_history(_config(source_run_id)) if stage in s.next]
    if not reached:
        if not graph.get_state(_config(source_run_id)).values:
            raise RunError(f"no run named {source_run_id!r}")
        raise RunError(f"run {source_run_id!r} never reached {stage!r}")

    values = reached[-1].values
    run_id = run_id or new_run_id(values["brief"])
    before, _ = RESTART_POINTS[stage]
    values = {**values, "run_id": run_id}
    # One update carries the state; the others only mark their node as done (a key can't
    # be written twice in one step).
    updates = [StateUpdate(values if n == 0 else {}, node) for n, node in enumerate(before)]
    graph.bulk_update_state(_config(run_id), [updates])

    # Copy the readable files of the stages that won't run again, so the new run's folder
    # tells the whole story.
    source, target = runs_dir / source_run_id, runs_dir / run_id
    target.mkdir(parents=True, exist_ok=True)
    rerun = [s for s, (node, _) in RESTART_POINTS.items() if node == before] or [stage]
    stages = list(RESTART_POINTS)
    first = min(stages.index(s) for s in rerun)
    earlier = [RUBRIC_FILE] + [RESTART_POINTS[s][1] for s in stages[:first]]
    for name in earlier:
        if (source / name).exists():
            shutil.copy(source / name, target / name)

    return _invoke(graph, None, run_id, f"rerun from {stage}")


def resume_run(graph: CompiledStateGraph, run_id: str) -> RunResult:
    snapshot = graph.get_state(_config(run_id))
    if not snapshot.values:
        raise RunError(f"no run named {run_id!r}")
    if not snapshot.next:
        raise RunError(f"run {run_id!r} has already finished")
    return _invoke(graph, Command(resume=True), run_id, "resume")
