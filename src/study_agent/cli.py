"""Command-line interface. Keep it thin: parse arguments, call the library, print."""

from pathlib import Path
from typing import Annotated

import typer
from dotenv import load_dotenv
from not_trust_me_bro.embeddings import Embedder

from study_agent.brief import BriefError, load_brief
from study_agent.config import get_library_settings, get_settings
from study_agent.graph import (
    RunError,
    build_graph,
    checkpointer,
    new_run_id,
    resume_run,
    start_run,
)
from study_agent.llm import LiteLLMClient, LLMError, Usage, missing_keys
from study_agent.rubric import RubricError, render_rubric
from study_agent.stages.library_rag import LibraryError, open_library
from study_agent.stages.planner import PlannerError, make_plan, rubric_for
from study_agent.state import Criterion, Plan, State

app = typer.Typer(
    help="A study and research agent: a cited report and a cheatsheet from a brief.",
    no_args_is_help=True,
)


def fail(message: str) -> typer.Exit:
    typer.secho(message, fg="red", err=True)
    return typer.Exit(1)


@app.command()
def plan(
    brief_path: Annotated[Path, typer.Argument(metavar="BRIEF", help="The brief (.md).")],
) -> None:
    """Preview the rubric and research plan for a brief. No pause, nothing saved."""
    try:
        brief = load_brief(brief_path)
        llm = LiteLLMClient.from_settings(get_settings())
        rubric, generated = rubric_for(brief, llm)
        result = make_plan(brief, rubric, llm)
    except (BriefError, LLMError, PlannerError) as e:
        raise fail(str(e)) from None

    _print_rubric(rubric, brief.topic, "generated rubric" if generated else "rubric")
    _print_plan(result)
    _print_usage(llm.usage)


@app.command()
def run(
    brief_path: Annotated[Path, typer.Argument(metavar="BRIEF", help="The brief (.md).")],
    yes: Annotated[
        bool, typer.Option("--yes", "-y", help="Accept a generated rubric without pausing.")
    ] = False,
) -> None:
    """Run the pipeline for a brief. Pauses for approval when the rubric is generated."""
    try:
        brief = load_brief(brief_path)
    except BriefError as e:
        raise fail(str(e)) from None
    run_id = new_run_id(brief)
    _run(lambda graph: start_run(graph, brief, run_id), approve=yes)


@app.command()
def resume(
    run_id: Annotated[str, typer.Argument(help="The run to continue (its folder in runs/).")],
) -> None:
    """Continue a paused run, e.g. after editing its rubric.md."""
    _run(lambda graph: resume_run(graph, run_id))


def _run(step, approve: bool = False) -> None:
    settings = get_settings()
    llm = LiteLLMClient.from_settings(settings)
    with (
        checkpointer(settings.runs_dir) as checkpoints,
        open_library(get_library_settings()) as library,
    ):
        # The library's own embedding model, loaded only if there is evidence to merge.
        embedder = Embedder(get_library_settings().embedding_model)
        graph = build_graph(
            llm, settings, checkpoints, library, embedder.embed_documents, approve=approve
        )
        try:
            result = step(graph)
        except RubricError as e:
            raise fail(f"{e}\nFix the rubric file, then run `sa resume` again.") from None
        except (LLMError, PlannerError, RunError, LibraryError) as e:
            raise fail(f"{e}\nThe run is saved: fix the cause, then `sa resume` it.") from None

    state = result.state
    if result.paused_at == "approve_rubric":
        _print_rubric(state["rubric"], state["brief"].topic, "generated rubric")
        typer.secho("Paused for your approval.", bold=True, fg="yellow")
        typer.echo(f"  Edit (or just read) {result.rubric_path}")
        typer.echo(f"  then continue with: sa resume {result.run_id}")
    else:
        _print_plan(state["plan"])
        _print_evidence(state)
        _print_draft(state)
        _print_evaluations(state)
        typer.secho(f"\nRun {result.run_id} finished.", bold=True)
        typer.echo(f"  Report: {settings.outputs_dir / state['brief'].slug / 'report.md'}")
        typer.echo(f"  Run files: {settings.runs_dir / result.run_id}")
    _print_usage(llm.usage)


def _print_evidence(state: State) -> None:
    library, merge = state.get("library_report"), state.get("merge_report")
    if not merge or not merge.before:
        return
    typer.secho("\nevidence", bold=True)
    if library and library.questions:
        typer.echo(
            f"  library: {library.claims} claims from {library.passages} passages "
            f"for {library.questions} questions"
        )
        if library.unverified_quotes:
            typer.secho(
                f"  {library.unverified_quotes} quotes didn't match their passage: "
                "kept as low-confidence claims without a quote",
                fg="yellow",
            )
    typer.echo(f"  merged: {merge.after} claims ({merge.before - merge.after} duplicates removed)")
    for section in state["plan"].sections:
        counts = merge.sources.get(section.id, {})
        total = sum(counts.values())
        if not total:
            typer.secho(f"  {section.title}: no evidence (gap)", fg="red")
            continue
        top = ", ".join(f"{name} {n}" for name, n in list(counts.items())[:3])
        flag = "  ⚠ one-sided" if section.id in merge.one_sided else ""
        typer.secho(
            f"  {section.title}: {total} claims  [{top}]{flag}", fg="yellow" if flag else None
        )


def _print_draft(state: State) -> None:
    draft = state.get("draft")
    if not draft:
        return
    typer.secho("\nreport", bold=True)
    for s in draft.sections:
        if s.gap:
            typer.secho(f"  {s.title}: gap, no evidence", fg="red")
            continue
        line = f"  {s.title}: {len(s.text.split())} words, cites {len(s.cited)} evidence items"
        if s.invalid_citations:
            line += f"  ⚠ removed citations to evidence it wasn't given: {s.invalid_citations}"
        typer.secho(line, fg="yellow" if s.invalid_citations else None)


def _print_evaluations(state: State) -> None:
    evaluations = state.get("evaluations")
    if not evaluations:
        return
    typer.secho("\nevaluation", bold=True)
    for n, e in enumerate(evaluations, 1):
        typer.echo(
            f"  round {n}: {e.total(state['rubric']):g}/100, "
            f"{e.citations_checked} citations checked, {e.unsupported} unsupported, "
            f"{e.uncited_claims} uncited claims, {len(e.fixes)} fixes"
        )
    typer.secho(f"  {state['stop_reason']}", dim=True)
    for s in evaluations[-1].scores:
        typer.echo(f"    {s.criterion}: {s.score:g}/10")


def _print_rubric(rubric: list[Criterion], topic: str, label: str) -> None:
    typer.secho(f"\n{label}\n", bold=True)
    typer.echo(render_rubric(rubric, title=topic))


def _print_plan(result: Plan) -> None:
    typer.secho("requirements", bold=True)
    for r in result.requirements:
        typer.echo(f"  - {r}")
    for s in result.sections:
        typer.secho(f"\n{s.title}", bold=True)
        typer.echo(f"  {s.purpose}")
        typer.secho(f"  serves: {', '.join(s.criteria)}", dim=True)
        for q in s.questions:
            typer.echo(f"  ? {q}")


@app.command()
def config() -> None:
    """Show the current settings, the agent's and the library's (secrets are masked)."""
    settings = get_settings()
    typer.secho("study-agent (SA_)", bold=True)
    for name, value in settings.model_dump().items():
        if value is not None:
            typer.echo(f"  {name}: {value}")
    typer.secho(f"models (profile: {settings.profile})", bold=True)
    for role, m in settings.models().items():
        extras = [f"temperature={m.temperature}"]
        if m.max_tokens:
            extras.append(f"max_tokens={m.max_tokens}")
        if m.api_base:
            extras.append(f"api_base={m.api_base}")
        extras += [f"{k}={v}" for k, v in m.params.items()]
        typer.echo(f"  {role:<10} {m.model}  ({', '.join(extras)})")
        if missing := missing_keys(m):
            typer.secho(f"             ⚠ needs {', '.join(missing)}", fg="yellow")
    typer.secho("library: not-trust-me-bro (NTMB_)", bold=True)
    for name, value in get_library_settings().model_dump().items():
        typer.echo(f"  {name}: {value}")


def _print_usage(usage: Usage) -> None:
    if not usage.calls:
        return
    typer.secho("\nmodel usage", bold=True)
    for role, u in usage.by_role().items():
        cost = f"${u.cost:.4f}" if not u.unpriced_calls else "unpriced"
        typer.echo(
            f"  {role:<10} {u.calls} calls, {u.input_tokens + u.output_tokens} tokens, "
            f"{u.seconds:.1f}s, {cost}"
        )


def main() -> None:
    # Puts provider keys from `.env` into the environment, where LiteLLM looks for them.
    load_dotenv()
    app()
