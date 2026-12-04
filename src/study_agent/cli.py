"""Command-line interface. Keep it thin: parse arguments, call the library, print."""

import os
from pathlib import Path
from typing import Annotated
from uuid import UUID

import typer
from dotenv import load_dotenv
from not_trust_me_bro.embeddings import Embedder

from study_agent import tracing
from study_agent.brief import BriefError, load_brief
from study_agent.config import get_library_settings, get_settings
from study_agent.graph import (
    RESTART_POINTS,
    SUMMARY_FILE,
    RunError,
    build_graph,
    checkpointer,
    new_run_id,
    restart_run,
    resume_run,
    start_run,
)
from study_agent.llm import LiteLLMClient, LLMError, Usage, missing_keys
from study_agent.rubric import RubricError, render_rubric
from study_agent.stages.library_rag import LibraryError, open_library
from study_agent.stages.planner import PlannerError, make_plan, rubric_for
from study_agent.stages.research import Toolbox
from study_agent.state import Criterion, Plan
from study_agent.summary import render_summary, run_metrics
from study_agent.tools import http_client

_tracing_missing_key = False  # LANGSMITH_TRACING=true without a key; set by main()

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


@app.command()
def rerun(
    run_id: Annotated[str, typer.Argument(help="The run to start from (its folder in runs/).")],
    from_: Annotated[
        str,
        typer.Option("--from", help=f"The first stage to run again: {', '.join(RESTART_POINTS)}."),
    ],
) -> None:
    """Start a new run from a stage of an old one, reusing everything before that stage.

    The models come from the current settings, so `SA_PROFILE=cloud sa rerun <id> --from
    writer` writes with a paid model from the evidence a local run already found.
    """
    _run(
        lambda graph: restart_run(graph, run_id, from_, get_settings().runs_dir),
        origin=f"Restarted from run {run_id} at the {from_} stage.",
    )


def _run(step, approve: bool = False, origin: str = "") -> None:
    settings = get_settings()
    llm = LiteLLMClient.from_settings(settings)
    with (
        tracing.tracing(settings.profile),
        checkpointer(settings.runs_dir) as checkpoints,
        open_library(get_library_settings()) as library,
        http_client() as client,
    ):
        # The library's own embedding model, loaded only if there is evidence to merge.
        embedder = Embedder(get_library_settings().embedding_model)
        toolbox = Toolbox.live(client, web=bool(os.environ.get("TAVILY_API_KEY", "").strip()))
        graph = build_graph(
            llm,
            settings,
            checkpoints,
            library,
            embedder.embed_documents,
            approve=approve,
            toolbox=toolbox,
        )
        try:
            result = step(graph)
        except RubricError as e:
            raise fail(f"{e}\nFix the rubric file, then run `sa resume` again.") from None
        except RunError as e:
            raise fail(str(e)) from None
        except (LLMError, PlannerError, LibraryError) as e:
            raise fail(f"{e}\nThe run is saved: fix the cause, then `sa resume` it.") from None

    state = result.state
    if result.paused_at == "approve_rubric":
        _print_rubric(state["rubric"], state["brief"].topic, "generated rubric")
        typer.secho("Paused for your approval.", bold=True, fg="yellow")
        typer.echo(f"  Edit (or just read) {result.rubric_path}")
        typer.echo(f"  then continue with: sa resume {result.run_id}")
        _print_usage(llm.usage)
    else:
        summary = render_summary(state, llm.usage, origin)
        (settings.runs_dir / result.run_id / SUMMARY_FILE).write_text(summary)
        typer.echo(summary)
        typer.secho(f"Run {result.run_id} finished.", bold=True)
        typer.echo(f"  Report: {settings.outputs_dir / state['brief'].slug / 'report.md'}")
        if state.get("cheatsheet"):
            typer.echo(
                f"  Cheatsheet: {settings.outputs_dir / state['brief'].slug / 'cheatsheet.md'}"
            )
            typer.echo(
                f"  Anki cards: {settings.outputs_dir / state['brief'].slug / 'anki.csv'}"
                "  (Anki: File → Import)"
            )
        typer.echo(f"  Run files: {settings.runs_dir / result.run_id}")
        _log_metrics(result.trace_id, result.run_id, run_metrics(state, llm.usage))


def _log_metrics(trace_id: UUID | None, run_id: str, metrics: dict[str, float]) -> None:
    if not (tracing.enabled() and trace_id):
        return
    try:
        tracing.log_metrics(trace_id, metrics)
    except Exception as e:  # observability must never fail a finished run
        typer.secho(f"  ⚠ couldn't send the metrics to LangSmith: {e}", fg="yellow")
        return
    typer.echo(f"  Trace: LangSmith project {tracing.project()!r}, thread {run_id}")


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
    typer.secho("research tools", bold=True)
    typer.echo("  arxiv_search, wikipedia_lookup, fetch_page: no key needed")
    if os.environ.get("TAVILY_API_KEY"):
        typer.echo("  web_search: Tavily")
    else:
        typer.secho("  web_search: ⚠ needs TAVILY_API_KEY (free at tavily.com)", fg="yellow")
    typer.secho("tracing: LangSmith", bold=True)
    if tracing.enabled():
        typer.echo(f"  on, project {tracing.project()!r}")
    elif _tracing_missing_key:
        typer.secho("  ⚠ LANGSMITH_TRACING is on but LANGSMITH_API_KEY isn't set", fg="yellow")
    else:
        typer.echo("  off (set LANGSMITH_TRACING=true and LANGSMITH_API_KEY to turn it on)")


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
    global _tracing_missing_key
    _tracing_missing_key = tracing.configure()
    app()
