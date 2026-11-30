"""Command-line interface. Keep it thin: parse arguments, call the library, print."""

from pathlib import Path
from typing import Annotated

import typer
from dotenv import load_dotenv

from study_agent.brief import BriefError, load_brief
from study_agent.config import get_library_settings, get_settings
from study_agent.llm import LiteLLMClient, LLMError, Usage, missing_keys
from study_agent.rubric import render_rubric
from study_agent.stages.planner import PlannerError, make_plan, rubric_for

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
    """Show the rubric and research plan for a brief, without researching anything."""
    try:
        brief = load_brief(brief_path)
        llm = LiteLLMClient.from_settings(get_settings())
        rubric, generated = rubric_for(brief, llm)
        result = make_plan(brief, rubric, llm)
    except (BriefError, LLMError, PlannerError) as e:
        raise fail(str(e)) from None

    label = "generated rubric (you will be asked to approve it)" if generated else "rubric"
    typer.secho(f"\n{label}\n", bold=True)
    typer.echo(render_rubric(rubric, title=brief.topic))
    typer.secho("requirements", bold=True)
    for r in result.requirements:
        typer.echo(f"  - {r}")
    for s in result.sections:
        typer.secho(f"\n{s.title}", bold=True)
        typer.echo(f"  {s.purpose}")
        typer.secho(f"  serves: {', '.join(s.criteria)}", dim=True)
        for q in s.questions:
            typer.echo(f"  ? {q}")
    _print_usage(llm.usage)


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
