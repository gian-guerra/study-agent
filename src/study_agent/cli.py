"""Command-line interface. Keep it thin: parse arguments, call the library, print."""

import typer
from dotenv import load_dotenv

from study_agent.config import get_library_settings, get_settings
from study_agent.llm import missing_keys

app = typer.Typer(
    help="A study and research agent: a cited report and a cheatsheet from a brief.",
    no_args_is_help=True,
)


# With a single command, Typer would make it the root command (`sa` instead of `sa config`).
# An explicit callback keeps `sa` a command group while commands are added one by one.
@app.callback()
def _root() -> None:
    pass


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


def main() -> None:
    # Puts provider keys from `.env` into the environment, where LiteLLM looks for them.
    load_dotenv()
    app()
