from typer.testing import CliRunner

from study_agent.cli import app
from study_agent.config import ROLES, get_settings

runner = CliRunner()


def test_help_lists_commands():
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "config" in result.output


def test_config_shows_the_model_of_every_role_and_the_library_settings():
    result = runner.invoke(app, ["config"])
    assert result.exit_code == 0
    assert "models (profile: local)" in result.output
    for role in ROLES:
        assert f"  {role} " in result.output
    assert "embedding_model" in result.output


def test_config_warns_about_missing_provider_keys(monkeypatch):
    monkeypatch.setenv("SA_PROFILE", "cloud")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    get_settings.cache_clear()
    try:
        result = runner.invoke(app, ["config"])
    finally:
        get_settings.cache_clear()
    assert "⚠ needs ANTHROPIC_API_KEY" in result.output


def test_plan_reports_an_invalid_brief_without_calling_a_model(tmp_path):
    brief = tmp_path / "brief.md"
    brief.write_text("---\ngoal: G\n---\n")
    result = runner.invoke(app, ["plan", str(brief)])
    assert result.exit_code == 1
    assert "topic: Field required" in result.output


def test_rerun_reports_a_stage_the_run_never_reached(tmp_path, monkeypatch):
    monkeypatch.setenv("SA_RUNS_DIR", str(tmp_path))
    result = runner.invoke(app, ["rerun", "nope", "--from", "writer"])
    assert result.exit_code == 1
    assert "no run named 'nope'" in result.output
    assert "sa resume" not in result.output  # a rerun error isn't fixed by resuming
