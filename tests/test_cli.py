from typer.testing import CliRunner

from study_agent.cli import app
from study_agent.config import ROLES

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
