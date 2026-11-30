from pathlib import Path

import pytest

from study_agent.config import ROLES, LibrarySettings, Settings, load_profiles


def settings(**kwargs) -> Settings:
    return Settings(_env_file=None, **kwargs)


# --- profiles --------------------------------------------------------------------------------


def test_every_built_in_profile_resolves_every_role():
    profiles = load_profiles()
    assert {"local", "cloud", "hybrid"} <= set(profiles)
    for profile in profiles.values():
        assert set(profile) == set(ROLES)


def test_default_profile_runs_locally_without_api_keys():
    for config in settings().models().values():
        assert config.model.startswith("ollama")


def test_role_tables_only_change_what_they_set(tmp_path: Path):
    path = tmp_path / "models.toml"
    path.write_text(
        """
        [profiles.p.default]
        model = "ollama_chat/small"
        temperature = 0.1
        max_tokens = 500

        [profiles.p.writer]
        model = "openai/big"
        """
    )
    p = load_profiles(path)["p"]
    assert p["writer"].model == "openai/big"
    assert p["writer"].temperature == 0.1  # inherited from default
    assert p["writer"].max_tokens == 500
    assert p["planner"].model == "ollama_chat/small"


def test_profile_is_chosen_with_an_environment_variable(monkeypatch):
    monkeypatch.setenv("SA_PROFILE", "cloud")
    assert settings().model_for("writer").model.startswith("anthropic/")


def test_unknown_profile_names_the_available_ones():
    with pytest.raises(ValueError, match="available"):
        settings(profile="nope").models()


def test_unknown_role_in_a_profile_file_is_rejected(tmp_path: Path):
    path = tmp_path / "models.toml"
    path.write_text('[profiles.p.default]\nmodel = "a/b"\n[profiles.p.writter]\nmodel = "c/d"\n')
    with pytest.raises(ValueError, match="writter"):
        load_profiles(path)


def test_unknown_model_key_is_rejected(tmp_path: Path):
    path = tmp_path / "models.toml"
    path.write_text('[profiles.p.default]\nmodel = "a/b"\ntemprature = 0.5\n')
    with pytest.raises(ValueError, match="temprature"):
        load_profiles(path)


# --- overrides -------------------------------------------------------------------------------


def test_role_override_changes_only_that_role_and_drops_provider_specific_keys(tmp_path: Path):
    path = tmp_path / "models.toml"
    path.write_text(
        """
        [profiles.p.default]
        model = "ollama_chat/small"
        api_base = "http://gpu-box:11434"
        temperature = 0.3
        """
    )
    models = settings(models_file=path, profile="p", writer_model="openai/big").models()
    assert models["writer"].model == "openai/big"
    assert models["writer"].api_base is None  # belonged to the Ollama server
    assert models["writer"].temperature == 0.3  # kept
    assert models["planner"].api_base == "http://gpu-box:11434"  # other roles untouched


def test_role_override_from_the_environment(monkeypatch):
    monkeypatch.setenv("SA_EVALUATOR_MODEL", "gemini/flash")
    assert settings().model_for("evaluator").model == "gemini/flash"


# --- library settings ------------------------------------------------------------------------


def test_library_settings_keep_their_own_prefix(monkeypatch):
    # One .env configures both: SA_ variables don't leak into the library and vice versa.
    monkeypatch.setenv("NTMB_RETRIEVAL_K", "9")
    monkeypatch.setenv("SA_PROFILE", "cloud")
    assert LibrarySettings(_env_file=None).retrieval_k == 9
    assert settings().profile == "cloud"
