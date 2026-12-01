"""Settings, read from environment variables and the `.env` file.

Every setting can be overridden with an environment variable prefixed `SA_`,
e.g. `SA_PROFILE=cloud`. Settings are added here as each task needs them.

Models are chosen per **role** (a phase of the pipeline), never per provider: stages ask for
"the writer", and a profile in `models.toml` says which model that is. LiteLLM turns the
"provider/model" string into the right API call, so switching between local and cloud
providers is a configuration change, not a code change.

Library settings (Weaviate, embeddings, retrieval) belong to not-trust-me-bro and keep its
`NTMB_` prefix. Both read the same `.env`, so one file configures both and the agent queries
the same collection that `ntmb ingest` wrote.
"""

import tomllib
from functools import lru_cache
from importlib.resources import files
from pathlib import Path
from typing import Any, Literal, get_args

from not_trust_me_bro.config import Settings as LibrarySettings
from not_trust_me_bro.config import get_settings as get_library_settings
from pydantic import BaseModel, ConfigDict, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

__all__ = [
    "ROLES",
    "LibrarySettings",
    "ModelConfig",
    "Role",
    "Settings",
    "get_library_settings",
    "get_settings",
    "load_profiles",
]

Role = Literal["planner", "researcher", "writer", "evaluator", "cheap"]
ROLES: tuple[Role, ...] = get_args(Role)


class ModelConfig(BaseModel):
    """Everything needed to call one model. Passed to LiteLLM as is."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    model: str  # LiteLLM "provider/model", e.g. "ollama_chat/qwen3:14b"
    temperature: float = 0.2
    max_tokens: int | None = None
    api_base: str | None = None  # a remote Ollama, or any OpenAI-compatible server
    params: dict[str, Any] = {}  # any extra LiteLLM argument (e.g. reasoning_effort)


Profile = dict[Role, ModelConfig]


def load_profiles(path: Path | None = None) -> dict[str, Profile]:
    """Read model profiles from a TOML file (the built-in `models.toml` by default).

    Each profile has a `default` table and optional per-role tables. A role table only holds
    the keys it changes; the rest come from `default`.
    """
    text = path.read_text() if path else files("study_agent").joinpath("models.toml").read_text()
    raw = tomllib.loads(text).get("profiles", {})
    if not raw:
        raise ValueError(f"no [profiles.*] tables in {path or 'the built-in models.toml'}")

    profiles: dict[str, Profile] = {}
    for name, tables in raw.items():
        unknown = set(tables) - {"default", *ROLES}
        if unknown:
            raise ValueError(
                f"profile {name!r}: unknown role(s) {sorted(unknown)}; roles are {list(ROLES)}"
            )
        if "default" not in tables:
            raise ValueError(f"profile {name!r} has no [profiles.{name}.default] table")
        default = tables["default"]
        profiles[name] = {
            role: ModelConfig.model_validate(default | tables.get(role, {})) for role in ROLES
        }
    return profiles


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="SA_", env_file=".env", extra="ignore")

    # Which models each role uses. See models.toml for the built-in profiles.
    profile: str = "local"
    models_file: Path | None = None  # your own profiles; default: the built-in models.toml

    # Quick per-role override of the model only. It drops the profile's `api_base` and
    # `params` for that role, since those usually belong to the previous provider.
    planner_model: str | None = None
    researcher_model: str | None = None
    writer_model: str | None = None
    evaluator_model: str | None = None
    cheap_model: str | None = None

    # Evidence merge: claims at least this similar (cosine, 0-1) are one claim. Measured on
    # real claims: >= 0.95 is the same sentence, 0.90-0.95 the same idea reworded, < 0.89
    # related but different points.
    # The research agent's budgets, in tool calls (searches and reads). Each question gets
    # its share of what's left, so later sections aren't starved.
    research_steps_per_question: int = Field(default=8, ge=2)
    research_max_steps: int = Field(default=150, ge=2)

    # The cheatsheet check loop: fix rounds after the first check, and the two-page limit.
    cheatsheet_rounds: int = Field(default=2, ge=0)
    cheatsheet_max_words: int = Field(default=1100, ge=200)

    dedupe_threshold: float = 0.90

    # Evaluator loop: stop when the report scores at least `target_score` (out of 100) with
    # no citation problems, after `max_rounds` evaluations, or when a revision improves the
    # score by less than `min_gain` without reducing citation problems.
    target_score: float = 80
    max_rounds: int = 3
    min_gain: float = 2

    # Where runs (state snapshots per stage) and finished outputs are written.
    runs_dir: Path = Path("runs")
    outputs_dir: Path = Path("outputs")

    def models(self) -> Profile:
        """The model config for every role: the active profile plus any overrides."""
        profiles = load_profiles(self.models_file)
        if self.profile not in profiles:
            raise ValueError(
                f"unknown model profile {self.profile!r}; available: {sorted(profiles)}"
            )
        resolved = dict(profiles[self.profile])
        for role in ROLES:
            override = getattr(self, f"{role}_model")
            if override:
                resolved[role] = resolved[role].model_copy(
                    update={"model": override, "api_base": None, "params": {}}
                )
        return resolved

    def model_for(self, role: Role) -> ModelConfig:
        return self.models()[role]


@lru_cache
def get_settings() -> Settings:
    return Settings()
