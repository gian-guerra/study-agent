"""Real model calls, one per profile. Slow or paid, so not part of the default run:
`uv run pytest -m llm`. Each profile is skipped when its keys or Ollama models are missing."""

import httpx
import pytest
from pydantic import BaseModel

from study_agent.config import load_profiles
from study_agent.llm import LiteLLMClient, missing_keys

pytestmark = pytest.mark.llm


class Capital(BaseModel):
    country: str
    capital: str


def local_models() -> set[str]:
    try:
        tags = httpx.get("http://localhost:11434/api/tags", timeout=2).json()
    except httpx.HTTPError:
        return set()
    return {m["name"] for m in tags["models"]}


@pytest.mark.parametrize("profile", ["local", "hybrid", "cloud"])
def test_every_role_of_the_profile_returns_a_valid_response(profile: str):
    models = load_profiles()[profile]
    for config in models.values():
        if config.model.startswith("ollama"):
            if config.model.split("/", 1)[1] not in local_models():
                pytest.skip(f"{config.model} is not available in Ollama")
        elif missing := missing_keys(config):
            pytest.skip(f"{config.model} needs {', '.join(missing)}")

    llm = LiteLLMClient(models)
    ask = [{"role": "user", "content": "What is the capital of Peru?"}]
    for role in models:
        assert llm.complete(role, ask, Capital).capital == "Lima"
    assert set(llm.usage.by_role()) == set(models)
