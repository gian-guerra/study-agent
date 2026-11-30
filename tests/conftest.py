import os

import pytest

from study_agent.config import Settings, get_settings


@pytest.fixture(autouse=True)
def ignore_local_env(monkeypatch):
    """Tests see the defaults, not my `.env` (SA_PROFILE=openai, say) or my shell's SA_ vars.
    Provider keys stay: live tests (`-m llm`) need them."""
    monkeypatch.setitem(Settings.model_config, "env_file", None)
    for name in [k for k in os.environ if k.startswith("SA_")]:
        monkeypatch.delenv(name)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()
