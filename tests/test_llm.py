import os
from types import SimpleNamespace

import litellm
import pytest
from pydantic import BaseModel

from study_agent.config import ModelConfig, load_profiles
from study_agent.llm import LLM, FakeLLM, LiteLLMClient, LLMError, MissingKeyError, extract_json


class Capital(BaseModel):
    country: str
    capital: str


PERU = '{"country": "Peru", "capital": "Lima"}'
ASK = [{"role": "user", "content": "Capital of Peru?"}]


def response(content: str, input_tokens: int = 10, output_tokens: int = 5):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
        usage=SimpleNamespace(prompt_tokens=input_tokens, completion_tokens=output_tokens),
    )


class ScriptedCompletion:
    """Stands in for litellm.completion: replies in order and records every call."""

    def __init__(self, *replies: str | Exception):
        self.replies = list(replies)
        self.calls: list[dict] = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return response(reply)


def client(completion, **configs: ModelConfig) -> LiteLLMClient:
    default = ModelConfig(model="ollama_chat/qwen3:14b")
    roles = ("planner", "researcher", "writer", "evaluator", "cheap")
    return LiteLLMClient({r: configs.get(r, default) for r in roles}, completion)


@pytest.fixture
def anthropic_key(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")


# --- calling the right model -----------------------------------------------------------------


def test_uses_the_roles_model_config(anthropic_key):
    completion = ScriptedCompletion(PERU)
    writer = ModelConfig(
        model="anthropic/claude-sonnet-5-5",
        temperature=0.7,
        max_tokens=900,
        api_base="https://proxy.example",
        params={"top_p": 0.9},
    )
    client(completion, writer=writer).complete("writer", ASK, Capital)
    call = completion.calls[0]
    assert call["model"] == "anthropic/claude-sonnet-5-5"
    assert call["temperature"] == 0.7
    assert call["max_tokens"] == 900
    assert call["api_base"] == "https://proxy.example"
    assert call["top_p"] == 0.9
    assert call["response_format"] is Capital
    assert "think" not in call and "num_ctx" not in call  # only for local models


def test_local_models_dont_think_unless_params_say_so():
    completion = ScriptedCompletion(PERU, PERU)
    thinking = ModelConfig(model="ollama_chat/qwen3:14b", params={"think": True})
    llm = client(completion, writer=thinking)
    llm.complete("planner", ASK, Capital)
    llm.complete("writer", ASK, Capital)
    assert completion.calls[0]["think"] is False
    assert completion.calls[1]["think"] is True
    assert completion.calls[0]["num_ctx"] == 16384  # never Ollama's silent 4K default


def test_schema_goes_in_the_prompt_only_when_the_model_cant_enforce_it(anthropic_key):
    completion = ScriptedCompletion(PERU, PERU)
    cloud = ModelConfig(model="anthropic/claude-sonnet-5-5")
    llm = client(completion, writer=cloud)
    llm.complete("planner", ASK, Capital)  # local: no guaranteed schema support
    llm.complete("writer", ASK, Capital)
    assert '"capital"' in completion.calls[0]["messages"][-1]["content"]
    assert completion.calls[1]["messages"] == ASK


def test_same_stage_code_runs_on_local_and_cloud_profiles(anthropic_key):
    def stage(llm: LLM) -> Capital:  # a stage only knows the role, never the model
        return llm.complete("writer", ASK, Capital)

    for profile, expected in [("local", "ollama"), ("cloud", "anthropic")]:
        completion = ScriptedCompletion(PERU)
        assert stage(LiteLLMClient(load_profiles()[profile], completion)).capital == "Lima"
        assert completion.calls[0]["model"].startswith(expected)


# --- validation and retries ------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        PERU,
        f"```json\n{PERU}\n```",
        f"<think>The capital is Lima {{maybe}}</think>\n{PERU}",
        f"Sure! Here it is: {PERU} Hope that helps.",
    ],
)
def test_extracts_json_from_common_wrappers(text: str):
    assert Capital.model_validate_json(extract_json(text)).capital == "Lima"


def test_invalid_reply_is_retried_once_with_the_error():
    completion = ScriptedCompletion('{"country": "Peru"}', PERU)
    assert client(completion).complete("writer", ASK, Capital).capital == "Lima"
    retry = completion.calls[1]["messages"]
    assert retry[-2] == {"role": "assistant", "content": '{"country": "Peru"}'}
    assert "capital" in retry[-1]["content"] and "Field required" in retry[-1]["content"]


def test_invalid_twice_fails_naming_the_role_model_and_type():
    completion = ScriptedCompletion("not json", "still not json")
    with pytest.raises(LLMError, match=r"writer role \(ollama_chat/qwen3:14b\).*Capital twice"):
        client(completion).complete("writer", ASK, Capital)


# --- configuration and provider errors -------------------------------------------------------


def test_missing_key_fails_before_any_call(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    completion = ScriptedCompletion(PERU)
    llm = client(completion, evaluator=ModelConfig(model="anthropic/claude-haiku-5-5"))
    with pytest.raises(MissingKeyError, match="evaluator role.*ANTHROPIC_API_KEY.*SA_PROFILE"):
        llm.complete("evaluator", ASK, Capital)
    assert completion.calls == []


def test_local_models_need_no_keys():
    assert client(ScriptedCompletion(PERU)).complete("cheap", ASK, Capital).country == "Peru"


@pytest.mark.parametrize(
    ("error", "message"),
    [
        (litellm.APIConnectionError("refused", "ollama", "qwen3:14b"), "Is Ollama running"),
        (litellm.NotFoundError("no model", "qwen3:14b", "ollama"), "ollama pull qwen3:14b"),
        (
            litellm.BadRequestError("Invalid schema for response_format", "qwen3:14b", "ollama"),
            "planner role .* rejected the request: .*Invalid schema",
        ),
    ],
)
def test_provider_errors_become_readable(error: Exception, message: str):
    with pytest.raises(LLMError, match=message):
        client(ScriptedCompletion(error)).complete("planner", ASK, Capital)


# --- usage -----------------------------------------------------------------------------------


def test_usage_is_recorded_per_role_including_retries():
    completion = ScriptedCompletion("bad", PERU, PERU)
    llm = client(completion)
    llm.complete("writer", ASK, Capital)
    llm.complete("cheap", ASK, Capital)
    usage = llm.usage.by_role()
    assert usage["writer"].calls == 2  # the retry costs tokens too
    assert usage["writer"].input_tokens == 20
    assert usage["cheap"].calls == 1
    # The fake response has no price: counted as unpriced, never as free.
    assert usage["writer"].unpriced_calls == 2


# --- FakeLLM ---------------------------------------------------------------------------------


def test_fake_llm_replies_per_role_in_order_and_records_calls():
    fake = FakeLLM({"writer": [PERU, {"country": "Chile", "capital": "Santiago"}]})
    assert fake.complete("writer", ASK, Capital).capital == "Lima"
    assert fake.complete("writer", ASK, Capital).capital == "Santiago"
    assert [c.role for c in fake.calls] == ["writer", "writer"]
    with pytest.raises(AssertionError, match="no response left for the writer role"):
        fake.complete("writer", ASK, Capital)


def test_an_empty_key_in_env_counts_as_missing(monkeypatch):
    from study_agent.config import ModelConfig
    from study_agent.llm import missing_keys

    monkeypatch.setenv("OPENAI_API_KEY", "")
    assert missing_keys(ModelConfig(model="openai/gpt-6-luna")) == ["OPENAI_API_KEY"]
    assert os.environ["OPENAI_API_KEY"] == ""  # left as it was
