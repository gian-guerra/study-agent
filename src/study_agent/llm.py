"""Every model call goes through one narrow interface: `LLM.complete(role, messages, type)`.

Stages ask for a **role** ("writer") and a **response type** (a Pydantic model), never for a
model or a provider. Which model plays each role comes from the active profile (config.py),
and LiteLLM turns it into the right API call. Switching between local and cloud models is
therefore a configuration change; no stage code changes.

- `LiteLLMClient`: the real client. Validates every response, retries once with the
  validation error, and records tokens, cost and latency per role.
- `FakeLLM`: scripted responses per role, so stage tests never call a model.
"""

import json
import os
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, TypedDict, TypeVar

import litellm
from pydantic import BaseModel, ValidationError

from study_agent.config import ModelConfig, Profile, Role, Settings

litellm.suppress_debug_info = True

T = TypeVar("T", bound=BaseModel)

LOCAL_CONTEXT = 16384  # tokens; a model's `params.num_ctx` overrides it


class Message(TypedDict):
    role: Literal["system", "user", "assistant"]
    content: str


class LLM(Protocol):
    def complete(self, role: Role, messages: list[Message], response_model: type[T]) -> T: ...


class LLMError(RuntimeError):
    pass


class MissingKeyError(LLMError):
    pass


# --- Usage -----------------------------------------------------------------------------------


@dataclass(frozen=True)
class Call:
    role: Role
    model: str
    input_tokens: int
    output_tokens: int
    cost: float | None  # USD; None when LiteLLM doesn't know the model's price
    seconds: float


@dataclass
class RoleUsage:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost: float = 0.0  # known costs only
    unpriced_calls: int = 0
    seconds: float = 0.0


@dataclass
class Usage:
    calls: list[Call] = field(default_factory=list)

    def by_role(self) -> dict[Role, RoleUsage]:
        totals: dict[Role, RoleUsage] = {}
        for c in self.calls:
            t = totals.setdefault(c.role, RoleUsage())
            t.calls += 1
            t.input_tokens += c.input_tokens
            t.output_tokens += c.output_tokens
            t.seconds += c.seconds
            if c.cost is None:
                t.unpriced_calls += 1
            else:
                t.cost += c.cost
        return totals

    @property
    def cost(self) -> float:
        return sum(c.cost or 0 for c in self.calls)


# --- Real client -----------------------------------------------------------------------------


def missing_keys(config: ModelConfig) -> list[str]:
    """Environment variables the model needs but that aren't set, e.g. ["ANTHROPIC_API_KEY"].

    Base URLs don't count: they have defaults (Ollama on localhost) or come from `api_base`.
    """
    # LiteLLM counts an empty key (`OPENAI_API_KEY=` in .env) as set, so hide empty ones.
    empty = {k: v for k, v in os.environ.items() if k.endswith("_KEY") and not v.strip()}
    for k in empty:
        del os.environ[k]
    try:
        missing = litellm.validate_environment(model=config.model).get("missing_keys", [])
    finally:
        os.environ.update(empty)
    return [k for k in missing if not k.endswith("_API_BASE")]


def extract_json(text: str) -> str:
    """The JSON object in a response, without thinking blocks or Markdown fences around it."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    start, end = text.find("{"), text.rfind("}")
    return text[start : end + 1] if start != -1 and end > start else text.strip()


def schema_instruction(response_model: type[BaseModel]) -> str:
    schema = json.dumps(response_model.model_json_schema())
    return f"Reply with only a JSON object that matches this JSON schema, nothing else:\n{schema}"


# (model=..., messages=..., **kwargs) -> a LiteLLM ModelResponse. Swappable in tests.
Completion = Callable[..., Any]


class LiteLLMClient:
    def __init__(self, models: Profile, completion: Completion = litellm.completion):
        self.models = models
        self.completion = completion
        self.usage = Usage()
        self._checked: set[str] = set()

    @classmethod
    def from_settings(cls, settings: Settings) -> "LiteLLMClient":
        return cls(settings.models())

    def complete(self, role: Role, messages: list[Message], response_model: type[T]) -> T:
        config = self.models[role]
        self._check_environment(role, config)

        messages = list(messages)
        if not litellm.supports_response_schema(model=config.model):
            # Schema enforcement isn't guaranteed for this model: describe it in the prompt too.
            messages.append({"role": "user", "content": schema_instruction(response_model)})

        for attempt in (1, 2):
            text = self._call(role, config, messages, response_model)
            try:
                return response_model.model_validate_json(extract_json(text))
            except ValidationError as e:
                if attempt == 2:
                    raise LLMError(
                        f"the {role} role ({config.model}) returned an invalid "
                        f"{response_model.__name__} twice. Last error:\n{e}"
                    ) from None
                messages += [
                    {"role": "assistant", "content": text},
                    {
                        "role": "user",
                        "content": f"That reply was invalid:\n{e}\n\n"
                        "Reply again with only the corrected JSON object.",
                    },
                ]
        raise AssertionError("unreachable")

    def _call(
        self,
        role: Role,
        config: ModelConfig,
        messages: list[Message],
        response_model: type[BaseModel],
    ) -> str:
        kwargs: dict[str, Any] = {
            "temperature": config.temperature,
            "response_format": response_model,
            "drop_params": True,  # e.g. reasoning models that reject a custom temperature
            "num_retries": 2,  # transient errors: rate limits, timeouts, 5xx
        }
        if config.max_tokens:
            kwargs["max_tokens"] = config.max_tokens
        if config.api_base:
            kwargs["api_base"] = config.api_base
        if config.model.startswith("ollama"):
            kwargs["think"] = False  # local thinking models are ~10x slower; params can enable it
            # Ollama's default context window can be as small as 4K tokens, and it cuts longer
            # prompts silently. The evaluator's prompt (a whole report) already reaches ~3.7K.
            kwargs["num_ctx"] = LOCAL_CONTEXT
        kwargs |= config.params

        start = time.monotonic()
        try:
            response = self.completion(model=config.model, messages=messages, **kwargs)
        except litellm.AuthenticationError:
            raise MissingKeyError(
                f"the {role} role ({config.model}): the provider rejected the API key"
            ) from None
        except litellm.NotFoundError:
            hint = (
                f" Pull it with `ollama pull {config.model.split('/', 1)[1]}`."
                if (config.model.startswith("ollama"))
                else ""
            )
            raise LLMError(f"the {role} role: model {config.model} not found.{hint}") from None
        except litellm.BadRequestError as e:  # e.g. a schema the provider doesn't accept
            raise LLMError(
                f"the {role} role ({config.model}) rejected the request: {e.message}"
            ) from None
        except litellm.APIConnectionError as e:
            where = config.api_base or "its default address"
            hint = " Is Ollama running?" if config.model.startswith("ollama") else ""
            raise LLMError(
                f"the {role} role: can't reach {config.model} at {where}.{hint} ({e})"
            ) from None
        seconds = time.monotonic() - start

        self.usage.calls.append(
            Call(
                role=role,
                model=config.model,
                input_tokens=response.usage.prompt_tokens,
                output_tokens=response.usage.completion_tokens,
                cost=self._cost(response),
                seconds=seconds,
            )
        )
        return response.choices[0].message.content or ""

    def _check_environment(self, role: Role, config: ModelConfig) -> None:
        if config.model in self._checked:
            return
        missing = missing_keys(config)
        if missing:
            raise MissingKeyError(
                f"the {role} role uses {config.model}, which needs {', '.join(missing)}. "
                "Set it in .env, or switch to a profile that doesn't (SA_PROFILE=local)."
            )
        self._checked.add(config.model)

    @staticmethod
    def _cost(response: Any) -> float | None:
        try:
            return litellm.completion_cost(completion_response=response)
        except Exception:  # unknown model price: report it as unpriced rather than as free
            return None


# --- Fake client for tests -------------------------------------------------------------------


@dataclass(frozen=True)
class FakeCall:
    role: Role
    messages: list[Message]
    response_model: type[BaseModel]


class FakeLLM:
    """Returns scripted responses per role, in order. Each response can be a model instance,
    a dict or a JSON string; dicts and strings are validated into the requested type."""

    def __init__(self, responses: dict[Role, list[BaseModel | dict | str]]):
        self.responses = {role: list(queue) for role, queue in responses.items()}
        self.calls: list[FakeCall] = []

    def complete(self, role: Role, messages: list[Message], response_model: type[T]) -> T:
        self.calls.append(FakeCall(role, list(messages), response_model))
        queue = self.responses.get(role)
        if not queue:
            raise AssertionError(f"FakeLLM has no response left for the {role} role")
        response = queue.pop(0)
        if isinstance(response, response_model):
            return response
        if isinstance(response, str):
            return response_model.model_validate_json(response)
        return response_model.model_validate(
            response.model_dump() if isinstance(response, BaseModel) else response
        )
