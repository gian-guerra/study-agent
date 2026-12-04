"""Observability through LangSmith: one trace per run, with every node, model call and tool.

Off unless `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY` are set, and free when off: the
`@traceable` wrappers only record anything inside an enabled tracing context.

- Graph nodes: LangGraph traces them itself.
- Model calls: `traced_completion` records the messages, the reply, tokens, cost and model.
- Tools and library retrieval: wrapped where they are built (`Toolbox.live`, `Library`).
- Research questions: one span each, so a question's searches and reads sit together.
- Metrics: `log_metrics` attaches the run's scores to its trace as feedback.

A run and its resumes share LangGraph's `thread_id`, so LangSmith groups them as one thread.
Prompts include library passages and fetched pages; `LANGSMITH_HIDE_INPUTS=true` keeps them out.
"""

import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any
from uuid import UUID

import litellm
from langsmith import traceable, tracing_context
from langsmith.run_trees import get_cached_client

DEFAULT_PROJECT = "study-agent"


def project() -> str:
    return os.environ.get("LANGSMITH_PROJECT", "").strip() or DEFAULT_PROJECT


def _flag_on() -> bool:
    return os.environ.get("LANGSMITH_TRACING", "").strip().lower() == "true"


def enabled() -> bool:
    return _flag_on() and bool(os.environ.get("LANGSMITH_API_KEY", "").strip())


def configure() -> bool:
    """Called once at startup. Without a key, `LANGSMITH_TRACING=true` would make LangSmith
    try (and warn) on every call: turn it off instead. Returns True when that happened, so
    `sa config` can say why tracing is off."""
    if enabled():
        os.environ.setdefault("LANGSMITH_PROJECT", DEFAULT_PROJECT)
        return False
    missing_key = _flag_on()
    os.environ["LANGSMITH_TRACING"] = "false"
    return missing_key


@contextmanager
def tracing(profile: str) -> Iterator[None]:
    """The tags and metadata every trace of a run command carries."""
    on = enabled()
    with tracing_context(
        enabled=on,
        project_name=project() if on else None,
        tags=["study-agent", f"profile:{profile}"],
        metadata={"profile": profile},
    ):
        yield


# --- Model calls -----------------------------------------------------------------------------


def _llm_inputs(inputs: dict) -> dict:
    hidden = ("completion", "drop_params", "num_retries")
    shown = {k: v for k, v in inputs.items() if k not in hidden}
    if (response_format := shown.get("response_format")) is not None:
        shown["response_format"] = getattr(response_format, "__name__", str(response_format))
    return shown


def usage_metadata(response: Any) -> dict:
    """Tokens and cost in the shape LangSmith adds up per run."""
    u = response.usage
    usage = {
        "input_tokens": u.prompt_tokens,
        "output_tokens": u.completion_tokens,
        "total_tokens": u.prompt_tokens + u.completion_tokens,
    }
    try:
        usage["total_cost"] = litellm.completion_cost(completion_response=response)
    except Exception:  # unknown price: leave it out rather than report it as free
        pass
    return usage


def _llm_outputs(response: Any) -> dict:
    message = response.choices[0].message
    return {
        "choices": [{"message": {"role": "assistant", "content": message.content or ""}}],
        "usage_metadata": usage_metadata(response),
    }


@traceable(
    run_type="llm", name="completion", process_inputs=_llm_inputs, process_outputs=_llm_outputs
)
def traced_completion(completion: Callable[..., Any], model: str, messages: list, **kwargs):
    return completion(model=model, messages=messages, **kwargs)


def llm_extra(role: str, model: str) -> dict:
    """`langsmith_extra` for one model call: named after the role, priced by model."""
    provider, _, name = model.partition("/")
    return {
        "name": role,
        "metadata": {"ls_provider": provider, "ls_model_name": name or model, "role": role},
    }


# --- Tools -----------------------------------------------------------------------------------


def _page_outputs(page: Any) -> dict:
    """A fetched page can be a whole PDF: keep the trace readable."""
    text = page.text
    return {
        "source": page.source,
        "chars": len(text),
        "text": text if len(text) <= 3000 else text[:3000] + " […]",
        "next_start": page.next_start,
    }


def tool(name: str, fn: Callable, pages: bool = False) -> Callable:
    kwargs = {"process_outputs": _page_outputs} if pages else {}
    return traceable(run_type="tool", name=name, **kwargs)(fn)


def retriever_outputs(chunks: list) -> dict:
    """LangSmith shows a retriever's documents when they come in this shape."""
    return {
        "documents": [
            {
                "page_content": c.text,
                "type": "Document",
                "metadata": {"source": c.citation, "score": c.score},
            }
            for c in chunks
        ]
    }


# --- Metrics ---------------------------------------------------------------------------------


def log_metrics(trace_id: UUID, metrics: dict[str, float]) -> None:
    """Attach the run's metrics to its trace, so runs can be compared and charted in LangSmith.
    Waits for the trace to be sent first: feedback needs its run to exist."""
    from langchain_core.tracers.langchain import wait_for_all_tracers

    wait_for_all_tracers()
    client = get_cached_client()
    client.flush()
    for key, value in metrics.items():
        client.create_feedback(run_id=trace_id, trace_id=trace_id, key=key, score=value)
