from types import SimpleNamespace
from typing import TypedDict
from uuid import uuid4

import pytest
from langchain_core.tracers.langchain import wait_for_all_tracers
from langgraph.graph import END, START, StateGraph
from langsmith import Client, tracing_context
from pydantic import BaseModel

from study_agent import tracing
from study_agent.config import ModelConfig
from study_agent.llm import Call, LiteLLMClient, Usage
from study_agent.state import Evaluation, ResearchReport, SheetCheck, SheetFix
from study_agent.summary import run_metrics
from study_agent.tools import Page
from study_agent.tracing import retriever_outputs, tool


class Recorder(Client):
    """A LangSmith client that keeps the runs instead of sending them."""

    def __init__(self):
        super().__init__(api_key="test", api_url="http://127.0.0.1:9", auto_batch_tracing=False)
        self.seen: dict = {}

    def create_run(self, name, inputs, run_type, **kwargs):
        self.seen[kwargs["id"]] = {
            "name": name,
            "run_type": run_type,
            "parent": kwargs.get("parent_run_id"),
            "inputs": inputs,
            "outputs": kwargs.get("outputs"),
            "metadata": (kwargs.get("extra") or {}).get("metadata", {}),
        }

    def update_run(self, run_id, **kwargs):
        self.seen.setdefault(run_id, {})["outputs"] = kwargs.get("outputs")


class Answer(BaseModel):
    answer: str


def completion(model, messages, **kwargs):
    message = SimpleNamespace(content='{"answer": "ATP"}')
    usage = SimpleNamespace(prompt_tokens=10, completion_tokens=3)
    return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=usage)


def llm() -> LiteLLMClient:
    client = LiteLLMClient({"writer": ModelConfig(model="openai/gpt-6-luna")}, completion)
    client._checked.add("openai/gpt-6-luna")  # no key check in tests
    return client


class S(TypedDict, total=False):
    answer: str


def graph(client: LiteLLMClient):
    def write(state: S) -> S:
        messages = [{"role": "user", "content": "What does creatine recycle?"}]
        return {"answer": client.complete("writer", messages, Answer).answer}

    g = StateGraph(S)
    g.add_node("write", write)
    g.add_edge(START, "write")
    g.add_edge("write", END)
    return g.compile()


def by_name(recorder: Recorder, name: str) -> dict:
    return next(r for r in recorder.seen.values() if r.get("name") == name)


def test_model_calls_nest_under_their_node_with_tokens_and_model():
    recorder, trace_id = Recorder(), uuid4()
    with tracing_context(enabled=True, client=recorder, project_name="test"):
        graph(llm()).invoke({}, {"run_id": trace_id, "run_name": "run X"})
    wait_for_all_tracers()

    root = recorder.seen[trace_id]
    node, call = by_name(recorder, "write"), by_name(recorder, "writer")
    assert root["name"] == "run X"
    assert call["run_type"] == "llm"
    assert call["parent"] in recorder.seen and call["parent"] != trace_id  # under the node
    assert node["run_type"] == "chain"
    assert call["outputs"]["usage_metadata"] == {
        "input_tokens": 10,
        "output_tokens": 3,
        "total_tokens": 13,
    }
    assert call["outputs"]["choices"][0]["message"]["content"] == '{"answer": "ATP"}'
    assert call["metadata"]["ls_model_name"] == "gpt-6-luna"
    assert call["metadata"]["ls_provider"] == "openai"
    assert call["inputs"]["messages"][0]["content"] == "What does creatine recycle?"
    assert call["inputs"]["response_format"] == "Answer"
    assert "completion" not in call["inputs"]


def test_nothing_is_recorded_when_tracing_is_off():
    recorder = Recorder()
    with tracing_context(enabled=False, client=recorder):
        assert graph(llm()).invoke({})["answer"] == "ATP"
    wait_for_all_tracers()
    assert recorder.seen == {}


def test_tools_are_traced_and_long_pages_cut():
    recorder = Recorder()
    source = {"kind": "web", "title": "A page", "url": "https://example.org"}
    fetch = tool("fetch_page", lambda url: Page(source=source, text="x" * 5000), pages=True)
    with tracing_context(enabled=True, client=recorder, project_name="test"):
        page = fetch("https://example.org")
    assert len(page.text) == 5000  # the tool's caller still gets everything

    run = by_name(recorder, "fetch_page")
    assert run["run_type"] == "tool"
    assert run["outputs"]["chars"] == 5000
    assert run["outputs"]["text"].endswith("[…]") and len(run["outputs"]["text"]) < 3100


def test_retriever_outputs_are_documents():
    chunk = SimpleNamespace(text="Stored in muscle.", citation="book.pdf, p. 3", score=1)
    assert retriever_outputs([chunk]) == {
        "documents": [
            {
                "page_content": "Stored in muscle.",
                "type": "Document",
                "metadata": {"source": "book.pdf, p. 3", "score": 1},
            }
        ]
    }


@pytest.mark.parametrize(
    ("env", "on"),
    [
        ({}, False),
        ({"LANGSMITH_TRACING": "true"}, False),  # no key
        ({"LANGSMITH_TRACING": "true", "LANGSMITH_API_KEY": "  "}, False),
        ({"LANGSMITH_TRACING": "false", "LANGSMITH_API_KEY": "k"}, False),
        ({"LANGSMITH_TRACING": "TRUE", "LANGSMITH_API_KEY": "k"}, True),
    ],
)
def test_enabled_needs_the_flag_and_a_key(monkeypatch, env, on):
    for name in ("LANGSMITH_TRACING", "LANGSMITH_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    assert tracing.enabled() is on


def test_project_defaults_to_study_agent(monkeypatch):
    monkeypatch.delenv("LANGSMITH_PROJECT", raising=False)
    assert tracing.project() == "study-agent"
    monkeypatch.setenv("LANGSMITH_PROJECT", "exams")
    assert tracing.project() == "exams"


def test_run_metrics():
    usage = Usage(
        [
            Call("writer", "m", 100, 50, 0.01, 2.0),
            Call("evaluator", "m", 100, 50, None, 1.5),
        ]
    )
    evaluation = Evaluation(
        scores=[
            {"criterion": "a", "score": 8, "justification": "x"},
            {"criterion": "b", "score": 7, "justification": "y"},
        ],
        unsupported=1,
        uncited_claims=2,
    )
    state = {
        "evidence": [object()] * 12,
        "research_report": ResearchReport(searches=9, reads=4, tool_errors=1),
        "evaluations": [evaluation, evaluation],
        "cheatsheet_checks": [
            SheetCheck(fixes=[SheetFix(target="extras", fix="cut it")], words=1200)
        ],
    }
    assert run_metrics(state, usage) == {
        "cost_usd": 0.01,
        "model_calls": 2,
        "model_seconds": 3.5,
        "evidence_claims": 12,
        "research_searches": 9,
        "research_reads": 4,
        "research_tool_errors": 1,
        "rubric_score": 7.5,
        "citation_problems": 3,
        "revision_rounds": 2,
        "cheatsheet_open_fixes": 1,
        "cheatsheet_words": 1200,
    }


def test_run_metrics_leave_out_stages_that_did_not_run():
    assert run_metrics({}, Usage()) == {"cost_usd": 0, "model_calls": 0, "model_seconds": 0}


def test_configure_turns_tracing_off_without_a_key(monkeypatch):
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.delenv("LANGSMITH_API_KEY", raising=False)
    assert tracing.configure() is True  # tracing was asked for: `sa config` warns
    assert tracing.enabled() is False

    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    assert tracing.configure() is False


def test_configure_keeps_tracing_with_a_key(monkeypatch):
    monkeypatch.delenv("LANGSMITH_PROJECT", raising=False)  # configure sets its default
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("LANGSMITH_API_KEY", "k")
    assert tracing.configure() is False
    assert tracing.enabled() is True
