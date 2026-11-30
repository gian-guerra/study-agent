# study-agent

A study and research agent. Give it a **brief** (a topic, what you want to understand,
and optionally a rubric) and it produces:

- a **cited report**, checked against the rubric, and
- a **cheatsheet** that is easy to absorb: plain explanations first, then precise
  definitions, a glossary, self-test questions, and Anki cards for spaced review.

It researches your own library through
[not-trust-me-bro](https://github.com/gian-guerra/not-trust-me-bro) and the web
(arXiv, Wikipedia, web search), and every claim cites its source.

## How it works

```
Brief ──► Planner ──► (rubric approval) ──► Library RAG ─┐
                                        └─► Web research ┴─► Evidence merge
                                                                │
                                   ┌────────────────────────────┴───────┐
                          Writer ⇄ Evaluator ──► Report        Cheatsheet ⇄ Check
                                                               ──► Markdown + Anki
```

The full design is in [PLAN.md](PLAN.md).

## Setup

study-agent reads your library through not-trust-me-bro, so set that up first: clone it next
to this repo as `../RAG`, start Weaviate and ingest some documents (see its README).

```bash
cd ../RAG && docker compose up -d && cd -
uv sync
cp .env.example .env      # optional: models per role, API keys
uv run sa config          # shows the agent's and the library's settings
uv run pytest             # fast, no model calls
uv run pytest -m llm      # real calls per profile; skips profiles without keys or models
```

## Choosing models

Each phase of the pipeline (planner, researcher, writer, evaluator, cheap jobs) uses its own
model, set by a **profile** in [`models.toml`](src/study_agent/models.toml). Any provider
LiteLLM supports works: local Ollama, OpenAI, Anthropic, Gemini, or an OpenAI-compatible
server.

| Profile | Use it for |
|---|---|
| `local` (default) | Free and private, no API keys |
| `hybrid` | The cloud plans and writes, local models do the bulk work |
| `cloud` | Best quality |

```bash
SA_PROFILE=hybrid uv run sa config            # see which model each phase uses
SA_WRITER_MODEL=openai/gpt-6-luna uv run sa …  # change one phase only
```

For your own profiles, copy `models.toml`, edit it and set `SA_MODELS_FILE`.

## Status

🚧 Planning. Next milestone: cited reports from the local library (`sa run`).

## License

MIT
