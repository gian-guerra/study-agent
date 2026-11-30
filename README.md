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

## Running

```bash
uv run sa plan briefs/examples/social-status.md    # preview the rubric and plan, saves nothing
uv run sa run briefs/examples/social-status.md     # the whole pipeline
uv run sa resume <run-id>                          # continue after approving a generated rubric
uv run sa rerun <run-id> --from writer             # a new run from a stage of an old one
```

A run writes the report to `outputs/<topic>/report.md`. Its working files go in
`runs/<run-id>/`: the rubric, the plan, the evidence, each round's draft, the evaluations,
and `summary.md` (evidence per section, scores per round, tokens and cost per model).

`rerun` reuses everything before the stage you name, with the models of the current
settings. It's the cheap way to compare models: `SA_PROFILE=cloud uv run sa rerun <run-id>
--from writer` writes from the evidence a local run already found.

## Choosing models

Each phase of the pipeline (planner, researcher, writer, evaluator, cheap jobs) uses its own
model, set by a **profile** in [`models.toml`](src/study_agent/models.toml). Any provider
LiteLLM supports works: local Ollama, OpenAI, Anthropic, Gemini, or an OpenAI-compatible
server.

| Profile | Use it for |
|---|---|
| `local` (default) | Free and private, no API keys |
| `openai` | GPT-6 Luna for every phase: a whole report for cents |
| `hybrid` | The cloud plans and writes, local models do the bulk work |
| `cloud` | Best quality |

```bash
SA_PROFILE=hybrid uv run sa config            # see which model each phase uses
SA_WRITER_MODEL=openai/gpt-6-luna uv run sa …  # change one phase only
```

For your own profiles, copy `models.toml`, edit it and set `SA_MODELS_FILE`.

## Status

Iteration 1 works: cited, rubric-checked reports from the local library. Next: web research
(iteration 2), then the cheatsheet.

## License

MIT
