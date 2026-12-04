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

A run writes its outputs to `outputs/<topic>/`, depending on the brief's `outputs`:

- `report.md`: the cited report, checked against the rubric.
- `cheatsheet.md`: concepts from plain words to definition, a concept map, confusions,
  glossary, self-test and sources, checked for accuracy and jargon.
- `anki.csv`: the self-test and glossary as cards. In Anki (2.1.55 or newer): File → Import,
  pick the file, Import. The deck, note type and tags come from the file; importing a
  regenerated file updates the cards instead of duplicating them.

Its working files go in `runs/<run-id>/`: the rubric, the plan, the evidence, each round's
draft, the evaluations, and `summary.md` (evidence per section, scores per round, the
cheatsheet checks, tokens and cost per model).

### Writing a brief

```markdown
---
topic: Creatine supplementation
goal: Understand how creatine works, how strong the evidence is, and how to dose it safely
outputs: [report, cheatsheet]   # either or both
library: []                     # "all", a list of library sources, or [] for none
web: true                       # let the research agent search papers and the web
rubric: rubric.md               # optional; without one, the planner writes one for you to approve
---
Free notes: what you already know, the angle you want, what to skip.
```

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

## Tracing

Runs can be traced in [LangSmith](https://smith.langchain.com): every stage, every model call
(with its prompt, reply, tokens and cost) and every research tool call, nested as they ran.
Tracing is off by default. To turn it on, create an API key in LangSmith and add it to `.env`:

```bash
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=lsv2_...
# LANGSMITH_PROJECT=study-agent   # the default
```

`uv run sa config` shows whether tracing is on. In LangSmith:

- **Traces**: one per command (`run`, `resume`, `rerun from …`), named after the run ID.
- **Threads**: a run's start, resumes and reruns together, under its run ID.
- **Feedback**: each finished run's metrics, such as `rubric_score`, `citation_problems`,
  `research_reads`, `cheatsheet_words` and `cost_usd`, to compare runs side by side.

Traces include the prompts, and so the passages from your library and the pages the agent
read. To keep them out of LangSmith and send only the structure, timings and token counts,
also set `LANGSMITH_HIDE_INPUTS=true` and `LANGSMITH_HIDE_OUTPUTS=true`.

## Status

Iteration 1 works: cited, rubric-checked reports from the local library. Next: web research
(iteration 2), then the cheatsheet.

## License

MIT
