# Study Agent — Plan

A general-purpose study and research agent. I give it a **brief**: a topic, what I want
to understand, and optionally a rubric. It researches my own library and the web, then
produces:

1. a **cited report** that is checked against the rubric, and
2. a **cheatsheet** that is easy to absorb, with self-test questions and Anki cards for
   spaced review.

Example uses:
- **Self-directed research:** "How does creatine work, and what does the evidence say?"
- **Learning a field:** "Operating systems: process scheduling"
- **Online courses and degree units:** ingest the course material, then run one brief
  per module

It is a **workflow with one agentic step**, not a multi-agent system. The stages always
run in the same order. Only the web research step decides for itself which tools to call
and when to stop.

## The brief

```markdown
---
topic: Creatine supplementation
goal: Understand the mechanism, the strength of the evidence, dosing and safety
outputs: [report, cheatsheet]     # or just [cheatsheet]
library: [nutrition-books]         # not_trust_me_bro sources to search; [] = none
web: true                          # allow the research agent
rubric: rubric.md                  # optional; generated if missing
---
Anything else: angle, depth, what I already know, what to skip.
```

- **Rubric given** (a course assignment or online course): it is used as is.
- **No rubric** (self-directed topics): the planner writes one from the goal, then
  **pauses so I can edit it** before any research starts. This is the cheapest point to
  steer the whole run.

## Design decisions

| Decision | Why |
|---|---|
| Research stages return **evidence**, not drafts | Merging two full drafts loses citations and causes repetition, and it costs extra writing passes. One writer working from merged evidence is cheaper and more coherent. |
| The rubric shapes the **plan** and is used again by the **evaluator** | Structural gaps get fixed in the outline, before any text is written. |
| A generated rubric is **approved by me** before research | A vague rubric leads to a vague report. Editing about ten lines up front is cheaper than editing a whole report afterwards. |
| The cheatsheet is built from **merged evidence**, not from the report | The report only covers what the rubric asks for. The evidence covers the whole topic and keeps its citations. |
| **Cheatsheet-only mode** | When I just want to learn something, the writer loop is unnecessary work. The study branch can run without it. |
| Every cheatsheet ends with **self-test questions and an Anki export** | Rereading is a low-utility study method. Retrieval practice and spaced review are what make the material stick. |
| `not_trust_me_bro` stays a **retrieval library**. All study outputs live **here** | The RAG does one job: grounded, cited answers from my library. Cheatsheets need web evidence too, which only this project has. |
| **No shared library package** (yet) | A third package only pays off when a second project needs the same code. Until then it adds versioning work for nothing. Extract one if that happens. |
| Models are chosen per **role**, through **profiles** | The stages are roles, not separate systems. Each role (planner, researcher, writer, evaluator, cheap) gets its own model, so cost goes where quality shows. See "Model configuration". |
| LiteLLM is the provider layer, with no adapters of our own | It already speaks to Ollama, OpenAI, Anthropic, Gemini and OpenAI-compatible servers. `not_trust_me_bro` uses it too. Writing a wrapper per provider would duplicate it. |
| LangGraph for orchestration | Gives typed shared state, parallel branches, bounded loops and the **interrupt** used for rubric approval. |
| The style pass is **optional** and shapes voice only | It is useful for notes and essays I keep. Turn it off for cheatsheets and quick research. |

## Model configuration

Three layers, each with one job:

| Layer | Job | Where |
|---|---|---|
| **Provider** | Turn `"provider/model"` into the right API call | LiteLLM |
| **Role → model** | Say which model, temperature, max tokens and `api_base` each phase uses | Profiles in `models.toml`, chosen with `SA_PROFILE` |
| **Stage interface** | Stages ask for a role and a response type, never a model or a provider | The `LLM` protocol (PER-20) |

- **Built-in profiles:** `local` (default: everything on Ollama, free, no keys), `hybrid`
  (cloud planner and writer, local bulk work) and `cloud` (best quality).
- **Profile format:** a `default` table plus per-role tables that only contain the keys
  they change. Unknown roles or keys are errors, so a typo can't silently fall back to
  the default.
- **One-off changes:** `SA_<ROLE>_MODEL` replaces one role's model without writing a
  profile. It drops that role's `api_base` and `params`, because those belonged to the
  previous provider.
- **Own profiles:** copy `models.toml`, edit it, and set `SA_MODELS_FILE`.
- **Cost:** the LLM client (PER-20) records tokens and cost per role, so the evaluation
  set (PER-37) can show which role is worth upgrading.

## Pipeline

```mermaid
flowchart LR
    brief[/"Brief: topic, goal, optional rubric"/] --> planner["1. Planner"]
    planner --> generated{"Rubric generated?"}
    generated -->|"Yes"| approval["1b. I approve or edit"]
    generated -->|"No"| libraryRag
    generated -->|"No"| researchAgent
    approval --> libraryRag["2a. Library RAG"]
    approval --> researchAgent[["2b. Research agent"]]
    libraryRag <--> library[("not_trust_me_bro")]
    researchAgent <--> webTools{{"papers, arXiv, Wikipedia, web"}}
    libraryRag --> merge["3. Evidence merge"]
    researchAgent --> merge

    subgraph reportBranch ["Report branch"]
        writer["4. Writer"] --> evaluator["5. Evaluator"]
        evaluator --> passCheck{"Score met or 3 rounds?"}
        passCheck -->|"No, fixes"| writer
        passCheck -->|"Yes"| stylePass["6. Style pass (optional)"]
        stylePass --> preserve{"7. Claims intact?"}
    end

    subgraph studyBranch ["Study branch"]
        cheatsheet["S1. Cheatsheet"] --> sheetCheck{"S2. Accurate, jargon defined?"}
        sheetCheck -->|"No, fixes"| cheatsheet
    end

    merge --> writer
    merge --> cheatsheet
    preserve --> reportOut[/"Cited report"/]
    sheetCheck -->|"Yes"| sheetOut[/"Cheatsheet + Anki cards"/]
```

```
Brief (topic, goal, optional rubric)
        │
   [1] Planner ── requirements, rubric if missing, outline, research questions
        │
   [1b] Rubric approval ── only when the rubric was generated (I edit or approve it)
        │
   ┌────┴─────┐                 (parallel)
[2a] Library RAG         [2b] Research agent (tool loop)
     not_trust_me_bro         papers · arXiv · Wikipedia · web
   └────┬─────┘
        │  evidence notes + sources
   [3] Evidence merge ── dedupe, flag conflicts, map to outline, mark gaps
        │
   ┌────┴────────────────────────────────┐        (parallel)
   │  REPORT BRANCH (if "report")        │  STUDY BRANCH (if "cheatsheet")
   [4] Writer ── one draft, cited        [S1] Cheatsheet
        │                                     │
   [5] Evaluator ── rubric scores        [S2] Check ── accurate? every term defined?
        │   └── below threshold and           │   └── fail → back to [S1] (max 2 rounds)
        │       rounds < 3 → back to [4]      │
   [6] Style pass (optional)             <slug>.md + <slug>.anki.csv
        │                                     │
   [7] Preservation check                     │
        └──────────────┬──────────────────────┘
                       │
   Report + cheatsheet + run summary (scores, sources, open gaps, cost)
```

## Shared state

```python
class State(TypedDict):
    brief: Brief                  # topic, goal, outputs, library, web, notes
    rubric: list[Criterion]       # name, description, weight, levels
    rubric_generated: bool        # true → pause for approval
    plan: Plan                    # requirements, outline sections, research questions
    library_evidence: list[Evidence]
    web_evidence: list[Evidence]
    evidence: list[Evidence]      # merged, each tagged with outline section(s)
    draft: str
    evaluation: Evaluation        # per-criterion score, fixes, total
    revision_round: int
    styled_draft: str
    cheatsheet: Cheatsheet
    summary: RunSummary

class Evidence(BaseModel):
    claim: str                    # one fact or argument
    quote: str | None             # exact supporting passage
    source: Source                # title, author, year, url/doc+page, kind (library|arxiv|wiki|web)
    evidence_level: str | None    # e.g. meta-analysis, RCT, textbook, blog (for empirical topics)
    sections: list[str]           # outline section ids it supports
    confidence: Literal["high", "medium", "low"]
```

Every LLM stage returns **structured output** that is validated with Pydantic, so a bad
response fails loudly instead of passing garbage to the next stage.

## Stages

### 1. Planner
- **Input:** the brief and, if provided, the rubric.
- **Does:** extracts the requirements, writes a rubric if none was given (4–6 weighted
  criteria derived from the goal), builds an outline in which each section names the
  criteria it serves, and writes 5–10 research questions per section.
- **Check:** every rubric criterion is covered by at least one section.

### 1b. Rubric approval (only for generated rubrics)
- A LangGraph interrupt. It saves `rubric.md` to the run folder and waits until I edit or
  approve it, then resumes.

### 2a. Library RAG
- Calls `not_trust_me_bro`'s `Retriever.retrieve()` for each research question, limited to
  the sources the brief names, and turns the retrieved chunks into `Evidence` with page
  citations.
- **Only an adapter is needed here.** Retrieval itself stays in the RAG repo.
- Skipped when `library: []`.

### 2b. Research agent (the only agentic step)
- **Tools:** `paper_search` (Europe PMC: medicine, nutrition, psychology), `arxiv_search`
  (physics, CS, maths), `wikipedia_lookup`, `web_search` (Tavily), `fetch_page` (HTML, PDF
  with page markers, open-access papers as JATS XML). arXiv alone can't serve health
  briefs: it has nothing on creatine.
- **Loop:** for each research question, search, read and extract `Evidence`, then stop once
  the question is answered or a budget is hit (8 tool calls per question and 150 per run
  by default; each question gets its share of what's left).
- **How:** every step is a structured decision (`{"action": "read", "hit": 3}`) through the
  same `complete()` as the other stages, not provider tool calling: it works on any model,
  local ones included, and tests run on `FakeLLM`. The agent reads numbered search results
  only, so each claim keeps the index's title, authors and year. Reads reuse the library
  extraction and quote check; the agent sees a short list of the claims each read gave.
- **Rules:** Wikipedia is used for orientation only and is never cited as the final
  source. Prefer primary sources. For empirical topics such as health or nutrition,
  prefer systematic reviews and meta-analyses and record `evidence_level`. Every claim
  needs a URL.
- Skipped when `web: false`.

### 3. Evidence merge
- Runs once both evidence branches (library and research, in parallel) are done.
- Removes duplicate claims (embedding similarity ≥ 0.90) and keeps the strongest source for
  each: a verified quote, then my library (course material), then the evidence level, then
  papers over websites.
- Flags conflicts between sources instead of silently resolving them, so that the writer
  can discuss them. Embeddings pick candidate pairs (related, not duplicates, different
  sources); the evaluator model decides which contradict, one call per section.
- Maps each item to outline sections and marks sections with no evidence as **gaps**.

## Report branch

### 4. Writer
- **Input:** outline, evidence grouped by section, requirements and, on later rounds, the
  evaluator's fixes.
- **Rules:** may only make claims backed by evidence, cites inline, and writes
  "[GAP: …]" instead of inventing support.
- On a revision round it **edits** the existing draft according to the fixes, rather than
  rewriting it from scratch.

### 5. Evaluator (evaluator–optimizer loop)
- Scores each rubric criterion separately and quotes the part of the draft that justifies
  each score.
- Returns concrete fixes ("Section 3 states X without evidence; use Evidence #12"), not
  general advice.
- **Loop exit:** weighted score ≥ target, **or** 3 rounds, **or** an improvement under
  2 points since the last round (diminishing returns).
- Uses a different prompt and, ideally, a different model from the writer, which reduces
  self-agreement bias.

### 6. Style pass (optional, on hold)

> **On hold (30 Nov 2026).** The focus is the report itself, with all the evidence. Stages 6
> and 7 stay designed here but aren't built until this is picked up again.

- **One-time setup:** from 3–5 samples of my own writing, extract a style guide covering
  sentence length, typical connectors, tone and vocabulary. Store it in `style/`.
- **Each run:** rewrite the text using the guide plus 2 samples as few-shot examples, and
  keep every claim and citation.

### 7. Preservation check
- Compares the claims and citations in the draft before and after the style pass.
- If anything is lost or changed in meaning, it reverts that paragraph to the
  pre-style version and flags it.

## Study branch

Runs in parallel with the report branch as soon as the evidence merge is done, and runs
on its own in cheatsheet-only mode. It doesn't depend on the draft, so a failure in the
writer loop doesn't block it.

### S1. Cheatsheet
- **Input:** topic, merged evidence, and the outline as a hint for which concepts matter
  most.
- **Format (one or two pages, Markdown):**
  1. **The topic in one sentence**
  2. **Key concepts**, each built up in a fixed order, from easy to precise:
     plain explanation → analogy → precise technical definition → tiny example →
     why it matters
  3. **How the concepts connect:** a short chain or a small Mermaid diagram
  4. **Common confusions:** "X is not Y because…"
  5. **Glossary:** every technical term, defined the first time it appears
  6. **Self-test:** 5–10 questions, with answers at the end, not inline
  7. **Sources:** document and page, or URL, for each concept
- **Also outputs** `<slug>.anki.csv` (front, back, source) from the self-test and
  glossary, ready to import into Anki.

### S2. Cheatsheet check
- **Accuracy:** every technical definition and example matches a cited evidence item. The
  evaluator model checks each concept against the evidence it was written from:
  oversimplified, unsupported or wrong.
- **Coverage:** every outline section with evidence is drawn on by a concept (code, from
  each concept's evidence → its sections). Criteria are covered through their sections.
- **Readability:** in code, no glossary term in "in plain words", no concept named before
  it is explained, at most ~1,100 words (two pages). The evaluator lists jargon missing from
  the glossary and self-test questions that only test recall.
- On failure, sends specific fixes back to S1, with a maximum of 2 rounds. Fixes are
  targeted: a concept fix rewrites that concept only, glossary and self-test fixes rerun
  the extras, an uncovered section gets a new concept from its own evidence.

## Relationship with `not_trust_me_bro`

| Repo | Owns |
|---|---|
| [`not_trust_me_bro`](https://github.com/gian-guerra/not-trust-me-bro) | Ingestion, retrieval, citations, grounded Q&A over my library |
| `study-agent` (this project) | Briefs, rubrics, web research, reports, cheatsheets, Anki export, orchestration |

- **Changes needed in the RAG repo:** none for the code. Its roadmap item
  "Study tools: summaries, flashcards, quizzes" moves here, so one of the two roadmaps
  should drop it to avoid planning the same feature twice.
- **Public API this project depends on:** `open_rag`, `Rag.ingest()`, `Rag.sources()` and
  `Retriever.retrieve()`. Keep these stable.
- **Dependency, while developing both:** use a local editable path, so changes in the
  RAG repo are picked up immediately.
  ```toml
  [tool.uv.sources]
  not-trust-me-bro = { path = "../RAG", editable = true }
  ```
- **Once the API is stable:** switch to a Git dependency pinned to a tag.
  ```toml
  [tool.uv.sources]
  not-trust-me-bro = { git = "https://github.com/gian-guerra/not-trust-me-bro", tag = "v0.2.0" }
  ```
- Both projects share one Weaviate instance (the RAG `docker-compose.yml`) and the same
  embedding model settings. Otherwise this project would query a collection with
  mismatched vectors.
- **Adding course material** (an online course or degree unit) is done with the RAG's own
  `ntmb ingest`. This project only reads from the library.

## Project layout

```
study-agent/
├── PLAN.md
├── pyproject.toml          # depends on not_trust_me_bro
├── src/study_agent/
│   ├── brief.py            # parse brief front matter + body
│   ├── state.py            # State, Evidence, Plan, Evaluation, Cheatsheet models
│   ├── graph.py            # LangGraph wiring, branches, rubric interrupt
│   ├── tracing.py          # LangSmith tracing and run metrics (optional)
│   ├── stages/
│   │   ├── planner.py
│   │   ├── library_rag.py  # adapter over not_trust_me_bro.Retriever
│   │   ├── research.py     # tool-using agent
│   │   ├── merge.py
│   │   ├── writer.py
│   │   ├── evaluator.py
│   │   ├── style.py
│   │   ├── preserve.py
│   │   ├── cheatsheet.py
│   │   └── cheatsheet_check.py
│   ├── exports/anki.py
│   ├── tools/              # europepmc, arxiv, wikipedia, web search, fetch
│   ├── prompts/            # one .md prompt per stage
│   └── cli.py              # `sa run brief.md`, `sa cheatsheet brief.md`
├── briefs/                 # my briefs and rubrics
├── outputs/                # <slug>/report.md, cheatsheet.md, anki.csv (kept)
├── style/                  # my writing samples + extracted guide
├── runs/                   # one folder per run: state snapshots per stage
└── tests/
```

Saving a **state snapshot after every stage** to `runs/` means any stage can be re-run
on its own while debugging, without paying for the whole pipeline again.

## Observability

Optional tracing in LangSmith (`tracing.py`), off unless `LANGSMITH_TRACING` and
`LANGSMITH_API_KEY` are set. LangGraph traces the nodes; the LiteLLM calls, the research
tools and library retrieval are wrapped with `@traceable`, so one trace shows every stage,
model call (tokens, cost, model) and tool call, nested. Each research question gets its own
span. A finished run's headline numbers (`run_metrics`) go to its trace as feedback, which
is where the evaluation set (milestone 5) compares runs. `summary.md` stays the offline
record: tracing adds detail, it doesn't replace it.

## Build order

Each milestone works end to end before the next one starts. The report is the core
product, so it comes first. Its writer and evaluator loop is also the riskiest part and
the one that tests the rubric design.

1. **Cited report from my library:** brief parsing, planner (including the generated
   rubric and the approval pause), the library RAG adapter, evidence merge, the writer
   and the evaluator loop. `sa run` works for any topic I have material on.
2. **Research agent + cross-source merge:** topics with nothing in my library, such as
   creatine, now work too.
3. **Study branch:** cheatsheet, cheatsheet check and Anki export, running in parallel
   with the report branch. `sa cheatsheet` runs it on its own.
4. **Style pass + preservation check** (optional). *On hold: not built for now.*
5. **Evaluation set:** 3–5 topics I already know well, so I can judge accuracy myself.
   Track rubric score, citation validity (does each cited passage really say that?),
   cheatsheet self-test quality and cost per run.
6. **Polish:** per-run cost and latency report, and caching of tool calls.

## Risks

| Risk | Mitigation |
|---|---|
| Hallucinated or wrong citations | The writer and cheatsheet may only cite `Evidence` items. Spot-check that each quote exists in its source. |
| A generated rubric is shallow or misses what I care about | The approval pause, plus examples of good rubrics in the planner prompt. |
| Weak web sources on empirical topics (health, nutrition) | Prefer reviews and meta-analyses, record `evidence_level`, and show it in the cheatsheet. |
| The evaluator grades its own work too generously | Use a separate prompt and model, require quoted justification, and calibrate it against topics I know well. |
| The cheatsheet oversimplifies until it is wrong | Every simple explanation is followed by the precise definition, and S2 checks both against evidence. |
| Research agent runs on and on, or drifts off topic | Hard budgets on tool calls, plus questions tied to outline sections. |
| Style pass changes meaning | The preservation check (stage 7). |
| The RAG repo's API changes and breaks this project | Pin to a tag once stable, and add one integration test that calls `retrieve()`. |
| Cost grows with revision rounds | Round caps, a cheap model for scoring, snapshot reuse and cheatsheet-only mode. |
| Used for graded coursework | Follow the course's AI-use policy and disclose where required. |
