"""The research agent: for each research question, decide what to search and read, and
when to stop. The only agentic step of the pipeline.

Each step is a structured decision (`Step`) through the same `LLM.complete` as every other
stage, so it works with any provider, local models included, and tests run on `FakeLLM`.
The agent can only read a numbered search result, never a URL of its own, so every claim
keeps the title, authors and year the index gave (PDF metadata can be junk).

Reading reuses the library stage's extraction: the cheap model turns the text into claims
with exact quotes, and each quote is checked against what was read. The agent only sees a
short summary of what each read produced, which keeps its context small.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

import httpx
from langsmith import trace
from pydantic import model_validator

from study_agent.llm import LLM, Message
from study_agent.prompts import load_prompt
from study_agent.stages.library_rag import Extraction, quote_in
from study_agent.state import Brief, Evidence, Model, Plan, ResearchReport, Section
from study_agent.tools import Hit, Page, ToolError
from study_agent.tools.arxiv import arxiv_search
from study_agent.tools.europepmc import paper_search
from study_agent.tools.web import fetch_page, web_search
from study_agent.tools.wikipedia import wikipedia_lookup
from study_agent.tracing import tool

SEARCHES = {
    "paper_search": "peer-reviewed papers and preprints (Europe PMC: medicine, nutrition, "
    "psychology, biology)",
    "arxiv_search": "arXiv preprints (computer science, physics, maths)",
    "web_search": "the web (official sites, documentation, news)",
}
WIKIPEDIA_PREVIEW = 1500  # characters of an article shown to the agent

Action = Literal["paper_search", "arxiv_search", "web_search", "wikipedia_lookup", "read", "done"]


class Step(Model):
    thought: str = ""
    action: Action
    query: str = ""
    hit: int | None = None

    @model_validator(mode="after")
    def _arguments(self) -> "Step":
        if self.action == "read" and self.hit is None:
            raise ValueError("a read needs `hit`: the number n of a search result H<n>")
        if self.action not in ("read", "done") and not self.query.strip():
            raise ValueError(f"{self.action} needs a `query`")
        return self


@dataclass
class Toolbox:
    """The tools the agent may use. Tests pass fakes; `live` builds the real ones."""

    search: dict[str, Callable[[str], list[Hit]]]
    wikipedia: Callable[[str], Page]
    fetch: Callable[[str], Page]

    @classmethod
    def live(cls, client: httpx.Client, web: bool) -> "Toolbox":
        search = {
            "paper_search": tool("paper_search", lambda query: paper_search(client, query)),
            "arxiv_search": tool("arxiv_search", lambda query: arxiv_search(client, query)),
        }
        if web:  # only with a Tavily key
            search["web_search"] = tool("web_search", lambda query: web_search(client, query))
        return cls(
            search=search,
            wikipedia=tool(
                "wikipedia_lookup", lambda query: wikipedia_lookup(client, query), pages=True
            ),
            fetch=tool("fetch_page", lambda url: fetch_page(client, url), pages=True),
        )


@dataclass
class _Run:
    """What the agent has found so far, across questions."""

    toolbox: Toolbox
    llm: LLM
    brief: Brief
    report: ResearchReport = field(default_factory=ResearchReport)
    evidence: list[Evidence] = field(default_factory=list)
    pages: dict[str, Page] = field(default_factory=dict)  # fetched once per run


def gather_web_evidence(
    brief: Brief,
    plan: Plan,
    llm: LLM,
    toolbox: Toolbox,
    steps_per_question: int = 8,
    max_steps: int = 150,
) -> tuple[list[Evidence], ResearchReport]:
    run = _Run(toolbox, llm, brief)
    questions = [(s, q) for s in plan.sections for q in s.questions]
    for n, (section, question) in enumerate(questions):
        left = max_steps - run.report.steps
        if left <= 0:
            run.report.skipped.append(question)
            continue
        # This question's share of what's left, so the last sections still get some.
        budget = min(steps_per_question, max(2, left // (len(questions) - n)), left)
        with trace(f"research: {question}", "chain", inputs={"question": question}):
            _research(run, section, question, budget)
    return run.evidence, run.report


def _research(run: _Run, section: Section, question: str, budget: int) -> None:
    run.report.questions += 1
    tools = "\n".join(
        f"- {name}: search {what}." for name, what in SEARCHES.items() if name in run.toolbox.search
    )
    tools += "\n- wikipedia_lookup: the Wikipedia article for `query`, to get oriented."
    messages = load_prompt(
        "research",
        tools=tools,
        budget=str(budget),
        topic=run.brief.topic,
        goal=run.brief.goal,
        section=f"{section.title}: {section.purpose}",
        question=question,
    )
    hits: list[Hit] = []
    read: set[int] = set()
    found = 0
    for _ in range(budget):
        step = run.llm.complete("researcher", messages, Step)
        if step.action == "done":
            break
        run.report.steps += 1
        try:
            observation, claims = _act(run, step, section, question, hits, read)
        except ToolError as e:
            run.report.tool_errors += 1
            if str(e) not in run.report.errors and len(run.report.errors) < 10:
                run.report.errors.append(str(e))
            observation, claims = f"Error: {e}", 0
        found += claims
        messages = messages + [
            {"role": "assistant", "content": step.model_dump_json()},
            {"role": "user", "content": observation},
        ]
    else:
        run.report.out_of_budget.append(question)
    if not found:
        run.report.empty_questions.append(question)


def _act(
    run: _Run, step: Step, section: Section, question: str, hits: list[Hit], read: set[int]
) -> tuple[str, int]:
    """Do one action. Returns what the agent sees and the number of claims it produced."""
    if step.action == "wikipedia_lookup":
        page = run.toolbox.wikipedia(step.query)
        return (
            f"Wikipedia, {page.source.title} (orientation only, not citable):\n"
            f"{page.text[:WIKIPEDIA_PREVIEW]}",
            0,
        )
    if step.action in SEARCHES:
        if step.action not in run.toolbox.search:
            raise ToolError(f"{step.action} isn't available in this run")
        run.report.searches += 1
        new = run.toolbox.search[step.action](step.query)
        if not new:
            return f"No results for {step.query!r}. Try other terms or another search.", 0
        first = len(hits) + 1
        hits.extend(new)
        return "\n".join(_describe(n, h) for n, h in enumerate(new, first)), 0

    # read
    if not 1 <= step.hit <= len(hits):
        raise ToolError(f"there is no H{step.hit}; results so far are H1 to H{len(hits)}")
    if step.hit in read:
        raise ToolError(f"H{step.hit} was already read for this question")
    read.add(step.hit)
    run.report.reads += 1
    hit = hits[step.hit - 1]
    text, kind = _text(run, hit)
    claims = _extract(run, hit, text, section, question)
    if not claims:
        return f"Read H{step.hit} ({kind}): nothing that answers the question.", 0
    listed = "\n".join(f"- {e.claim}" for e in claims)
    return f"Read H{step.hit} ({kind}): {len(claims)} claims.\n{listed}", len(claims)


def _describe(n: int, hit: Hit) -> str:
    s = hit.source
    tags = [s.citation()]
    if hit.evidence_level:
        tags.append(hit.evidence_level)
    tags.append("full text" if hit.full_text else "abstract only")
    snippet = " ".join(hit.snippet.split())[:300]
    return f"[H{n}] {s.title} ({', '.join(tags)})\n    {snippet}"


def _text(run: _Run, hit: Hit) -> tuple[str, str]:
    """The text to extract from, and what it is. Falls back to the snippet (an abstract,
    for papers) when there is no free full text or it can't be fetched."""
    if hit.full_text:
        try:
            if hit.read_url not in run.pages:
                run.pages[hit.read_url] = run.toolbox.fetch(hit.read_url)
            return run.pages[hit.read_url].text, "full text"
        except ToolError:
            if not hit.snippet:
                raise
    if not hit.snippet:
        raise ToolError("no full text and no abstract to read")
    run.report.abstract_only += 1
    return hit.snippet, "abstract only"


def _extract(run: _Run, hit: Hit, text: str, section: Section, question: str) -> list[Evidence]:
    messages: list[Message] = load_prompt(
        "extract",
        topic=run.brief.topic,
        section=f"{section.title}: {section.purpose}",
        question=question,
        passages=f"[1] ({hit.source.citation()}: {hit.source.title})\n{text}",
    )
    claims = [c for c in run.llm.complete("cheap", messages, Extraction).claims if c.passage == 1]
    evidence = []
    for c in claims:
        verified = quote_in(c.quote, text)
        run.report.claims += 1
        run.report.unverified_quotes += not verified
        evidence.append(
            Evidence(
                claim=c.claim,
                quote=c.quote.strip() if verified else None,
                source=hit.source,
                evidence_level=hit.evidence_level,
                sections=[section.id],
                confidence="high" if verified else "low",
            )
        )
    run.evidence.extend(evidence)
    return evidence
